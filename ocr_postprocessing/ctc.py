"""The OCR output as it comes from the stamp OCR: a CTC probability matrix ``[T, C]``.

Column 0 is the blank, column ``i > 0`` is ``alphabet[i - 1]``; the alphabet is the
``Outputs[0].Alphabet`` of the model's ``model.json``. Everything in this package works
on that matrix, not on a string: a date, a number, a street or a department code is
scored whole against the matrix (``wildctc``), which is where the gain over the
plain best-path reading comes from.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_NEG_INF = -1e30


@dataclass
class CTCAlphabet:
    alphabet: str                       # without blank: column i > 0 -> alphabet[i - 1]
    index: dict = field(init=False, repr=False)

    def __post_init__(self):
        self.index = {ch: i + 1 for i, ch in enumerate(self.alphabet)}

    @classmethod
    def from_model_json(cls, path: str | Path) -> 'CTCAlphabet':
        """The alphabet of an OCR model folder (``model.json``) or of the file itself."""
        p = Path(path)
        if p.is_dir():
            p = p / 'model.json'
        return cls(json.loads(p.read_text('utf-8'))['Outputs'][0]['Alphabet'])


def as_matrix(probs) -> np.ndarray:
    """The model's output as it comes (``[1, T, C]``) or already ``[T, C]`` -> float32 ``[T, C]``."""
    m = np.asarray(probs, np.float32)
    return m[0] if m.ndim == 3 else m


def greedy(probs: np.ndarray, abc: CTCAlphabet) -> str:
    """Best path: the argmax of every row, repeats merged, blanks dropped."""
    idx = as_matrix(probs).argmax(axis=1)
    out, prev = [], -1
    for i in idx:
        if i != prev and i != 0:
            out.append(abc.alphabet[i - 1])
        prev = i
    return ''.join(out)


def min_char_prob(probs: np.ndarray) -> float:
    """Minimum argmax probability over emitted non-blank CTC runs (0.0 when empty)."""
    m = as_matrix(probs)
    if m.size == 0:
        return 0.0
    max_p = m.max(axis=1)
    idx = m.argmax(axis=1)
    ps = [float(max_p[t]) for t in range(len(idx)) if idx[t] != 0 and (t == 0 or idx[t] != idx[t - 1])]
    return min(ps) if ps else 0.0


def _log_add(a: float, b: float) -> float:
    if a <= _NEG_INF / 2:
        return b
    if b <= _NEG_INF / 2:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def exact_logprob(probs: np.ndarray, text: str, index: dict[str, int]) -> float:
    """Exact CTC forward log P(text | probs) without wildcards."""
    m = as_matrix(probs)
    seq: list[int] = []
    for ch in text:
        c = index.get(ch)
        if c is None:
            return _NEG_INF
        seq.append(c)
    t_steps = m.shape[0]
    seq_len = len(seq)
    if seq_len == 0:
        return float(np.sum(np.log(np.clip(m[:, 0].astype(np.float64), 1e-30, 1.0))))
    if seq_len > t_steps:
        return _NEG_INF
    states = 2 * seq_len + 1
    ext_idx = np.zeros(states, dtype=np.int32)
    ext_idx[1::2] = seq
    p = np.clip(m.astype(np.float64), 1e-30, 1.0)
    emit = p[:, ext_idx]

    can_skip = np.zeros(states, dtype=bool)
    for s in range(3, states, 2):
        if ext_idx[s] != ext_idx[s - 2]:
            can_skip[s] = True

    alpha = np.zeros(states, dtype=np.float64)
    alpha[0] = emit[0, 0]
    alpha[1] = emit[0, 1]
    scale = 0.0
    for t in range(1, t_steps):
        z = alpha.sum()
        if z <= 0.0:
            return _NEG_INF
        scale += math.log(z)
        alpha /= z
        nxt = alpha.copy()
        nxt[1:] += alpha[:-1]
        nxt[can_skip] += alpha[:-2][can_skip[2:]]
        alpha = nxt * emit[t]

    zf = alpha[states - 1] + alpha[states - 2]
    if zf <= 0.0:
        return _NEG_INF
    return scale + math.log(zf)


def prefix_beam_search(
    probs: np.ndarray,
    abc: CTCAlphabet,
    beam_size: int = 20,
    top_k_frame: int = 5,
    min_prob: float = 1e-4,
) -> list[tuple[str, float]]:
    """Exact CTC prefix beam search in log space, returning [(text, log_prob)] best-first."""
    m = as_matrix(probs)
    t_steps = m.shape[0]
    log_p = np.log(np.clip(m.astype(np.float64), 1e-30, 1.0))

    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    for t in range(t_steps):
        row = m[t]
        lrow = log_p[t]
        if row[0] > 1.0 - min_prob:
            lb = float(lrow[0])
            beam = {pref: (_log_add(pb + lb, pnb + lb), _NEG_INF) for pref, (pb, pnb) in beam.items()}
            continue

        nb = row[1:]
        cand_ids = np.where(nb >= min_prob)[0] + 1
        if len(cand_ids) > top_k_frame:
            order = np.argpartition(row[cand_ids], -top_k_frame)[-top_k_frame:]
            cand_ids = cand_ids[order]

        lb = float(lrow[0])
        new_beam: dict[tuple[int, ...], tuple[float, float]] = {}
        for pref, (pb, pnb) in beam.items():
            n_pb, n_pnb = new_beam.get(pref, (_NEG_INF, _NEG_INF))
            new_beam[pref] = (_log_add(n_pb, _log_add(pb + lb, pnb + lb)), n_pnb)

            last = pref[-1] if pref else -1
            for c_id in cand_ids:
                ci = int(c_id)
                lc = float(lrow[ci])
                if ci == last:
                    cpb, cpnb = new_beam.get(pref, (_NEG_INF, _NEG_INF))
                    new_beam[pref] = (cpb, _log_add(cpnb, pnb + lc))
                    npref = pref + (ci,)
                    npb, npnb = new_beam.get(npref, (_NEG_INF, _NEG_INF))
                    new_beam[npref] = (npb, _log_add(npnb, pb + lc))
                else:
                    npref = pref + (ci,)
                    npb, npnb = new_beam.get(npref, (_NEG_INF, _NEG_INF))
                    new_beam[npref] = (npb, _log_add(npnb, _log_add(pb + lc, pnb + lc)))

        if len(new_beam) > beam_size:
            beam = dict(sorted(
                new_beam.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_size])
        else:
            beam = new_beam

    out = [
        (''.join(abc.alphabet[i - 1] for i in pref), _log_add(pb, pnb))
        for pref, (pb, pnb) in beam.items()
    ]
    out.sort(key=lambda x: -x[1])
    return out


def join(mats: list[np.ndarray], abc: CTCAlphabet) -> np.ndarray:
    """Matrices of several crops of one field in a row, a space between them."""
    mats = [np.asarray(m, np.float32) for m in mats]
    if len(mats) == 1:
        return mats[0]
    sep = np.zeros((2, mats[0].shape[1]), np.float32)
    sep[0, abc.index[' ']] = 1
    sep[1, 0] = 1
    out = [mats[0]]
    for m in mats[1:]:
        out += [sep, m]
    return np.vstack(out)


class MatrixJoiner:
    """What ``decode.street_choice`` needs of an OCR: ``join`` and ``abc``."""

    def __init__(self, abc: CTCAlphabet):
        self.abc = abc

    def join(self, mats):
        return join(mats, self.abc)
