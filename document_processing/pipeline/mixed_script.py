"""Targeted dual-script OCR resolvers for fields that mix Latin and Cyrillic.

Two document families have fields whose mandatory printed format mixes Latin
and Cyrillic glyphs that no single OCR alphabet can emit alone:

1. ``BIRTHCERT`` ``Licence_number`` (``<ROMAN>-<CYR2> [№] <6 digits>``):
   ``OCRCyrillic`` cannot emit Roman ``I``/``V``/``X``, while ``OCRLatin``
   cannot emit Cyrillic. Because ``OCRCyrillic`` already runs on word 0, we
   locate its hyphen probability peak ``t*``, crop only the short left prefix
   for ``OCRLatin`` (CTC Viterbi over ``I..XXXIX`` with ``I<-{I,1,L,|}``
   aliases), and decode the 2-letter Cyrillic suffix directly on ``P_cyr[t*+1:]``
   (5-state backward Viterbi). Zero new weights, +~10 ms on birth certificates
   only, 0 ms elsewhere.

2. ``STS`` front fields:
   - ``Body_number`` (Latin-routed for VIN) can hold Cyrillic ``ОТСУТСТВУЕТ``.
   - ``Chassis_number`` (Cyrillic-routed for ``ОТСУТСТВУЕТ``) can hold an
     alphanumeric/VIN frame number.
   - ``Type_approval`` (Latin-routed, kept unsplit to preserve dots inside
     ``E-JP.SA01.34108``) starts with Cyrillic ``ТС`` or ``ЕАЭС`` before ``RU``.

All helpers degrade cleanly to the primary OCR reading when their structural
trigger does not match, so valid single-script readings incur zero extra OCR
calls and zero regressions.
"""
from __future__ import annotations

import re

import numpy as np


def _int_to_roman(n: int) -> str:
    vals = (
        (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),
        (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'),
    )
    out = []
    for v, s in vals:
        while n >= v:
            out.append(s)
            n -= v
    return ''.join(out)


#: Statutory ZAGS birth-certificate series cover Roman numerals I..XXXIX.
ROMAN_1_39 = tuple(_int_to_roman(i) for i in range(1, 40))
RUS_LETTERS = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'

_NEG_INF = -1e30


def _prep_roman_matrix() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mp = {'I': 1, 'V': 2, 'X': 3}
    encoded = []
    for r in ROMAN_1_39:
        ext = [0]
        for ch in r:
            ext.append(mp[ch])
            ext.append(0)
        sk = [False] * len(ext)
        for s in range(2, len(ext)):
            if ext[s] != 0 and ext[s] != ext[s - 2]:
                sk[s] = True
        encoded.append((ext, sk))
    n = len(encoded)
    s_max = max(len(ext) for ext, _ in encoded)
    ext_mat = np.zeros((n, s_max), dtype=np.int32)
    skip_mat = np.zeros((n, s_max), dtype=bool)
    end1 = np.zeros(n, dtype=np.int32)
    end2 = np.zeros(n, dtype=np.int32)
    for i, (ext, sk) in enumerate(encoded):
        length = len(ext)
        ext_mat[i, :length] = ext
        skip_mat[i, :length] = sk
        end1[i] = length - 1
        end2[i] = length - 2
    return ext_mat, skip_mat, end1, end2


_ROMAN_EXT, _ROMAN_SKIP, _ROMAN_END1, _ROMAN_END2 = _prep_roman_matrix()


def _make_regret_logp(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    lp = np.log(np.clip(probs, eps, 1.0))
    return lp - np.max(lp, axis=1, keepdims=True)


def _roman_ctc_viterbi(logp_4: np.ndarray) -> str:
    """Best Roman numeral in I..XXXIX over [T, 4] regret log-probs [blank, I, V, X]."""
    T = logp_4.shape[0]
    if T == 0:
        return ''
    n = _ROMAN_EXT.shape[0]
    dp = np.full((n, _ROMAN_EXT.shape[1]), _NEG_INF, dtype=np.float64)
    rows_idx = np.arange(n)
    dp[:, 0] = logp_4[0, _ROMAN_EXT[:, 0]]
    dp[:, 1] = logp_4[0, _ROMAN_EXT[:, 1]]

    for t in range(1, T):
        prev = dp
        m1 = np.full_like(prev, _NEG_INF)
        m1[:, 1:] = prev[:, :-1]
        best = np.maximum(prev, m1)
        m2 = np.full_like(prev, _NEG_INF)
        m2[:, 2:] = prev[:, :-2]
        best = np.where(_ROMAN_SKIP, np.maximum(best, m2), best)
        dp = best + logp_4[t, _ROMAN_EXT]

    sc = np.maximum(dp[rows_idx, _ROMAN_END1], dp[rows_idx, _ROMAN_END2])
    bi = int(np.argmax(sc))
    return ROMAN_1_39[bi] if sc[bi] > _NEG_INF / 2 else ''


def _ctc_best_2char_suffix(lp_b: np.ndarray, lp_c: np.ndarray, chars: str = RUS_LETTERS) -> str:
    """Exact 5-state backward CTC Viterbi for the best 2-letter string over [0..T)."""
    T, K = lp_c.shape
    if T < 2 or K == 0:
        return ''

    b2 = _NEG_INF
    c2 = np.full(K, _NEG_INF, dtype=np.float64)
    b1 = _NEG_INF
    b1_c2 = -1
    c1 = np.full(K, _NEG_INF, dtype=np.float64)
    c1_c2 = np.full(K, -1, dtype=np.int32)
    b0 = _NEG_INF
    b0_pair = (-1, -1)

    for t in range(T - 1, -1, -1):
        lb = float(lp_b[t])
        lc = lp_c[t]
        if t == T - 1:
            b2 = lb
            c2 = lc.copy()
        else:
            nb2 = lb + b2
            nc2 = lc + np.maximum(c2, b2)

            top1_idx = int(np.argmax(c2))
            top1_val = float(c2[top1_idx])
            if b1 >= top1_val:
                nb1, nb1_c2 = lb + b1, b1_c2
            else:
                nb1, nb1_c2 = lb + top1_val, top1_idx

            old = c2[top1_idx]
            c2[top1_idx] = _NEG_INF
            top2_idx = int(np.argmax(c2))
            top2_val = float(c2[top2_idx])
            c2[top1_idx] = old

            alt_val = np.full(K, top1_val, dtype=np.float64)
            alt_idx = np.full(K, top1_idx, dtype=np.int32)
            alt_val[top1_idx] = top2_val
            alt_idx[top1_idx] = top2_idx

            best_v = c1.copy()
            best_k = c1_c2.copy()

            m_b1 = b1 > best_v
            best_v = np.where(m_b1, b1, best_v)
            best_k = np.where(m_b1, b1_c2, best_k)

            m_alt = alt_val > best_v
            best_v = np.where(m_alt, alt_val, best_v)
            best_k = np.where(m_alt, alt_idx, best_k)

            nc1 = lc + best_v
            nc1_c2 = best_k

            best_c1_idx = int(np.argmax(c1))
            best_c1_val = float(c1[best_c1_idx])
            if b0 >= best_c1_val:
                nb0, nb0_pair = lb + b0, b0_pair
            else:
                nb0, nb0_pair = lb + best_c1_val, (best_c1_idx, int(c1_c2[best_c1_idx]))

            b2, c2, b1, b1_c2, c1, c1_c2, b0, b0_pair = (
                nb2, nc2, nb1, nb1_c2, nc1, nc1_c2, nb0, nb0_pair,
            )

    best_c1_now = int(np.argmax(c1))
    if b0 >= c1[best_c1_now]:
        score = b0
        i1, i2 = b0_pair
    else:
        score = float(c1[best_c1_now])
        i1, i2 = best_c1_now, int(c1_c2[best_c1_now])
    if i1 >= 0 and i2 >= 0 and score > _NEG_INF / 2:
        return chars[i1] + chars[i2]
    return ''


def _ocr_alphabet(engine) -> str:
    post = getattr(getattr(engine, 'model', None), 'postprocessings', None)
    if post and hasattr(post[0], 'alphabet'):
        return post[0].alphabet
    return ''


def decode_birthcert_series(
    word_patch: np.ndarray,
    ocr_cyr,
    ocr_lat,
    fallback_text: str,
    pad: float = 0.03,
    min_hyphen_prob: float = 0.01,
) -> tuple[str, bool]:
    """Decode a birth-certificate ``<ROMAN>-<CYR2>`` word patch.

    Returns ``(decoded_text, fired)``. When no hyphen peak >= ``min_hyphen_prob``
    is present or either half fails to decode, returns ``(fallback_text, False)``.
    """
    cyr_alpha = _ocr_alphabet(ocr_cyr)
    lat_alpha = _ocr_alphabet(ocr_lat)
    if '-' not in cyr_alpha or not all(c in lat_alpha for c in ('I', 'V', 'X')):
        return fallback_text, False
    if word_patch is None or word_patch.ndim < 2 or word_patch.shape[1] < 8:
        return fallback_text, False

    raw_cyr = ocr_cyr.predict_fv(word_patch)[ocr_cyr.model_name]['ocr_raw_output']
    pc = np.asarray(raw_cyr[0][0], dtype=np.float64)
    T = pc.shape[0]
    if T < 3:
        return fallback_text, False

    hyphen_idx = cyr_alpha.index('-') + 1
    if hyphen_idx >= pc.shape[1]:
        return fallback_text, False
    mid_hp = pc[1:T - 1, hyphen_idx]
    if float(np.max(mid_hp)) < min_hyphen_prob:
        return fallback_text, False

    t_star = 1 + int(np.argmax(mid_hp))
    w = word_patch.shape[1]
    x_star = int(round((t_star + 0.5) / T * w))
    x_l = max(2, min(w - 2, int(round(x_star + pad * w))))
    crop_l = word_patch[:, :x_l]

    raw_lat = ocr_lat.predict_fv(crop_l)[ocr_lat.model_name]['ocr_raw_output']
    pl = np.asarray(raw_lat[0][0], dtype=np.float64)
    if pl.shape[0] == 0:
        return fallback_text, False

    lp_l = _make_regret_logp(pl)
    i_candidates = [lp_l[:, lat_alpha.index('I') + 1]]
    for alias in ('1', 'L', '|'):
        if alias in lat_alpha:
            i_candidates.append(lp_l[:, lat_alpha.index(alias) + 1])

    lp4 = np.empty((pl.shape[0], 4), dtype=np.float64)
    lp4[:, 0] = lp_l[:, 0]
    lp4[:, 1] = np.maximum.reduce(i_candidates)
    lp4[:, 2] = lp_l[:, lat_alpha.index('V') + 1]
    lp4[:, 3] = lp_l[:, lat_alpha.index('X') + 1]
    roman = _roman_ctc_viterbi(lp4)
    if not roman:
        return fallback_text, False

    rus_chars = ''.join(c for c in RUS_LETTERS if c in cyr_alpha)
    rus_idx = [cyr_alpha.index(c) + 1 for c in rus_chars]
    lp_c = _make_regret_logp(pc[t_star + 1:])
    cyr2 = _ctc_best_2char_suffix(lp_c[:, 0], lp_c[:, rus_idx], rus_chars)
    if not cyr2:
        return fallback_text, False
    return f'{roman}-{cyr2}', True


def drop_birthcert_num_sign(words: list[str], series_fired: bool) -> list[str]:
    """Drop the middle ``№`` misread token when words are ``[series, noise, 5+digits]``."""
    if not series_fired or len(words) != 3:
        return words
    mid, num = words[1].strip(), words[2].strip()
    if num.isdigit() and len(num) >= 5 and len(mid) <= 2 and (not mid.isdigit() or len(mid) == 1):
        return [words[0], words[2]]
    return words


# ---------------------------------------------------------------------------
# STS mixed-script helpers (Body_number, Chassis_number, Type_approval)
# ---------------------------------------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def looks_like_absent_cyr(text: str) -> bool:
    """True if Cyrillic OCR reads an STS absence marker (``ОТСУТСТВУЕТ``, etc.)."""
    t = re.sub(r'\s+', ' ', (text or '').upper()).strip()
    if not t:
        return False
    if 'ОТСУТСТВ' in t or t in ('НЕТ', 'Б/Н', 'БН', 'НЕ УСТАНОВЛЕНО', 'НЕ УСТАНОВЛЕН'):
        return True
    if len(t) >= 8 and _levenshtein(t, 'ОТСУТСТВУЕТ') <= 3:
        return True
    return False


def looks_like_absent_lat(text: str) -> bool:
    """Trigger on Latin-routed ``Body_number`` to check whether it is Cyrillic ``ОТСУТСТВУЕТ``."""
    t = re.sub(r'\s+', '', (text or '').upper())
    if len(t) < 6:
        return False
    t_no0 = t.replace('0', 'O')
    return not any(c.isdigit() for c in t_no0)


def resolve_sts_body_number(lat_text: str, patches: list[np.ndarray], ocr_cyr) -> str:
    """Fallback to ``OCRCyrillic`` only when Latin ``Body_number`` has no digits."""
    if not patches or not looks_like_absent_lat(lat_text):
        return lat_text
    parts = [
        ocr_cyr.fix_errors('Body_number', ocr_cyr.predict(p)[ocr_cyr.model_name]['ocr_output'])
        for p in patches
    ]
    cyr_text = ' '.join(w for w in parts if w).strip()
    return cyr_text if looks_like_absent_cyr(cyr_text) else lat_text


def resolve_sts_chassis_number(cyr_text: str, patches: list[np.ndarray], ocr_lat) -> str:
    """Fallback to ``OCRLatin`` when Cyrillic ``Chassis_number`` is not an absence word."""
    t = (cyr_text or '').strip()
    if not patches or not t or looks_like_absent_cyr(t):
        return cyr_text
    has_digit = any(c.isdigit() for c in t)
    if not (has_digit or len(t) >= 6):
        return cyr_text
    parts = [
        ocr_lat.fix_errors('Chassis_number', ocr_lat.predict(p)[ocr_lat.model_name]['ocr_output'])
        for p in patches
    ]
    lat_text = ' '.join(w for w in parts if w).strip()
    return lat_text if any(c.isdigit() for c in lat_text) else cyr_text


_TA_TC_RE = re.compile(r'^TC\s*RU\s*([CE]-.+)$')
_TA_GEN_RE = re.compile(r'^([A-Z0-9]{2,5})\s*RU\s*([CE]-.+)$')


def resolve_sts_type_approval(lat_text: str, patches: list[np.ndarray], ocr_cyr) -> str:
    """Fix the Cyrillic ``ТС`` / ``ЕАЭС`` prefix on unsplit Latin ``Type_approval``."""
    t = (lat_text or '').strip()
    if not t:
        return lat_text
    m = _TA_TC_RE.match(t)
    if m:
        return f'ТС RU {m.group(1)}'
    m = _TA_GEN_RE.match(t)
    if not m or not patches:
        return lat_text
    prefix_lat, body = m.group(1), m.group(2)
    p0 = patches[0]
    if p0 is None or p0.ndim < 2 or p0.shape[1] < 16:
        return lat_text
    left = p0[:, :max(8, int(round(0.28 * p0.shape[1])))]
    cyr_left = re.sub(
        r'[^А-ЯЁ]', '',
        (ocr_cyr.predict(left)[ocr_cyr.model_name]['ocr_output'] or '').upper(),
    )
    if cyr_left:
        if 'ЕАЭС' in cyr_left or (len(cyr_left) >= 3 and _levenshtein(cyr_left[:4], 'ЕАЭС') <= 1):
            return f'ЕАЭС RU {body}'
        if cyr_left.startswith('ТС'):
            return f'ТС RU {body}'
    if re.match(r'^EA[3E9B8S]C$', prefix_lat):
        return f'ЕАЭС RU {body}'
    return lat_text


# ---------------------------------------------------------------------------
# STS CTC quote-run & legal-form cleanup (pure post-join string helper)
# ---------------------------------------------------------------------------

_STS_DQUOTE_RUN = re.compile(r'"{2,}')
# Single unsplit word with leading + trailing quote runs and interior quote(s):
# BiLSTM boundary hallucination on unsplit '<PREFIX> "<NAME>"'.
_STS_UNSPLIT_QUOTED = re.compile(r'^"{2,}([^"\s]+)"+([^"\s]+)"{2,}$')
_STS_OOO_TOKEN = re.compile(r'(?<!\S)[О0]{3}(?!\S)')
_STS_OOO_BEFORE_QUOTE = re.compile(r'(?<!\S)[О0]{3}(?=\s+")')


def clean_sts_ocr_field(field_name: str, text: str) -> str:
    """Clean STS CTC quote-run oscillations and ``ООО`` digit-zero confusions.

    Scoped to STS documents only (must not run before BIRTHCERT ruler cleanup).
    """
    if not text or not isinstance(text, str):
        return text

    if field_name == 'Issue_date':
        if '"' in text:
            return re.sub(r'\s+', ' ', text.replace('"', ' ')).strip()
        return text

    raw_words = text.split()
    if not raw_words:
        return text

    cleaned: list[str] = []
    for w in raw_words:
        m = _STS_UNSPLIT_QUOTED.match(w)
        if m:
            cleaned.append(f'{m.group(1)} "{m.group(2)}"')
        else:
            cleaned.append(_STS_DQUOTE_RUN.sub('"', w))

    # Merge inner boundary when adjacent raw words BOTH carried facing quote runs
    # (multi-word quoted legal name split by WordsDetector).
    for i in range(len(raw_words) - 1):
        if (re.search(r'"{2,}$', raw_words[i])
                and re.search(r'^"{2,}', raw_words[i + 1])
                and cleaned[i].endswith('"')
                and cleaned[i + 1].startswith('"')
                and len(cleaned[i]) > 1
                and len(cleaned[i + 1]) > 1):
            cleaned[i] = cleaned[i][:-1]
            cleaned[i + 1] = cleaned[i + 1][1:]

    out = ' '.join(cleaned)
    if field_name == 'Last_name_ru':
        out = _STS_OOO_TOKEN.sub(lambda m: 'ООО' if '0' in m.group(0) else m.group(0), out)
    elif field_name == 'Special_marks':
        out = _STS_OOO_BEFORE_QUOTE.sub(lambda m: 'ООО' if '0' in m.group(0) else m.group(0), out)
    return re.sub(r'\s+', ' ', out).strip()
