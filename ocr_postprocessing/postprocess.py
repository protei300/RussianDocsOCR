"""Fields of one stamp in, the same fields improved out.

Input - the fields of one registration stamp, as the field network of the client's
pipeline cuts them, each with the CTC matrix of the stamp OCR::

    [{'label': 'date' | 'addr_line' | 'issuer_line' | 'code' | 'house' | 'flat' | 'korp',
      'probs': np.ndarray [T, C]},          # softmax rows of the OCR (blank + alphabet)
     ...]                                   # any other keys are passed through

Output - the same list, in the same order, each field with ``raw`` (the plain best
path), ``text`` (the improved reading, in the form the field is written on the
stamp) and ``changed``; plus ``stamp`` - what the fields say together:
``date, region, district, locality, street, house, building, flat, code``.

How a field is improved (every step was measured on the stamp test, see README):

* **date** - every real date is scored whole against the matrix with a wildcard for
  the noise between its parts (``wildctc.best_date``), then written in the form the
  stamp uses («18 ОКТЯБРЯ 2007 Г.», «21.09.2023»), the form also scored on the matrix;
* **house, flat, korp** - the likeliest «number [letter] [/number]» on the matrix
  (``decode.best_number``);
* **code** - the reading and its department-code neighbours (FMS), scored on the
  matrix; the one that agrees with the place (region = first two digits) wins;
* **address lines** - cut into pieces by type words (region, district, locality,
  street, numbers) and linked through KLADR: region -> locality -> street, backed by
  the department code; a street is chosen among the found locality's streets on the
  matrix; a misread name word is replaced by the dictionary's word;
* **issuer lines** - words fixed by the unit names of the department code (FMS).

The code helps every other field: it gives the region (and with it the pool of
localities and streets) and the unit name, which names the city or district.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from . import rules
from .ctc import CTCAlphabet, MatrixJoiner, as_matrix, greedy, join
from .decode import best_number, code_scores, street_choice
from .dictionaries import AddressBook, DepartmentCodes
from .textnorm import MONTHS_GEN, RE_DATE_NUM, RE_DATE_WORD, digits_fixed, norm
from .wildctc import WildCTC, best_date

LABELS = ('date', 'addr_line', 'issuer_line', 'code', 'house', 'flat', 'korp')      # the client's field network
NET_CLASSES = ('date', 'place', 'street', 'house', 'building', 'flat', 'code')    # the service's fields_m
NUM_LABEL = {'house': 'house', 'flat': 'flat', 'korp': 'building'}
#: number type words inside an address line -> stamp field
NUM_WORDS = {'Д': 'house', 'ДОМ': 'house', 'КВ': 'flat', 'КВАРТИРА': 'flat', 'КОРП': 'building',
             'КОРПУС': 'building', 'К': 'building', 'СТР': 'structure', 'СТРОЕНИЕ': 'structure'}
STAMP_FIELDS = ('date', 'region', 'district', 'locality', 'street', 'house', 'building', 'structure', 'flat',
                'code')

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS = REPO_ROOT / 'service' / 'ml' / 'registration' / 'assets'


def _default_ref_path(env_name: str, filename: str) -> Path:
    explicit = os.environ.get(env_name)
    if explicit:
        return Path(explicit)
    models_root = Path(os.environ.get('RDOCS_MODELS_ROOT') or REPO_ROOT)
    refs_dir = Path(os.environ.get('RDOCS_REGISTRATION_REFS')
                    or (models_root / 'document_processing' / 'models' / 'RegistrationRefs'))
    candidate = refs_dir / filename
    if candidate.is_file():
        return candidate
    return ASSETS / filename


@dataclass
class References:
    """Where the dictionaries are. The same environment variables as the service."""
    addressru: Path = None          # KLADR/FIAS tree, AddressRU layout (folder or flat zip)
    fms_csv: Path = None            # department codes ``code,name``
    street_names: Path = None       # frequent street names of all KLADR, JSON list

    def __post_init__(self):
        self.addressru = Path(self.addressru or _default_ref_path('RDOCS_ADDRESSRU', 'addressru.zip'))
        self.fms_csv = Path(self.fms_csv or _default_ref_path('RDOCS_FMS_UNIT', 'fms_unit_2026-09-22.csv'))
        self.street_names = Path(self.street_names or _default_ref_path('RDOCS_STREET_NAMES', 'street_names_kladr.json'))

    def available(self) -> bool:
        return all(p.is_file() for p in (self.addressru, self.fms_csv, self.street_names))


# ------------------------------------------------------------------------------------------ dates
DATE_TAILS = ('', ' Г.', ' Г', 'Г.', ' ГОД', ' ГОДА')
_RE_DATE_YEAR_SUFFIX = re.compile(r'\s*Г\.?\s*$', re.IGNORECASE)


def strip_date_year_suffix(text: str) -> str:
    """Drop trailing 'г.' / 'г' from a stamp date text (blank-border artifact)."""
    return _RE_DATE_YEAR_SUFFIX.sub('', text.strip()).strip()


def date_text(value: str, mats: list[np.ndarray], index: dict) -> str:
    """'DD.MM.YYYY' -> the stamp's own form of it, the likeliest on the matrix: day with or without a
    zero, month as a word or a number, the parts by spaces or dots, with any trailing 'г.' dropped."""
    d, m, y = (int(x) for x in value.split('.'))
    days = [f'{d:02d}'] + ([str(d)] if d < 10 else [])
    cands = []
    for dd in days:
        for yy in (str(y), f'{y % 100:02d}'):                # «29.03.99» - a two-digit year is written too
            cands += [f'{dd} {MONTHS_GEN[m - 1]} {yy}{t}' for t in DATE_TAILS]
            cands += [f'{dd}.{m:02d}.{yy}{t}' for t in DATE_TAILS]
            cands += [f'{dd} {m:02d} {yy}{t}' for t in DATE_TAILS]
    wcs = [WildCTC(x, index, 1e-4) for x in mats]           # almost no wildcard: the whole text is scored
    for w in wcs:
        w.score_many([[c] for c in cands])
    best = max(cands, key=lambda c: sum(w.score([c]) for w in wcs))
    return strip_date_year_suffix(best)


def date_init(raw: str) -> tuple | None:
    """The date of the plain reading, if it has one - the start of the search."""
    t = digits_fixed(norm(raw))
    m = RE_DATE_NUM.search(t)
    if m:
        d, mo, y = int(m['d']), int(m['m']), int(m['y'])
    else:
        m = RE_DATE_WORD.search(t)
        if not m:
            return None
        mw = m['m']
        mo = next((i + 1 for i, w in enumerate(MONTHS_GEN) if w[:3] == mw[:3]), None)
        if mo is None:
            return None
        d, y = int(rules.fix_num(m['d'])), int(rules.fix_num(m['y']))
    if y < 100:
        y += 2000 if y < 50 else 1900
    return (d, mo, y) if 1 <= d <= 31 and 1 <= mo <= 12 else None


_RE_STRICT_NUM = re.compile(r'(?<!\d)(\d{2})[ .](\d{2})[ .]((?:19|20)\d{2})(?!\d)')
_RE_STRICT_WORD = re.compile(r'(?<!\d)(\d{1,2}) (' + '|'.join(MONTHS_GEN) + r') ((?:19|20)\d{2})(?!\d)')


def strict_date(raw: str) -> str | None:
    """'DD.MM.YYYY' if the reading holds exactly one whole date in a strict form («18 09 2018 Г.»,
    «18 СЕНТЯБРЯ 2018»), a real day not in the future; else None."""
    import datetime as dt
    t = norm(raw)
    hits = [(int(m[1]), int(m[2]), int(m[3])) for m in _RE_STRICT_NUM.finditer(t)]
    hits += [(int(m[1]), MONTHS_GEN.index(m[2]) + 1, int(m[3])) for m in _RE_STRICT_WORD.finditer(t)]
    if len(hits) != 1:
        return None
    d, m, y = hits[0]
    try:
        v = dt.date(y, m, d)
    except ValueError:
        return None
    return f'{d:02d}.{m:02d}.{y}' if v <= dt.date.today() and y >= 1950 else None


# ---------------------------------------------------------------------------------------- address
def address_pieces(text: str) -> list[tuple[str, str]]:
    """An address line -> pieces (kind, text): kind 'street', 'house' / 'flat' / 'building' /
    'structure' (the number), or 'place' (region, district, locality - the rules tell them apart)."""
    out = []
    for chunk in norm(text).split(','):
        toks = rules.tokens(chunk)
        if not toks:
            continue
        cur_kind, cur = None, []

        def flush(kind, items):
            if items:
                out.append((kind or 'place', ' '.join(items)))
        for i, t in enumerate(toks):
            nxt = toks[i + 1] if i + 1 < len(toks) else ''
            if t in NUM_WORDS and (re.match(r'[\dОЗБ]', nxt) or t not in ('Д', 'К')):
                flush(cur_kind, cur)
                cur_kind, cur = NUM_WORDS[t], []          # «Д. 58», «КВ. 495»; «Д. ИВАНОВКА» is a village
                continue
            if t in rules.STREET_T and cur_kind not in ('street',):
                flush(cur_kind, cur)
                cur_kind, cur = 'street', [t]
                continue
            if cur_kind in NUM_WORDS.values() and cur:     # «Д. 5 КВ 7»: a number takes one token
                flush(cur_kind, cur)
                cur_kind, cur = None, []
            if t in rules.REGION_T | rules.DISTRICT_T | rules.LOCALITY_T and cur_kind == 'street':
                flush(cur_kind, cur)
                cur_kind, cur = None, []
            cur.append(t)
        flush(cur_kind, cur)
    return out


def address_line_pieces(lines):
    previous_index, previous_text = -2, ''
    for index, text in lines:
        number = norm(text)
        # Пометка квартиры может остаться в конце предыдущего блока.
        # Продолжением считаем только соседний блок, целиком состоящий из номера.
        if (index == previous_index + 1
                and re.search(r'\b(?:КВ|КВАРТИРА)[\s.,№:]*$', norm(previous_text))
                and re.fullmatch(r'\d+(?:\s*-?\s*[А-Я])?(?:\s*/\s*\d+[А-Я]?)?[.,]?', number)):
            yield index, 'flat', rules.num_value(number)
        else:
            for kind, value in address_pieces(text):
                yield index, kind, value
        previous_index, previous_text = index, text


def _replace_words(raw: str, names: list[str], mat: np.ndarray | None = None, index: dict | None = None,
                   cutoff: float = 80, margin: float = 6.0) -> str:
    """Words of ``raw`` that are misreadings of the dictionary ``names`` -> the dictionary's word.

    Not touched: a word in another case of the same name («ОМСКОЙ», the name is «ОМСКАЯ»), numbers, type
    words, words shorter than 4 letters; a word that is another word of the same root («ЧАПАЕВА» and
    «ЧАПАЕВСК», «БИРОБИДЖАНСКИЙ» and «БИРОБИДЖАН») - more than two letters apart; a word cut by the edge of
    the crop («ЛОЯРОСЛАВЕЦКОМ» inside «МАЛОЯРОСЛАВЕЦКОМ»). With the line's matrix a change is kept only if
    the matrix finds the new line at most ``margin`` (log P) less likely than the reading."""
    vocab = {w for n in names for w in re.findall(r'[А-ЯЁ]+', norm(n)) if len(w) >= 4}
    if not vocab:
        return raw
    stems = {rules.stem(w) for w in vocab}
    vl = list(vocab)

    def fix(m):
        w = m.group(0)
        if len(w) < 4 or w in vocab or w in rules.ALL_T or w in rules.NUM_T or rules.stem(w) in stems:
            return w
        hit = process.extractOne(w, vl, scorer=fuzz.ratio)
        if not hit or hit[1] < cutoff:
            return w
        c = hit[0]
        if Levenshtein.distance(w, c) > 2 or w in c or c in w:
            return w
        return c
    new = re.sub(r'[А-ЯЁ]+', fix, raw)
    if new != raw and mat is not None:
        w = WildCTC(mat, index, 1e-4)
        if w.score([new]) < w.score([raw]) - margin:
            return raw
    return new


# ---------------------------------------------------------------------------------------------- main
class OCRPostprocessor:
    """One per process: the dictionaries are loaded once and kept in memory. Two inputs:
    ``process_crops`` - crops of the client's field network (labels ``LABELS``), ``process_boxes`` -
    boxes of the service's field network ``fields_m`` (labels ``NET_CLASSES``)."""

    def __init__(self, alphabet: CTCAlphabet | str | Path, refs: References | None = None, preload: bool = True,
                 vocabulary: bool = True):
        if hasattr(alphabet, 'alphabet'):                          # any alphabet object: the service's too
            alphabet = CTCAlphabet(alphabet.alphabet)
        elif isinstance(alphabet, Path) or (isinstance(alphabet, str) and Path(alphabet).exists()):
            alphabet = CTCAlphabet.from_model_json(alphabet)          # a model folder or its model.json
        else:
            alphabet = CTCAlphabet(str(alphabet))                     # the alphabet itself
        self.abc = alphabet
        self.refs = refs or References()
        import json
        self.dicts = rules.Dicts(AddressBook(self.refs.addressru), DepartmentCodes(self.refs.fms_csv))
        self.common_streets = json.loads(self.refs.street_names.read_text('utf-8')) \
            if self.refs.street_names.exists() else []
        self._codes = list(self.dicts.codes._load())
        # everything in memory before the first stamp: localities of every region with search keys
        self.load_seconds = self.dicts.book.preload(key=rules._key) if preload else 0.0
        for r in self.dicts.regions:
            self.dicts.locs(r.key)
        self._joiner = MatrixJoiner(self.abc)
        # the crop-level rules with their word vocabulary (``crop.CropImprover``), shared
        from .crop import CropImprover
        self.crops = CropImprover(self.abc, self.refs) if vocabulary else None

    # ---------------------------------------------------------------------------- public
    def process_crops(self, fields: list[dict]) -> dict:
        idx = self.abc.index
        out = [{k: v for k, v in f.items() if k != 'probs'} for f in fields]
        mats = [as_matrix(f['probs']) for f in fields]
        for o, m in zip(out, mats):
            o['raw'] = greedy(m, self.abc)
            o['text'] = o['raw']
        by = defaultdict(list)
        for i, f in enumerate(fields):
            by[f['label']].append(i)

        # dates: each date field on its own (a stamp may carry two)
        dates = []
        for i in by.get('date', []):
            v = self._date(mats[i], out[i]['raw'])
            out[i]['value'] = v
            raw_or_fmt = (
                out[i]['raw']
                if date_init(out[i]['raw']) == tuple(int(x) for x in v.split('.'))
                else date_text(v, [mats[i]], idx)
            )
            out[i]['text'] = strip_date_year_suffix(raw_or_fmt)
            dates.append(v)
        # numbers of their own fields
        nums = {'house': [], 'building': [], 'flat': []}
        for lab, fld in NUM_LABEL.items():
            for i in by.get(lab, []):
                raw = out[i]['raw']
                v = None
                if re.search(r'\d', raw):
                    r = best_number([mats[i]], idx, rules.num_value(raw))
                    v = r[0] if r else None
                v = v or raw
                out[i]['value'] = v
                # the stamp's own form of the same number stays («11-А», not «11А»)
                same = re.fullmatch(r'\d+(?:\s*[-/]?\s*[А-Я])?(?:\s*/\s*\d+[А-Я]?)?', norm(raw).strip())                     and rules.num_value(raw) == v
                out[i]['text'] = norm(raw).strip() if same else v
                nums[fld].append(v)
        # department code: the reading and its FMS neighbours on the matrix
        codes, code_i = None, None
        for i in by.get('code', []):
            m = re.search(r'([0-9ОЗБЧТ]{3})\s*[-–.]?\s*([0-9ОЗБЧТ]{2,3})', norm(out[i]['raw']))
            if m:
                read = f'{rules.fix_num(m.group(1))}-{rules.fix_num(m.group(2))}'
                codes, code_i = code_scores(read, [mats[i]], idx, self._codes), i
                break

        # address: the pieces of every line as the readings the rules know
        reads = defaultdict(list)
        street_lines = []
        address_lines = [(i, out[i]['raw']) for i in by.get('addr_line', [])]
        for i, kind, txt in address_line_pieces(address_lines):
            reads[kind].append({'text': txt, 'source': i})
            if kind == 'street':
                street_lines.append(i)
        for fld, vs in nums.items():
            reads[fld] += [{'text': v} for v in vs]
        # the unit name of the issuer lines names the region / city: an extra place hint, after the address
        issuer = ' '.join(out[i]['raw'] for i in by.get('issuer_line', []))
        reads['code'] = [{'text': codes['read']}] if codes else []
        sources = {}
        f = rules.stamp_fields(dict(reads), self.dicts, dates[0] if dates else None, None, codes,
                               provenance=sources)
        if 'region' not in f and issuer:
            r = self.dicts.book.region_in_text(issuer)
            if r is not None:
                f['region'] = r.name
        # street: dictionary names on the matrices of the lines that carry it
        if not self._verify_address_street(address_lines, f, sources):
            self._street(f, reads, [mats[i] for i in dict.fromkeys(street_lines)], by, out, mats)
        # back to the fields: code, address and issuer lines with dictionary words
        if code_i is not None and f.get('code'):
            out[code_i]['text'] = out[code_i]['value'] = f['code']
        names = [f[k] for k in ('region', 'district', 'locality', 'street') if f.get(k)]
        for i in by.get('addr_line', []):
            out[i]['text'] = _replace_words(out[i]['raw'], names, mats[i], idx)
        unit = self.dicts.codes.names(f['code']) if f.get('code') in self.dicts.codes else []
        for i in by.get('issuer_line', []):
            out[i]['text'] = _replace_words(out[i]['raw'], unit + names, mats[i], idx)
        # then the words no dictionary of this stamp knows: the vocabulary of all KLADR and FMS names
        if self.crops is not None:
            for i in by.get('addr_line', []) + by.get('issuer_line', []):
                out[i]['text'] = self.crops.words(out[i]['text'], mats[i])
        street_hint = None
        if not f.get('street') and not street_lines:
            # Используем исправленный текст и сохраняем исходный индекс блока,
            # чтобы исключить подтверждённую улицу при разборе административных полей.
            corrected = [
                {'text': text, 'source': i}
                for i in by.get('addr_line', [])
                for kind, text in address_pieces(out[i]['text']) if kind == 'place'
            ]
            match = self._exact_street(corrected, out)
            locality_source = 'addr_line'
            if match is None and len(by.get('addr_line', [])) == 1 and len(corrected) == 1:
                # На старых штампах город может быть напечатан в шапке,
                # а в адресной части могут остаться только улица и отдельные номера.
                match = self._street_from_header(corrected[0], by.get('issuer_line', []), out)
                locality_source = 'issuer_line'
            if match is not None:
                street_line, locality_line, locality, street = match
                # Повторяем разбор населённого пункта без строки улицы, чтобы сохранить
                # район, подтверждённый другими строками или справочником.
                place_reads = {**reads, 'place': [p for p in reads['place'] if p['source'] != street_line['source']]}
                place = rules.stamp_fields(place_reads, self.dicts, dates[0] if dates else None, None, codes)
                region = self.dicts.region_by_key2(locality.key[:2])
                f.update(region=region.name, locality=locality.name, street=street.name)
                if place.get('region') == region.name and place.get('locality') == locality.name and place.get('district'):
                    f['district'] = place['district']
                elif not place.get('district') or locality_source == 'issuer_line':
                    f.pop('district', None)
                sources['street'] = {
                    'field_index': street_line['source'],
                    'locality_index': locality_line['source'],
                    'locality_source': locality_source,
                    'street_key': street.key,
                }
                sources['locality'] = {'method': 'exact_pair', 'source': locality_source,
                                       'field_index': locality_line['source'], 'text': out[locality_line['source']]['raw']}

        if not f.get('street'):
            exact, street_hint = self._pair_in_header_region(by.get('addr_line', []), by.get('issuer_line', []), out)
            if exact:
                previous = dict(sources.get('locality', {}), value=f.get('locality'), region=f.get('region'))
                f.update(region=exact['region'], locality=exact['locality'], street=exact['street'])
                sources['locality'] = {
                    'method': 'exact_pair_in_header_region', 'source': 'addr_line',
                    'field_index': exact['locality_index'], 'text': out[exact['locality_index']]['raw'],
                    'region_source': 'issuer_line', 'region_text': exact['region_text'], 'previous': previous,
                }
                sources['street'] = {k: exact[k] for k in (
                    'field_index', 'locality_index', 'locality_source', 'street_key', 'raw_text', 'matched_text',
                )}

        # Улица может быть уже найдена, а город ещё отсутствовать.
        # Перед подстановкой города из шапки сверяем пару со справочником.
        if not f.get('street') or not f.get('locality'):
            pair = self._confirm_address_pair(by.get('addr_line', []), by.get('issuer_line', []), out, f)
            if pair:
                street_index, locality_index, source, locality, street = pair
                region = self.dicts.region_by_key2(locality.key[:2])
                if not f.get('street'):
                    # Значение района могло появиться из блока с улицей.
                    # Проверяем остальные блоки, прежде чем сохранять район.
                    other_reads = {**reads, 'place': [
                        item for item in reads['place'] if item['source'] != street_index
                    ]}
                    other = rules.stamp_fields(other_reads, self.dicts, dates[0] if dates else None, None, codes)
                    if not other.get('district'):
                        f.pop('district', None)
                f.setdefault('street', street.name)
                f.update(locality=locality.name, region=region.name)
                sources['street'] = {
                    'field_index': street_index, 'locality_index': locality_index,
                    'locality_source': source, 'street_key': street.key,
                }
                sources['locality'] = {'method': 'exact_pair', 'source': source, 'field_index': locality_index,
                                       'text': out[locality_index]['raw']}

        if not f.get('street'):
            match, remaining_hint = self._remaining_street(by.get('addr_line', []), out, f)
            if match:
                f['street'] = match['street']
                sources['street'] = {k: v for k, v in match.items() if k != 'street'}
            elif street_hint is None:
                street_hint = remaining_hint or self._street_by_shared_word(by.get('addr_line', []), by.get('issuer_line', []), out)
        # Ищем улицу в подтверждённом населённом пункте после основных правил.
        if not f.get('street'):
            lines = [(i, out[i]['text']) for i in by.get('addr_line', []) if out[i]['text']]
            street_hint = self._apply_confirmed_street(lines, f, sources, street_hint)
        if not f.get('street'):
            street_hint = self._street_from_unmarked_district(address_lines, f, sources, street_hint)
        if f.get('street'):
            street_hint = None

        for o in out:
            o['changed'] = o['text'] != o['raw']
        result = {'fields': out, 'stamp': {k: f[k] for k in STAMP_FIELDS if f.get(k)}}
        if sources:
            result['parse_sources'] = sources
        if street_hint:
            result['street_hint'] = street_hint
        locality_hint = self._locality_hint_from_header(by.get('issuer_line', []), out, f, sources)
        if locality_hint:
            result['locality_hint'] = locality_hint
        corrected_address = [(i, out[i]['text']) for i, _ in address_lines]
        address_search = self._search_ocr_address(address_lines, f, sources, locality_hint, street_hint,
                                                  corrected_address=corrected_address)
        if address_search:
            result['address_search'] = address_search
        return result

    def search_address_text(self, query, context=None):
        """Ищет адрес в том же справочнике, который используется для текста штампа."""
        parts = [part.strip() for part in re.split(r'[,;\n]+', query) if part.strip()]
        lines = []
        reads = defaultdict(list)
        for part in parts:
            words = rules.tokens(part)
            # Свободный ввод допускает пробел между городом и названием улицы.
            start = 1 if words and words[0] in rules.LOCALITY_T else 0
            if ' '.join(words[start:]) not in self._localities_by_name:
                for end in range(len(words) - 1, start, -1):
                    name = ' '.join(words[start:end])
                    if name in self._localities_by_name and words[end] not in rules.NUM_T:
                        lines.append(' '.join(words[:end]))
                        part = ' '.join(words[end:])
                        break
            lines.append(part)
        entries = list(enumerate(lines))
        for index, kind, value in address_line_pieces(entries):
            reads[kind].append({'text': value, 'source': index})
        sources = {}
        parsed = rules.stamp_fields(dict(reads), self.dicts, None, None, None, provenance=sources)
        if sources.get('locality', {}).get('method') != 'exact':
            # Для ручного ввода один однозначный населённый пункт не требует названия региона.
            explicit_cities = {'Г', 'ГОР', 'ГОРОД'}
            matches = {}
            for reading in reads['place']:
                words = rules.tokens(reading['text'])
                if not words:
                    continue
                marker = words[0] if words[0] in rules.LOCALITY_T else None
                name = ' '.join(words[1:] if marker else words)
                for place in self._localities_by_name.get(name, {}).values():
                    if marker in explicit_cities and place.type != 'ГОРОД':
                        continue
                    if marker in ('С', 'СЕЛО') and place.type != 'СЕЛО':
                        continue
                    matches[place.key] = place
            if len(matches) == 1:
                place = next(iter(matches.values()))
                region = self.dicts.region_by_key2(place.key[:2])
                if region:
                    parsed.update(locality=place.name, region=region.name)
                    sources['locality'] = {'method': 'exact'}
        locality_hint = None
        if context and not any(
                words[0] in rules.LOCALITY_T
                for _, text in entries if (words := rules.tokens(text))):
            places = self._localities_by_name.get(norm(context.get('locality')), {}).values()
            regions = {region.name for place in places
                       if (region := self.dicts.region_by_key2(place.key[:2]))
                       and norm(region.name) == norm(context.get('region'))}
            if regions:
                locality_hint = {'locality': norm(context.get('locality')), 'region': next(iter(regions))}
        return self._search_ocr_address(entries, parsed, sources, locality_hint) or {'query': query}

    def _search_ocr_address(self, lines, parsed, sources, locality_hint, street_hint=None, *, corrected_address=None):
        if not lines:
            return None
        # Строка для оператора сохраняет порядок блоков и подписи числовых полей.
        parts = [' '.join(text.split()).strip(' ,') for _, text in lines if text.strip(' ,')]
        pieces = {kind for _, text in lines for kind, _ in address_pieces(text)}
        numbers = {'house': 'Д.', 'building': 'КОРП.', 'structure': 'СТР.', 'flat': 'КВ.'}
        parts.extend(f'{label} {parsed[key]}' for key, label in numbers.items()
                     if parsed.get(key) and key not in pieces)
        if not parts:
            return None
        result = {'query': ', '.join(parts)}
        locality_source = sources.get('locality') or {}
        city = {key: parsed[key] for key in ('locality', 'region') if parsed.get(key)}
        if locality_source.get('source') == 'issuer_line' and city.get('locality'):
            # Подтверждённый город из шапки тоже нужен при отдельном поиске по строке OCR.
            result['city_from_header'] = city
        if locality_source.get('method') not in ('exact', 'exact_pair', 'exact_pair_in_header_region'):
            village = self._verify_village_address(corrected_address or lines, parsed.get('region'))
            if village:
                result['candidates'] = [
                    {**village, **{k: parsed[k] for k in numbers if parsed.get(k)}}]
                return result
            if not locality_hint:
                return result
            city = {key: locality_hint[key] for key in ('locality', 'region')}
            locality_source = {'method': 'exact'}
            result['city_from_header'] = city
        checked = city.copy()
        evidence = {'locality': locality_source}
        if self._verify_address_street(lines, checked, evidence):
            entries = [{'street': checked['street'], 'type': evidence['street']['type']}]
        else:
            match, alternatives = self._street_in_confirmed_place(lines, city, locality_source)
            entries = [{'street': match['street']}] if match else []
            if alternatives and alternatives.get('alternatives'):
                entries = alternatives['alternatives']
        # Подсказка по сохранившемуся слову дополняет поиск в том же городе.
        if not entries and street_hint and street_hint.get('street') and (
                norm(street_hint.get('locality')) == norm(city.get('locality'))):
            entries = [{**{k: street_hint[k] for k in ('street', 'street_key', 'type') if street_hint.get(k)},
                        'suggested': True}]
        if entries:
            result['candidates'] = [
                {**city, **entry, **{k: parsed[k] for k in numbers if parsed.get(k)}} for entry in entries]
        return result

    def _verify_village_address(self, lines, region_name):
        # Запись села должна быть дочерней для явно указанного города.
        cities = {}
        villages = []
        for index, text in lines:
            marker, *words = rules.tokens(self._street_line_name(text)) or ['']
            if marker in ('Г', 'ГОР', 'ГОРОД'):
                for city in self._localities_by_name.get(' '.join(words), {}).values():
                    region = self.dicts.region_by_key2(city.key[:2])
                    if city.type == 'ГОРОД' and region and norm(region.name) == norm(region_name):
                        cities[city.key] = (index, region)
            elif marker in ('С', 'СЕЛО') and words:
                villages.append((index, ' '.join(words)))
        if len(cities) != 1 or len(villages) != 1:
            return None
        city_key, (city_index, region) = next(iter(cities.items()))
        village_index, village_name = villages[0]
        if village_index <= city_index:
            return None
        places = [place for place in self.dicts.book.children(city_key)
                  if place.type == 'СЕЛО' and norm(place.name) == village_name]
        if len(places) != 1:
            return None
        place = places[0]
        names = set()
        for index, text in lines:
            if index <= village_index:
                continue
            words = rules.tokens(self._street_line_name(text))
            if words and words[0] in ('УЛ', 'УЛИЦА'):
                words = words[1:]
            if words and not set(words) & (rules.ALL_T | rules.NUM_T):
                names.add(self._verified_street_key(words))
        matches = [street for street in self.dicts.book.streets(place)
                   if self._verified_street_key(rules.tokens(street.name)) in names]
        if len({(street.name, street.type) for street in matches}) != 1:
            return None
        street = matches[0]
        return {'locality': place.name, 'region': region.name, 'street': street.name, 'type': street.type}

    def _locality_hint_from_header(self, indices, fields, parsed, sources):
        # Шапка может указывать место выдачи, поэтому найденный город остаётся подсказкой.
        if (sources.get('locality') or {}).get('method') in ('exact', 'exact_pair', 'exact_pair_in_header_region'):
            return None
        candidates = {city.key: (index, city) for index, city in self._header_cities(indices, fields)}
        if len(candidates) != 1:
            return None
        index, city = next(iter(candidates.values()))
        if norm(parsed.get('locality')) == norm(city.name):
            return None
        region = self.dicts.region_by_key2(city.key[:2])
        if region is None:
            return None
        return {'locality': city.name, 'region': region.name, 'method': 'explicit_city_in_header',
                'field_index': index, 'locality_key': city.key, 'text': fields[index]['text']}

    @cached_property
    def _localities_by_name(self):
        names = defaultdict(dict)
        for region in self.dicts.regions:
            places = self.dicts.locs(region.key)
            if region.type == 'ГОРОД':
                places = (*places, region)
            for place in places:
                names[norm(place.name)][place.key] = place
        return names

    @staticmethod
    def _street_line_name(text):
        # В одном блоке с улицей могут быть номера дома и квартиры.
        return re.split(
            r'[,;]|\s+(?:Д\.?|ДОМ|К\.?|КОРП\.?|КОРПУС|КВ\.?|КВАРТИРА|СТР\.?)\s*\d',
            norm(text), maxsplit=1,
        )[0].strip(' .')

    def _verify_address_street(self, lines, parsed, sources):
        # Составной результат может содержать два явно указанных адреса.
        if '/' in parsed.get('street', ''):
            return False
        # Явный тип населённого пункта ограничивает поиск одноимённых записей.
        locality = norm(parsed.get('locality'))
        if not locality or sources.get('locality', {}).get('method') not in (
                'exact', 'exact_pair', 'exact_pair_in_header_region'):
            return False
        city_markers = {'Г', 'ГОР', 'ГОРОД'}
        city_name = rules.tokens(locality)
        city_lines = [
            i for i, text in lines if (words := rules.tokens(text))
            and words[0] in city_markers and words[1:1 + len(city_name)] == city_name
        ]
        places = [place for place in self._localities_by_name.get(locality, {}).values()
                  if (region := self.dicts.region_by_key2(place.key[:2]))
                  and norm(region.name) == norm(parsed.get('region'))
                  and (not city_lines or place.type == 'ГОРОД')]
        if len(places) != 1:
            return False
        types = {'УЛ': 'УЛИЦА', 'УЛИЦА': 'УЛИЦА', 'ПР-КТ': 'ПРОСПЕКТ',
                 'ПЕР': 'ПЕРЕУЛОК', 'ПР-Д': 'ПРОЕЗД', 'ПРОЕЗД': 'ПРОЕЗД'}
        candidates = []
        pending = None
        for i, text in lines:
            words = rules.tokens(self._street_line_name(text))
            if pending:
                marker_index, kind, prefix = pending
                if words and words[0] not in rules.ALL_T | rules.NUM_T:
                    candidates.append((2, i, marker_index, kind, prefix + words))
                pending = None
            for kind, piece in address_pieces(text):
                label, *name = rules.tokens(piece)
                if kind == 'street' and label in types and name and name not in (['ИМ'], ['ИМЕНИ']):
                    candidates.append((2, i, i, types[label], name))
            label_tail = re.search(
                r'(?:^|[\s,])(УЛ|УЛИЦА|ПР-КТ|ПЕР|ПР-Д|ПРОЕЗД)[\s.,]*(?:(ИМ(?:ЕНИ)?)[\s.,]*)?$', norm(text))
            if label_tail:
                label, prefix = label_tail.groups()
                pending = (i, types[label], [prefix] if prefix else [])
            if city_lines and i > city_lines[-1] and len(words) >= 3 and words[0].isalpha():
                # Перед полным нумерованным названием может стоять повреждённая пометка.
                if re.fullmatch(r'\d+-(?:Я|Й|АЯ|ЫЙ|ОЙ)', words[1]) and words[0] not in rules.ALL_T | rules.NUM_T:
                    candidates.append((1, i, None, None, words[1:]))
        if not candidates:
            return False
        hits = []
        for priority, i, marker_index, kind, words in candidates:
            for street in self.dicts.book.streets(places[0]):
                if (kind is None or street.type == kind) and (
                        self._verified_street_key(words) == self._verified_street_key(rules.tokens(street.name))):
                    hits.append((priority, i, marker_index, street))
        if not hits:
            return False
        highest = max(hit[0] for hit in hits)
        matches = [hit for hit in hits if hit[0] == highest]
        if len({(hit[3].name, hit[3].type) for hit in matches}) != 1:
            return False
        _, index, marker_index, street = matches[0]
        keys = sorted({hit[3].key for hit in matches})
        parsed['street'] = street.name
        # Убираем район только при совпадении со строкой улицы и отсутствии отдельного подтверждения.
        district = parsed.get('district')
        if district and rules._key(district) == rules._key(street.name) and not any(
                rules._key(seg['raw']) == rules._key(district)
                for i, text in lines if i != index for seg in rules.segments([text])):
            parsed.pop('district', None)
        method = 'split_label' if marker_index is not None and marker_index != index else 'verified_address'
        sources['street'] = {'method': method, 'field_index': index, 'marker_index': marker_index,
                             'type': street.type}
        sources['street'].update({'street_key': keys[0]} if len(keys) == 1 else {'street_keys': keys})
        return True

    def _verified_street_key(self, words):
        # Сверяем варианты юбилейного названия, сохраняя число и остальные слова.
        name = re.sub(r'^(\d+)(?: |-)ЛЕТ(?:ИЯ)?(?= )', r'\1-ЛЕТИЯ', ' '.join(words))
        return self._numbered_street_key(name.split())

    def _street_from_unmarked_district(self, lines, parsed, sources, hint):
        district = parsed.get('district')
        if not district or not (parsed.get('house') or parsed.get('flat')) or (hint or {}).get('alternatives'):
            return hint
        # Явный район сохраняем, даже если его название есть в справочнике улиц.
        if any(seg['kind'] == 'district' and rules._key(seg['raw']) == rules._key(district)
               for seg in rules.segments([text for _, text in lines])):
            return hint
        key = self._verified_street_key(rules.tokens(district))
        index = next((i for i, text in lines
                      if self._verified_street_key(rules.tokens(self._street_line_name(text))) == key), None)
        if index is None:
            return hint
        # Строки с явной пометкой другого типа уже проверены отдельным правилом.
        if any(next_index == index and re.search(
                r'(?:^|[\s,])(?:УЛ|УЛИЦА|ПР-КТ|ПЕР|ПР-Д|ПРОЕЗД)[\s.,]*$', norm(text))
               for (_, text), (next_index, _) in zip(lines, lines[1:])):
            return hint
        locality = parsed.get('locality')
        if not locality:
            return hint or {'street': district, 'field_index': index, 'method': 'unmarked_district_candidate'}
        if sources.get('locality', {}).get('method') not in ('exact', 'exact_pair', 'exact_pair_in_header_region'):
            return hint
        places = [place for place in self._localities_by_name.get(norm(locality), {}).values()
                  if (region := self.dicts.region_by_key2(place.key[:2]))
                  and norm(region.name) == norm(parsed.get('region'))]
        if len(places) != 1:
            return hint
        entries = [street for street in self.dicts.book.streets(places[0])
                   if self._verified_street_key(rules.tokens(street.name)) == key]
        if not entries or {entry.type for entry in entries} != {'УЛИЦА'} or len({entry.name for entry in entries}) != 1:
            return hint
        keys = sorted({entry.key for entry in entries})
        parsed['street'] = entries[0].name
        parsed.pop('district')
        sources['street'] = {'method': 'confirmed_unmarked_district', 'field_index': index}
        sources['street'].update({'street_key': keys[0]} if len(keys) == 1 else {'street_keys': keys})
        return None

    def _apply_confirmed_street(self, lines, parsed, sources, hint):
        if parsed.get('street'):
            return hint
        match, late_hint = self._street_in_confirmed_place(lines, parsed, sources.get('locality'))
        if not match:
            # Дополняем прежнюю подсказку, если полное имя указывает на ту же запись.
            if hint and late_hint and late_hint.get('street_key') == hint.get('street_key'):
                return {**hint, **late_hint}
            # Показываем все точные совпадения, если прежняя подсказка даёт один вариант.
            if late_hint and late_hint.get('alternatives'):
                return late_hint
            return hint or late_hint
        parsed['street'] = match['street']
        district = parsed.get('district')
        if district and rules._key(district) == rules._key(match['street']):
            # Сохраняем явно обозначенный район, даже если его название совпадает с улицей.
            typed = rules.segments([text for _, text in lines])
            if not any(seg['kind'] == 'district' and rules._key(seg['raw']) == rules._key(district) for seg in typed):
                parsed.pop('district', None)
        sources['street'] = {key: value for key, value in match.items() if key != 'street'}
        return None

    def _street_in_confirmed_place(self, lines, parsed, locality_source):
        """Сверяет улицу со справочником подтверждённого населённого пункта."""
        # Приблизительно найденный город может дать улицу по другому адресу.
        # Требуем единственную запись населённого пункта в выбранном регионе.
        if (locality_source or {}).get('method') not in ('exact', 'exact_pair', 'exact_pair_in_header_region'):
            return None, None
        places = [p for p in self._localities_by_name.get(norm(parsed.get('locality')), {}).values()
                  if (region := self.dicts.region_by_key2(p.key[:2]))
                  and norm(region.name) == norm(parsed.get('region'))]
        if len(places) != 1:
            return None, None
        place = places[0]
        streets = self.dicts.book.streets(place)
        place_name = norm(place.name)
        place_indices = [
            i for i, text in lines
            if norm(text).strip(' .,') == place_name
            or any(seg['kind'] == 'locality' and norm(seg['raw']) == place_name for seg in rules.segments([text]))
        ]
        place_index = max(place_indices, default=-1)

        # На старом штампе «ул.», «пр-кт» или «пер.» могут стоять в конце блока,
        # а название — в следующем блоке.
        # Сверяем название только с записями указанного типа.
        split_types = {'УЛ': 'УЛИЦА', 'УЛИЦА': 'УЛИЦА', 'ПР-КТ': 'ПРОСПЕКТ', 'ПЕР': 'ПЕРЕУЛОК'}
        split_matches = {}
        non_street_indices = set()
        for (marker_index, text), (i, continuation) in zip(lines, lines[1:]):
            marker = re.search(r'(?:^|[\s,])(УЛ|УЛИЦА|ПР-КТ|ПЕР)[\s.,]*(?:(ИМ(?:ЕНИ)?)[\s.,]*)?$', norm(text))
            if not marker:
                continue
            label, prefix = marker.groups()
            street_type = split_types[label]
            if street_type != 'УЛИЦА':
                non_street_indices.add(i)
            name = self._street_line_name(continuation)
            if not name or not name[0].isalpha():
                continue
            if prefix:
                name = f'{prefix} {name}'
            for street in streets:
                if street.type == street_type and rules.tokens(street.name) == rules.tokens(name):
                    split_matches[street.key] = {
                        'street': street.name, 'field_index': i, 'marker_index': marker_index,
                        'street_key': street.key, 'method': 'split_label',
                    }
        if split_matches:
            return (next(iter(split_matches.values())) if len(split_matches) == 1 else None), None

        candidates = []
        markers = rules.ALL_T | rules.NUM_T
        for i, text in lines:
            if i <= place_index:
                # Строка без пометки перед населённым пунктом может обозначать район.
                continue
            if i in non_street_indices:
                # После «пр-кт» или «пер.» не ищем совпадения среди объектов другого типа.
                continue
            words = rules.tokens(self._street_line_name(text))
            if (words and not markers.intersection(words)
                    and ' '.join(words) != norm(place.name) and not any(word.isdigit() for word in words)):
                candidates.append((i, words))

        # Без пометки типа одно имя может совпасть и с улицей, и с площадью.
        matches = {}
        for i, words in candidates:
            for street in streets:
                if rules.tokens(street.name) == words:
                    matches[street.key] = (i, street)
        if len(matches) == 1:
            i, street = next(iter(matches.values()))
            return {'street': street.name, 'field_index': i, 'street_key': street.key,
                    'method': 'confirmed_locality'}, None
        if matches:
            variants = [{'street': s.name, 'type': s.type, 'street_key': s.key}
                        for _, s in sorted(matches.values(), key=lambda item: (item[1].type, item[1].name))]
            return None, {'locality': place.name, 'method': 'ambiguous_street', 'alternatives': variants}

        # Для подсказки требуем совпадения двух целых слов и сравниваем название полностью.
        similar = {}
        for i, words in candidates:
            if len(words) < 2:
                continue
            for street in streets:
                street_words = rules.tokens(street.name)
                if len(set(words) & set(street_words)) < 2:
                    continue
                distance = Levenshtein.distance(' '.join(words), ' '.join(street_words))
                if street.key not in similar or distance < similar[street.key][0]:
                    similar[street.key] = (distance, i, street)
        ranked = sorted(similar.values(), key=lambda item: item[0])
        # Допускаем до двух правок. Следующий кандидат должен требовать ещё хотя бы две.
        if ranked and ranked[0][0] <= 2 and (len(ranked) == 1 or ranked[1][0] >= ranked[0][0] + 2):
            distance, i, street = ranked[0]
            return None, {'street': street.name, 'type': street.type, 'locality': place.name,
                          'street_key': street.key, 'field_index': i, 'distance': distance,
                          'method': 'similar_full_street'}
        return None, None

    def _explicit_regions(self, words):
        """Ищет название региона рядом с обозначением его типа."""
        for region in self.dicts.regions:
            if region.type == 'ГОРОД':
                continue
            width = len(rules.tokens(region.name))
            key = rules._key(region.name)
            for start in range(len(words) - width + 1):
                end = start + width
                typed = ((start > 0 and words[start - 1] in rules.REGION_T)
                         or (end < len(words) and words[end] in rules.REGION_T))
                if typed and rules._key(' '.join(words[start:end])) == key:
                    yield region
                    break

    def _pair_in_header_region(self, address_indices, header_indices, fields):
        """Сверяет населённый пункт с указанным типом и отдельную строку улицы по региону из шапки."""
        if len(address_indices) < 2 or not header_indices:
            return None, None
        header = ' '.join(fields[i]['raw'] for i in header_indices)
        regions = list(self._explicit_regions(rules.tokens(header)))
        if len(regions) != 1:
            return None, None
        region = regions[0]
        lines = {i: rules.tokens(fields[i]['raw']) for i in address_indices}
        address_regions = {r.key for r in self._explicit_regions([word for words in lines.values() for word in words])}
        if address_regions - {region.key}:
            return None, None

        locality_types = {
            'Г': {'ГОРОД'}, 'ГОР': {'ГОРОД'}, 'ГОРОД': {'ГОРОД'},
            'С': {'СЕЛО'}, 'СЕЛО': {'СЕЛО'}, 'Д': {'ДЕРЕВНЯ'}, 'ДЕР': {'ДЕРЕВНЯ'},
            'ПОС': {'ПОСЕЛОК', 'ПОСЕЛЕНИЕ', 'ПОСЕЛОК ГОРОДСКОГО ТИПА'},
        }
        place_lines = [(i, ' '.join(words[1:]), locality_types[words[0]])
                       for i, words in lines.items() if len(words) > 1 and words[0] in locality_types]
        if len(place_lines) != 1:
            return None, None
        locality_index, name, types = place_lines[0]
        markers = rules.REGION_T | rules.DISTRICT_T | rules.LOCALITY_T | rules.NUM_T
        street_lines = {i: words[1:] if words[0] in ('УЛ', 'УЛИЦА') else words
                        for i, words in lines.items()
                        if i > locality_index and words and not markers.intersection(words)}
        if not street_lines:
            return None, None
        street_variants = {}
        for i, words in street_lines.items():
            street_variants[i] = {tuple(words): fields[i]['raw']}
            corrected = rules.tokens(fields[i]['text'])
            if corrected and corrected[0] in ('УЛ', 'УЛИЦА'):
                corrected = corrected[1:]
            # Постобработка могла исправить один символ («МЯЧУРИНА» → «МИЧУРИНА»).
            # Для сверки сохраняем оба варианта.
            raw_name, corrected_name = ' '.join(words), ' '.join(corrected)
            if len(raw_name) == len(corrected_name) and Levenshtein.distance(raw_name, corrected_name) == 1:
                street_variants[i][tuple(corrected)] = fields[i]['text']

        exact, approximate = {}, {}
        for place in self.dicts.locs(region.key):
            if norm(place.type) not in types:
                continue
            distance = Levenshtein.distance(name, norm(place.name), score_cutoff=2)
            if distance and (distance > 2 or len(name) < 7 or len(place.name) < 7):
                continue
            for street in self.dicts.book.streets(place):
                if street.type != 'УЛИЦА':
                    continue
                street_words = tuple(rules.tokens(street.name))
                for index, variants in street_variants.items():
                    if street_words in variants:
                        matches = approximate if distance else exact
                        matches[(place.key, street.key)] = {
                            'field_index': index, 'locality_index': locality_index,
                            'locality_source': 'addr_line', 'street_key': street.key,
                            'street': street.name, 'locality': place.name, 'region': region.name,
                            'region_text': header, 'method': 'approximate_locality' if distance else 'exact_pair',
                            'raw_text': fields[index]['raw'], 'matched_text': variants[street_words],
                        }
        if len(exact) == 1:
            return next(iter(exact.values())), None
        if not exact and len(approximate) == 1:
            return None, next(iter(approximate.values()))
        return None, None

    def _remaining_street(self, indices, fields, parsed):
        """Проверяет строку целиком, если штатный разбор оставил улицу пустой."""
        if len(indices) < 2:
            return None, None
        street_index = indices[-1]
        street_words = rules.tokens(fields[street_index]['text'])
        if not street_words or set(street_words) & (rules.REGION_T | rules.DISTRICT_T):
            return None, None

        locality_name = norm(parsed.get('locality'))
        region_name = norm(parsed.get('region'))
        locations = {}
        for index in indices[:-1]:
            words = rules.tokens(fields[index]['text'])
            if not words:
                continue
            marker = words[0] if words[0] in rules.LOCALITY_T else None
            name = ' '.join(words[1:] if marker else words)
            corrected_city = False
            if not name or (not marker and locality_name and name != locality_name):
                # Допускаем один лишний символ с любого края названия города («НМОСКВА»).
                # Замены внутри названия оставляют совпадение неоднозначным.
                if not locality_name or len(name) != len(locality_name) + 1 or locality_name not in (name[1:], name[:-1]):
                    continue
                name = locality_name
                corrected_city = True
            for place in self._localities_by_name.get(name, {}).values():
                if marker in ('Г', 'ГОР', 'ГОРОД') and place.type != 'ГОРОД':
                    continue
                if corrected_city and place.type != 'ГОРОД':
                    continue
                region = self.dicts.region_by_key2(place.key[:2])
                if region_name and region and norm(region.name) != region_name:
                    continue
                locations[place.key] = (index, marker, place)
        if len(locations) != 1:
            return None, None

        index, marker, place = next(iter(locations.values()))
        # При расхождении типа со справочником оставляем результат подсказкой.
        conflict = marker in ('С', 'СЕЛО') and place.type != 'СЕЛО'
        key = self._numbered_street_key(street_words)
        exact, hints = {}, {}
        for street in self.dicts.book.streets(place):
            if street.type != 'УЛИЦА':
                continue
            candidate = rules.tokens(street.name)
            evidence = {'field_index': street_index, 'locality_index': index,
                        'locality_source': 'addr_line', 'street_key': street.key, 'street': street.name}
            if self._numbered_street_key(candidate) == key:
                exact[street.key] = evidence
            elif (len(street_words) == len(candidate) == 2
                  and street_words[0][:1] == candidate[0][:1]
                  and min(len(street_words[1]), len(candidate[1])) >= 5
                  and Levenshtein.distance(street_words[1], candidate[1]) <= 2
                  and (street_words[1] == candidate[1] or min(len(street_words[0]), len(candidate[0])) == 1)):
                hints[street.key] = {**evidence, 'locality': place.name}
        if len(exact) == 1 and not conflict:
            return next(iter(exact.values())), None
        if not exact and len(hints) == 1:
            return None, next(iter(hints.values()))
        return None, None

    @staticmethod
    def _numbered_street_key(words):
        if len(words) > 1 and re.fullmatch(r'\d+-(?:Я|Й|АЯ|ЫЙ|ОЙ)', words[0]):
            return (*words[1:], words[0])
        return tuple(words)

    def _exact_street(self, places, fields):
        """Ищет единственную улицу в населённом пункте, явно указанном строкой выше."""
        markers = rules.REGION_T | rules.DISTRICT_T | rules.LOCALITY_T | rules.STREET_T | rules.NUM_T
        localities, candidates, region_keys = [], [], set()
        for line in places:
            tokens = rules.tokens(line['text'])
            if not tokens:
                continue
            if set(tokens) & rules.REGION_T:
                name = ' '.join(t for t in tokens if t not in rules.REGION_T)
                region_keys.update(r.key for r in self.dicts.regions if norm(r.name) == name)
            elif len(tokens) > 1 and tokens[0] in rules.LOCALITY_T and not markers.intersection(tokens[1:]):
                localities.append((line, tokens[0], ' '.join(tokens[1:])))
            elif not markers.intersection(tokens):
                raw = fields[line['source']]['raw']
                if len(address_pieces(raw)) == 1 and not markers.intersection(rules.tokens(raw)):
                    candidates.append((line, ' '.join(tokens)))
        if len(localities) != 1 or not candidates:
            return None
        locality_line, marker, name = localities[0]
        hits = {}
        for locality in self._localities_by_name.get(name, {}).values():
            if region_keys and locality.key[:2] not in region_keys:
                continue
            if marker in ('Г', 'ГОР', 'ГОРОД') and locality.type != 'ГОРОД':
                continue
            for street in self.dicts.book.streets(locality):
                for line, text in candidates:
                    if line['source'] > locality_line['source'] and street.type == 'УЛИЦА' and norm(street.name) == text:
                        hits[(line['source'], street.key)] = (line, locality_line, locality, street)
        return next(iter(hits.values())) if len(hits) == 1 else None

    @cached_property
    def _cities_by_stem(self):
        cities = defaultdict(dict)
        for places in self._localities_by_name.values():
            for place in places.values():
                if place.type == 'ГОРОД':
                    cities[rules._key(place.name)][place.key] = place
        return cities

    def _street_from_header(self, line, header_indices, fields):
        """Сверяет улицу без пометки с городом, явно указанным в шапке."""
        # Убираем случайную точку или кавычку по краям блока.
        # Пунктуацию внутри названия учитываем при точной сверке со справочником.
        address = norm(fields[line['source']]['text']).strip(' .,;:!"()')
        raw = fields[line['source']]['raw']
        markers = rules.ALL_T | rules.NUM_T
        if (len(address_pieces(raw)) != 1
                or markers.intersection(rules.tokens(raw) + rules.tokens(address))
                or not re.fullmatch(r'[А-Я-]+(?: [А-Я-]+)*', address)):
            return None

        hits = {}
        for i, locality in self._header_cities(header_indices, fields):
            for street in self.dicts.book.streets(locality):
                if street.type == 'УЛИЦА' and norm(street.name) == address:
                    hits[(locality.key, street.key)] = (line, {'source': i}, locality, street)
        return next(iter(hits.values())) if len(hits) == 1 else None

    def _header_cities(self, indices, fields):
        for i in indices:
            # Маркер города может стоять после ведомства, как в «ПВО УВД Г. УССУРИЙСКА».
            # Читаем название города до знака препинания или конца строки с учётом склонения.
            for city in re.finditer(
                r'(?<![А-Я0-9-])(?:Г(?:ОР)?\s*\.\s*|Г(?:ОР)?\s+|ГОРОД(?:А|У|Е)?\s+)([А-Я-]+(?: [А-Я-]+)*)(?=\s*[.,;:!"()]|$)',
                norm(fields[i]['text']),
            ):
                # Возвращаем название к словарной форме по основе («ЧЕЛЯБИНСКА» → «ЧЕЛЯБИНСК»).
                # Прилагательные в названиях районов обрабатывает adj_nom().
                for locality in self._cities_by_stem.get(rules._key(city[1]), {}).values():
                    yield i, locality

    def _confirm_address_pair(self, address_indices, header_indices, fields, parsed):
        """Ищет точное совпадение улицы в городе, подтверждённом другим блоком."""
        city_markers = {'Г', 'ГОР', 'ГОРОД', 'ГОРОДА', 'ГОРОДУ', 'ГОРОДЕ'}
        city_lines = {}
        city_crop_indices = set()
        for i in address_indices:
            for segment in rules.segments([fields[i]['text']]):
                if segment['kind'] == 'locality':
                    city_crop_indices.add(i)
            words = rules.tokens(fields[i]['text'])
            if not words:
                continue
            marked = words[0] in city_markers
            name = ' '.join(words[1:] if marked else words)
            for city in self._localities_by_name.get(name, {}).values():
                if city.type == 'ГОРОД':
                    city_lines[city.key] = (i, city)

        if city_lines:
            locations, source = city_lines, 'addr_line'
        else:
            locations = {city.key: (i, city) for i, city in self._header_cities(header_indices, fields)}
            source = 'issuer_line'
        if len(locations) != 1:
            return None

        city_index, city = next(iter(locations.values()))
        type_names = {
            'УЛ': 'УЛИЦА', 'УЛИЦА': 'УЛИЦА', 'ПР': 'ПРОСПЕКТ', 'ПР-КТ': 'ПРОСПЕКТ',
            'ПР-Т': 'ПРОСПЕКТ', 'ПРОСП': 'ПРОСПЕКТ', 'ПРОСПЕКТ': 'ПРОСПЕКТ',
            'ПЕР': 'ПЕРЕУЛОК', 'ПЕРЕУЛОК': 'ПЕРЕУЛОК', 'ПР-Д': 'ПРОЕЗД', 'ПРОЕЗД': 'ПРОЕЗД',
        }
        hits = {}
        known_street = rules.tokens(parsed.get('street') or '')
        for i in address_indices:
            if i == city_index or (source == 'addr_line' and i < city_index):
                continue
            for text in dict.fromkeys((fields[i]['text'], fields[i]['raw'])):
                words = rules.tokens(text)
                if not words or set(words) & (rules.REGION_T | rules.DISTRICT_T):
                    continue
                street_type = type_names.get(words[0])
                name = words[1:] if street_type else words
                # Начало слова «ГОРЬКОГО» можно ошибочно принять за маркер города.
                # В таком случае проверяем весь блок целиком.
                if i in city_crop_indices and words[0] in rules.LOCALITY_T:
                    continue
                if not name or (known_street and name != known_street):
                    continue
                for street in self.dicts.book.streets(city):
                    if (street_type is None or street_type == street.type) and rules.tokens(street.name) == name:
                        hits[(i, street.key)] = (i, city_index, source, city, street)
        return next(iter(hits.values())) if len(hits) == 1 else None

    def _street_by_shared_word(self, address_indices, header_indices, fields):
        """Предлагает одну улицу из справочника по целому распознанному слову."""
        if not address_indices:
            return None
        street_index = address_indices[-1]
        words = rules.tokens(fields[street_index]['text'])
        markers = rules.ALL_T | rules.NUM_T
        if len(words) < 2 or markers.intersection(words) or any(not word.isalpha() for word in words):
            return None
        shared_candidates = {word for word in words if len(word) >= 4}
        if not shared_candidates:
            return None

        places = [s for i in address_indices for s in rules.segments([fields[i]['text']])]
        city_lines = [
            (i, tokens) for i in address_indices[:-1]
            if (tokens := rules.tokens(fields[i]['text'])) and tokens[0] in ('Г', 'ГОР', 'ГОРОД')
        ]
        if len(city_lines) == 1:
            i, tokens = city_lines[0]
            regions = {norm(s['raw']) for s in places if s['kind'] == 'region'}
            locations = {
                p.key: (i, p) for p in self._localities_by_name.get(' '.join(tokens[1:]), {}).values()
                if p.type == 'ГОРОД'
                and (not regions or norm(self.dicts.region_by_key2(p.key[:2]).name) in regions)
            }
            source = 'addr_line'
        elif len(address_indices) == 1:
            locations = {p.key: (i, p) for i, p in self._header_cities(header_indices, fields)}
            source = 'issuer_line'
        else:
            return None
        if len(locations) != 1:
            return None

        index, locality = next(iter(locations.values()))
        hits = {}
        for street in self.dicts.book.streets(locality):
            candidate = rules.tokens(street.name)
            common = shared_candidates.intersection(candidate)
            if street.type == 'УЛИЦА' and common and candidate != words:
                hits[street.key] = {
                    'field_index': street_index, 'locality_index': index,
                    'locality_source': source, 'street_key': street.key,
                    'locality': locality.name, 'street': street.name, 'matched_words': sorted(common),
                }
        return next(iter(hits.values())) if len(hits) == 1 else None

    # ---------------------------------------------------------------------------- place on the matrix
    #: fields chosen on the matrices of the place boxes, in this order (each narrows the next)
    place_ctc = ('region', 'district', 'locality')
    place_margin = 8.0
    #: these fields, once found by the rules, are replaced on the matrix only by a piece typed as them
    place_typed_only = ('region',)
    street_ml, street_mc, street_limit = 10.0, 15.0, 150   # the street: margins for the locality's streets / frequent names           # log P a dictionary name may lose to the free reading of its box
    place_limit = 20

    def _place_ctc(self, f: dict, boxes: list) -> None:
        """Region, district, locality chosen on the matrices of the place boxes, as the street is: for
        every place piece the dictionary names most like its words - regions; the region's districts; the
        region's localities (all cities when the region is unknown) - each scored whole on the box's
        matrices; the best one at most ``place_margin`` worse than the piece's own reading wins. A piece
        typed as another field, or already taken by another field, is not tried."""
        d = self.dicts
        for field in self.place_ctc:
            reg = next((r for r in d.regions if r.name == f.get('region')), None)
            if field == 'locality':
                if reg is not None and reg.type == 'ГОРОД':
                    continue
                pool = d.locs(reg.key) if reg is not None else d.book.cities()
                keys = d.book.loc_keys.get(reg.key) if reg is not None else None
            elif field == 'district':
                if reg is None:
                    continue
                pool, keys = d.areas(reg.key), None
            else:
                pool, keys = d.regions, None
            if not pool:
                continue
            if keys is None or len(keys) != len(pool):
                keys = [rules._key(x.name) for x in pool]
            others = [k for k in ('region', 'district', 'locality') if k != field]
            skip = {rules._key(f[k]) for k in others if f.get(k)}
            best = None
            for raw, ms in boxes:
                for seg in rules.segments([raw]):
                    if seg['kind'] not in (None, field) or not seg['key']                             or (field in self.place_typed_only and f.get(field) and seg['kind'] != field) \
                            or any(fuzz.ratio(seg['key'], k) >= 85 for k in skip):
                        continue
                    free = ' '.join(seg['words'])
                    cands = process.extract(seg['key'], keys, scorer=fuzz.ratio, limit=self.place_limit)
                    names = list(dict.fromkeys(pool[i].name for _, _, i in cands))
                    tot, fs = defaultdict(float), 0.0
                    for m in ms:
                        if m is None:
                            continue
                        w = WildCTC(m, self.abc.index, 0.1)
                        w.score_many([free.split()] + [n.split() for n in names])
                        fs += w.score(free.split())
                        for n in names:
                            tot[n] += w.score(n.split())
                    if not tot:
                        continue
                    sc, name = max((v, k) for k, v in tot.items())
                    n_m = sum(m is not None for m in ms)
                    gain = sc - fs + (5.0 if seg['kind'] == field else 0.0)
                    if sc >= fs - self.place_margin * n_m and (best is None or gain > best[0]):
                        best = (gain, name)
            if best is not None:
                f[field] = best[1]

    street_after_place = True     # the street pool from the locality chosen on the matrix

    def _found_place(self, f: dict, loc, region):
        """The dictionary objects of the region and locality as finally chosen (``_place_ctc`` may have
        changed them): the same names, the rules' objects kept when they agree."""
        d = self.dicts
        if f.get('region') and (region is None or region.name != f['region']):
            region = next((r for r in d.regions if r.name == f['region']), region)
        if f.get('locality') and (loc is None or loc.name != f['locality']) and region is not None:
            same = [x for x in d.locs(region.key) if x.name == f['locality']]
            if same:
                loc = sorted(same, key=lambda x: (x.type not in ('ГОРОД', 'Г'), len(x.key)))[0]
        return loc, region

    # ---------------------------------------------------------------------------- date
    #: which crops of a date box the date is searched on: 'margin' (the date's margin, measured best:
    #: 85.4 % against 84.0 % for both summed on the 515-stamp test), 'plain', 'both'
    date_crops = 'margin'
    #: a plain reading that is already a whole valid date (strict pattern) is taken as is
    date_greedy_first = True

    def _date(self, mat, raw: str) -> str:
        """The likeliest real date on the matrix: coordinate ascent started from the plain reading's date
        and from a neutral one (15.06.2005); a search started far away gets stuck in a worse date (the
        reading «24 12 2019» came out as 12.02.2001)."""
        if self.date_greedy_first:
            v = strict_date(greedy(mat[0] if isinstance(mat, list) else mat, self.abc))
            if v:
                return v
        starts = [s for s in (date_init(raw), None) if s is not None or True]
        best = None
        for init in dict.fromkeys(starts):
            v, sc = best_date(mat if isinstance(mat, list) else [mat], self.abc.index, init=init)
            if best is None or sc > best[1]:
                best = (v, sc)
        return best[0]

    # ---------------------------------------------------------------------------- street
    def _street(self, f: dict, reads: dict, mats: list, by: dict, out: list, all_mats: list) -> None:
        d = self.dicts
        texts = rules.dedupe_texts([r['text'] for r in reads.get('street', [])])
        free = ' '.join(t for t in rules.tokens(' '.join(texts)) if t not in rules.STREET_T)
        pl = rules.place_fields(dict(reads), f.get('code'), d)
        loc, region = pl.get('_loc'), pl.get('_region')
        local = []
        if loc is not None:
            local = [p.name for p in d.book.streets(loc)]
        elif region is not None and region.type == 'ГОРОД':
            local = [p.name for p in d.book.children(region.key) if p.level == 'street']
        if free and mats:
            st = street_choice(free, [[m] for m in mats], self._joiner, local, self.common_streets, 1)
            if st:
                f['street'] = st
            return
        # no street type word: a handwritten line «ПУШКИНА» - a street of the found locality, if it is one
        if not local:
            return
        for i in by.get('addr_line', []):
            if any(k != 'place' for k, _ in address_pieces(out[i]['raw'])):
                continue
            key = rules.name_key(out[i]['raw'], drop=rules.ALL_T).replace(' ', '')
            if not key or any(fuzz.ratio(key, rules._key(f.get(k, ''))) >= 75 for k in ('region', 'district',
                                                                                          'locality')):
                continue
            hit = process.extractOne(key, [rules._key(n) for n in local], scorer=fuzz.ratio)
            if hit and hit[1] >= 80:
                f['street'] = local[hit[2]]
                return

    # ---------------------------------------------------------------------------- boxes of fields_m
    def process_boxes(self, boxes: list[dict]) -> dict:
        """Boxes of the service's field network in, the same boxes with ``raw`` / ``text`` and the stamp's
        fields out. A box: ``{'label': one of NET_CLASSES, 'probs': [matrix of the plain crop, matrix of
        the crop with the date margin] (or one matrix for both), 'quad': 4 corners on the stamp (reading
        order and the overlap of date boxes), 'conf'}``. This is the stamp pipeline of the service
        (``service/ml/registration/stamp.py``)."""
        idx = self.abc.index
        out = [{k: v for k, v in b.items() if k != 'probs'} for b in boxes]
        pads = []
        for b in boxes:
            m = b['probs']
            ms = [as_matrix(x) if x is not None else None
                  for x in (m if isinstance(m, (list, tuple)) else [m, m])]
            pads.append(ms)
        for o, ms in zip(out, pads):
            o['raw'] = o['text'] = greedy(ms[0], self.abc) if ms[0] is not None else ''
        order = defaultdict(list)
        for i, b in enumerate(boxes):
            if pads[i][0] is not None:
                order[b['label']].append(i)

        def yx(i):
            q = np.asarray(boxes[i]['quad'], np.float64)
            return q[:, 1].mean(), q[:, 0].mean()
        for c, ii in order.items():
            if all('quad' in boxes[i] for i in ii):
                ii.sort(key=yx)
        reads = {c: [{'text': out[i]['raw']} for i in ii] for c, ii in order.items()}
        mats = {c: [pads[i] for i in ii] for c, ii in order.items()}
        d = self.dicts
        # date: deduped boxes, the date margin, one joined matrix
        date = None
        di = [i for i, b in enumerate(boxes) if b['label'] == 'date']
        if di and all('quad' in boxes[i] for i in di):
            qs = _dedupe([(i, np.asarray(boxes[i]['quad'], np.float64)) for i in di])
            qs.sort(key=lambda x: (np.mean(x[1][:, 1]), np.mean(x[1][:, 0])))
            di = [i for i, _ in qs]
        dm = [pads[i][1] for i in di if pads[i][1] is not None]
        d0 = [pads[i][0] for i in di if pads[i][0] is not None]
        if dm:
            src = {'margin': [join(dm, self.abc)], 'plain': [join(d0, self.abc)] if d0 else [join(dm, self.abc)],
                   'both': [join(dm, self.abc)] + ([join(d0, self.abc)] if d0 else [])}[self.date_crops]
            date = self._date(src, ' '.join(out[i]['raw'] for i in di))
        # numbers: every box of house / building / flat on its own
        nums = {}
        for c in ('house', 'building', 'flat'):
            vals = []
            for r, ms in zip(reads.get(c, []), mats.get(c, [])):
                v = best_number(ms, idx, rules.num_value(r['text']))
                vals.append(v[0] if v else None)
            nums[c] = vals
        # code: the reading and its FMS neighbours, scored on the first code box
        codes, read = None, ''
        for r in reads.get('code', []):
            m = re.search(r'([0-9ОЗБЧТ]{3})\s*[-–.]?\s*([0-9ОЗБЧТ]{2,3})', norm(r['text']))
            if m:
                read = f'{rules.fix_num(m.group(1))}-{rules.fix_num(m.group(2))}'
                break
        if read and mats.get('code'):
            codes = code_scores(read, mats['code'][0], idx, self._codes)
        f = rules.stamp_fields(reads, d, date, nums, codes)
        if self.place_ctc:
            self._place_ctc(f, [(out[i]['raw'], pads[i]) for i in order.get('place', [])])
        # street: dictionary names scored on the matrix, among the streets of the locality found
        texts = rules.dedupe_texts([r['text'] for r in reads.get('street', [])])
        free = ' '.join(t for t in rules.tokens(' '.join(texts)) if t not in rules.STREET_T)
        if free and mats.get('street'):
            pl = rules.place_fields(reads, rules.code_field(reads, d), d)
            loc, region = pl.get('_loc'), pl.get('_region')
            if self.street_after_place:
                loc, region = self._found_place(f, loc, region)
            local = []
            if loc is not None:
                local = [p.name for p in d.book.streets(loc)]
            elif region is not None and region.type == 'ГОРОД':
                local = [p.name for p in d.book.children(region.key) if p.level == 'street']
            st = street_choice(free, mats['street'], self._joiner, local, self.common_streets, 2,
                               self.street_ml, self.street_mc, self.street_limit)
            if st:
                f['street'] = st
        stamp = {k: v for k, v in f.items() if k in STAMP_FIELDS and v}
        # back to the boxes
        names = [stamp[k] for k in ('region', 'district', 'locality', 'street') if stamp.get(k)]
        for c, ii in order.items():
            for j, i in enumerate(ii):
                o = out[i]
                if c in ('place', 'street'):
                    o['text'] = _replace_words(o['raw'], names, pads[i][0], idx)
                elif c in nums and j < len(nums[c]) and nums[c][j]:
                    o['text'] = nums[c][j]
                elif c == 'code' and stamp.get('code'):
                    o['text'] = stamp['code']
        if date and len(di) == 1 and pads[di[0]][0] is not None:
            out[di[0]]['text'] = date_text(date, [pads[di[0]][0]], idx)
        for o in out:
            o['changed'] = o['text'] != o['raw']
        return {'fields': out, 'stamp': stamp}


def _dedupe(items: list, thr: float = 0.5) -> list:
    """Nearly coincident boxes of one field (the network puts two on one line) - one, or the date is
    read twice. Overlap is the intersection over the smaller area."""
    import cv2
    keep = []
    for i, q in items:
        a = np.float32(q)
        if all(cv2.intersectConvexConvex(a, np.float32(k))[0] / max(1e-6, min(cv2.contourArea(a),
               cv2.contourArea(np.float32(k)))) < thr for _, k in keep):
            keep.append((i, q))
    return keep
