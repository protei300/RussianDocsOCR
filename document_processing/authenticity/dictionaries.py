"""Reference dictionaries and transliteration helpers for Stage 1 authenticity checks."""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..config import models_root

#: Official 2-digit OKATO subject codes plus known federal/reserved passport series
#: prefixes (e.g. 09 reserve, 39 Crimea 2014-2015, 21/23/43/74 newer territories).
#: Kept as a frozenset for O(1) membership checks in PASS-2.
OKATO_PASSPORT_REGIONS = frozenset({
    '01', '03', '04', '05', '07', '08', '09',
    '10', '11', '12', '14', '15', '17', '18', '19',
    '20', '21', '22', '23', '24', '25', '26', '27', '28', '29',
    '30', '32', '33', '34', '35', '36', '37', '38', '39',
    '40', '41', '42', '43', '44', '45', '46', '47', '49',
    '50', '52', '53', '54', '55', '56', '57', '58',
    '60', '61', '63', '64', '65', '66', '67', '68', '69',
    '70', '71', '73', '74', '75', '76', '77', '78', '79',
    '80', '81', '82', '83', '84', '85', '86', '87', '88', '89',
    '90', '91', '92', '93', '94', '95', '96', '97', '98', '99',
})

#: Official Russian driving licence categories and subcategories (DL-6).
DL_VALID_CATEGORIES = frozenset({
    'A', 'A1', 'B', 'B1', 'C', 'C1', 'D', 'D1',
    'BE', 'CE', 'C1E', 'DE', 'D1E',
    'M', 'TM', 'TB',
})

#: External passport 2-digit series prefixes by blank type.
#: 5-year (non-biometric): 50-54 (MID/consular), 60-69 (FMS/MVD), 10-29 (service/diplomatic/consular).
#: 10-year (biometric): 55-59 (MID biometric), 70-79 (FMS/MVD biometric).
EXT_SERIES_5Y = frozenset(
    [f'{i:02d}' for i in range(10, 30)]
    + [f'{i:02d}' for i in range(50, 55)]
    + [f'{i:02d}' for i in range(60, 70)]
)
EXT_SERIES_10Y = frozenset(
    [f'{i:02d}' for i in range(55, 60)]
    + [f'{i:02d}' for i in range(70, 80)]
)

#: Boilerplate words ignored when comparing an issuing authority name against
#: the FMS unit registry (PASS-6).
_FMS_STOPWORDS = frozenset({
    'В', 'ВИЗОВОЙ', 'ВНУТРЕННИХ', 'ВОПРОСАМ', 'Г', 'ГОВД', 'ГОР', 'ГОРОД',
    'ГОРОДА', 'ГОРОДЕ', 'ГОРОДСКОЕ', 'ГОРОДСКОГО', 'ГОРОДСКОЙ', 'ГУ', 'ГУВД',
    'ДЕЛ', 'И', 'КРАЮ', 'КРАЯ', 'МВД', 'МИГРАЦИИ', 'МИГРАЦИОННОЙ', 'МИЛИЦИ',
    'МИЛИЦИИ', 'МО', 'МП', 'МРО', 'МУНИЦИПАЛЬНОГО', 'ОБЛ', 'ОБЛАСТИ', 'ОВД',
    'ОВМ', 'ОКРУГ', 'ОКРУГА', 'ОКРУГУ', 'ОМВД', 'ОТДЕЛ', 'ОТДЕЛА', 'ОТДЕЛЕНИЕ',
    'ОТДЕЛЕНИЕМ', 'ОТДЕЛЕНИЯ', 'ОТДЕЛОМ', 'ОУФМС', 'ОФМС', 'ПАСПОРТНО',
    'ПАСПОРТНЫЙ', 'ПО', 'ПОЛИЦИИ', 'ПОС', 'ПОСЕЛЕНИЯ', 'ПОСЕЛКА', 'ПОСЕЛКОВЫМ',
    'Р', 'РАЙОН', 'РАЙОНА', 'РАЙОНЕ', 'РАЙОНУ', 'РЕСП', 'РЕСПУБЛИКЕ',
    'РЕСПУБЛИКИ', 'РНЕ', 'РОВД', 'РОССИИ', 'РОССИЙСКОЙ', 'РФ', 'СЛУЖБЫ', 'ТП',
    'УВД', 'УМВД', 'УПРАВЛЕНИЕ', 'УПРАВЛЕНИЕМ', 'УФМС', 'ФЕДЕРАЛЬНОЙ',
    'ФЕДЕРАЦИИ', 'ФМС',
})

#: Homoglyph maps for OCR / adversarial mixed-script normalization.
_LAT_TO_CYR = str.maketrans({
    'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н', 'K': 'К',
    'M': 'М', 'O': 'О', 'P': 'Р', 'T': 'Т', 'X': 'Х', 'Y': 'У',
    'a': 'а', 'c': 'с', 'e': 'е', 'o': 'о', 'p': 'р', 'x': 'х', 'y': 'у',
})

_CYR_TO_LAT = str.maketrans({
    'А': 'A', 'В': 'B', 'С': 'C', 'Е': 'E', 'Н': 'H', 'К': 'K',
    'М': 'M', 'О': 'O', 'Р': 'P', 'Т': 'T', 'Х': 'X', 'У': 'Y',
    'а': 'a', 'с': 'c', 'е': 'e', 'о': 'o', 'р': 'p', 'х': 'x', 'у': 'y',
})


def normalize_cyr_homoglyphs(text: str) -> str:
    """Replace Latin lookalikes (A/B/C/E/H/K/M/O/P/T/X/Y) with Cyrillic counterparts."""
    return text.translate(_LAT_TO_CYR)


def normalize_lat_homoglyphs(text: str) -> str:
    """Replace Cyrillic lookalikes (А/В/С/Е/Н/К/М/О/Р/Т/Х/У) with Latin counterparts."""
    return text.translate(_CYR_TO_LAT)


_RU_SUFFIX_RE = re.compile(
    r'(?:СКОГО|СКОМУ|СКОЙ|СКАЯ|СКОЕ|СКИЕ|СКИХ|СКИМ|СКОМ|НОГО|НОМУ|НОЙ|НАЯ|НОЕ|'
    r'ОГО|ЕМУ|ОМУ|АЯ|ЯЯ|ОЕ|ЕЕ|ОЙ|ЕЙ|ИЙ|ЫЙ|ОВ|ЕВ|АМ|ЯМ|АХ|ЯХ|ОМ|ЕМ|Ы|И|А|Я|Е|У|Ю)$'
)


def _find_fms_csv() -> Optional[Path]:
    refs_dir = models_root() / 'models' / 'RegistrationRefs'
    if not refs_dir.is_dir():
        return None
    matches = sorted(refs_dir.glob('fms_unit_*.csv'))
    return matches[-1] if matches else None


@lru_cache(maxsize=1)
def load_fms_codes() -> Optional[Dict[str, Tuple[str, ...]]]:
    """Lazily load ``code -> (name, ...)`` from ``RegistrationRefs/fms_unit_*.csv``.

    Returns ``None`` when the reference CSV is not installed (e.g. older weight
    bundles before ``models-v14``).
    """
    csv_path = _find_fms_csv()
    if csv_path is None:
        return None
    grouped: Dict[str, list[str]] = {}
    with csv_path.open('r', encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh):
            code = (row.get('code') or '').strip()
            name = (row.get('name') or '').strip().upper()
            if code and name:
                grouped.setdefault(code, []).append(name)
    return {code: tuple(names) for code, names in grouped.items()}


def fms_meaningful_tokens(text: str) -> set[str]:
    """Extract normalized geographic/unit stems from an authority name."""
    cleaned = normalize_cyr_homoglyphs(text.upper()).replace('Ё', 'Е')
    words = re.findall(r'[А-ЯA-Z0-9]+', cleaned)
    tokens = set()
    for word in words:
        if len(word) < 3 or word in _FMS_STOPWORDS:
            continue
        stem = _RU_SUFFIX_RE.sub('', word) if len(word) >= 5 else word
        if len(stem) < 3:
            stem = word[:4] if len(word) >= 5 else word
        if stem in _FMS_STOPWORDS:
            continue
        tokens.add(stem)
    return tokens


# Multi-character Latin transliteration sequences normalized in a SINGLE regex
# pass (longest first) so earlier replacements cannot feed later ones.
_LATIN_MAP = {
    'SHCH': 'W', 'SCH': 'W', 'TSCH': 'W',
    'ZH': 'J', 'KH': 'H', 'TS': 'C', 'TC': 'C',
    'CH': '4', 'SH': 'S',
    'YU': 'U', 'IU': 'U', 'JU': 'U',
    'YA': 'A', 'IA': 'A', 'JA': 'A',
    'YO': 'E', 'IO': 'E', 'YE': 'E', 'IE': 'E',
    'X': 'KS', 'PH': 'F',
    'EE': 'I', 'IY': 'I', 'II': 'I', 'YI': 'I', 'YY': 'I',
    'Y': 'I', 'Q': 'K',
}
_LATIN_RE = re.compile('|'.join(sorted(_LATIN_MAP, key=len, reverse=True)))

_CYR_TO_SKELETON = {
    'А': 'A', 'Б': 'B', 'В': 'V', 'Г': 'G', 'Д': 'D', 'Е': 'E', 'Ё': 'E',
    'Ж': 'J', 'З': 'Z', 'И': 'I', 'Й': 'I', 'К': 'K', 'Л': 'L', 'М': 'M',
    'Н': 'N', 'О': 'O', 'П': 'P', 'Р': 'R', 'С': 'S', 'Т': 'T', 'У': 'U',
    'Ф': 'F', 'Х': 'H', 'Ц': 'C', 'Ч': '4', 'Ш': 'S', 'Щ': 'W', 'Ъ': '',
    'Ы': 'I', 'Ь': '', 'Э': 'E', 'Ю': 'U', 'Я': 'A',
}


def _cyr_skeleton(text: str) -> str:
    letters = re.findall(r'[А-ЯЁ]', text.upper())
    raw = ''.join(_CYR_TO_SKELETON.get(ch, '') for ch in letters)
    return re.sub(r'(.)\1+', r'\1', raw)


def _lat_skeleton(text: str) -> str:
    s = re.sub(r'[^A-Z]', '', text.upper())
    s = _LATIN_RE.sub(lambda m: _LATIN_MAP[m.group(0)], s)
    return re.sub(r'(.)\1+', r'\1', s)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def translit_similarity(cyr_text: str, lat_text: str) -> float:
    """Return normalized similarity in ``[0.0, 1.0]`` between Russian and Latin names.

    Uses a transliteration-agnostic phonetic skeleton so historical GOST/MVD and
    modern ICAO 9303 spellings (e.g. ``YULIA`` / ``IULIIA`` / ``JULIYA``) score
    near 1.0 while genuinely different names or cross-script injections score low.
    """
    a = _cyr_skeleton(cyr_text)
    b = _lat_skeleton(lat_text)
    if not a or not b:
        return 0.0
    dist = _levenshtein(a, b)
    sim = max(0.0, 1.0 - dist / max(len(a), len(b)))
    # Penalize foreign-script injections (e.g. Latin words inside a Cyrillic field)
    cyr_all = re.findall(r'[А-ЯЁA-Z]', cyr_text.upper())
    lat_all = re.findall(r'[А-ЯЁA-Z]', lat_text.upper())
    foreign_in_cyr = sum(1 for ch in cyr_all if 'A' <= ch <= 'Z') / max(len(cyr_all), 1)
    foreign_in_lat = sum(1 for ch in lat_all if not ('A' <= ch <= 'Z')) / max(len(lat_all), 1)
    penalty = max(foreign_in_cyr, foreign_in_lat)
    if penalty > 0.0:
        sim *= max(0.0, 1.0 - penalty)
    return sim
