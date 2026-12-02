"""Stage 1 single-image document authenticity and consistency checks.

Implements the deterministic rules of ``docs/plan-document-authenticity.md``
(Stage 1) for internal Russian passports (``INTPASSPORT_1997``, ``INTPASSPORT_2011``),
external Russian passports (``EXTPASSPORT_2003``, ``EXTPASSPORTBIO_2007``),
and Russian driving licences (``DL_2011``, ``DL_2020``).

Kept deliberately separate from ``document_processing/validation/``:
``validation`` asks whether OCR misread a field; ``authenticity`` asks whether
the document's own fields, series, blank era, authority and spread numbers are
mutually consistent.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, Mapping, Optional, Tuple

from ..pipeline.dates import canonical_date
from ..validation.fields import MISMATCH as FIELD_MISMATCH
from ..validation.fields import family as doc_family
from ..validation.mrz import numbers_agree, parse_mrz, printed_number, validate_mrz
from .barcode import check_dl_barcode_internal, cross_check_birthcert_qr
from .dictionaries import (
    DL_VALID_CATEGORIES,
    EXT_SERIES_5Y,
    EXT_SERIES_10Y,
    OKATO_PASSPORT_REGIONS,
    fms_meaningful_tokens,
    load_fms_codes,
    normalize_cyr_homoglyphs,
    normalize_lat_homoglyphs,
    translit_similarity,
)
from .visual import evaluate_visual_authenticity

# Per-check statuses
OK = 'ok'
WARN = 'warn'
SUSPECT = 'suspect'
NOT_APPLICABLE = 'not_applicable'

# Document-level aggregated statuses
CLEAN = 'clean'
REVIEW = 'review'
UNAVAILABLE = 'unavailable'

VALID_AUTHENTICITY_MODES: Tuple[str, ...] = ('off', 'warn')
DEFAULT_AUTHENTICITY_MODE: str = 'warn'

_SEX_RU = {'М': 'M', 'МУЖ': 'M', 'МУЖ.': 'M', 'Ж': 'F', 'ЖЕН': 'F', 'ЖЕН.': 'F'}
_SEX_EN = {'M': 'M', 'F': 'F'}


def normalize_authenticity_mode(mode: Optional[str]) -> str:
    """Validate and normalize the pipeline authenticity mode ('off' | 'warn')."""
    if mode is None:
        return DEFAULT_AUTHENTICITY_MODE
    normalized = str(mode).strip().lower()
    if normalized not in VALID_AUTHENTICITY_MODES:
        raise ValueError(
            f"authenticity must be one of {VALID_AUTHENTICITY_MODES}, got {mode!r}"
        )
    return normalized


def _clean_str(ocr: Mapping[str, Any], key: str) -> Optional[str]:
    val = ocr.get(key)
    if not isinstance(val, str) or not val.strip():
        return None
    return val.strip()


def _digits(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ''
    return re.sub(r'\D', '', text, flags=re.ASCII)


def _as_date(field_name: str, text: Optional[str]) -> Optional[date]:
    canonical = canonical_date(field_name, text) if text else None
    if not canonical:
        return None
    day, month, year = map(int, canonical.split('.'))
    return date(year, month, day)


def _doc_year_suffix(doc_type: Optional[str]) -> Optional[str]:
    if not doc_type or '_' not in doc_type:
        return None
    return doc_type.rsplit('_', 1)[-1].upper()


#: ``field_checks`` check IDs indicating genuine OCR corruption of the field itself
#: (broken MRZ check digits, impossible calendar date, malformed FMS code).
#: Cross-field conflicts with a *verified* MRZ (MRZ-2, MRZ-5, MRZ-7), line-1 noise
#: (MRZ-9), future dates (GEN-2), and missing-space format diffs (PASS-1/EXT-1)
#: are NOT here because an attacker can trigger them trivially on forged docs.
_OCR_GARBLE_IDS = frozenset({'MRZ-1', 'GEN-1', 'PASS-4'})


def _check_entry_failed(item: Mapping[str, Any]) -> bool:
    if 'result' in item:
        return item.get('result') == FIELD_MISMATCH
    if 'agrees' in item:
        return item.get('agrees') is False
    return False


def _field_has_ocr_mismatch(
    field_checks: Optional[Mapping[str, Any]],
    *names: str,
) -> bool:
    if not field_checks:
        return False
    for name in names:
        entry = field_checks.get(name)
        if not isinstance(entry, Mapping) or entry.get('status') != FIELD_MISMATCH:
            continue
        checks_list = entry.get('checks')
        # Synthetic unit-test stubs pass {'status': 'mismatch', 'checks': []}:
        # preserve downgrade when no check IDs were supplied.
        if not checks_list:
            return True
        failed_ids = {
            str(c.get('id'))
            for c in checks_list
            if isinstance(c, Mapping) and _check_entry_failed(c)
        }
        if failed_ids & _OCR_GARBLE_IDS:
            return True
    return False


def _entry(
    status: str,
    reason: Optional[str] = None,
    *,
    score: Optional[float] = None,
    detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {'status': status}
    if score is not None:
        out['score'] = round(float(score), 4)
    if reason is not None:
        out['reason'] = reason
    if detail is not None:
        out['detail'] = detail
    return out


def _downgrade_if_ocr_mismatch(
    status: str,
    reason: str,
    field_checks: Optional[Mapping[str, Any]],
    *fields: str,
) -> Tuple[str, str]:
    """Never scream 'suspect' when ``field_checks`` flagged genuine OCR corruption."""
    if status == SUSPECT and _field_has_ocr_mismatch(field_checks, *fields):
        return WARN, f'{reason} (возможно, ошибка OCR: field_checks=mismatch)'
    return status, reason


def _years_span_matches(issue: date, expiry: date, expected_years: int, tolerance_days: int = 3) -> bool:
    """True when ``expiry`` is within ``tolerance_days`` of ``issue + expected_years``."""
    try:
        target = date(issue.year + expected_years, issue.month, issue.day)
    except ValueError:
        # Feb 29 -> Feb 28 on non-leap year
        target = date(issue.year + expected_years, issue.month, 28)
    return abs((expiry - target).days) <= tolerance_days


def _resolve_blank_year(yy: int, reference_year: int) -> int:
    """Map a 2-digit passport series year onto a 4-digit year near ``reference_year``."""
    cand_2000 = 2000 + yy
    cand_1900 = 1900 + yy
    if abs(cand_2000 - reference_year) <= abs(cand_1900 - reference_year):
        return cand_2000
    return cand_1900


# ── Internal passport checks ──────────────────────────────────────────────────

def _check_spread_numbers(
    ocr: Mapping[str, Any],
    spread_numbers: Optional[Mapping[str, Optional[str]]],
    field_checks: Optional[Mapping[str, Any]],
    today: date,
) -> Dict[str, Any]:
    """Compare page 2 and page 3 vertical series/numbers (and MRZ when verified)."""
    if not spread_numbers:
        return _entry(NOT_APPLICABLE, 'на развороте найден только один номер')
    p2_raw = spread_numbers.get('page2')
    p3_raw = spread_numbers.get('page3')
    p2 = _digits(p2_raw)
    p3 = _digits(p3_raw)
    if not p2 or not p3:
        return _entry(NOT_APPLICABLE, 'нет раздельных чтений обеих страниц разворота')

    detail: Dict[str, Any] = {'page2': p2, 'page3': p3}

    # Optional third witness: verified MRZ number
    mrz_text = _clean_str(ocr, 'MRZ')
    mrz_num = None
    if mrz_text:
        checked = validate_mrz(mrz_text, today=today)
        checks_map = checked.get('checks') or {}
        if checks_map.get('document_number') == 'ok' and checks_map.get('personal_number') == 'ok':
            zone = parse_mrz(mrz_text, internal=True, today=today)
            mrz_num = _digits(printed_number(zone, internal=True))
            if mrz_num:
                detail['mrz'] = mrz_num

    if p2 == p3:
        if mrz_num and not numbers_agree(mrz_num, p2):
            status, reason = _downgrade_if_ocr_mismatch(
                SUSPECT,
                f'номера стр. 2 и стр. 3 ({p2}) расходятся с МЧЗ ({mrz_num})',
                field_checks, 'Licence_number', 'MRZ',
            )
            return _entry(status, reason, detail=detail)
        return _entry(OK, detail=detail)

    # If a verified MRZ is present and disagrees with BOTH page 2 and page 3 by
    # >= 2 digits (or wrong digit count), that cannot be explained by a single-digit
    # OCR glitch on one weaker page.
    if mrz_num and len(mrz_num) == 10 and not numbers_agree(mrz_num, p2) and not numbers_agree(mrz_num, p3):
        d2 = sum(a != b for a, b in zip(p2, mrz_num)) if len(p2) == 10 else 10
        d3 = sum(a != b for a, b in zip(p3, mrz_num)) if len(p3) == 10 else 10
        if min(d2, d3) >= 2:
            status, reason = _downgrade_if_ocr_mismatch(
                SUSPECT,
                f'номера стр. 2 ({p2}) и стр. 3 ({p3}) оба расходятся с МЧЗ ({mrz_num})',
                field_checks, 'Licence_number', 'MRZ',
            )
            return _entry(status, reason, detail=detail)

    # Disagreement between page 2 and page 3: a single-digit difference on two
    # 10-digit readings is typically a glare/blur OCR glitch on the weaker half
    # (measured on 100 real passports in Passports_Damir: both false suspects
    # had hamming=1), so keep 1-digit differences as 'warn' and flag >=2 digits
    # as 'suspect'.
    if len(p2) == 10 and len(p3) == 10:
        hamming = sum(a != b for a, b in zip(p2, p3))
        detail['hamming'] = hamming
        if hamming == 1:
            return _entry(
                WARN,
                f'расхождение в 1 цифре на развороте: стр. 2={p2}, стр. 3={p3}',
                detail=detail,
            )
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT,
            f'расхождение серий/номеров разворота: стр. 2={p2}, стр. 3={p3}',
            field_checks, 'Licence_number',
        )
        return _entry(status, reason, detail=detail)

    return _entry(
        WARN,
        f'неполное совпадение номеров разворота: стр. 2={p2}, стр. 3={p3}',
        detail=detail,
    )


def _check_series_era_triangle(
    ocr: Mapping[str, Any],
    doc_type: str,
    field_checks: Optional[Mapping[str, Any]],
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Check mutual consistency of blank series year, issue date and blank era (1997/2011)."""
    today = today or date.today()
    era = _doc_year_suffix(doc_type)
    num_digits = _digits(_clean_str(ocr, 'Licence_number'))
    issue = _as_date('Issue_date', _clean_str(ocr, 'Issue_date'))
    has_series = len(num_digits) == 10

    if not has_series and issue is None:
        return _entry(NOT_APPLICABLE, 'нет серии и даты выдачи')

    blank_year = None
    if has_series:
        yy = int(num_digits[2:4])
        ref_year = issue.year if issue is not None else min(today.year, 2020)
        blank_year = _resolve_blank_year(yy, ref_year)

    worst = OK
    reasons: list[str] = []
    detail: Dict[str, Any] = {'era': era}
    if blank_year is not None:
        detail['blank_year'] = blank_year
    if issue is not None:
        detail['issue_year'] = issue.year

    def raise_status(new_status: str, msg: str):
        nonlocal worst
        order = {OK: 0, WARN: 1, SUSPECT: 2}
        if order[new_status] > order[worst]:
            worst = new_status
        reasons.append(msg)

    # 0. Absolute plausibility bounds for RF internal passports (introduced in 1997)
    if issue is not None:
        if issue.year < 1997:
            raise_status(SUSPECT, f'дата выдачи паспорта РФ ({issue.strftime("%d.%m.%Y")}) раньше 1997 г.')
        elif issue > today:
            raise_status(SUSPECT, f'дата выдачи паспорта ({issue.strftime("%d.%m.%Y")}) в будущем')
    if blank_year is not None:
        if blank_year < 1997:
            raise_status(SUSPECT, f'год печати бланка ({blank_year}) раньше 1997 г.')
        elif blank_year > today.year + 1:
            raise_status(SUSPECT, f'год печати бланка ({blank_year}) в будущем')

    # 1. Asymmetric blank_year vs issue_year check (calibrated on 91 Damir passports: all in [-2, +2])
    if blank_year is not None and issue is not None:
        diff = blank_year - issue.year
        detail['blank_minus_issue_years'] = diff
        if diff >= 3:
            raise_status(SUSPECT, f'бланк {blank_year} г. напечатан на {diff} г. позже выдачи ({issue.year})')
        elif diff == 2:
            raise_status(WARN, f'бланк {blank_year} г. напечатан на 2 г. позже выдачи ({issue.year})')
        elif diff <= -7:
            raise_status(SUSPECT, f'бланк {blank_year} г. старше выдачи ({issue.year}) на {-diff} лет')
        elif diff <= -4:
            raise_status(WARN, f'бланк {blank_year} г. старше выдачи ({issue.year}) на {-diff} лет')

    # 2. Blank era (1997 without MRZ vs 2011 with MRZ) vs issue date
    if era == '1997' and issue is not None:
        if issue >= date(2012, 1, 1):
            raise_status(SUSPECT, f'бланк без МЧЗ (1997) с датой выдачи {issue.strftime("%d.%m.%Y")}')
        elif issue >= date(2011, 7, 1):
            raise_status(WARN, f'бланк без МЧЗ (1997) выдан в переходном полугодии {issue.strftime("%d.%m.%Y")}')
    elif era == '2011' and issue is not None:
        if issue < date(2011, 1, 1):
            raise_status(SUSPECT, f'бланк с МЧЗ (2011) с датой выдачи {issue.strftime("%d.%m.%Y")}')
        elif issue < date(2011, 7, 1):
            raise_status(WARN, f'бланк с МЧЗ (2011) выдан до 01.07.2011 ({issue.strftime("%d.%m.%Y")})')

    # 3. Blank era vs blank print year from series
    if era == '1997' and blank_year is not None:
        if blank_year >= 2012:
            raise_status(SUSPECT, f'бланк без МЧЗ (1997) с серией {blank_year} г.')
    elif era == '2011' and blank_year is not None:
        if blank_year <= 2009:
            raise_status(SUSPECT, f'бланк с МЧЗ (2011) с серией {blank_year} г.')
        elif blank_year == 2010:
            raise_status(WARN, 'бланк с МЧЗ (2011) с серией 2010 г.')

    if worst == OK:
        return _entry(OK, detail=detail)

    joined = '; '.join(reasons)
    status, reason = _downgrade_if_ocr_mismatch(
        worst, joined, field_checks, 'Licence_number', 'Issue_date',
    )
    return _entry(status, reason, detail=detail)


def _classify_issuer_agency(org: str) -> Optional[str]:
    u = normalize_cyr_homoglyphs(org.upper()).replace('Ё', 'Е')
    has_fms = bool(re.search(r'(?:^|\W)(?:УФМС|ОУФМС|ОФМС|ФМС)(?:\W|$)', u))
    has_mvd = bool(re.search(r'(?:^|\W)(?:МВД|УМВД|ОМВД)(?:\W|$)', u))
    has_ovd = bool(re.search(r'(?:^|\W)(?:ОВД|УВД|РОВД|ГРУВД|ГОМ|ГУВД)(?:\W|$)|ВНУТРЕННИХ\s+ДЕЛ', u))
    if has_fms and has_mvd:
        return 'CONFLICT'
    # Transition names like "УВД ... УФМС" count as UFMS
    if has_fms:
        return 'UFMS'
    if has_mvd and has_ovd:
        return 'MVD_OVD'
    if has_mvd:
        return 'MVD'
    if has_ovd:
        return 'OVD'
    return None


def _check_issuer_era(
    ocr: Mapping[str, Any],
    field_checks: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Check issuing authority agency (OVD / UFMS / MVD) against issue year."""
    org = _clean_str(ocr, 'Issue_organization_ru')
    issue = _as_date('Issue_date', _clean_str(ocr, 'Issue_date'))
    if not org or issue is None:
        return _entry(NOT_APPLICABLE, 'нет органа выдачи или даты выдачи')

    agency = _classify_issuer_agency(org)
    if agency is None:
        return _entry(NOT_APPLICABLE, 'тип ведомства в органе выдачи не распознан')

    y = issue.year
    detail = {'agency': agency, 'issue_year': y}
    if agency == 'CONFLICT':
        return _entry(WARN, f'противоречивое сочетание ведомств (УФМС и МВД) в {y} г.', detail=detail)
    if agency == 'MVD_OVD':
        if y <= 2012:
            return _entry(OK, detail=detail)
        return _entry(WARN, f'совместное упоминание ОВД и МВД в {y} г.', detail=detail)
    if agency == 'OVD':
        if y <= 2010:
            return _entry(OK, detail=detail)
        if y <= 2012:
            return _entry(WARN, f'ОВД/УВД указано в {y} г. (переходный период после передачи в УФМС)', detail=detail)
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT, f'ОВД/УВД не выдавало паспорта в {y} г.', field_checks, 'Issue_date',
        )
        return _entry(status, reason, detail=detail)

    if agency == 'UFMS':
        if 2004 <= y <= 2018:
            return _entry(OK, detail=detail)
        if y in (2003, 2019):
            return _entry(WARN, f'УФМС указано на границе эпохи ({y} г.)', detail=detail)
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT, f'УФМС не действовало в {y} г.', field_checks, 'Issue_date',
        )
        return _entry(status, reason, detail=detail)

    # MVD: used both before ~2007 (regional MVDs in republics) and from 2016 onward
    if y <= 2007 or y >= 2016:
        return _entry(OK, detail=detail)
    return _entry(WARN, f'МВД указано в период работы УФМС ({y} г.)', detail=detail)


def _check_series_okato(
    ocr: Mapping[str, Any],
    field_checks: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """PASS-2: first two digits of internal passport series against OKATO regions."""
    digits = _digits(_clean_str(ocr, 'Licence_number'))
    if len(digits) != 10:
        return _entry(NOT_APPLICABLE, 'номер паспорта не 10 цифр')
    prefix = digits[:2]
    detail = {'region_prefix': prefix}
    if prefix == '00':
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT, 'код региона серии 00 не существует', field_checks, 'Licence_number',
        )
        return _entry(status, reason, detail=detail)
    if prefix in OKATO_PASSPORT_REGIONS:
        return _entry(OK, detail=detail)
    return _entry(WARN, f'код региона серии {prefix} отсутствует в таблице ОКАТО', detail=detail)


def _check_fms_code(
    ocr: Mapping[str, Any],
    fms_codes: Optional[Mapping[str, Tuple[str, ...]]],
) -> Dict[str, Any]:
    """PASS-6 (soft): verify subdivision code exists in FMS registry and agrees with authority name."""
    code_raw = _clean_str(ocr, 'Issue_organisation_code')
    if not code_raw:
        return _entry(NOT_APPLICABLE, 'нет кода подразделения')
    code = ' '.join(code_raw.split())
    if not re.fullmatch(r'[0-9]{3}-[0-9]{3}', code):
        return _entry(NOT_APPLICABLE, 'код подразделения не в формате NNN-NNN')

    registry = fms_codes if fms_codes is not None else load_fms_codes()
    if registry is None:
        return _entry(NOT_APPLICABLE, 'справочник ФМС (RegistrationRefs) не установлен')

    known_names = registry.get(code)
    if not known_names:
        return _entry(WARN, f'код подразделения {code} не найден в справочнике ФМС', detail={'code': code})

    org = _clean_str(ocr, 'Issue_organization_ru')
    if not org:
        return _entry(OK, detail={'code': code, 'known_entries': len(known_names)})

    org_tokens = fms_meaningful_tokens(org)
    if not org_tokens:
        return _entry(
            NOT_APPLICABLE,
            'название органа не содержит географических токенов для сверки',
            detail={'code': code, 'known_entries': len(known_names)},
        )

    best_overlap = 0
    for known in known_names:
        overlap = len(org_tokens & fms_meaningful_tokens(known))
        if overlap > best_overlap:
            best_overlap = overlap
            if best_overlap >= 1:
                break

    if best_overlap >= 1:
        return _entry(OK, detail={'code': code, 'known_entries': len(known_names)})
    return _entry(
        WARN,
        f'название органа не совпало со справочником ФМС для кода {code}',
        detail={'code': code, 'known_entries': len(known_names)},
    )


# ── External passport checks ──────────────────────────────────────────────────

def _check_ext_series_type(
    ocr: Mapping[str, Any],
    doc_type: str,
    field_checks: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """EXT-2: match 2-digit series against 5y (2003) vs 10y biometric (2007) blank & validity."""
    digits = _digits(_clean_str(ocr, 'Licence_number'))
    if len(digits) != 9:
        return _entry(NOT_APPLICABLE, 'номер загранпаспорта не 9 цифр')
    series = digits[:2]
    is_bio = 'BIO' in (doc_type or '').upper()
    issue = _as_date('Issue_date', _clean_str(ocr, 'Issue_date'))
    expiry = _as_date('Expiration_date', _clean_str(ocr, 'Expiration_date'))
    span = (expiry.year - issue.year) if (issue and expiry) else None
    detail: Dict[str, Any] = {'series': series, 'biometric': is_bio}
    if span is not None:
        detail['validity_years'] = span

    if series in EXT_SERIES_10Y:
        if not is_bio:
            status, reason = _downgrade_if_ocr_mismatch(
                SUSPECT, f'биометрическая серия {series} на 5-летнем бланке', field_checks, 'Licence_number',
            )
            return _entry(status, reason, detail=detail)
        if issue is not None and expiry is not None and not _years_span_matches(issue, expiry, 10):
            status, reason = _downgrade_if_ocr_mismatch(
                SUSPECT, f'биометрическая серия {series} при сроке действия != 10 лет ({issue.strftime("%d.%m.%Y")}..{expiry.strftime("%d.%m.%Y")})',
                field_checks, 'Licence_number', 'Issue_date', 'Expiration_date',
            )
            return _entry(status, reason, detail=detail)
        return _entry(OK, detail=detail)

    if series in EXT_SERIES_5Y:
        if is_bio:
            status, reason = _downgrade_if_ocr_mismatch(
                SUSPECT, f'5-летняя серия {series} на биометрическом бланке', field_checks, 'Licence_number',
            )
            return _entry(status, reason, detail=detail)
        if issue is not None and expiry is not None and not _years_span_matches(issue, expiry, 5):
            status, reason = _downgrade_if_ocr_mismatch(
                SUSPECT, f'5-летняя серия {series} при сроке действия != 5 лет ({issue.strftime("%d.%m.%Y")}..{expiry.strftime("%d.%m.%Y")})',
                field_checks, 'Licence_number', 'Issue_date', 'Expiration_date',
            )
            return _entry(status, reason, detail=detail)
        return _entry(OK, detail=detail)

    return _entry(WARN, f'неизвестная серия загранпаспорта {series}', detail=detail)


def _check_ext_sex(
    ocr: Mapping[str, Any],
    field_checks: Optional[Mapping[str, Any]],
    today: date,
) -> Dict[str, Any]:
    """EXT-6: Russian sex, Latin sex and MRZ sex must agree."""
    seen: Dict[str, str] = {}
    ru = _clean_str(ocr, 'Sex_ru')
    if ru:
        ru_norm = normalize_cyr_homoglyphs(ru.upper())
        if ru_norm in _SEX_RU:
            seen['Sex_ru'] = _SEX_RU[ru_norm]
        elif ru.upper() in _SEX_EN:
            seen['Sex_ru'] = _SEX_EN[ru.upper()]
    en = _clean_str(ocr, 'Sex_en')
    if en:
        en_norm = normalize_lat_homoglyphs(en.upper())
        if en_norm in _SEX_EN:
            seen['Sex_en'] = _SEX_EN[en_norm]
        elif en.upper() in _SEX_RU:
            seen['Sex_en'] = _SEX_RU[en.upper()]
    mrz_text = _clean_str(ocr, 'MRZ')
    if mrz_text:
        zone = parse_mrz(mrz_text, internal=False, today=today)
        mrz_sex = (zone.get('sex') or '').upper()
        if mrz_sex in ('M', 'F'):
            seen['MRZ'] = mrz_sex

    if len(seen) < 2:
        return _entry(NOT_APPLICABLE, 'меньше двух источников поля пола')
    if len(set(seen.values())) == 1:
        return _entry(OK, detail=seen)

    status, reason = _downgrade_if_ocr_mismatch(
        SUSPECT, f'расхождение пола между полями: {seen}',
        field_checks, 'Sex_ru', 'Sex_en', 'MRZ',
    )
    return _entry(status, reason, detail=seen)


def _check_name_translit(
    ocr: Mapping[str, Any],
    pairs: Tuple[Tuple[str, str], ...],
    min_sim: float = 0.65,
) -> Dict[str, Any]:
    """Soft cross-check of Cyrillic and Latin name fields."""
    scores: Dict[str, float] = {}
    low: list[str] = []
    for ru_key, en_key in pairs:
        ru_val = _clean_str(ocr, ru_key)
        en_val = _clean_str(ocr, en_key)
        if not ru_val or not en_val:
            continue
        sim = translit_similarity(ru_val, en_val)
        pair_name = ru_key.removesuffix('_ru')
        scores[pair_name] = round(sim, 3)
        if sim < min_sim:
            low.append(f'{pair_name} ({sim:.2f})')

    if not scores:
        return _entry(NOT_APPLICABLE, 'нет пар кириллица/латиница для сверки')
    avg_score = sum(scores.values()) / len(scores)
    if not low:
        return _entry(OK, score=avg_score, detail=scores)
    return _entry(
        WARN,
        f'слабое совпадение транслитерации: {", ".join(low)}',
        score=avg_score,
        detail=scores,
    )


# ── Driving licence checks ────────────────────────────────────────────────────

def _check_dl_number_format(ocr: Mapping[str, Any]) -> Dict[str, Any]:
    """DL-1: 10-digit Russian driving licence number."""
    raw = _clean_str(ocr, 'Licence_number')
    if raw is None:
        return _entry(NOT_APPLICABLE, 'нет номера ВУ')
    digits = _digits(raw)
    if len(digits) == 10 and re.fullmatch(r'[0-9 ]+', ' '.join(raw.split())):
        return _entry(OK, detail={'digits': len(digits)})
    return _entry(WARN, f'номер ВУ не соответствует формату 10 цифр ({len(digits)} цифр)')


def _check_dl_categories(ocr: Mapping[str, Any]) -> Dict[str, Any]:
    """DL-6: every category token belongs to the official RF category set."""
    raw = _clean_str(ocr, 'Driver_class')
    if raw is None:
        return _entry(NOT_APPLICABLE, 'нет поля категорий')
    tokens = [normalize_lat_homoglyphs(t.upper()) for t in re.split(r'[\s,;/]+', raw) if t]
    if not tokens:
        return _entry(NOT_APPLICABLE, 'пустое поле категорий')
    unknown = [t for t in tokens if t not in DL_VALID_CATEGORIES]
    detail = {'categories': tokens}
    if not unknown:
        return _entry(OK, detail=detail)
    detail['unknown'] = unknown
    return _entry(WARN, f'неизвестные категории ВУ: {", ".join(unknown)}', detail=detail)


def _check_dl_region_match(ocr: Mapping[str, Any]) -> Dict[str, Any]:
    """DL-3 (soft): first 2 digits of DL series vs 4-digit GIBDD code (skipping federal 99)."""
    num_digits = _digits(_clean_str(ocr, 'Licence_number'))
    code_digits = _digits(_clean_str(ocr, 'Issue_organisation_code'))
    if len(num_digits) != 10:
        return _entry(NOT_APPLICABLE, 'нет 10-значного номера ВУ или 4-значного кода ГИБДД')
    series_reg = num_digits[:2]
    if series_reg == '00':
        return _entry(WARN, 'код региона серии ВУ 00 не существует', detail={'series_region': series_reg})
    if len(code_digits) != 4:
        return _entry(NOT_APPLICABLE, 'нет 10-значного номера ВУ или 4-значного кода ГИБДД')
    code_reg = code_digits[:2]
    detail = {'series_region': series_reg, 'gibdd_region': code_reg}
    if code_reg == '00':
        return _entry(WARN, 'код подразделения ГИБДД начинается с 00', detail=detail)
    if series_reg == '99':
        return _entry(NOT_APPLICABLE, 'централизованная федеральная серия 99', detail=detail)
    if series_reg == code_reg:
        return _entry(OK, detail=detail)
    return _entry(
        WARN,
        f'регион серии ВУ ({series_reg}) отличается от кода ГИБДД ({code_reg})',
        detail=detail,
    )


def _check_dl_era(
    ocr: Mapping[str, Any],
    doc_type: str,
    field_checks: Optional[Mapping[str, Any]],
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Check driving licence blank era (DL_2011 vs DL_2020) against issue year."""
    today = today or date.today()
    era = _doc_year_suffix(doc_type)
    issue = _as_date('Issue_date', _clean_str(ocr, 'Issue_date'))
    if era not in ('2011', '2020') or issue is None:
        return _entry(NOT_APPLICABLE, 'нет эпохи бланка ВУ или даты выдачи')
    y = issue.year
    detail = {'era': era, 'issue_year': y}
    if issue > today:
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT, f'дата выдачи ВУ ({issue.strftime("%d.%m.%Y")}) в будущем', field_checks, 'Issue_date',
        )
        return _entry(status, reason, detail=detail)
    if era == '2020':
        if y >= 2019:
            return _entry(OK, detail=detail)
        if y == 2018:
            return _entry(WARN, f'бланк ВУ нового образца (DL_2020) выдан в {y} г.', detail=detail)
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT, f'бланк ВУ нового образца (DL_2020) не мог быть выдан в {y} г.',
            field_checks, 'Issue_date',
        )
        return _entry(status, reason, detail=detail)

    # DL_2011
    if 2011 <= y <= 2021:
        return _entry(OK, detail=detail)
    if y < 2011:
        status, reason = _downgrade_if_ocr_mismatch(
            SUSPECT, f'бланк ВУ образца 2011 г. выдан в {y} г.', field_checks, 'Issue_date',
        )
        return _entry(status, reason, detail=detail)
    return _entry(WARN, f'бланк ВУ образца 2011 г. выдан в {y} г.', detail=detail)


# ── Public entry point ────────────────────────────────────────────────────────

def _aggregate_status(checks: Mapping[str, Mapping[str, Any]]) -> str:
    statuses = [c.get('status') for c in checks.values()]
    if any(s == SUSPECT for s in statuses):
        return SUSPECT
    if any(s == WARN for s in statuses):
        return REVIEW
    if any(s == OK for s in statuses):
        return CLEAN
    return UNAVAILABLE


def evaluate_authenticity(
    ocr: Optional[Mapping[str, Any]],
    doc_type: Optional[str],
    *,
    field_checks: Optional[Mapping[str, Any]] = None,
    spread_numbers: Optional[Mapping[str, Optional[str]]] = None,
    barcode: Optional[Mapping[str, Any]] = None,
    canvas: Optional[Any] = None,
    text_fields_meta: Optional[Mapping[str, Any]] = None,
    quality: Optional[Mapping[str, Any]] = None,
    quality_scores: Optional[Mapping[str, Any]] = None,
    fms_codes: Optional[Mapping[str, Tuple[str, ...]]] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Run Stage 1–3 authenticity, consistency, barcode and visual CV checks.

    Returns a JSON-serializable dict::

        {
            'status': 'clean' | 'review' | 'suspect' | 'unavailable',
            'doc_type': '<DocType>',
            'checks': {
                '<check_id>': {'status': 'ok'|'warn'|'suspect'|'not_applicable', ...},
            },
        }
    """
    ocr = ocr or {}
    today = today or date.today()
    fam = doc_family(doc_type)
    upper_type = (doc_type or '').upper()
    checks: Dict[str, Dict[str, Any]] = {}

    if fam == 'INTPASSPORT':
        checks['spread_numbers_match'] = _check_spread_numbers(
            ocr, spread_numbers, field_checks, today,
        )
        checks['series_era_triangle'] = _check_series_era_triangle(
            ocr, doc_type or '', field_checks, today=today,
        )
        checks['issuer_era_consistent'] = _check_issuer_era(ocr, field_checks)
        checks['series_region_okato'] = _check_series_okato(ocr, field_checks)
        checks['fms_code_lookup'] = _check_fms_code(ocr, fms_codes)
    elif fam == 'EXTPASSPORT':
        checks['ext_series_type_match'] = _check_ext_series_type(
            ocr, doc_type or '', field_checks,
        )
        checks['ext_sex_match'] = _check_ext_sex(ocr, field_checks, today)
        checks['ext_name_translit'] = _check_name_translit(
            ocr, (('Last_name_ru', 'Last_name_en'), ('First_name_ru', 'First_name_en')),
        )
    elif fam == 'DL':
        checks['dl_number_format'] = _check_dl_number_format(ocr)
        checks['dl_categories_valid'] = _check_dl_categories(ocr)
        checks['dl_region_match'] = _check_dl_region_match(ocr)
        checks['dl_era_consistent'] = _check_dl_era(ocr, doc_type or '', field_checks, today=today)
        checks['dl_name_translit'] = _check_name_translit(
            ocr,
            (
                ('Last_name_ru', 'Last_name_en'),
                ('First_name_ru', 'First_name_en'),
                ('Middle_name_ru', 'Middle_name_en'),
            ),
        )
    elif upper_type.startswith('DLBACK'):
        checks['dl_back_pdf417_decoded'] = check_dl_barcode_internal(barcode)
    elif upper_type == 'BIRTHCERT_2018':
        checks['birthcert_qr_match'] = cross_check_birthcert_qr(
            ocr, barcode, field_checks=field_checks,
        )

    if canvas is not None or quality_scores is not None:
        visual_checks = evaluate_visual_authenticity(
            canvas,
            doc_type,
            text_fields_meta=text_fields_meta,
            quality=quality,
            quality_scores=quality_scores,
        )
        checks.update(visual_checks)

    return {
        'status': _aggregate_status(checks),
        'doc_type': doc_type,
        'checks': checks,
    }
