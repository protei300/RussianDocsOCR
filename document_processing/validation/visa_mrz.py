"""Machine-readable zone of the Russian visa sticker (VISA-1 .. VISA-6).

Two lines of 44 characters, but NOT the ICAO MRV-A layout, so ``mrz.py`` cannot
read it: every field of line 2 sits elsewhere, the birth date is DDMMYY rather
than YYMMDD, and there is no composite digit. The layout below was recovered
from real stickers, not taken from an official description:

* line 1 - ``V``, then ``surname<<given<names``, then a check digit over the
  name area. Names are the RUSSIAN spelling written with the order No. 279
  table (``ZONE_LETTERS``), not the Latin name printed on the sticker;
* line 2 - passport number (12) + digit, nationality (3), birth date DDMMYY +
  digit, sex, invitation number (9) + digit, visa ID (9) + digit.

On 57 stickers read in full the digits of the passport number, the birth date
and the visa ID agreed on all 57, the invitation number's on 56 and the name's
on 46; every one of those 12 failures was O read for 0 or 0/1 read for O/I.

The validity period is NOT in the zone, so ``Stay_from``/``Stay_to`` have no
reference here. The visa ID starts with the issuing office's letters, which the
zone does not transliterate (ГНЧ is ``CAN``, ШАН is ``SHA``), so against the
page only its digits are compared.
"""
import re
from datetime import date

from ..pipeline.dates import canonical_date
from .mrz import (_SEX_TOKENS, FILLER, LINE_LEN, ZONE_LETTERS, _mrz_date, check_digit,
                  split_lines)

#: Line-2 layout: (name, payload slice, check-digit position).
_LINE2_FIELDS = (
    ('passport_number', slice(0, 12), 12),
    ('birth_date', slice(16, 22), 22),
    ('invitation_number', slice(24, 33), 33),
    ('visa_id', slice(34, 43), 43),
)
_NAME_AREA = slice(1, 43)
_NAME_DIGIT = 43

_ZONE_CHARS = re.compile(r'^[A-Z0-9<]{44}$')

#: The table has no 0 and no 1, so in the name area they can only be a misread
#: O and I. The check digit then says whether the replacement is right.
_NAME_REPAIR = str.maketrans({'0': 'O', '1': 'I'})

#: Zone characters -> Cyrillic. The table is one-to-one, so the Russian
#: spelling is recovered exactly.
_CYRILLIC = {ord(zone): chr(letter) for letter, zone in ZONE_LETTERS.items()}


def is_visa_zone(mrz_text: str) -> bool:
    """Whether the zone is a Russian visa's rather than an ICAO one.

    ICAO visas also start with ``V``. They either continue with a filler
    (``V<``) or, with a subtype letter, still have the birth date at positions
    13-18 of line 2, where this layout has the nationality.
    """
    lines = split_lines(mrz_text)
    if not lines or lines[0][:1] != 'V' or lines[0][1:2] == FILLER:
        return False
    return not (len(lines) > 1 and len(lines[1]) == LINE_LEN and lines[1][13].isdigit())


def _digit_ok(payload: str, digit: str) -> bool:
    expected = check_digit(payload)
    return expected is not None and str(expected) == digit


def _name_area(line1: str):
    """The name area and whether it had to be repaired to pass its digit.

    A repair is accepted only when the check digit proves it; otherwise the
    reading is returned untouched.
    """
    area, digit = line1[_NAME_AREA], line1[_NAME_DIGIT]
    if not _digit_ok(area, digit):
        repaired = area.translate(_NAME_REPAIR)
        if repaired != area and _digit_ok(repaired, digit):
            return repaired, True
    return area, False


def validate_visa_mrz(mrz_text: str, today: date = None) -> dict:
    """Verify the five check digits. Same shape as ``mrz.validate_mrz``.

    ``checks`` are about the zone AS READ: a name area that passes only after
    0/1 -> O/I is still ``failed`` there. ``name_repaired`` tells that case
    apart, and ``fields`` then carries the repaired names.
    """
    lines = split_lines(mrz_text)
    result = {'ok': False, 'checks': {}, 'lines': len(lines)}
    if len(lines) != 2:
        result['error'] = 'expected 2 lines'
        return result
    for number, line in enumerate(lines, 1):
        if not _ZONE_CHARS.match(line):
            result['error'] = f'line {number} malformed (len={len(line)})'
            return result

    line1, line2 = lines
    checks = result['checks']
    checks['name'] = 'ok' if _digit_ok(line1[_NAME_AREA], line1[_NAME_DIGIT]) else 'failed'
    for name, payload, digit in _LINE2_FIELDS:
        checks[name] = 'ok' if _digit_ok(line2[payload], line2[digit]) else 'failed'
    result['name_repaired'] = _name_area(line1)[1]
    result['ok'] = all(v == 'ok' for v in checks.values())
    result['fields'] = parse_visa_mrz(mrz_text, today=today)
    return result


def _strip(text: str):
    return text.replace(FILLER, ' ').strip() or None


def parse_visa_mrz(mrz_text: str, today: date = None) -> dict:
    """Field values carried by the zone. Missing/malformed parts come back None.

    ``surname``/``given_names`` are as the zone writes them; ``*_ru`` are the
    same names turned back into Cyrillic. ``given_names`` includes the
    patronymic when there is one: the zone does not tell them apart.
    """
    lines = split_lines(mrz_text)
    fields = {}
    if lines and len(lines[0]) == LINE_LEN:
        area, _ = _name_area(lines[0])
        surname, _, given = area.partition(FILLER * 2)
        fields['document_type'] = lines[0][0]
        fields['surname'] = _strip(surname)
        fields['given_names'] = _strip(given)
        for name in ('surname', 'given_names'):
            value = fields[name]
            fields[f'{name}_ru'] = value.translate(_CYRILLIC) if value else None
    if len(lines) > 1 and len(lines[1]) == LINE_LEN:
        line2 = lines[1]
        birth = line2[16:22]
        fields['passport_number'] = line2[0:12].replace(FILLER, '') or None
        fields['nationality'] = line2[13:16].replace(FILLER, '') or None
        # DDMMYY here, YYMMDD in every ICAO zone.
        fields['birth_date'] = _mrz_date(birth[4:6] + birth[2:4] + birth[0:2],
                                         'past', today=today)
        fields['sex'] = line2[23] if line2[23] in ('M', 'F') else None
        fields['invitation_number'] = line2[24:33].replace(FILLER, '') or None
        fields['visa_id'] = line2[34:43].replace(FILLER, '') or None
    return fields


def visa_date(field: str, text: str) -> str:
    """A visa's stay date with the century written out; anything else unchanged.

    The «24» series of the blank prints ``24.05.25``. ``canonical_date`` refuses
    a two-digit year because it cannot know the century, but a stay period on
    this sticker is always 20xx. Without this every correctly read date of that
    series would fail GEN-1. The birth date is left alone: its century is not
    known from the field.
    """
    if field in ('Stay_from', 'Stay_to'):
        short = re.fullmatch(r'([0-9]{2}\.[0-9]{2}\.)([0-9]{2})', text.strip())
        if short:
            return f'{short.group(1)}20{short.group(2)}'
    return text


def _alnum(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def _last_digits(text: str) -> str:
    """The number after the office's letters: ``Д2П000000`` -> ``000000``.

    The office part may itself hold a digit, and its letters are read by
    different alphabets on the two sides, so only the closing run is used.
    """
    found = re.search(r'[0-9]+$', re.sub(r'[\s<]', '', text))
    return found.group() if found else ''


def page_agreement(fields: dict, ocr: dict) -> dict:
    """Zone against page: ``{page field: (agrees, zone value, zone part)}``.

    Only fields present on both sides. ``zone part`` names the check digit that
    covers the value, None for the sex, which has none.
    """
    out = {}

    def page(name):
        value = (ocr or {}).get(name)
        return value.strip() if isinstance(value, str) and value.strip() else None

    number, visa_id = fields.get('passport_number'), fields.get('visa_id')
    text = page('Licence_number')
    if number and text:
        out['Licence_number'] = (_alnum(text) == number, number, 'passport_number')
    text = page('Birth_date')
    if fields.get('birth_date') and text:
        out['Birth_date'] = (canonical_date('Birth_date', text) == fields['birth_date'],
                             fields['birth_date'], 'birth_date')
    text = page('Visa_number')
    if visa_id and _last_digits(visa_id) and text:
        out['Visa_number'] = (_last_digits(text) == _last_digits(visa_id), visa_id, 'visa_id')
    for name in ('Sex_en', 'Sex_ru'):
        text = page(name)
        if fields.get('sex') and text:
            out[name] = (_SEX_TOKENS.get(text.upper()) == fields['sex'], fields['sex'], None)
    return out


def cross_check_visa(mrz_text: str, ocr: dict, today: date = None) -> dict:
    """The zone against the printed fields. Same shape as ``mrz.cross_check``.

    ``Last_name_en``/``First_name_en`` are not compared: the zone holds the
    Russian spelling, so a correctly read Latin name never matches it.
    """
    agreement = page_agreement(parse_visa_mrz(mrz_text, today=today), ocr)
    checks = {name: 'ok' if agrees else 'mismatch' for name, (agrees, _, _) in agreement.items()}
    return {'ok': all(v == 'ok' for v in checks.values()) if checks else None,
            'checks': checks}
