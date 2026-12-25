"""Tests for the Russian visa zone (VISA-1 .. VISA-6 in docs/validation-checks.md).

Every zone here is FICTITIOUS: invented names and numbers, with the check
digits computed by ``_zone`` from the documented positions.
"""
from datetime import date

import pytest

from document_processing.validation import (check_digit, cross_check_visa, field_checks,
                                            is_visa_zone, parse_visa_mrz, validate,
                                            validate_visa_mrz)
from document_processing.validation.fields import MISMATCH, UNCHECKED, VERIFIED, family

TODAY = date(2026, 12, 1)


def _zone(name='OBRAZEC<<IM8', passport='E00000000', nationality='CHN', birth='010190',
          sex='M', invitation='', visa_id='D2P000000'):
    area = name.ljust(42, '<')
    number, invited = passport.ljust(12, '<'), invitation.ljust(9, '<')
    return (f'V{area}{check_digit(area)}\n'
            f'{number}{check_digit(number)}{nationality}{birth}{check_digit(birth)}{sex}'
            f'{invited}{check_digit(invited)}{visa_id}{check_digit(visa_id)}')


VISA = _zone()
PAGE = {
    'MRZ': VISA,
    'Visa_number': 'Д2П000000',
    'Licence_number': 'E00000000',
    'Citizenship': 'КИТАЙ',
    'Last_name_en': 'OBRAZETS',
    'First_name_en': 'IMIA',
    'Birth_date': '01.01.1990',
    'Sex_en': 'МУЖ',
    'Stay_from': '24.05.2025',
    'Stay_to': '24.12.2025',
}


def test_the_layout_is_pinned_by_a_literal_zone():
    """Not built by ``_zone``: a shared mistake in positions would hide itself."""
    literal = ('VOBRAZEC<<IM8<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<1\n'
               'E00000000<<<8CHN0101907M<<<<<<<<<0D2P0000002')
    assert VISA == literal
    result = validate_visa_mrz(literal, today=TODAY)
    assert result['ok']
    assert result['checks'] == dict.fromkeys(
        ('name', 'passport_number', 'birth_date', 'invitation_number', 'visa_id'), 'ok')


def test_parse_fields():
    fields = parse_visa_mrz(_zone(invitation='2F0000001', sex='F'), today=TODAY)
    assert fields == {
        'document_type': 'V',
        'surname': 'OBRAZEC', 'given_names': 'IM8',
        'surname_ru': 'ОБРАЗЕЦ', 'given_names_ru': 'ИМЯ',
        'passport_number': 'E00000000', 'nationality': 'CHN',
        'birth_date': '01.01.1990', 'sex': 'F',
        'invitation_number': '2F0000001', 'visa_id': 'D2P000000',
    }


def test_birth_date_is_day_first():
    assert parse_visa_mrz(_zone(birth='310785'), today=TODAY)['birth_date'] == '31.07.1985'
    assert parse_visa_mrz(_zone(birth='850731'), today=TODAY)['birth_date'] is None


def test_names_come_back_in_cyrillic():
    fields = parse_visa_mrz(_zone('47KIN9<<6L9VIRA<73ENOVNA'))
    assert fields['surname_ru'] == 'ШЮКИНЬ'
    assert fields['given_names_ru'] == 'ЭЛЬВИРА ЮЧЕНОВНА'


@pytest.mark.parametrize('line, position, part', [
    (0, 2, 'name'), (1, 1, 'passport_number'), (1, 16, 'birth_date'),
    (1, 24, 'invitation_number'), (1, 40, 'visa_id'),
])
def test_one_wrong_character_fails_its_own_digit_only(line, position, part):
    # Position 2 of the name, not 3: R is 27, so R read as 7 keeps the digit.
    lines = VISA.split('\n')
    old = lines[line][position]
    new = '7' if old != '7' else '8'
    lines[line] = lines[line][:position] + new + lines[line][position + 1:]
    result = validate_visa_mrz('\n'.join(lines))
    assert not result['ok']
    assert [name for name, verdict in result['checks'].items() if verdict == 'failed'] == [part]


def test_name_misread_as_digits_is_repaired_only_when_the_digit_proves_it():
    """0 and 1 are never in the name table; the reading itself still fails."""
    misread = VISA.replace('OBRAZEC<<IM8', '0BRAZEC<<1M8')
    result = validate_visa_mrz(misread)
    assert result['checks']['name'] == 'failed' and not result['ok']
    assert result['name_repaired']
    assert result['fields']['surname'] == 'OBRAZEC'
    assert result['fields']['given_names'] == 'IM8'

    hopeless = VISA.replace('OBRAZEC<<IM8', '0BRAZEK<<1M8')
    result = validate_visa_mrz(hopeless)
    assert not result['name_repaired']
    assert result['fields']['surname'] == '0BRAZEK'


@pytest.mark.parametrize('text, error', [
    (VISA[:-1], 'line 2 malformed (len=43)'),
    (VISA[1:], 'line 1 malformed (len=43)'),
    (VISA.split('\n')[0], 'expected 2 lines'),
    ('', 'expected 2 lines'),
])
def test_malformed_zone_is_a_finding(text, error):
    result = validate_visa_mrz(text)
    assert not result['ok']
    assert result['error'] == error


def test_only_the_russian_layout_is_taken_for_a_visa():
    assert is_visa_zone(VISA)
    assert is_visa_zone(_zone('NUSA<<IM8'))
    # ICAO MRV-A, without and with a subtype letter.
    icao2 = 'L000000000UTO9001011M3001011<<<<<<<<<<<<<<<<'
    assert not is_visa_zone('V<UTOSPECIMEN<<ANNA'.ljust(44, '<') + '\n' + icao2)
    assert not is_visa_zone('VNUTOSPECIMEN<<ANNA'.ljust(44, '<') + '\n' + icao2)
    assert not is_visa_zone('P<RUSROGOVA<<IRINA'.ljust(44, '<'))
    assert not is_visa_zone('')


def test_cross_check_compares_what_both_sides_carry():
    result = cross_check_visa(VISA, PAGE, today=TODAY)
    # The Latin name is not compared: the zone holds the Russian spelling.
    assert result == {'ok': True, 'checks': {
        'Licence_number': 'ok', 'Birth_date': 'ok', 'Visa_number': 'ok', 'Sex_en': 'ok'}}
    result = cross_check_visa(VISA, dict(PAGE, Visa_number='Д2П000001', Birth_date=None))
    assert result['checks'] == {
        'Licence_number': 'ok', 'Visa_number': 'mismatch', 'Sex_en': 'ok'}
    assert cross_check_visa(VISA, {'MRZ': VISA}) == {'ok': None, 'checks': {}}


def test_office_letters_do_not_have_to_match():
    zone = _zone(visa_id='CAN000123')
    assert cross_check_visa(zone, {'Visa_number': 'ГНЧ 000123'})['ok']


def test_validate_picks_the_visa_layout():
    result = validate(PAGE, today=TODAY)
    assert result['mrz_checksum']['ok']
    assert result['mrz_checksum']['fields']['visa_id'] == 'D2P000000'
    assert result['mrz_vs_visual']['ok']


def test_field_verdicts():
    assert family('VISARUS_ALL') == 'VISARUS'
    verdicts = {name: entry['status']
                for name, entry in field_checks(PAGE, 'VISARUS_ALL', today=TODAY).items()}
    assert verdicts == {
        'MRZ': UNCHECKED, 'Visa_number': VERIFIED, 'Licence_number': VERIFIED,
        'Citizenship': UNCHECKED, 'Last_name_en': UNCHECKED, 'First_name_en': UNCHECKED,
        'Birth_date': VERIFIED, 'Sex_en': VERIFIED,
        'Stay_from': UNCHECKED, 'Stay_to': UNCHECKED,
    }


def test_a_part_with_a_failed_digit_is_no_reference():
    broken = VISA.replace('D2P0000002', 'D2P0000012')
    verdicts = field_checks(dict(PAGE, MRZ=broken), 'VISARUS_ALL', today=TODAY)
    assert verdicts['MRZ']['status'] == MISMATCH
    assert verdicts['Visa_number']['status'] == UNCHECKED
    assert verdicts['Licence_number']['status'] == VERIFIED


def test_a_repaired_name_is_noted_not_refuted():
    misread = VISA.replace('OBRAZEC<<IM8', '0BRAZEC<<1M8')
    zone = field_checks(dict(PAGE, MRZ=misread), 'VISARUS_ALL', today=TODAY)['MRZ']
    assert zone['status'] == UNCHECKED
    assert zone['checks'] == [{'id': 'VISA-1', 'kind': 'refuting', 'result': 'ok'}]
    assert [note['id'] for note in zone['notes']] == ['VISA-1']
    # The zone as read is still reported as failed.
    assert not validate(dict(PAGE, MRZ=misread), today=TODAY)['mrz_checksum']['ok']
    assert field_checks(PAGE, 'VISARUS_ALL', today=TODAY)['MRZ']['notes'] == []


@pytest.mark.parametrize('zone', [
    # The replacement does not satisfy the digit.
    VISA.replace('OBRAZEC<<IM8', '0BRAZEK<<1M8'),
    # The name is repaired, but line 2 has an error of its own.
    VISA.replace('OBRAZEC<<IM8', '0BRAZEC<<1M8').replace('D2P0000002', 'D2P0000012'),
])
def test_a_repair_does_not_excuse_other_errors(zone):
    entry = field_checks(dict(PAGE, MRZ=zone), 'VISARUS_ALL', today=TODAY)['MRZ']
    assert entry['status'] == MISMATCH
    assert entry['notes'] == []


def test_two_digit_years_of_the_24_series():
    page = dict(PAGE, Stay_from='24.05.25', Stay_to='24.12.25')
    verdicts = field_checks(page, 'VISARUS_ALL', today=TODAY)
    assert verdicts['Stay_from']['status'] == UNCHECKED
    page['Stay_to'] = '24.12.24'
    verdicts = field_checks(page, 'VISARUS_ALL', today=TODAY)
    assert verdicts['Stay_from']['status'] == verdicts['Stay_to']['status'] == MISMATCH
    assert verdicts['Stay_to']['checks'][-1]['id'] == 'VISA-6'
    # The migration card keeps refusing a two-digit year.
    card = field_checks({'Stay_from': '24.05.25'}, 'MIGRATIONCARD_ALL', today=TODAY)
    assert card['Stay_from']['status'] == MISMATCH
