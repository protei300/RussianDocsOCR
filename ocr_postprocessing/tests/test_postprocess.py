"""The post-processing on matrices built from strings (one-hot rows with blanks between characters):
no OCR model needed, the dictionaries are the ones shipped in service/ml/registration/assets."""
from __future__ import annotations

import numpy as np
import pytest

from ocr_postprocessing import CTCAlphabet, OCRPostprocessor, greedy
from ocr_postprocessing.postprocess import References, address_pieces

ABC = CTCAlphabet(' "(),-./:№0123456789АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ')


def matrix(text: str, p: float = 0.9) -> np.ndarray:
    """A CTC matrix that reads ``text``: every character on its own row, a blank row after it."""
    n = len(ABC.alphabet) + 1
    rows = [np.eye(n)[0]]
    for ch in text:
        r = np.full(n, (1 - p) / (n - 1))
        r[ABC.index[ch]] = p
        rows += [r, np.eye(n)[0] * p + (1 - p) / n]
    return np.array(rows, np.float32)


@pytest.fixture(scope='module')
def pp():
    refs = References()
    if not refs.addressru.exists() or not refs.fms_csv.exists():
        pytest.skip('dictionaries are not installed')
    return OCRPostprocessor(ABC, refs)


def test_matrix_reads_back():
    assert greedy(matrix('Г. ИРКУТСК'), ABC) == 'Г. ИРКУТСК'


def test_same_fields_out(pp):
    fields = [{'label': 'date', 'probs': matrix('18 ОКТЯБРЯ 2007 Г.'), 'id': 7},
              {'label': 'house', 'probs': matrix('11-А')}]
    out = pp.process_crops(fields)
    assert [f['label'] for f in out['fields']] == ['date', 'house']
    assert out['fields'][0]['id'] == 7 and 'probs' not in out['fields'][0]
    assert out['fields'][0]['text'] == '18 ОКТЯБРЯ 2007' and out['fields'][0]['value'] == '18.10.2007'
    assert out['fields'][0]['raw'] == '18 ОКТЯБРЯ 2007 Г.'
    assert out['fields'][1]['text'] == '11-А'                  # the stamp's own form of the number stays
    assert out['stamp']['date'] == '18.10.2007'


def test_misread_city_fixed_by_dictionary(pp):
    m = matrix('Г. ИРКУОСК')
    row = 1 + 2 * 'Г. ИРКУОСК'.index('О')
    m[row, ABC.index['О']], m[row, ABC.index['Т']] = 0.5, 0.4     # the network hesitated between О and Т
    out = pp.process_crops([{'label': 'addr_line', 'probs': matrix('ИРКУТСКАЯ ОБЛ.')},
                      {'label': 'addr_line', 'probs': m}])
    assert out['fields'][1]['text'] == 'Г. ИРКУТСК' and out['fields'][1]['changed']
    assert out['fields'][0]['changed'] is False
    assert out['stamp']['locality'] == 'ИРКУТСК'


def test_confident_reading_kept(pp):
    out = pp.process_crops([{'label': 'addr_line', 'probs': matrix('Г. ИРКУОСК', 0.9999)}])  # sure of «О»
    assert out['fields'][0]['text'] == 'Г. ИРКУОСК'


def test_word_of_same_root_not_replaced(pp):
    out = pp.process_crops([{'label': 'addr_line', 'probs': matrix('САМАРСКАЯ ОБЛ., Г. ЧАПАЕВСК')},
                      {'label': 'addr_line', 'probs': matrix('УЛ. ЧАПАЕВА')}])
    assert out['fields'][1]['text'] == 'УЛ. ЧАПАЕВА'


def test_code_gives_region(pp):
    out = pp.process_crops([{'label': 'code', 'probs': matrix('380-050')},
                      {'label': 'addr_line', 'probs': matrix('Г. ИРКУТСК')}])
    assert out['stamp']['code'] == '380-050'
    assert out['stamp']['region'] == 'ИРКУТСКАЯ'


def test_address_pieces():
    assert address_pieces('Г. ЛИПЕЦК, УЛ. МИРА, Д. 5, КВ. 7') == [
        ('place', 'Г ЛИПЕЦК'), ('street', 'УЛ МИРА'), ('house', '5'), ('flat', '7')]
    assert address_pieces('Д. ИВАНОВКА')[0][0] == 'place'          # «Д.» before a name is a village


@pytest.mark.parametrize(('lines', 'locality', 'street', 'source'), [
    ([('addr_line', 'Г. МОСКВА'), ('addr_line', 'ФЕОДОСИЙСКАЯ')],
     'МОСКВА', 'ФЕОДОСИЙСКАЯ', 'addr_line'),
    ([('issuer_line', 'Г. НОВОСИБИРСК'), ('addr_line', 'БЕЛИНСКОГО')],
     'НОВОСИБИРСК', 'БЕЛИНСКОГО', 'issuer_line'),
    ([('issuer_line', 'Г. ВЛАДИВОСТОКА'), ('addr_line', 'ЯСЕНЕВАЯ')],
     'ВЛАДИВОСТОК', 'ЯСЕНЕВАЯ', 'issuer_line'),
    ([('issuer_line', 'УВДР. В Г. УССУРИЙСК'), ('addr_line', 'МУРАВЬЕВА')],
     'УССУРИЙСК', 'МУРАВЬЕВА', 'issuer_line'),
    ([('issuer_line', 'ПВО УВД Г. УССУРИЙСКА'), ('addr_line', '. ХМЕЛЬНИЦКОГО')],
     'УССУРИЙСК', 'ХМЕЛЬНИЦКОГО', 'issuer_line'),
])
def test_street_confirmed_in_named_city(pp, lines, locality, street, source):
    result = pp.process_crops([{'label': label, 'probs': matrix(text)} for label, text in lines])
    assert result['stamp']['locality'] == locality
    assert result['stamp']['street'] == street
    assert 'district' not in result['stamp']
    assert result['parse_sources']['street']['locality_source'] == source


def test_stamp_header_requires_explicit_city(pp):
    result = pp.process_crops([
        {'label': 'issuer_line', 'probs': matrix('НАХОДКИНСКОГО ГУВД')},
        {'label': 'addr_line', 'probs': matrix('СПОРТИВНАЯ')},
    ])
    assert 'street' not in result.get('parse_sources', {})


def test_header_region_confirms_explicit_village_and_street(pp):
    lines = [
        ('issuer_line', 'ПО АМУРСКОЙ ОБЛАСТИ В Г. БЛАГОВЕЩЕНСКЕ'),
        ('addr_line', 'С. ПЛОДОПИТОМНИК'),
        ('addr_line', 'МИЧУРИНА'),
    ]
    result = pp.process_crops([{'label': label, 'probs': matrix(text)} for label, text in lines])
    assert result['stamp']['region'] == 'АМУРСКАЯ'
    assert result['stamp']['locality'] == 'ПЛОДОПИТОМНИК'
    assert result['stamp']['street'] == 'МИЧУРИНА'
    source = result['parse_sources']['locality']
    assert source['method'] == 'exact_pair_in_header_region'
    assert source['text'] == 'С. ПЛОДОПИТОМНИК'
    assert source['previous']['value'] == 'МИЧУРИНСК'
    assert source['previous']['method'] == 'approximate'


def test_header_region_suggests_village_with_ocr_error(pp):
    lines = [
        ('issuer_line', 'ПО ПРИМОРСКОМУ КРАЮ В ПАРТИЗАНСКОМ РАЙОНЕ'),
        ('addr_line', 'С. НОВИНСКОЕ'),
        ('addr_line', 'ВЕСЕННЯЯ'),
    ]
    result = pp.process_crops([{'label': label, 'probs': matrix(text)} for label, text in lines])
    assert 'street' not in result['stamp']
    assert result['street_hint']['locality'] == 'НОВИЦКОЕ'
    assert result['street_hint']['street'] == 'ВЕСЕННЯЯ'


def test_header_region_checks_existing_one_character_ocr_correction(pp):
    fields = [
        {'raw': 'С. ПЛОДОПИТОМНИК'},
        {'raw': 'МЯЧУРИНА', 'text': 'МИЧУРИНА'},
        {'raw': 'ПО АМУРСКОЙ ОБЛАСТИ'},
    ]
    exact, hint = pp._pair_in_header_region([0, 1], [2], fields)
    assert hint is None
    assert exact['locality'] == 'ПЛОДОПИТОМНИК'
    assert exact['street'] == 'МИЧУРИНА'
    assert exact['raw_text'] == 'МЯЧУРИНА'
    assert exact['matched_text'] == 'МИЧУРИНА'


@pytest.mark.parametrize(('region', 'locality', 'marker', 'line', 'street'), [
    ('ПРИМОРСКИЙ', 'ВЛАДИВОСТОК', 'Г. ВЛАДИВОСТОК, УЛ.', 'САХАЛИНСКАЯ, Д. 58', 'САХАЛИНСКАЯ'),
    ('САХА /ЯКУТИЯ/', 'НЕРЮНГРИ', 'Г. НЕРЮНГРИ, УЛ, ИМ', 'КРАВЧЕНКО, Д. 12', 'ИМ КРАВЧЕНКО'),
    ('ХАБАРОВСКИЙ', 'ХАБАРОВСК', 'Г. ХАБАРОВСК, УЛ.', 'ВОЛОГОДСКАЯ, Д. 14А', 'ВОЛОГОДСКАЯ'),
    ('ПРИМОРСКИЙ', 'ПАРТИЗАНСК', 'Г. ПАРТИЗАНСК, УЛ.', 'М.И. КУТУЗОВА, ДОМ 40', 'М.И. КУТУЗОВА'),
    ('ПРИМОРСКИЙ', 'ПАРТИЗАНСК', 'Г. ПАРТИЗАНСК, УЛ.', 'А.В. СУВОРОВА, Д. 7', 'А.В. СУВОРОВА'),
    ('БАШКОРТОСТАН', 'БАШ-ИЛЬЧИКЕЕВО', 'БАШ-ИЛЬЧИКЕЕВО, УЛ.', 'ТОПОЛИНАЯ, Д. 6', 'ТОПОЛИНАЯ'),
])
def test_street_label_spans_two_fields(pp, region, locality, marker, line, street):
    parsed = {'region': region, 'locality': locality, 'house': '17', 'flat': '2'}
    sources = {'locality': {'method': 'exact'}}
    assert pp._apply_confirmed_street([(0, marker), (1, line)], parsed, sources, None) is None
    assert (parsed['street'], parsed['house'], parsed['flat']) == (street, '17', '2')
    assert sources['street']['method'] == 'split_label'


@pytest.mark.parametrize(('marker', 'street'), [
    ('ПР-КТ', 'ПОБЕДЫ'),
    ('ПР-КТ.', 'ПОБЕДЫ'),
    ('ПЕР', 'АЛМАЗНЫЙ'),
    ('ПЕР.', 'АЛМАЗНЫЙ'),
])
def test_typed_street_label_spans_two_fields(pp, marker, street):
    lines = [f'Г. ЧЕЛЯБИНСК, {marker}', f'{street}, Д. 12, КВ. 5']
    result = pp.process_crops([{'label': 'addr_line', 'probs': matrix(line)} for line in lines])

    assert result['stamp']['locality'] == 'ЧЕЛЯБИНСК'
    assert result['stamp']['street'] == street
    assert result['stamp']['house'] == '12'
    assert result['stamp']['flat'] == '5'
    assert result['parse_sources']['street']['method'] == 'split_label'
    assert result['parse_sources']['street']['marker_index'] == 0
    assert result['parse_sources']['street']['field_index'] == 1


@pytest.mark.parametrize(('marker', 'line', 'expected'), [
    ('КВ.', '50', '50'),
    ('КВАРТИРА', '50А', '50А'),
    ('КВ.', 'СТР. 50', None),
    ('КВ.', '50 ЛЕТ ОКТЯБРЯ', None),
    ('', '50', None),
])
def test_flat_number_on_next_address_line(pp, marker, line, expected):
    lines = [f'Г. НАХОДКА, УЛ. ГАГАРИНА, Д. 12, {marker}', line]
    result = pp.process_crops([{'label': 'addr_line', 'probs': matrix(text)} for text in lines])

    assert result['stamp']['house'] == '12'
    assert result['stamp'].get('flat') == expected


@pytest.mark.parametrize('marker', ['ПР-КТ', 'ПЕР.'])
def test_split_non_street_label_does_not_match_a_street(pp, marker):
    parsed = {'region': 'ПРИМОРСКИЙ', 'locality': 'ВЛАДИВОСТОК'}
    lines = [(0, 'Г. ВЛАДИВОСТОК'), (1, marker), (2, 'САХАЛИНСКАЯ')]

    assert pp._street_in_confirmed_place(lines, parsed, {'method': 'exact'}) == (None, None)


def test_confirmed_city_keeps_ambiguous_street_types_as_hint(pp):
    parsed = {'region': 'НОВОСИБИРСКАЯ', 'locality': 'НОВОСИБИРСК'}
    match, hint = pp._street_in_confirmed_place([(0, 'Р Г. НОВОСИБИРСК'), (1, 'КИРОВА')],
                                                parsed, {'method': 'exact'})
    assert match is None
    assert {v['type'] for v in hint['alternatives']} == {'УЛИЦА', 'ПЛОЩАДЬ'}


@pytest.mark.parametrize(('lines', 'expected'), [
    # Номера домов и помещений в примерах заданы для теста.
    (['КРАЙ ПРИМОРСКИЙ', 'Г. ВЛАДИВОСТОК, ПР-КТ', '100 ЛЕТ ВЛАДИВОСТОКА,', 'Д. 18, КВ. 45'],
     '100-ЛЕТИЯ ВЛАДИВОСТОКА'),
    (['КРАЙ ПРИМОРСКИЙ', 'Г. НАХОДКА, УЛ.', 'ГАГАРИНА, Д. 8, КОМ.', '23'], 'ГАГАРИНА'),
    (['ГОР. АСТРАХАНЬ', 'СОВЕТСКИЙ', 'УЛ.2-Я РОВНАЯ'], 'РОВНАЯ 2-Я'),
    (['ОБЛ МОСКОВСКАЯ', 'ГОР. КОТЕЛЬНИКИ', 'АПРОЕЗД 2-Й ПОКРОВСКИЙ', 'ДОМ 12'], '2-Й ПОКРОВСКИЙ'),
    (['ОБЛ МОСКОВСКАЯ', 'ГОР. КОТЕЛЬНИКИ', 'ПАРОЕЗД 2-Й ПОКРОВСКИЙ', 'ДОМ 12'], '2-Й ПОКРОВСКИЙ'),
])
def test_verified_address_preserves_explicit_type_and_number(pp, lines, expected):
    result = pp.process_crops([{'label': 'addr_line', 'probs': matrix(line)} for line in lines])
    assert result['stamp']['street'] == expected
    split = expected in ('ГАГАРИНА', '100-ЛЕТИЯ ВЛАДИВОСТОКА')
    assert result['parse_sources']['street']['method'] == ('split_label' if split else 'verified_address')
    if expected == 'ГАГАРИНА':
        assert len(result['parse_sources']['street']['street_keys']) == 2
        assert result['stamp']['house'] == '8'
        assert result['stamp'].get('district') != 'ГАГАРИНА'


def test_anniversary_street_key_preserves_number_and_name(pp):
    key = pp._verified_street_key
    expected = key(['50-ЛЕТИЯ', 'ОКТЯБРЯ'])
    assert key(['50', 'ЛЕТ', 'ОКТЯБРЯ']) == expected
    assert key(['50', 'ЛЕТИЯ', 'ОКТЯБРЯ']) == expected
    assert key(['60', 'ЛЕТ', 'ОКТЯБРЯ']) != expected
    assert key(['50', 'ЛЕТ', 'ПОБЕДЫ']) != expected


def test_unmarked_district_with_house_is_checked_as_street(pp):
    parsed = {'region': 'ПРИМОРСКИЙ', 'locality': 'ВЛАДИВОСТОК', 'district': 'САХАЛИНСКАЯ', 'house': '26'}
    sources = {'locality': {'method': 'exact'}}
    pp._street_from_unmarked_district([(0, 'САХАЛИНСКАЯ, Д. 26')], parsed, sources, None)
    assert parsed['street'] == 'САХАЛИНСКАЯ'
    assert 'district' not in parsed


def test_unmarked_district_with_flat_and_without_city_is_only_a_hint(pp):
    parsed = {'region': 'ПРИМОРСКИЙ', 'district': 'СПОРТИВНАЯ', 'flat': '50'}
    hint = pp._street_from_unmarked_district([(0, 'СПОРТИВНАЯ')], parsed, {}, None)
    assert hint['street'] == 'СПОРТИВНАЯ'
    assert 'street' not in parsed and parsed['district'] == 'СПОРТИВНАЯ'
    assert pp._street_from_unmarked_district([(0, 'Р-Н СПОРТИВНАЯ')], parsed, {}, None) is None


def test_unmarked_district_preserves_street_and_square_ambiguity(pp):
    parsed = {'region': 'НОВОСИБИРСКАЯ', 'locality': 'НОВОСИБИРСК', 'district': 'КИРОВА', 'house': '1'}
    sources = {'locality': {'method': 'exact'}}
    lines = [(0, 'КИРОВА')]
    assert pp._street_from_unmarked_district(lines, parsed, sources, None) is None
    _, hint = pp._street_in_confirmed_place(lines, parsed, sources['locality'])
    assert hint['alternatives']
    assert pp._street_from_unmarked_district(lines, parsed, sources, hint) == hint
    assert 'street' not in parsed


def test_header_city_hint_does_not_require_a_street(pp):
    fields = [{'text': 'УМВД РОССИИ ПО Г. ВЛАДИВОСТОКУ'}]
    parsed = {'locality': 'ПРИМОРЬЕ'}
    hint = pp._locality_hint_from_header([0], fields, parsed, {'locality': {'method': 'inferred'}})
    assert (hint['region'], hint['locality']) == ('ПРИМОРСКИЙ', 'ВЛАДИВОСТОК')
    assert parsed == {'locality': 'ПРИМОРЬЕ'}
    assert pp._locality_hint_from_header([0], fields, parsed, {'locality': {'method': 'exact'}}) is None
    fields.append({'text': 'УМВД РОССИИ ПО Г. ЧЕЛЯБИНСКУ'})
    assert pp._locality_hint_from_header([0, 1], fields, parsed, {}) is None


def test_ocr_address_search_preserves_blocks_and_separate_numbers(pp):
    lines = [(0, 'ОБЛ МОСКОВСКАЯ'), (1, 'ГОР. КОТЕЛЬНИКИ'),
             (2, 'АПРОЕЗД 2-Й ПОКРОВСКИЙ'), (3, 'ДОМ 7')]
    parsed = {'locality': 'КОТЕЛЬНИКИ', 'region': 'МОСКОВСКАЯ', 'house': '7', 'flat': '15Б'}
    result = pp._search_ocr_address(lines, parsed, {'locality': {'method': 'exact'}}, None)
    assert result['query'].endswith('АПРОЕЗД 2-Й ПОКРОВСКИЙ, ДОМ 7, КВ. 15Б')
    assert result['candidates'] == [{**parsed, 'street': '2-Й ПОКРОВСКИЙ', 'type': 'ПРОЕЗД'}]
    assert 'street' not in parsed


def test_ocr_address_search_lists_ambiguous_types(pp):
    result = pp._search_ocr_address(
        [(0, 'Р Г. НОВОСИБИРСК'), (1, 'КИРОВА')],
        {'locality': 'НОВОСИБИРСК', 'region': 'НОВОСИБИРСКАЯ'}, {'locality': {'method': 'exact'}}, None)
    assert {candidate['type'] for candidate in result['candidates']} == {'УЛИЦА', 'ПЛОЩАДЬ'}


def test_ocr_address_search_passes_confirmed_header_city(pp):
    parsed = {'locality': 'УССУРИЙСК', 'region': 'ПРИМОРСКИЙ', 'house': '17', 'flat': '3'}
    sources = {'locality': {'method': 'exact_pair', 'source': 'issuer_line'}}
    result = pp._search_ocr_address([(0, 'МУРАВЬЕВА')], parsed, sources, None)
    assert result['query'] == 'МУРАВЬЕВА, Д. 17, КВ. 3'
    assert result['city_from_header'] == {'locality': 'УССУРИЙСК', 'region': 'ПРИМОРСКИЙ'}
    assert result['candidates'][0]['street'] == 'МУРАВЬЕВА'


@pytest.mark.parametrize('query', [
    'Владивосток, Сахалинская, д. 58, кв. 21',
    'Владивосток Сахалинская д. 58, кв. 21',
])
def test_manual_address_search_uses_local_dictionary(pp, query):
    results = pp.search_address_text(query)['candidates']
    assert any((item['locality'], item['street'], item['house'], item['flat'])
               == ('ВЛАДИВОСТОК', 'САХАЛИНСКАЯ', '58', '21') for item in results)


def test_ocr_address_search_checks_corrected_village_against_parent_city(pp):
    raw = [(0, 'ПРИМОРСКИЙ КРАЙ-'), (1, 'ГОР. ЛЕСОЗАВОДСК'), (2, 'С. ПОЛЕБОЕ'), (3, 'ЭНЕРГЕТИКОВ')]
    corrected = [*raw[:2], (2, 'С. ПОЛЕВОЕ'), raw[3]]
    parsed = {'locality': 'ПОЛЕВОЕ', 'region': 'ПРИМОРСКИЙ', 'house': '11'}
    sources = {'locality': {'method': 'approximate'}}
    result = pp._search_ocr_address(raw, parsed, sources, None, corrected_address=corrected)
    assert 'С. ПОЛЕБОЕ' in result['query']
    assert result['candidates'] == [{**parsed, 'street': 'ЭНЕРГЕТИКОВ', 'type': 'УЛИЦА'}]
    wrong_parent = [raw[0], (1, 'ГОР. ВЛАДИВОСТОК'), *corrected[2:]]
    assert 'candidates' not in pp._search_ocr_address(raw, parsed, sources, None, corrected_address=wrong_parent)


def test_ocr_address_search_keeps_shared_word_hint_for_header_city(pp):
    lines = [(0, 'АДИ ГОРШКОВА')]
    parsed = {'locality': 'НАДЫМ', 'house': '9', 'flat': '35'}
    city = {'locality': 'ВЛАДИВОСТОК', 'region': 'ПРИМОРСКИЙ'}
    hint = {'locality': 'ВЛАДИВОСТОК', 'street': 'АДМИРАЛА ГОРШКОВА'}
    result = pp._search_ocr_address(lines, parsed, {'locality': {'method': 'approximate'}}, city, hint)
    assert result['city_from_header'] == city
    assert result['candidates'] == [{**city, 'street': 'АДМИРАЛА ГОРШКОВА', 'house': '9',
                                     'flat': '35', 'suggested': True}]
    hint['locality'] = 'НАДЫМ'
    assert 'candidates' not in pp._search_ocr_address(lines, parsed, {}, city, hint)


def test_confirmed_city_suggests_full_street_name_for_ocr_error(pp):
    parsed = {'region': 'ХАБАРОВСКИЙ', 'locality': 'ХАБАРОВСК'}
    match, hint = pp._street_in_confirmed_place([(0, 'Г. ХАБАРОВСК'), (1, 'МОРОЗОВА ПАВЛА ЛЕОИТЕВИЧА')],
                                                parsed, {'method': 'exact'})
    assert match is None
    assert hint['street'] == 'МОРОЗОВА ПАВЛА ЛЕОНТЬЕВИЧА'


def test_street_lookup_skips_district_before_explicit_settlement(pp):
    parsed = {'region': 'ЗАБАЙКАЛЬСКИЙ', 'locality': 'АГИНСКОЕ'}
    lines = [(0, 'ЗАБАЙКАЛЬСКИЙ КРАЙ'), (1, 'АГИНСКИЙ'), (2, 'ПОС. АГИНСКОЕ')]
    match, hint = pp._street_in_confirmed_place(lines, parsed, {'method': 'exact'})
    assert match is None and hint is None


@pytest.mark.parametrize(('city', 'raw', 'street', 'hint'), [
    ('С. НИЖНИЙ ИЛЬДИКАН', 'НАБЕРЕЖНАЯ', 'НАБЕРЕЖНАЯ', None),
    ('ВЛАДИВОСТОК', 'ВОЕННОЕ ШОССЕ', 'ВОЕННОЕ ШОССЕ', None),
    ('Г. АРТЕМ', '2-Я ЗАПАДНАЯ', 'ЗАПАДНАЯ 2-Я', None),
    ('НМОСКВА', 'ЗЮЗИНСКАЯ', 'ЗЮЗИНСКАЯ', None),
    ('С. СПАССК-ДАЛЬНИЙ', 'Л. ТОЛСТОГО', None, 'ЛЬВА ТОЛСТОГО'),
    ('Г. ДЕРБЕНТ', 'ЗОИ КОСМОДЕМЬЯНСКА', None, 'З.КОСМОДЕМЬЯНСКОЙ'),
])
def test_remaining_street(pp, city, raw, street, hint):
    fields = [{'raw': text, 'text': text} for text in (city, raw)]
    parsed = {'locality': 'МОСКВА'} if city == 'НМОСКВА' else {}
    exact, suggestion = pp._remaining_street([0, 1], fields, parsed)
    assert (exact or {}).get('street') == street
    assert (suggestion or {}).get('street') == hint


@pytest.mark.parametrize(('lines', 'street', 'word'), [
    ([('issuer_line', 'Г. ВЛАДИВОСТОКА'), ('addr_line', 'АДИ ГОРШКОВА')],
     'АДМИРАЛА ГОРШКОВА', 'ГОРШКОВА'),
    ([('addr_line', 'САРАТОВСКАЯ ОБЛ.'), ('addr_line', 'Г. БАЛАКОВО'), ('addr_line', 'АРИЯ ЛАЗО')],
     'СЕРГЕЯ ЛАЗО', 'ЛАЗО'),
])
def test_street_hint_by_shared_word(pp, lines, street, word):
    result = pp.process_crops([{'label': label, 'probs': matrix(text)} for label, text in lines])
    assert 'street' not in result['stamp']
    assert result['street_hint']['street'] == street
    assert result['street_hint']['matched_words'] == [word]


@pytest.mark.parametrize(('address', 'header', 'city', 'street', 'street_type'), [
    (['ПР. ПОБЕДЫ'], 'В КАЛИНИНСКОМ РАЙОНЕ ГОРОДА ЧЕЛЯБИНСКА',
     'ЧЕЛЯБИНСК', 'ПОБЕДЫ', 'ПРОСПЕКТ'),
    (['ПР. МОСКОВСКИЙ'], 'В Г.КОМСОМОЛЬСКЕ-НА-АМУРЕ',
     'КОМСОМОЛЬСК-НА-АМУРЕ', 'МОСКОВСКИЙ', 'ПРОСПЕКТ'),
    (['В ЦЕНТРАЛЬНОМ ОКРУГЕ', 'ИНТЕРНАЦИОНАЛЬНЫЙ'], 'В Г.КОМСОМОЛЬСКЕ-НА-АМУРЕ',
     'КОМСОМОЛЬСК-НА-АМУРЕ', 'ИНТЕРНАЦИОНАЛЬНЫЙ', 'ПРОСПЕКТ'),
    (['КАЛЬВИЦА'], 'САХА (ЯКУТИЯ) В ГОР ЯКУТСКЕ', 'ЯКУТСК', 'КАЛЬВИЦА', 'УЛИЦА'),
    (['КАЛЬВИЦА'], 'УВД ПО ГОРОДУ ЯКУТСКУ', 'ЯКУТСК', 'КАЛЬВИЦА', 'УЛИЦА'),
    (['ХАБАРОВСК', 'ГОРЬКОГО'], '', 'ХАБАРОВСК', 'ГОРЬКОГО', 'УЛИЦА'),
])
def test_confirm_street_and_city(pp, address, header, city, street, street_type):
    fields = [{'raw': text, 'text': text} for text in [*address, header]]
    parsed = {'street': street} if address[0].startswith('ПР.') else {}
    pair = pp._confirm_address_pair(range(len(address)), [len(address)], fields, parsed)
    assert pair is not None
    assert pair[3].name == city
    assert (pair[4].name, pair[4].type) == (street, street_type)


@pytest.fixture(scope='module')
def imp():
    from ocr_postprocessing.crop import CropImprover
    refs = References()
    if not refs.addressru.exists() or not refs.fms_csv.exists():
        pytest.skip('dictionaries are not installed')
    return CropImprover(ABC, refs)


def test_crop_alone(imp):
    """One crop, no stamp: the format and the matrix are enough."""
    r_date = imp.improve('date', matrix('18 09 2018 Г.'))
    assert r_date['value'] == '18.09.2018' and r_date['text'] == '18 09 2018'
    assert imp.improve('house', matrix('80 А'))['text'] == '80 А'          # the number's own form stays
    assert imp.improve('code', matrix('380-050'))['text'] == '380-050'
    m = matrix('ОТДЕЛ ПО РОПОСАМ МИГРАЦИИ')
    row = 1 + 2 * 'ОТДЕЛ ПО РОПОСАМ МИГРАЦИИ'.index('Р', 9)
    m[row, ABC.index['Р']], m[row, ABC.index['В']] = 0.5, 0.4
    r = imp.improve('issuer_line', m)
    assert r['text'] == 'ОТДЕЛ ПО ВОПРОСАМ МИГРАЦИИ' and r['changed']


def test_model_output_shape_accepted(pp, imp):
    """The OCR's output as it comes, [1, T, C], is taken as well as [T, C]."""
    m = matrix('Г. ИРКУТСК')
    assert pp.process_crops([{'label': 'addr_line', 'probs': m[None]}])['fields'][0]['raw'] == 'Г. ИРКУТСК'
    assert imp.improve('addr_line', m[None])['raw'] == 'Г. ИРКУТСК'
