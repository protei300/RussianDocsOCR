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


@pytest.mark.parametrize(('lines', 'locality', 'street'), [
    ([('addr_line', 'Г. МОСКВА'), ('addr_line', 'ФЕОДОСИЙСКАЯ')], 'МОСКВА', 'ФЕОДОСИЙСКАЯ'),
    ([('issuer_line', 'Г. НОВОСИБИРСК'), ('addr_line', 'БЕЛИНСКОГО')], 'НОВОСИБИРСК', 'БЕЛИНСКОГО'),
    ([('issuer_line', 'Г. ВЛАДИВОСТОКА'), ('addr_line', 'ЯСЕНЕВАЯ')], 'ВЛАДИВОСТОК', 'ЯСЕНЕВАЯ'),
    ([('issuer_line', 'УВДР. В Г. УССУРИЙСК'), ('addr_line', 'МУРАВЬЕВА')], 'УССУРИЙСК', 'МУРАВЬЕВА'),
    ([('issuer_line', 'ПВО УВД Г. УССУРИЙСКА'), ('addr_line', '. ХМЕЛЬНИЦКОГО')], 'УССУРИЙСК', 'ХМЕЛЬНИЦКОГО'),
    ([('issuer_line', 'В Г.КОМСОМОЛЬСКЕ-НА-АМУРЕ'), ('addr_line', 'ВОЛОГОДСКОГО')],
     'КОМСОМОЛЬСК-НА-АМУРЕ', 'ВОЛОГОДСКОГО'),
    ([('issuer_line', 'УВД ПО ГОРОДУ ЯКУТСКУ'), ('addr_line', 'КАЛЬВИЦА')], 'ЯКУТСК', 'КАЛЬВИЦА'),
    ([('issuer_line', 'САХА (ЯКУТИЯ) В ГОР ЯКУТСКЕ'), ('addr_line', 'КАЛЬВИЦА')], 'ЯКУТСК', 'КАЛЬВИЦА'),
])
def test_bare_street_and_header_city_pairs(pp, lines, locality, street):
    res = pp.process_crops([{'label': label, 'probs': matrix(text)} for label, text in lines])
    assert res['stamp']['locality'] == locality
    assert res['stamp']['street'] == street
    assert 'district' not in res['stamp']


def test_header_region_preserves_explicit_village_over_header_city(pp):
    res = pp.process_crops([
        {'label': 'issuer_line', 'probs': matrix('ПО АМУРСКОЙ ОБЛАСТИ В Г. БЛАГОВЕЩЕНСКЕ')},
        {'label': 'addr_line', 'probs': matrix('С. ПЛОДОПИТОМНИК')},
        {'label': 'addr_line', 'probs': matrix('МИЧУРИНА')},
    ])
    assert res['stamp']['region'] == 'АМУРСКАЯ'
    assert res['stamp']['locality'] == 'ПЛОДОПИТОМНИК'
    assert res['stamp']['street'] == 'МИЧУРИНА'


@pytest.mark.parametrize(('lines', 'expected'), [
    (['КРАЙ ПРИМОРСКИЙ', 'Г. ВЛАДИВОСТОК, ПР-КТ', '100 ЛЕТ ВЛАДИВОСТОКА,', 'Д. 18, КВ. 45'],
     '100-ЛЕТИЯ ВЛАДИВОСТОКА'),
    (['Г. НЕРЮНГРИ, УЛ, ИМ', 'КРАВЧЕНКО, Д. 12'], 'ИМ КРАВЧЕНКО'),
    (['Г. ЧЕЛЯБИНСК, ПР-КТ.', 'ПОБЕДЫ, Д. 12, КВ. 5'], 'ПОБЕДЫ'),
    (['Г. ЧЕЛЯБИНСК, ПЕР.', 'АЛМАЗНЫЙ, Д. 12'], 'АЛМАЗНЫЙ'),
    (['ГОР. АСТРАХАНЬ', 'СОВЕТСКИЙ', 'УЛ.2-Я РОВНАЯ'], 'РОВНАЯ 2-Я'),
    (['ОБЛ МОСКОВСКАЯ', 'ГОР. КОТЕЛЬНИКИ', 'АПРОЕЗД 2-Й ПОКРОВСКИЙ', 'ДОМ 12'], '2-Й ПОКРОВСКИЙ'),
])
def test_numbered_anniversary_and_split_streets(pp, lines, expected):
    res = pp.process_crops([{'label': 'addr_line', 'probs': matrix(line)} for line in lines])
    assert res['stamp']['street'] == expected


@pytest.mark.parametrize(('marker', 'line', 'expected'), [
    ('КВ.', '50', '50'),
    ('КВАРТИРА', '50А', '50А'),
    ('КВ.', 'СТР. 50', None),
    ('КВ.', '50 ЛЕТ ОКТЯБРЯ', None),
    ('', '50', None),
])
def test_flat_number_carried_to_next_address_line(pp, marker, line, expected):
    lines = [f'Г. НАХОДКА, УЛ. ГАГАРИНА, Д. 12, {marker}', line]
    res = pp.process_crops([{'label': 'addr_line', 'probs': matrix(t)} for t in lines])
    assert res['stamp']['house'] == '12'
    assert res['stamp'].get('flat') == expected


@pytest.mark.parametrize(('header', 'expected_region'), [
    ('ОВД В КИРОВСКОМ РАЙОНЕ Г. САМАРЫ', None),
    ('ОВД В КИРОВСКОМ РАЙОНЕ Г. НОВОСИБИРСКА', 'НОВОСИБИРСКАЯ'),
    ('УФМС РОССИИ ПО РЕСПУБЛИКЕ КОМИ', 'КОМИ'),
    ('УФМС РОССИИ ПО РЕСПУБЛИКЕ САХА (ЯКУТИЯ)', 'САХА /ЯКУТИЯ/'),
    ('УФМС РОССИИ ПО ХАНТЫ-МАНСИЙСКОМУ АО', 'ХАНТЫ-МАНСИЙСКИЙ АВТОНОМНЫЙ ОКРУГ - ЮГРА'),
    ('УФМС РОССИИ ПО ЧЕЛЯБННСКОЙ ОБЛАСТИ', 'ЧЕЛЯБИНСКАЯ'),
    ('УФМС РОССИИ ПО АЛТАЙСКОМУ КРАЮ', 'АЛТАЙСКИЙ'),
    ('УФМС РОССИИ ПО РЕСПУБЛИКЕ АЛТАЙ', 'АЛТАЙ'),
    ('УФМС РОССИИ ПО РЕСПУБЛИКЕ КРЫМ', 'КРЫМ'),
])
def test_region_in_text_typed_aliases_and_district_guard(pp, header, expected_region):
    got = pp.dicts.book.region_in_text(header)
    assert (got.name if got else None) == expected_region


def test_glued_and_dangling_house_numbers(pp):
    assert address_pieces('УЛ. ЛЕНИНА, Д5, КВ12') == [
        ('street', 'УЛ ЛЕНИНА'), ('house', '5'), ('flat', '12'),
    ]
    res = pp.process_crops([
        {'label': 'addr_line', 'probs': matrix('Г. ИРКУТСК, УЛ. ЛЕНИНА, Д.')},
        {'label': 'addr_line', 'probs': matrix('15А')},
    ])
    assert res['stamp']['house'] == '15А'


def test_bare_house_number_before_flat_or_building():
    assert address_pieces('12, КВ. 45') == [('house', '12'), ('flat', '45')]
    assert address_pieces('УЛ. ЛЕНИНА, 12А, КОРП. 2') == [
        ('street', 'УЛ ЛЕНИНА'), ('house', '12А'), ('building', '2'),
    ]
    # Already has explicit house -> do not touch an earlier numeric place piece
    assert address_pieces('620000, Д. 10, КВ. 5') == [
        ('place', '620000'), ('house', '10'), ('flat', '5'),
    ]


def test_ctc_beam_and_issuer_rescoring(pp):
    from ocr_postprocessing.ctc import exact_logprob, min_char_prob, prefix_beam_search

    # Build a synthetic CTC matrix where greedy reads OOV "ОЗД" (З slightly > В),
    # while valid FMS word "ОВД" has close probability within margin.
    m = matrix('ОЗД РОССИИ')
    assert min_char_prob(m) >= 0.89
    z_col = pp.abc.index['З']
    v_col = pp.abc.index['В']
    z_frames = [t for t in range(len(m)) if m[t].argmax() == z_col]
    assert z_frames
    for t in z_frames:
        m[t, :] = 1e-4
        m[t, z_col] = 0.55
        m[t, v_col] = 0.44
        m[t] /= m[t].sum()
    assert 0.50 < min_char_prob(m) < 0.60

    cands = prefix_beam_search(m, pp.abc, beam_size=10)
    cand_texts = [t for t, _ in cands]
    assert 'ОЗД РОССИИ' in cand_texts
    assert 'ОВД РОССИИ' in cand_texts
    assert exact_logprob(m, 'ОВД РОССИИ', pp.abc.index) > exact_logprob(m, 'ОЗД РОССИИ', pp.abc.index) - 4.0

    # Lazy beam rescoring fixes OOV "ОЗД РОССИИ" -> "ОВД РОССИИ"
    assert pp.crops.rescore_issuer_beam('ОЗД РОССИИ', m) == 'ОВД РОССИИ'
    # Clean in-vocab issuer is untouched immediately (lazy guard)
    assert pp.crops.rescore_issuer_beam('ОВД РОССИИ', matrix('ОВД РОССИИ')) == 'ОВД РОССИИ'


def test_confidence_gated_number_skips_best_number(pp, monkeypatch):
    import ocr_postprocessing.postprocess as pp_mod

    called = {'n': 0}
    orig = pp_mod.best_number

    def spy(*args, **kwargs):
        called['n'] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(pp_mod, 'best_number', spy)
    # High-confidence valid hyphenated house number skips best_number and preserves form
    res = pp.process_crops([{'label': 'house', 'probs': matrix('11-А')}])
    assert called['n'] == 0
    assert res['fields'][0]['text'] == '11-А'
    assert res['stamp']['house'] == '11А'

    # Low-confidence house number still invokes best_number
    low = matrix('12')
    c2 = pp.abc.index['2']
    for t in range(len(low)):
        if low[t].argmax() == c2:
            low[t, :] = 1e-4
            low[t, c2] = 0.60
            low[t, pp.abc.index['3']] = 0.39
            low[t] /= low[t].sum()
    pp.process_crops([{'label': 'house', 'probs': low}])
    assert called['n'] == 1

