# -*- coding: utf-8 -*-
"""Tests for the v2 OCR engines (OCRLatin / OCRCyrillic) and their support code:
greedy CTC decode + per-step alphabet masking, the alphabet/mask resolver, and
the v2 preprocessing shape. Patches live in ``images/OCRv2/`` (fed as RGB, as the
pipeline does)."""
import cv2
import numpy as np
import pytest

from document_processing.pipeline_modules import OCRLatin, OCRCyrillic
from document_processing.config.alphabets import allowed_charset, default_country
from document_processing.processing.preprocessing import OCRv2Preprocessing
from document_processing.processing.postprocessing import OCRProbsPostprocessing

PATCHES = 'images/OCRv2'

# (file, ground truth). Diacritics are substituted to the RUS/USA mask:
# STRÎMBANU -> STRIMBANU, ЮЛІЯ -> ЮЛИЯ.
LATIN_CASES = [
    ('latin_banja.jpg', 'BANJA'),
    ('latin_date.jpg', '03/15/2026'),
    ('latin_diacritic.jpg', 'STRIMBANU'),
]
CYRILLIC_CASES = [
    ('cyrillic_nikolay.png', 'НИКОЛАЙ'),
    ('cyrillic_fms.png', 'ФМС77718'),
    ('cyrillic_julia.png', 'ЮЛИЯ'),
]


def _rgb(name):
    bgr = cv2.imread(f'{PATCHES}/{name}', cv2.IMREAD_COLOR)
    assert bgr is not None, f'missing patch {PATCHES}/{name}'
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@pytest.fixture(scope='module')
def accurate_engines():
    return OCRCyrillic(tier='accurate', device='cpu'), OCRLatin(tier='accurate', device='cpu')


@pytest.mark.parametrize('tier', ['accurate', 'fast'])
class TestOCRv2Engines:
    def test_latin(self, tier, accurate_engines):
        eng = accurate_engines[1] if tier == 'accurate' else OCRLatin(tier=tier, device='cpu')
        for name, gt in LATIN_CASES:
            pred = eng.predict(_rgb(name))[eng.model_name]['ocr_output']
            assert pred == gt, f'latin/{tier} {name}: {pred!r} != {gt!r}'

    def test_cyrillic(self, tier, accurate_engines):
        eng = accurate_engines[0] if tier == 'accurate' else OCRCyrillic(tier=tier, device='cpu')
        for name, gt in CYRILLIC_CASES:
            pred = eng.predict(_rgb(name))[eng.model_name]['ocr_output']
            assert pred == gt, f'cyrillic/{tier} {name}: {pred!r} != {gt!r}'


class TestAlphabetResolver:
    def test_defaults(self):
        assert default_country('cyrillic') == 'RUS'
        assert default_country('latin') == 'USA'

    def test_masks_include_digits_and_letters(self):
        cyr = allowed_charset('cyrillic')  # default RUS
        assert 'А' in cyr and 'Я' in cyr and '5' in cyr and '.' in cyr
        assert 'A' not in cyr  # no Latin letters in the Cyrillic mask
        lat = allowed_charset('latin')  # default USA
        assert 'A' in lat and 'Z' in lat and '5' in lat
        assert 'А' not in lat  # no Cyrillic in the Latin mask

    def test_extensible_country(self):
        ukr = allowed_charset('cyrillic', 'UKR')
        assert 'Ї' in ukr and 'Є' in ukr


class TestOCRProbsDecode:
    def test_greedy_collapse_and_blank(self):
        # alphabet 'AB', blank=0. Sequence: A A blank B -> "AB".
        post = OCRProbsPostprocessing(alphabet='AB', allowed=None, blank_index=0)
        probs = np.array([[[0.1, 0.8, 0.1],   # A
                           [0.1, 0.8, 0.1],   # A (repeat, collapsed)
                           [0.8, 0.1, 0.1],   # blank
                           [0.1, 0.1, 0.8]]]) # B
        assert post(probs) == 'AB'

    def test_masking_substitutes_not_drops(self):
        # alphabet index1='A'(allowed), index2='Ä'(disallowed). Model is confident
        # on Ä; masking must substitute -> 'A', not drop it.
        post = OCRProbsPostprocessing(alphabet='AÄ', allowed={'A'}, blank_index=0)
        probs = np.array([[[0.01, 0.02, 0.97]]])  # argmax = Ä (disallowed)
        assert post(probs) == 'A'

    def test_space_emitted_when_allowed_and_suppressed_to_blank_when_off(self):
        # alphabet: 1='А', 2='Б', 3=' '. Even though ' ' is not in allowed={'А','Б'},
        # it is a separator, never a diacritic:
        #   allow_space=True  -> 'А Б'
        #   allow_space=False -> space zeroed BEFORE argmax, so blank wins -> 'АБ' (no stray letter).
        post = OCRProbsPostprocessing(alphabet='АБ ', allowed={'А', 'Б'}, blank_index=0)
        probs = np.array([[
            [0.05, 0.90, 0.03, 0.02],  # А
            [0.30, 0.05, 0.05, 0.60],  # space > blank > letters
            [0.05, 0.03, 0.90, 0.02],  # Б
        ]])
        assert post(probs, allow_space=True) == 'А Б'
        assert post(probs, allow_space=False) == 'АБ'

    def test_cyrillic_supports_space_flag(self, accurate_engines):
        cyr = accurate_engines[0]
        assert cyr.supports_space is True
        assert OCRCyrillic(tier='fast', device='cpu').supports_space is False
        # cyrillic_fms.png visibly contains "ФМС 77718": space off -> glued, space on -> split
        assert cyr.predict(_rgb('cyrillic_fms.png'), allow_space=False)[cyr.model_name]['ocr_output'] == 'ФМС77718'
        assert cyr.predict(_rgb('cyrillic_fms.png'), allow_space=True)[cyr.model_name]['ocr_output'] == 'ФМС 77718'


class TestOCRv2Preprocessing:
    def test_shape_and_dtype(self):
        pre = OCRv2Preprocessing(height=32)
        img = np.zeros((64, 300, 3), dtype=np.uint8)
        out = pre(img)
        assert out.shape[0] == 1 and out.shape[1] == 32 and out.shape[3] == 3
        assert out.shape[2] == round(300 * 32 / 64)  # dynamic width, no padding
        assert out.dtype == np.uint8

    def test_bgr_flip(self):
        # a pure-red RGB image should become red-in-BGR (channel 2), height 32
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[..., 0] = 255  # R
        out = OCRv2Preprocessing(height=32, color_order='BGR')(img)
        assert out[0, :, :, 2].max() == 255 and out[0, :, :, 0].max() == 0


class TestDateNormalization:
    """Neither engine reads the printed separator of a digit date: both return
    '22/06/2010' for '22.06.2010' (see LATIN_CASES, whose ground truth is
    '03/15/2026'). The repair lives in fix_errors, and it has to be in BOTH
    engines: birth-certificate dates are Cyrillic-routed because the 2018 blank
    spells its months out, and for a while that route silently lost the repair.
    """

    def test_both_engines_normalize_a_digit_date(self, accurate_engines):
        for eng in accurate_engines:
            assert eng.fix_errors(field_type='Birth_date', text='22/06/2010') == '22.06.2010'

    def test_a_worded_date_is_left_alone(self, accurate_engines):
        """Fewer than eight digits, so nothing is rewritten - which is what lets
        one rule serve both birth-certificate blanks and SNILS."""
        cyr = accurate_engines[0]
        assert cyr.fix_errors(field_type='Birth_date', text='15 ОКТЯБРЯ 2020 Г.') == '15 ОКТЯБРЯ 2020 Г.'
        assert cyr.fix_errors(field_type='Issue_date', text='28 ИЮЛЯ 2010') == '28 ИЮЛЯ 2010'
        # SNILS reaches fix_errors one word at a time (the parity routing rule)
        for word in ('26', 'СЕНТЯБРЯ', '1997', 'ГОДА'):
            assert cyr.fix_errors(field_type='Birth_date', text=word) == word

    def test_the_rule_is_keyed_on_the_FIELD_not_on_the_digits(self, accurate_engines):
        """A series or a document number can hold eight digits too. Reformatting
        one as a date would be silent and wrong, so membership is by field name."""
        cyr = accurate_engines[0]
        assert cyr.fix_errors(field_type='Licence_number', text='II-МЮ 715330') == 'II-МЮ 715330'
        assert cyr.fix_errors(field_type='Act_number', text='11020277') == '11020277'
