"""Unit and end-to-end tests for dual-script OCR resolvers (Cycle 2a & 2b).

Covers:
  - BIRTHCERT Roman-series CTC Viterbi (I..XXXIX), 2-letter Cyrillic backward
    Viterbi, middle № noise drop, and end-to-end samples/BIRTHCERT_* exactness.
  - STS mixed-script Body_number / Chassis_number / Type_approval resolvers
    and Last_name_ru word splitting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from document_processing import Pipeline
from document_processing.pipeline.mixed_script import (
    ROMAN_1_39,
    RUS_LETTERS,
    _ctc_best_2char_suffix,
    _make_regret_logp,
    _roman_ctc_viterbi,
    clean_sts_ocr_field,
    drop_birthcert_num_sign,
    looks_like_absent_cyr,
    looks_like_absent_lat,
    resolve_sts_body_number,
    resolve_sts_chassis_number,
    resolve_sts_type_approval,
)
from document_processing.pipeline.options import OCROptionsSTS

SAMPLES = Path(__file__).resolve().parent.parent / 'samples'


class _StubOCR:
    def __init__(self, model_name: str, text: str):
        self.model_name = model_name
        self._text = text
        self.calls = 0

    def predict(self, patch):
        self.calls += 1
        return {self.model_name: {'ocr_output': self._text}}

    def fix_errors(self, field_type: str, text: str) -> str:
        return text


# ---------------------------------------------------------------------------
# Unit tests (no ONNX models required)
# ---------------------------------------------------------------------------

def test_roman_table_covers_1_to_39():
    assert len(ROMAN_1_39) == 39
    assert ROMAN_1_39[0] == 'I'
    assert ROMAN_1_39[3] == 'IV'
    assert ROMAN_1_39[13] == 'XIV'
    assert ROMAN_1_39[-1] == 'XXXIX'


@pytest.mark.parametrize('expected,seq', [
    ('I', [0, 1, 0, 0]),
    ('II', [0, 1, 0, 1, 0]),
    ('III', [1, 0, 1, 0, 1]),
    ('IV', [0, 1, 1, 2, 2, 0]),
    ('XIV', [0, 3, 1, 2, 0]),
    ('XXVIII', [3, 0, 3, 2, 1, 0, 1, 0, 1]),
    ('XXXIX', [3, 0, 3, 0, 3, 1, 3]),
])
def test_roman_ctc_viterbi_decodes_clean_paths(expected, seq):
    probs = np.full((len(seq), 4), 1e-4, dtype=np.float64)
    for t, cls in enumerate(seq):
        probs[t, cls] = 0.9997
    lp4 = _make_regret_logp(probs)
    assert _roman_ctc_viterbi(lp4) == expected


@pytest.mark.parametrize('expected', ['МЮ', 'ТВ', 'АА', 'ВС', 'ЯЯ'])
def test_cyr_2char_backward_viterbi_handles_distinct_and_repeated_letters(expected):
    i1 = RUS_LETTERS.index(expected[0])
    i2 = RUS_LETTERS.index(expected[1])
    # Insert a blank between letters so repeated letters ('АА', 'ЯЯ') are valid CTC
    T = 6
    K = len(RUS_LETTERS)
    probs = np.full((T, K + 1), 1e-4, dtype=np.float64)
    probs[0, 0] = 0.99
    probs[1, i1 + 1] = 0.99
    probs[2, 0] = 0.99
    probs[3, i2 + 1] = 0.99
    probs[4, i2 + 1] = 0.99
    probs[5, 0] = 0.99
    lp = _make_regret_logp(probs)
    assert _ctc_best_2char_suffix(lp[:, 0], lp[:, 1:], RUS_LETTERS) == expected


def test_drop_birthcert_num_sign_removes_spurious_middle_token():
    assert drop_birthcert_num_sign(['III-МЮ', 'Х', '961147'], True) == ['III-МЮ', '961147']
    assert drop_birthcert_num_sign(['IV-НА', '9', '450437'], True) == ['IV-НА', '450437']
    assert drop_birthcert_num_sign(['II-МЮ', '№', '715330'], True) == ['II-МЮ', '715330']
    # Must not drop if series did not fire or middle is a multi-digit number
    assert drop_birthcert_num_sign(['0КВ', 'М', '000000'], False) == ['0КВ', 'М', '000000']
    assert drop_birthcert_num_sign(['II-МЮ', '12', '715330'], True) == ['II-МЮ', '12', '715330']
    assert drop_birthcert_num_sign(['II-МЮ', '715330'], True) == ['II-МЮ', '715330']


def test_sts_last_name_ru_is_in_needed_split():
    assert 'Last_name_ru' in OCROptionsSTS().needed_split
    assert 'Type_approval' not in OCROptionsSTS().needed_split


def test_sts_body_number_fallback_skips_valid_vins_and_recovers_absent():
    patch = np.zeros((32, 160, 3), dtype=np.uint8)
    cyr = _StubOCR('OCRCyrillic', 'ОТСУТСТВУЕТ')
    # Valid VIN -> zero Cyrillic OCR calls
    assert resolve_sts_body_number('WF0DXXGAJD1A00001', [patch], cyr) == 'WF0DXXGAJD1A00001'
    assert cyr.calls == 0
    # Garbled ОТСУТСТВУЕТ read by Latin -> triggers Cyrillic & recovers
    assert resolve_sts_body_number('0TCYTCTBYET', [patch], cyr) == 'ОТСУТСТВУЕТ'
    assert cyr.calls == 1
    # Triggered but Cyrillic does NOT read an absence word -> keep original Latin
    cyr_other = _StubOCR('OCRCyrillic', 'АБВГДЕЖЗ')
    assert resolve_sts_body_number('ABCDEFGH', [patch], cyr_other) == 'ABCDEFGH'
    assert cyr_other.calls == 1


def test_sts_chassis_number_fallback_skips_absent_and_recovers_vin():
    patch = np.zeros((32, 160, 3), dtype=np.uint8)
    lat = _StubOCR('OCRLatin', 'JTEBU29J005012345')
    # Normal Cyrillic ОТСУТСТВУЕТ -> zero Latin OCR calls
    assert resolve_sts_chassis_number('ОТСУТСТВУЕТ', [patch], lat) == 'ОТСУТСТВУЕТ'
    assert lat.calls == 0
    # Garbled VIN read by Cyrillic -> triggers Latin & recovers
    assert resolve_sts_chassis_number('ТЕВИ29005012345', [patch], lat) == 'JTEBU29J005012345'
    assert lat.calls == 1


def test_sts_type_approval_fixes_tc_and_eaes_without_splitting_dots():
    patch = np.zeros((32, 240, 3), dtype=np.uint8)
    cyr_noop = _StubOCR('OCRCyrillic', '')
    # TC -> ТС with 0 extra OCR calls and dots intact
    assert resolve_sts_type_approval('TCRUE-JP.SA01.34108', [patch], cyr_noop) == 'ТС RU E-JP.SA01.34108'
    assert cyr_noop.calls == 0
    # Garbled ЕАЭС -> probes left 28% with OCRCyrillic
    cyr_eaes = _StubOCR('OCRCyrillic', 'ЕАЭС')
    assert resolve_sts_type_approval('FACRUE-RU.MT02.00123', [patch], cyr_eaes) == 'ЕАЭС RU E-RU.MT02.00123'
    assert cyr_eaes.calls == 1
    # Unrelated string untouched
    assert resolve_sts_type_approval('UNKNOWN123', [patch], cyr_noop) == 'UNKNOWN123'
    assert cyr_noop.calls == 0


def test_absent_predicates():
    assert looks_like_absent_cyr('ОТСУТСТВУЕТ')
    assert looks_like_absent_cyr('ОТСУТСТВУЕГ')
    assert not looks_like_absent_cyr('ХТА210990123456')
    assert looks_like_absent_lat('OTCYTCTBYET')
    assert looks_like_absent_lat('0TCYTCTBYET')
    assert not looks_like_absent_lat('XTA210990123456')


@pytest.mark.parametrize('field,src,expected', [
    ('Last_name_ru', 'ООО """""""РОМАШКА"""""""', 'ООО "РОМАШКА"'),
    ('Last_name_ru', 'ПАО """ЭНЕРГОСБЫТ"""""""', 'ПАО "ЭНЕРГОСБЫТ"'),
    ('Last_name_ru', '"""АО""""УРАЛСТРОЙ"""""""', 'АО "УРАЛСТРОЙ"'),
    ('Last_name_ru', '"""ООО""""РОМАШКА"""""""', 'ООО "РОМАШКА"'),
    ('Last_name_ru', 'О00 """""""РОМАШКА"""""""', 'ООО "РОМАШКА"'),
    ('Last_name_ru', '000 """"""АВТОТРЕЙД"""""""', 'ООО "АВТОТРЕЙД"'),
    ('Last_name_ru', 'О0О """""""РОМАШКА"""""""', 'ООО "РОМАШКА"'),
    ('Last_name_ru', '000 РОМАШКА', 'ООО РОМАШКА'),
    ('Last_name_ru', '000 """""""АЛЬФА""" """ЛИЗИНГ"""""""', 'ООО "АЛЬФА ЛИЗИНГ"'),
    ('Special_marks', 'ЛИЗИНГОДАТЕЛЬ ООО """""""ГАЗПРОМБАНК""" """ЛИЗИНГ""""""" ДОГОВОР',
     'ЛИЗИНГОДАТЕЛЬ ООО "ГАЗПРОМБАНК ЛИЗИНГ" ДОГОВОР'),
    ('Special_marks', 'СОБСТВЕННИК ТС 000 """""""АЛЬФА-ЛИЗИНГ"""""" ЛИЗИНГОПОЛУЧАТЕЛЬ',
     'СОБСТВЕННИК ТС ООО "АЛЬФА-ЛИЗИНГ" ЛИЗИНГОПОЛУЧАТЕЛЬ'),
    ('Special_marks', 'ДОГОВОР 000 ОТ 01.01.2020', 'ДОГОВОР 000 ОТ 01.01.2020'),
    ('Last_name_ru', 'ГК "А" """""""РОМАШКА"""""""', 'ГК "А" "РОМАШКА"'),
    ('Issue_date', '"""28""2019', '28 2019'),
    ('Issue_date', '05.03.2025', '05.03.2025'),
    ('Last_name_ru', 'ИВАНОВ', 'ИВАНОВ'),
    ('Last_name_en', '"OOO""ROMASHKA"""', '"OOO"ROMASHKA"'),
])
def test_clean_sts_ocr_field(field, src, expected):
    assert clean_sts_ocr_field(field, src) == expected


# ---------------------------------------------------------------------------
# End-to-end Pipeline tests on samples/BIRTHCERT_*
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def pipeline():
    return Pipeline(model_format='ONNX', device='cpu', ocr='accurate', verbose=False)


@pytest.mark.parametrize('rel,expected', [
    ('BIRTHCERT_1998/2_SYN_BIRTHCERT_2010.jpg', 'II-МЮ 715330'),
    ('BIRTHCERT_2018/1_SYN_BIRTHCERT_2020.jpg', 'IV-ТВ 911395'),
])
def test_birthcert_samples_read_roman_series_exact(pipeline, rel, expected):
    res = pipeline.process_img(str(SAMPLES / rel), ocr=True, check_quality=False)
    assert res.ocr.get('Licence_number') == expected
