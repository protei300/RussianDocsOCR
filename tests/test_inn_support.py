"""Tests for Russian INN certificate & 2026 EGRN extract support:
- OCROptionsINN routing for all 4 form types (INN_1999, INN_2011, INN_2017, INN_EGRN_2026)
- 12-digit FNS INN checksum validation (INN-1 format, INN-2 confirming check digits, INN-3 soft note, GEN-2 dates)
- Duplicate header/table field deduplication on INN_EGRN_2026 via FieldsStage._split_words
"""
from datetime import date

import numpy as np
import pytest

from document_processing.pipeline.fields import FieldsStage
from document_processing.pipeline.options import OCROptionsClass, OCROptionsINN
from document_processing.pipeline.results import PipelineResults
from document_processing.validation.fields import MISMATCH, UNCHECKED, VERIFIED, family, field_checks


@pytest.mark.parametrize("doc_type", ["INN_1999", "INN_2011", "INN_2017", "INN_EGRN_2026"])
def test_inn_options_and_family_cover_all_four_generations(doc_type):
    base, _year = doc_type.rsplit("_", maxsplit=1)
    opts = OCROptionsClass.make_options(base)
    assert isinstance(opts, OCROptionsINN)
    assert family(doc_type) == "INN"
    assert "Licence_number" in opts.ru_fields
    assert "Licence_number" not in opts.needed_split
    assert "Last_name_ru" in opts.ru_fields
    assert "Birth_date" in opts.ru_fields
    assert "Issue_date" in opts.ru_fields


def test_inn12_checksum_validation_verifies_valid_and_catches_single_digit_errors():
    # Valid 12-digit synthetic test INN (region 00, impossible real taxpayer, valid FNS check digits)
    # 0012345678 -> d11: 7*0+2*0+4*1+10*2+3*3+5*4+9*5+4*6+6*7+8*8 = 228 % 11 = 8
    # 00123456788 -> d12: 3*0+7*0+2*1+4*2+10*3+3*4+5*5+9*6+4*7+6*8+8*8 = 271 % 11 = 7
    valid_inn = "001234567887"
    ocr = {
        "Licence_number": valid_inn,
        "Last_name_ru": "ТЕСТОВ",
        "First_name_ru": "ИВАН",
        "Birth_date": "15.04.1990",
        "Issue_date": "07.05.2022",
        "Issue_organisation_code": "0012",
    }
    res = field_checks(ocr, "INN_2017", today=date(2026, 12, 22))
    assert res["Licence_number"]["status"] == VERIFIED
    ids = {c["id"]: c for c in res["Licence_number"]["checks"]}
    assert ids["INN-1"]["result"] == "ok"
    assert ids["INN-2"]["result"] == "ok"
    assert ids["INN-2"]["reference"] == "87"
    assert res["Licence_number"]["notes"] == []
    assert res["Birth_date"]["status"] == UNCHECKED
    assert res["Issue_date"]["status"] == UNCHECKED

    # Single-digit corruption in check digit (87 -> 88) must be caught as MISMATCH
    bad_ocr = dict(ocr, Licence_number="001234567888")
    res_bad = field_checks(bad_ocr, "INN_2011", today=date(2026, 12, 22))
    assert res_bad["Licence_number"]["status"] == MISMATCH
    bad_ids = {c["id"]: c for c in res_bad["Licence_number"]["checks"]}
    assert bad_ids["INN-1"]["result"] == "ok"
    assert bad_ids["INN-2"]["result"] == MISMATCH
    assert bad_ids["INN-2"]["reference"] == "87"

    # Non-digit OCR noise in INN must fail INN-1 format
    noisy_ocr = dict(ocr, Licence_number="00123456788О")  # Cyrillic O
    res_noisy = field_checks(noisy_ocr, "INN_EGRN_2026", today=date(2026, 12, 22))
    assert res_noisy["Licence_number"]["status"] == MISMATCH
    assert {c["id"]: c["result"] for c in res_noisy["Licence_number"]["checks"]}["INN-1"] == MISMATCH

    # Spaced 12-cell OCR output with valid check digits must still verify cleanly
    spaced_ocr = dict(ocr, Licence_number="0 0 1 2 3 4 5 6 7 8 8 7")
    res_spaced = field_checks(spaced_ocr, "INN_1999", today=date(2026, 12, 22))
    assert res_spaced["Licence_number"]["status"] == VERIFIED

    # Different tax office region produces soft note INN-3 without downgrading VERIFIED
    moved_ocr = dict(ocr, Issue_organisation_code="7701")
    res_moved = field_checks(moved_ocr, "INN_2017", today=date(2026, 12, 22))
    assert res_moved["Licence_number"]["status"] == VERIFIED
    assert any(n["id"] == "INN-3" for n in res_moved["Licence_number"]["notes"])

    # Impossible chronology (issue before birth) flagged by GEN-2
    bad_dates = dict(ocr, Birth_date="15.04.2024", Issue_date="07.05.2022")
    res_dates = field_checks(bad_dates, "INN_2017", today=date(2026, 12, 22))
    assert res_dates["Birth_date"]["status"] == MISMATCH
    assert res_dates["Issue_date"]["status"] == MISMATCH


def test_inn_egrn_2026_deduplicates_header_and_table_boxes_keeping_highest_confidence():
    class _StubWords:
        model_name = "WordsDetector"

        def predict_transform(self, patch):
            h, w = patch.shape[:2]
            return {"WordsDetector": {"warped_img": [patch], "bbox": [[0, 0, w, h]]}}

    class _StubStage(FieldsStage):
        def __init__(self):
            self.ocr_options = OCROptionsINN()
            self.results = PipelineResults()
            self.words_detector = _StubWords()
            self.ocr_cyr = None
            self.ocr_lat = None

        def _emit(self, *_a, **_kw):
            pass

    stage = _StubStage()
    # Two Last_name_ru boxes (header conf=0.72, table conf=0.95) and two Licence_number boxes
    p_hdr_name = np.full((30, 120, 3), 10, dtype=np.uint8)
    p_tbl_name = np.full((30, 120, 3), 20, dtype=np.uint8)
    p_hdr_inn = np.full((30, 160, 3), 30, dtype=np.uint8)
    p_tbl_inn = np.full((30, 160, 3), 40, dtype=np.uint8)
    tf = {
        "bbox": [
            [100, 150, 220, 180, 0.72, 0, "Last_name_ru"],
            [300, 420, 420, 450, 0.95, 0, "Last_name_ru"],
            [100, 210, 260, 240, 0.91, 1, "Licence_number"],
            [300, 460, 460, 490, 0.80, 1, "Licence_number"],
        ],
        "warped_img": [p_hdr_name, p_tbl_name, p_hdr_inn, p_tbl_inn],
    }

    words = stage._split_words(tf, "INN_EGRN")
    # Exactly ONE Last_name_ru (the higher-confidence table box) and ONE Licence_number (header box)
    assert len(words["Last_name_ru"]["patches"]) == 1
    assert int(words["Last_name_ru"]["patches"][0][0, 0, 0]) == 20
    assert len(words["Licence_number"]["patches"]) == 1
    assert int(words["Licence_number"]["patches"][0][0, 0, 0]) == 30
