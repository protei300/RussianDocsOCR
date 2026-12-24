"""Unit tests for VISARUS_ALL routing, labels, and validation integration (issue #34)."""
from datetime import date

from document_processing.pipeline.options import OCROptionsClass, OCROptionsVISARUS
from document_processing.validation.fields import MISMATCH, VERIFIED, field_checks
from service.ml.labels import FIELD_ORDER, field_display, field_script, order_fields


def test_make_options_routes_visarus_all():
    opts = OCROptionsClass.make_options("VISARUS_ALL")
    assert isinstance(opts, OCROptionsVISARUS)
    assert "Visa_number" in opts.ru_fields
    assert "Visa_number" not in opts.needed_split
    assert "Licence_number" in opts.en_fields
    assert "Licence_number" not in opts.needed_split
    assert "MRZ" in opts.en_fields
    assert "MRZ" not in opts.needed_split
    assert "Stay_from" in opts.extra_dates and "Stay_to" in opts.extra_dates
    assert "Inviting_party" in opts.needed_split
    assert "Visit_purpose" in opts.needed_split


def test_visarus_viewmodel_labels_and_order():
    assert "VISARUS" in FIELD_ORDER
    assert field_display("Visa_number") == "Visa ID"
    assert field_display("Stay_from") == "Entry from"
    assert field_display("Stay_to") == "Stay until"
    assert field_display("Invitation_number") == "Invitation number"
    assert field_script("Visa_number") == "num"
    assert field_script("Stay_from") == "num"
    ordered = order_fields(
        "VISARUS_ALL",
        ["MRZ", "Stay_to", "Visa_number", "Last_name_ru", "Stay_from", "Licence_number"],
    )
    assert ordered == [
        "Last_name_ru", "Licence_number", "Visa_number", "Stay_from", "Stay_to", "MRZ",
    ]


def test_visarus_field_checks_with_cyrillic_sex_and_series24_dates():
    mrz = (
        "VOBRAZEC<<IM8<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<1\n"
        "E00000000<<<8CHN0101907M<<<<<<<<<0D2P0000002"
    )
    ocr = {
        "MRZ": mrz,
        "Visa_number": "Д2П000000",
        "Licence_number": "E00000000",
        "Birth_date": "01.01.1990",
        "Sex_ru": "МУЖ",
        "Stay_from": "21.08.25",
        "Stay_to": "20.08.28",
    }
    verdicts = field_checks(ocr, "VISARUS_ALL", today=date(2026, 12, 23))
    assert verdicts["Visa_number"]["status"] == VERIFIED
    assert verdicts["Licence_number"]["status"] == VERIFIED
    assert verdicts["Birth_date"]["status"] == VERIFIED
    assert verdicts["Sex_ru"]["status"] == VERIFIED

    bad_stay = dict(ocr, Stay_from="21.08.28", Stay_to="20.08.25")
    bad_verdicts = field_checks(bad_stay, "VISARUS_ALL", today=date(2026, 12, 23))
    assert bad_verdicts["Stay_from"]["status"] == MISMATCH
    assert bad_verdicts["Stay_to"]["status"] == MISMATCH
