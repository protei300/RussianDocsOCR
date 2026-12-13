"""Unit tests for Stage 2 barcode decoding, parsing, pairing and cross-validation.

Covers PDF417 on ``DLBACK_ALL`` (all 4 confirmed encodings + synthetic visual
decode via ``zxingcpp.write_barcode``), QR on ``BIRTHCERT_2018`` (``BC-5``),
``cross_check_dl_sides`` tampering detection, ``pair_sides`` for ``DL``+``DLBACK``,
and graceful degradation when ``zxing-cpp`` is not installed.
"""
from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest

from document_processing.authenticity import (
    CLEAN,
    NOT_APPLICABLE,
    OK,
    REVIEW,
    SUSPECT,
    UNAVAILABLE,
    WARN,
    barcode as barcode_mod,
    check_dl_barcode_internal,
    cross_check_birthcert_qr,
    cross_check_dl_sides,
    decode_birthcert_qr,
    decode_dl_pdf417,
    evaluate_authenticity,
    parse_birthcert_qr,
    parse_dl_pdf417,
)
from document_processing.pipeline.documents import pair_sides
from document_processing.pipeline.pipeline import Pipeline
from document_processing.pipeline.results import PipelineResults

SAMPLE_PIPE = (
    '9914174662|20230418|20330418|КОЗЛОВ|АЛЕКСАНДР|КИРИЛЛОВИЧ|'
    '19990510|B,B1,BE,M|5608|991417466242'
)

SAMPLE_DL_FRONT_OCR = {
    'Licence_number': '99 14 174662',
    'Issue_date': '18.04.2023',
    'Expiration_date': '18.04.2033',
    'Birth_date': '10.05.1999',
    'Last_name_ru': 'КОЗЛОВ',
    'First_name_ru': 'АЛЕКСАНДР',
    'Middle_name_ru': 'КИРИЛЛОВИЧ',
    'Driver_class': 'B B1 BE M',
    'Issue_organisation_code': '5608',
}


def _make_dlback_canvas_with_pdf417(payload: str, *, right_side: bool = False) -> np.ndarray:
    """Synthesize an RGB DLBACK card canvas carrying a real vertical PDF417 barcode."""
    import zxingcpp

    bitmap = zxingcpp.write_barcode(
        zxingcpp.BarcodeFormat.PDF417,
        payload,
        width=520,
        height=160,
        quiet_zone=12,
        ec_level=2,
    )
    arr = np.asarray(bitmap, dtype=np.uint8)
    # Real Russian DLBACK prints PDF417 vertically on the left edge (90 deg CCW so
    # rotating the left strip 90 deg CW makes it horizontal).
    vert = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if right_side:
        vert = cv2.rotate(vert, cv2.ROTATE_180)
    vh, vw = vert.shape[:2]

    canvas = np.full((max(vh + 120, 760), 1200, 3), 240, dtype=np.uint8)
    y0 = (canvas.shape[0] - vh) // 2
    x0 = (canvas.shape[1] - vw - 40) if right_side else 40
    canvas[y0:y0 + vh, x0:x0 + vw] = cv2.cvtColor(vert, cv2.COLOR_GRAY2RGB)
    return canvas


def _make_birthcert_canvas_with_qr(payload: str) -> np.ndarray:
    """Synthesize an RGB BIRTHCERT_2018 canvas carrying a real QR code in the top-right corner."""
    import zxingcpp

    bitmap = zxingcpp.write_barcode(
        zxingcpp.BarcodeFormat.QRCode,
        payload,
        width=240,
        height=240,
        quiet_zone=12,
    )
    qr = np.asarray(bitmap, dtype=np.uint8)
    qh, qw = qr.shape[:2]
    canvas = np.full((1200, 900, 3), 242, dtype=np.uint8)
    y0, x0 = 60, canvas.shape[1] - qw - 60
    canvas[y0:y0 + qh, x0:x0 + qw] = cv2.cvtColor(qr, cv2.COLOR_GRAY2RGB)
    return canvas


# ── PDF417 payload parsing (all 4 live encodings) ─────────────────────────────

def test_parse_dl_pdf417_raw_pipe():
    res = parse_dl_pdf417(raw_text=SAMPLE_PIPE)
    assert res['encoding'] == 'raw_pipe'
    p = res['parsed']
    assert p is not None
    assert p['licence_number'] == '99 14 174662'
    assert p['licence_number_digits'] == '9914174662'
    assert p['issue_date'] == '18.04.2023'
    assert p['expiration_date'] == '18.04.2033'
    assert p['birth_date'] == '10.05.1999'
    assert p['last_name'] == 'КОЗЛОВ'
    assert p['first_name'] == 'АЛЕКСАНДР'
    assert p['middle_name'] == 'КИРИЛЛОВИЧ'
    assert p['categories'] == ['B', 'B1', 'BE', 'M']
    assert p['gibdd_code'] == '5608'
    assert p['tail'] == '991417466242'


def test_parse_dl_pdf417_b64_utf8_without_padding():
    b64 = base64.b64encode(SAMPLE_PIPE.encode('utf-8')).decode('ascii').rstrip('=')
    res = parse_dl_pdf417(raw_bytes=b64.encode('ascii'), raw_text=b64)
    assert res['encoding'] == 'b64_utf8_pipe'
    assert res['parsed']['licence_number_digits'] == '9914174662'
    assert res['parsed']['last_name'] == 'КОЗЛОВ'


def test_parse_dl_pdf417_b64_cp1251():
    b64 = base64.b64encode(SAMPLE_PIPE.encode('cp1251')).decode('ascii')
    res = parse_dl_pdf417(raw_bytes=b64.encode('ascii'), raw_text=b64)
    assert res['encoding'] == 'b64_cp1251_pipe'
    assert res['parsed']['last_name'] == 'КОЗЛОВ'
    assert res['parsed']['first_name'] == 'АЛЕКСАНДР'


def test_parse_dl_pdf417_binary_unparsed_safe():
    blob = bytes.fromhex('052d369d0102030405060708090a0b0c' * 4 + 'deadbeef010203040506')
    res = parse_dl_pdf417(raw_bytes=blob, raw_text='')
    assert res['encoding'] == 'binary_unparsed'
    assert res['parsed'] is None
    assert res['raw_text'] is None
    assert res['byte_length'] == len(blob)


# ── Visual decoding via zxing-cpp ─────────────────────────────────────────────

def test_decode_dl_pdf417_vertical_left_and_right_strips():
    b64_utf8 = base64.b64encode(SAMPLE_PIPE.encode('utf-8')).decode('ascii')

    canvas_left = _make_dlback_canvas_with_pdf417(b64_utf8, right_side=False)
    decoded_left = decode_dl_pdf417(canvas_left)
    assert decoded_left is not None
    assert decoded_left['encoding'] == 'b64_utf8_pipe'
    assert decoded_left['parsed']['licence_number_digits'] == '9914174662'
    assert decoded_left['position'] is not None
    xs = [pt[0] for pt in decoded_left['position']]
    assert max(xs) < canvas_left.shape[1] * 0.45

    canvas_right = _make_dlback_canvas_with_pdf417(b64_utf8, right_side=True)
    decoded_right = decode_dl_pdf417(canvas_right)
    assert decoded_right is not None
    assert decoded_right['parsed']['licence_number_digits'] == '9914174662'
    xs_r = [pt[0] for pt in decoded_right['position']]
    assert min(xs_r) > canvas_right.shape[1] * 0.55


def test_decode_dl_pdf417_recovers_blurred_bars_with_accurate_position():
    b64_utf8 = base64.b64encode(SAMPLE_PIPE.encode('utf-8')).decode('ascii')
    canvas = _make_dlback_canvas_with_pdf417(b64_utf8, right_side=False)
    # Simulate phone soft-focus across bars while preserving bar axis
    blurred = cv2.GaussianBlur(canvas, (0, 0), sigmaX=0.8, sigmaY=1.2)
    decoded = decode_dl_pdf417(blurred)
    assert decoded is not None
    assert decoded['parsed']['licence_number_digits'] == '9914174662'
    assert decoded['position'] is not None
    xs = [pt[0] for pt in decoded['position']]
    assert 0 <= min(xs) < max(xs) < canvas.shape[1] * 0.45


def test_decode_dl_pdf417_recovers_tilted_low_contrast_bars_with_deskew():
    b64_utf8 = base64.b64encode(SAMPLE_PIPE.encode('utf-8')).decode('ascii')
    canvas = _make_dlback_canvas_with_pdf417(b64_utf8, right_side=False)
    # Apply 5-degree tilt + soft focus + low-contrast illumination gradient on left strip
    h, w = canvas.shape[:2]
    rot = cv2.getRotationMatrix2D((w * 0.18, h * 0.5), 5.0, 1.0)
    tilted = cv2.warpAffine(canvas, rot, (w, h), flags=cv2.INTER_CUBIC, borderValue=(240, 240, 240))
    degraded = cv2.GaussianBlur(tilted, (0, 0), sigmaX=0.7, sigmaY=1.0)
    grad = np.linspace(0.65, 1.0, h, dtype=np.float32)[:, None, None]
    degraded = np.clip(degraded.astype(np.float32) * grad + 40.0, 0, 255).astype(np.uint8)
    decoded = decode_dl_pdf417(degraded)
    assert decoded is not None
    assert decoded['parsed']['licence_number_digits'] == '9914174662'
    assert decoded['position'] is not None
    xs = [pt[0] for pt in decoded['position']]
    assert 0 <= min(xs) < max(xs) < w * 0.45


def test_decode_dl_pdf417_blank_and_unavailable(monkeypatch):
    blank = np.full((600, 900, 3), 240, dtype=np.uint8)
    assert decode_dl_pdf417(blank) is None
    assert decode_dl_pdf417(None) is None

    monkeypatch.setattr(barcode_mod, '_get_zxing', lambda: None)
    assert barcode_mod.barcode_decoder_available() is False
    assert decode_dl_pdf417(blank) is None
    assert check_dl_barcode_internal(None)['status'] == NOT_APPLICABLE
    assert cross_check_dl_sides(SAMPLE_DL_FRONT_OCR, None)['status'] == NOT_APPLICABLE


# ── Cross-validation: DL front vs back PDF417 ─────────────────────────────────

def test_cross_check_dl_sides_exact_match_and_yo_normalization():
    pipe_yo = SAMPLE_PIPE.replace('КОЗЛОВ', 'СЕМЁНОВ')
    bc = parse_dl_pdf417(raw_text=pipe_yo)
    front = dict(SAMPLE_DL_FRONT_OCR, Last_name_ru='СЕМЕНОВ', Driver_class='M, BE, B1, B')
    res = cross_check_dl_sides(front, bc)
    assert res['status'] == OK
    assert res['score'] == 1.0
    assert res['detail']['mismatched'] == []
    assert len(res['detail']['matched']) == 9


@pytest.mark.parametrize(
    'field,tampered_value,expected_key',
    [
        ('Licence_number', '99 14 174669', 'licence_number'),
        ('Issue_date', '19.04.2023', 'issue_date'),
        ('Expiration_date', '18.04.2034', 'expiration_date'),
        ('Birth_date', '11.05.1999', 'birth_date'),
        ('Last_name_ru', 'ИВАНОВ', 'last_name'),
        ('First_name_ru', 'ДМИТРИЙ', 'first_name'),
        ('Middle_name_ru', 'ПЕТРОВИЧ', 'middle_name'),
        ('Driver_class', 'B B1 C M', 'categories'),
        ('Issue_organisation_code', '7701', 'gibdd_code'),
    ],
)
def test_cross_check_dl_sides_catches_every_tampered_field(field, tampered_value, expected_key):
    bc = parse_dl_pdf417(raw_text=SAMPLE_PIPE)
    tampered = dict(SAMPLE_DL_FRONT_OCR, **{field: tampered_value})
    res = cross_check_dl_sides(tampered, bc)
    assert res['status'] == SUSPECT
    assert any(m['field'] == expected_key for m in res['detail']['mismatched'])


def test_cross_check_dl_sides_downgrades_when_ocr_mismatch_flagged():
    bc = parse_dl_pdf417(raw_text=SAMPLE_PIPE)
    tampered = dict(SAMPLE_DL_FRONT_OCR, Expiration_date='18.04.2035')
    fc = {'Expiration_date': {'status': 'mismatch', 'checks': [], 'notes': []}}
    res = cross_check_dl_sides(tampered, bc, field_checks=fc)
    assert res['status'] == WARN


def test_cross_check_dl_sides_binary_unparsed_is_not_applicable():
    bc = parse_dl_pdf417(raw_bytes=b'\x05\x2d\x36\x9d' * 18)
    res = cross_check_dl_sides(SAMPLE_DL_FRONT_OCR, bc)
    assert res['status'] == NOT_APPLICABLE


# ── Standalone DLBACK authenticity & pair_sides integration ───────────────────

def test_evaluate_authenticity_dlback_standalone():
    bc_ok = parse_dl_pdf417(raw_text=SAMPLE_PIPE)
    rep_ok = evaluate_authenticity({}, 'DLBACK_ALL', barcode=bc_ok)
    assert rep_ok['status'] == CLEAN
    assert rep_ok['checks']['dl_back_pdf417_decoded']['status'] == OK

    bad_span = SAMPLE_PIPE.replace('20330418', '20280418')
    rep_warn = evaluate_authenticity({}, 'DLBACK_ALL', barcode=parse_dl_pdf417(raw_text=bad_span))
    assert rep_warn['status'] == REVIEW
    assert rep_warn['checks']['dl_back_pdf417_decoded']['status'] == WARN

    rep_none = evaluate_authenticity({}, 'DLBACK_ALL', barcode=None)
    assert rep_none['status'] == UNAVAILABLE
    assert rep_none['checks']['dl_back_pdf417_decoded']['status'] == NOT_APPLICABLE


def test_pair_sides_and_cross_check_dl_front_and_back():
    front = PipelineResults()
    front._meta_results['DocType'] = 'DL_2020'
    front._meta_results['OCR'] = dict(SAMPLE_DL_FRONT_OCR)
    front._meta_results['Authenticity'] = evaluate_authenticity(front.ocr, 'DL_2020')

    back = PipelineResults()
    back._meta_results['DocType'] = 'DLBACK_ALL'
    back._meta_results['Barcode'] = parse_dl_pdf417(raw_text=SAMPLE_PIPE)

    # Another unrelated DL card in the same frame must not cross-pair
    other_front = PipelineResults()
    other_front._meta_results['DocType'] = 'DL_2011'
    other_front._meta_results['OCR'] = {'Licence_number': '77 22 999999'}

    docs = [front, other_front, back]
    pair_sides(docs)
    assert front.paired_with == 2
    assert back.paired_with == 0
    assert other_front.paired_with is None

    Pipeline._cross_check_paired_sides(docs)
    assert front.authenticity['checks']['dl_back_pdf417_match']['status'] == OK
    assert front.authenticity['status'] == CLEAN

    # Now tamper the front surname while keeping the same licence number: pairing holds,
    # and cross-check flips front.authenticity to 'suspect'.
    front._meta_results['OCR']['Last_name_ru'] = 'ПОДМЕНИН'
    Pipeline._cross_check_paired_sides(docs)
    assert front.authenticity['checks']['dl_back_pdf417_match']['status'] == SUSPECT
    assert front.authenticity['status'] == SUSPECT


# ── BIRTHCERT_2018 QR (BC-5) ──────────────────────────────────────────────────

def test_birthcert_qr_parse_decode_and_cross_check():
    qr_payload = '|120239770000100123456|15.03.2023|77000001|IV-МЮ|654321|'
    parsed = parse_birthcert_qr(qr_payload)
    assert parsed['encoding'] == 'birthcert_pipe'
    assert parsed['parsed'] == {
        'act_number': '120239770000100123456',
        'act_date': '15.03.2023',
        'zags_code': '77000001',
        'series': 'IV-МЮ',
        'number': '654321',
    }

    canvas = _make_birthcert_canvas_with_qr(qr_payload)
    decoded = decode_birthcert_qr(canvas)
    assert decoded is not None
    assert decoded['parsed']['act_number'] == '120239770000100123456'
    assert decoded['position'] is not None

    ocr_ok = {
        'Act_number': '120239770000100123456',
        'Act_date': '15 марта 2023',
        'Licence_number': '1V-МЮ № 654321',  # noisy Roman series tolerated; 6-digit number checked
    }
    rep_ok = evaluate_authenticity(ocr_ok, 'BIRTHCERT_2018', barcode=decoded)
    assert rep_ok['status'] == CLEAN
    assert rep_ok['checks']['birthcert_qr_match']['status'] == OK

    ocr_bad = dict(ocr_ok, Act_number='120239770000100999999')
    rep_bad = evaluate_authenticity(ocr_bad, 'BIRTHCERT_2018', barcode=decoded)
    assert rep_bad['status'] == SUSPECT
    assert rep_bad['checks']['birthcert_qr_match']['status'] == SUSPECT

    # Unparsed QR text on BIRTHCERT_2018 -> warn (arbitrary non-ZAGS URL/text)
    non_zags = parse_birthcert_qr('https://example.com/not-zags')
    assert non_zags['parsed'] is None
    assert cross_check_birthcert_qr(ocr_ok, non_zags)['status'] == WARN


# ── Red-Team Stage 2 & Pipeline regressions ───────────────────────────────────

def test_parse_dl_pdf417_sanitizes_nul_urlsafe_b64_and_rejects_noisy_field0():
    # URL-safe base64 (- and _ instead of + and /)
    b64_urlsafe = base64.urlsafe_b64encode(SAMPLE_PIPE.encode('utf-8')).decode('ascii')
    res_u = parse_dl_pdf417(raw_bytes=b64_urlsafe.encode('ascii'), raw_text=b64_urlsafe)
    assert res_u['encoding'] == 'b64_utf8_pipe'
    assert res_u['parsed']['last_name'] == 'КОЗЛОВ'

    # Embedded NUL byte stripped safely
    with_nul = SAMPLE_PIPE.replace('КОЗЛОВ', 'КОЗ\x00ЛОВ')
    res_nul = parse_dl_pdf417(raw_text=with_nul)
    assert '\x00' not in (res_nul['raw_text'] or '')
    assert res_nul['parsed']['last_name'] == 'КОЗЛОВ'

    # Garbage letters in field 0 must NOT parse as valid licence number
    garbage = SAMPLE_PIPE.replace('9914174662|', 'AB99CD14174662EF|')
    res_bad = parse_dl_pdf417(raw_text=garbage)
    assert res_bad['parsed'] is None


def test_dl_barcode_empty_personal_fields_and_nonstandard_binary_warn():
    # Skeleton PDF417 with empty personal fields -> WARN internally and on cross-check
    skeleton = '9914174662|20230418|20330418|||||||'
    bc_skel = parse_dl_pdf417(raw_text=skeleton)
    assert check_dl_barcode_internal(bc_skel)['status'] == WARN
    assert cross_check_dl_sides(SAMPLE_DL_FRONT_OCR, bc_skel)['status'] == WARN

    # Non-standard 12-byte binary blob -> WARN (whereas 74B GIBDD packet stays NOT_APPLICABLE)
    bc_short_bin = parse_dl_pdf417(raw_bytes=b'\x01\x02\x03\x04' * 3)
    assert check_dl_barcode_internal(bc_short_bin)['status'] == WARN
    assert cross_check_dl_sides(SAMPLE_DL_FRONT_OCR, bc_short_bin)['status'] == WARN

    # Exact 10-year span check: 2020-12-31 -> 2030-01-01 is ~9 years, not 10
    bad_span = SAMPLE_PIPE.replace('20230418|20330418', '20201231|20300101')
    assert check_dl_barcode_internal(parse_dl_pdf417(raw_text=bad_span))['status'] == WARN

    # Homoglyph surname OCR matches cleanly
    front_hom = dict(SAMPLE_DL_FRONT_OCR, Last_name_ru='KOЗЛOB')
    assert cross_check_dl_sides(front_hom, parse_dl_pdf417(raw_text=SAMPLE_PIPE))['status'] == OK


def test_birthcert_qr_top_left_priority_conflicting_qrs_and_no_truncation():
    import zxingcpp

    qr_legit = '|120239770000100123456|15.03.2023|77000001|IV-МЮ|654321|'
    qr_decoy = '|120239770000100999999|15.03.2023|77000001|IV-МЮ|999999|'

    def _qr_img(text: str) -> np.ndarray:
        return cv2.cvtColor(
            np.asarray(
                zxingcpp.write_barcode(zxingcpp.BarcodeFormat.QRCode, text, width=220, height=220, quiet_zone=10),
                dtype=np.uint8,
            ),
            cv2.COLOR_GRAY2RGB,
        )

    # Top-left QR (Order 167/2018 official corner) decodes cleanly
    canvas = np.full((1200, 900, 3), 242, dtype=np.uint8)
    q1 = _qr_img(qr_legit)
    canvas[60:60 + q1.shape[0], 60:60 + q1.shape[1]] = q1
    dec_tl = decode_birthcert_qr(canvas)
    assert dec_tl is not None
    assert dec_tl['parsed']['act_number'] == '120239770000100123456'
    assert not dec_tl.get('conflicting_barcodes')

    # Add a second conflicting QR in top-right -> flagged as conflicting_barcodes -> SUSPECT
    q2 = _qr_img(qr_decoy)
    canvas[60:60 + q2.shape[0], 900 - 60 - q2.shape[1]:900 - 60] = q2
    dec_dual = decode_birthcert_qr(canvas)
    assert dec_dual is not None
    assert dec_dual.get('conflicting_barcodes') is True
    ocr = {'Act_number': '120239770000100123456', 'Act_date': '15.03.2023', 'Licence_number': 'IV-МЮ 654321'}
    assert cross_check_birthcert_qr(ocr, dec_dual)['status'] == SUSPECT

    # 7-digit forged OCR blank number must NOT silently truncate to match a 5-digit QR number
    short_qr = parse_birthcert_qr('|120239770000100123456|15.03.2023|77000001|IV-МЮ|54321|')
    ocr_7 = {'Act_number': '120239770000100123456', 'Act_date': '15.03.2023', 'Licence_number': 'IV-МЮ 1654321'}
    assert cross_check_birthcert_qr(ocr_7, short_qr)['status'] == SUSPECT


def test_cross_check_unpaired_single_dl_and_dlback_mismatch_mirrors_both_sides():
    """P0: 1 DL + 1 DLBACK in same frame with swapped licence number must NOT evade cross-check."""
    front = PipelineResults()
    front._meta_results['DocType'] = 'DL_2020'
    front._meta_results['OCR'] = dict(SAMPLE_DL_FRONT_OCR, Licence_number='77 99 000001')
    front._meta_results['Authenticity'] = evaluate_authenticity(front.ocr, 'DL_2020')

    back = PipelineResults()
    back._meta_results['DocType'] = 'DLBACK_ALL'
    back._meta_results['Barcode'] = parse_dl_pdf417(raw_text=SAMPLE_PIPE)
    back._meta_results['Authenticity'] = evaluate_authenticity({}, 'DLBACK_ALL', barcode=back.barcode)

    docs = [front, back]
    pair_sides(docs)
    assert front.paired_with is None
    assert back.paired_with is None

    Pipeline._cross_check_paired_sides(docs)
    assert front.authenticity['status'] == SUSPECT
    assert front.authenticity['checks']['dl_back_pdf417_match']['status'] == SUSPECT
    assert back.authenticity['status'] == SUSPECT
    assert back.authenticity['checks']['dl_back_pdf417_match']['status'] == SUSPECT


def test_n2_n3_n4_n5_round6_barcode_regressions():
    """Round-6 N2-N5: dual PDF417 left+right, QR top-left+bottom, 64B ASCII garbage, NUL/length sanitization."""
    import zxingcpp

    # N2: Dual conflicting vertical PDF417 (left fake + right real) -> conflicting_barcodes=True -> SUSPECT
    fake_pipe = SAMPLE_PIPE.replace('9914174662', '7712999999')
    canvas_left = _make_dlback_canvas_with_pdf417(fake_pipe, right_side=False)
    canvas_right = _make_dlback_canvas_with_pdf417(SAMPLE_PIPE, right_side=True)
    # Composite both barcodes onto one canvas (take darker pixels)
    dual_dl = np.minimum(canvas_left, canvas_right)
    dec_dl = decode_dl_pdf417(dual_dl)
    assert dec_dl is not None
    assert dec_dl.get('conflicting_barcodes') is True
    assert check_dl_barcode_internal(dec_dl)['status'] == SUSPECT
    assert cross_check_dl_sides(SAMPLE_DL_FRONT_OCR, dec_dl)['status'] == SUSPECT

    # N3: Dual conflicting QR on BIRTHCERT_2018 (top_left + bottom_left) -> conflicting_barcodes=True
    qr_legit = '|120239770000100123456|15.03.2023|77000001|IV-МЮ|654321|'
    qr_bottom = '|120239770000100999999|15.03.2023|77000001|IV-МЮ|999999|'

    def _qr_img(text: str) -> np.ndarray:
        return cv2.cvtColor(
            np.asarray(
                zxingcpp.write_barcode(zxingcpp.BarcodeFormat.QRCode, text, width=220, height=220, quiet_zone=10),
                dtype=np.uint8,
            ),
            cv2.COLOR_GRAY2RGB,
        )

    bc_canvas = np.full((1400, 1000, 3), 242, dtype=np.uint8)
    q1 = _qr_img(qr_legit)
    q2 = _qr_img(qr_bottom)
    bc_canvas[60:60 + q1.shape[0], 60:60 + q1.shape[1]] = q1
    bc_canvas[1050:1050 + q2.shape[0], 60:60 + q2.shape[1]] = q2
    dec_bc = decode_birthcert_qr(bc_canvas)
    assert dec_bc is not None
    assert dec_bc.get('conflicting_barcodes') is True

    # N4: 64 bytes of printable ASCII garbage must NOT masquerade as GIBDD binary packet
    ascii_64 = parse_dl_pdf417(raw_bytes=b'A' * 64, raw_text='A' * 64)
    assert ascii_64['encoding'] == 'text_unparsed'
    assert check_dl_barcode_internal(ascii_64)['status'] == WARN
    assert cross_check_dl_sides(SAMPLE_DL_FRONT_OCR, ascii_64)['status'] == WARN

    # N5: NUL bytes and >4KB length stripped in parse_birthcert_qr and CP1251 raw_bytes path
    dirty_qr = parse_birthcert_qr('|170202097701001234567|15.05.2020|7701|I-\x00МЮ|123456|' + 'X' * 50000)
    assert '\x00' not in (dirty_qr['raw_text'] or '')
    assert len(dirty_qr['raw_text'] or '') <= 4096
    assert dirty_qr['parsed'] is not None
    assert '\x00' not in (dirty_qr['parsed']['series'] or '')

    cp_bytes = (SAMPLE_PIPE.replace('КОЗЛОВ', 'КОЗ\x00ЛОВ') + 'X' * 10000).encode('cp1251')
    dirty_cp = parse_dl_pdf417(raw_bytes=cp_bytes, raw_text=None)
    assert '\x00' not in (dirty_cp['raw_text'] or '')
    assert len(dirty_cp['raw_text'] or '') <= 4096
