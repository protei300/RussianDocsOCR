"""Unit tests for Stage 3 visual CV authenticity checks (``authenticity/visual.py``)."""
from __future__ import annotations

import json

import cv2
import numpy as np

from document_processing.authenticity import (
    CLEAN,
    NOT_APPLICABLE,
    OK,
    REVIEW,
    SUSPECT,
    WARN,
    check_carrier_spoofing,
    check_ghost_photo_present,
    check_grayscale_copy,
    check_guilloche_integrity,
    check_photo_red_pattern,
    evaluate_authenticity,
    evaluate_visual_authenticity,
)


def _make_textured_passport_canvas(seed: int = 11) -> tuple[np.ndarray, dict]:
    """Synthetic RGB internal-passport-like spread (1000x700) with guilloche & red Face border."""
    rng = np.random.default_rng(seed)
    h, w = 1000, 700
    # Warm pink-beige guilloche paper with genuine multi-hue blue/pink accents
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing='ij')
    wave = 10.0 * np.sin(xx * 0.45 + 2.0 * np.sin(yy * 0.08)) * np.cos(yy * 0.35)
    noise = rng.normal(0, 2.5, size=(h, w))
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 228.0 + wave + noise
    base[:, :, 1] = 205.0 + wave * 0.7 + noise
    base[:, :, 2] = 200.0 + wave * 0.7 + noise
    # Blue-tinted page-2 header/stamp zone (authentic documents contain >1 color hue)
    base[60:240, 80:620, 0] -= 28.0
    base[60:240, 80:620, 2] += 22.0
    canvas = np.clip(base, 0, 255).astype(np.uint8)

    # Face bbox on page 3 (lower-left)
    fx1, fy1, fx2, fy2 = 60, 580, 230, 800
    # Crimson security ornament framing top/left/right of Face
    canvas[fy1 - 24:fy1 + 6, fx1 - 18:fx2 + 18] = (185, 38, 62)
    canvas[fy1:fy2, fx1 - 16:fx1 + 2] = (185, 38, 62)
    canvas[fy1:fy2, fx2 - 2:fx2 + 16] = (185, 38, 62)
    # Neutral portrait inside Face
    canvas[fy1 + 6:fy2 - 4, fx1 + 4:fx2 - 4] = (180, 170, 165)

    # Text field boxes on page 3 (preserving guilloche texture underneath)
    ln_box = [310, 560, 560, 600, 0.95, 0, 'Last_name_ru']
    fn_box = [310, 620, 540, 660, 0.95, 1, 'First_name_ru']
    cv2.putText(canvas, 'IVANOV', (320, 592), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 35), 2)
    cv2.putText(canvas, 'IVAN', (320, 652), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 35), 2)

    meta = {'bbox': [[fx1, fy1, fx2, fy2, 0.99, 9, 'Face'], ln_box, fn_box]}
    return canvas, meta


def _make_biometric_extpassport_canvas(with_ghost: bool = True) -> tuple[np.ndarray, dict]:
    """Synthetic RGB EXTPASSPORTBIO_2007 canvas (600x900) with main Face + optional ghost."""
    h, w = 600, 900
    canvas = np.full((h, w, 3), (236, 222, 218), dtype=np.uint8)
    # Draw recognizable patterned portrait inside Face box
    fx1, fy1, fx2, fy2 = 60, 140, 260, 400
    face = np.full((fy2 - fy1, fx2 - fx1), 220, dtype=np.uint8)
    cv2.ellipse(face, (100, 105), (56, 72), 0, 0, 360, 145, -1)
    cv2.circle(face, (78, 92), 10, 45, -1)
    cv2.circle(face, (122, 92), 10, 45, -1)
    cv2.ellipse(face, (100, 138), (22, 8), 0, 0, 180, 70, 3)
    cv2.ellipse(face, (100, 235), (84, 55), 0, 180, 360, 55, -1)
    canvas[fy1:fy2, fx1:fx2] = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)

    if with_ghost:
        # Reduced monochrome ghost portrait on right half (scale ~0.52)
        gw, gh = int((fx2 - fx1) * 0.52), int((fy2 - fy1) * 0.52)
        ghost = cv2.resize(face, (gw, gh), interpolation=cv2.INTER_AREA)
        # Subtle laser-engraved contrast blend over pink paper
        gx1, gy1 = 710, 180
        roi = canvas[gy1:gy1 + gh, gx1:gx1 + gw].astype(np.float32)
        g_rgb = cv2.cvtColor(ghost, cv2.COLOR_GRAY2RGB).astype(np.float32)
        canvas[gy1:gy1 + gh, gx1:gx1 + gw] = np.clip(0.45 * roi + 0.55 * g_rgb, 0, 255).astype(np.uint8)

    meta = {'bbox': [[fx1, fy1, fx2, fy2, 0.99, 9, 'Face']]}
    return canvas, meta


# ── Grayscale copy detection & color gating ───────────────────────────────────

def test_grayscale_copy_detects_bw_and_gates_color_checks():
    color_canvas, meta = _make_textured_passport_canvas()
    assert check_grayscale_copy(color_canvas)['status'] == OK

    # Pure B&W scan + slightly tinted scanner (±2 channel shift)
    gray = cv2.cvtColor(color_canvas, cv2.COLOR_RGB2GRAY)
    bw = np.stack([gray, np.clip(gray.astype(np.int16) + 2, 0, 255).astype(np.uint8), gray], axis=2)
    gs = check_grayscale_copy(bw)
    assert gs['status'] == WARN

    # Color-dependent photo_red_pattern must degrade to not_applicable on B&W scan
    checks = evaluate_visual_authenticity(bw, 'INTPASSPORT_2011', text_fields_meta=meta)
    assert checks['grayscale_copy']['status'] == WARN
    assert checks['photo_red_pattern']['status'] == NOT_APPLICABLE
    assert checks['guilloche_integrity']['status'] == OK


# ── Photo crimson border pattern ──────────────────────────────────────────────

def test_photo_red_pattern_ok_warn_and_glare_gate():
    canvas, meta = _make_textured_passport_canvas()
    res_ok = check_photo_red_pattern(canvas, meta['bbox'])
    assert res_ok['status'] == OK

    # Paste white-framed portrait covering the crimson border -> soft warn (never suspect)
    tampered = canvas.copy()
    tampered[550:800, 40:250] = (232, 232, 232)
    tampered[586:794, 66:224] = (180, 170, 165)
    res_warn = check_photo_red_pattern(tampered, meta['bbox'])
    assert res_warn['status'] == WARN

    # Heavy glare gates photo_red_pattern to not_applicable
    res_glare = check_photo_red_pattern(tampered, meta['bbox'], quality={'Glare': 'bad'})
    assert res_glare['status'] == NOT_APPLICABLE


# ── Guilloche background integrity ────────────────────────────────────────────

def test_guilloche_integrity_catches_whiteout_and_skips_blurry():
    canvas, meta = _make_textured_passport_canvas()
    res_ok = check_guilloche_integrity(canvas, meta['bbox'])
    assert res_ok['status'] == OK

    # Photoshop solid-fill whiteout rectangle over Last_name_ru + crisp text
    tampered = canvas.copy()
    tampered[560:600, 310:560] = (224, 206, 202)
    cv2.putText(tampered, 'FAKENAME', (320, 592), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    res_sus = check_guilloche_integrity(tampered, meta['bbox'])
    assert res_sus['status'] == SUSPECT
    assert res_sus['detail']['worst_field'] == 'Last_name_ru'

    # Very blurry/low-detail image -> not_applicable (never false suspect)
    blurry = cv2.GaussianBlur(canvas, (31, 31), 0)
    res_blur = check_guilloche_integrity(blurry, meta['bbox'])
    assert res_blur['status'] == NOT_APPLICABLE


# ── Biometric external passport ghost photo ───────────────────────────────────

def test_ghost_photo_present_ok_and_erased_suspect():
    canvas_ok, meta = _make_biometric_extpassport_canvas(with_ghost=True)
    res_ok = check_ghost_photo_present(canvas_ok, meta['bbox'])
    assert res_ok['status'] == OK
    assert res_ok['score'] > 0.3

    canvas_erased, meta_e = _make_biometric_extpassport_canvas(with_ghost=False)
    res_sus = check_ghost_photo_present(canvas_erased, meta_e['bbox'])
    assert res_sus['status'] == SUSPECT
    assert res_sus['score'] < 0.14


# ── Carrier spoofing (calibrated high-confidence warn) ────────────────────────

def test_carrier_spoofing_calibrated_thresholds():
    assert check_carrier_spoofing(None)['status'] == NOT_APPLICABLE
    assert check_carrier_spoofing({})['status'] == NOT_APPLICABLE
    # Moderate score (would have been raw FAKE at 0.30) stays OK to avoid 18% FPR
    assert check_carrier_spoofing({'PrintSpoofing': 0.25, 'LCDSpoofing': 0.95})['status'] == OK
    # High-confidence spoof (p_real < 0.05) -> soft warn (never suspect)
    res = check_carrier_spoofing({'PrintSpoofing': 0.02, 'LCDSpoofing': 0.95})
    assert res['status'] == WARN
    assert res['score'] == 0.02


# ── End-to-end integration with evaluate_authenticity ─────────────────────────

def test_evaluate_authenticity_merges_stage3_checks_and_keeps_stage1_compatible():
    ocr = {
        'Licence_number': '45 20 123456',
        'Issue_date': '10.05.2020',
        'Issue_organization_ru': 'ГУ МВД РОССИИ ПО Г. МОСКВЕ',
    }
    # Without canvas/quality_scores -> Stage 1 keys only (backwards compatible)
    rep_s1 = evaluate_authenticity(ocr, 'INTPASSPORT_2011')
    assert 'grayscale_copy' not in rep_s1['checks']
    assert rep_s1['status'] == CLEAN

    # With canvas + quality_scores -> Stage 3 keys merged seamlessly
    canvas, meta = _make_textured_passport_canvas()
    rep_s3 = evaluate_authenticity(
        ocr, 'INTPASSPORT_2011',
        canvas=canvas,
        text_fields_meta=meta,
        quality={'Glare': 'good'},
        quality_scores={'PrintSpoofing': 0.98, 'LCDSpoofing': 0.99},
    )
    assert rep_s3['status'] == CLEAN
    assert rep_s3['checks']['grayscale_copy']['status'] == OK
    assert rep_s3['checks']['photo_red_pattern']['status'] == OK
    assert rep_s3['checks']['guilloche_integrity']['status'] == OK
    assert rep_s3['checks']['carrier_spoofing']['status'] == OK

    # Tampered guilloche elevates document status to 'suspect'
    tampered = canvas.copy()
    tampered[560:600, 310:560] = (224, 206, 202)
    rep_tampered = evaluate_authenticity(
        ocr, 'INTPASSPORT_2011',
        canvas=tampered, text_fields_meta=meta,
        quality_scores={'PrintSpoofing': 0.98, 'LCDSpoofing': 0.99},
    )
    assert rep_tampered['status'] == SUSPECT

    # High-confidence spoofing elevates clean doc to 'review' (never 'suspect')
    rep_spoof = evaluate_authenticity(
        ocr, 'INTPASSPORT_2011',
        canvas=canvas, text_fields_meta=meta,
        quality_scores={'PrintSpoofing': 0.01, 'LCDSpoofing': 0.99},
    )
    assert rep_spoof['status'] == REVIEW


# ── Red-Team Stage 3 P2 regressions ───────────────────────────────────────────

def test_grayscale_copy_catches_warm_tinted_bw_scan():
    """P2: uniform warm sepia/red tint (R+11, G+5) on B&W scan must still warn."""
    color_canvas, _ = _make_textured_passport_canvas()
    assert check_grayscale_copy(color_canvas)['status'] == OK

    gray = cv2.cvtColor(color_canvas, cv2.COLOR_RGB2GRAY).astype(np.int16)
    warm_bw = np.clip(np.stack([gray + 11, gray + 5, gray], axis=2), 0, 255).astype(np.uint8)
    res = check_grayscale_copy(warm_bw)
    assert res['status'] == WARN
    assert res['detail']['rel_chroma_p90'] < 11.0


def test_photo_red_pattern_rejects_single_side_pink_patch_bypass():
    """P2: painting crimson on only one edge while wiping the other two must still warn."""
    canvas, meta = _make_textured_passport_canvas()
    tampered = canvas.copy()
    # Wipe entire frame around Face to neutral gray
    tampered[550:800, 40:250] = (220, 220, 220)
    tampered[586:794, 66:224] = (180, 170, 165)
    # Paint a thick crimson bar ONLY on top edge (>0.055 overall, but left & right == 0)
    tampered[556:586, 42:248] = (190, 32, 58)
    res = check_photo_red_pattern(tampered, meta['bbox'])
    assert res['status'] == WARN


def test_guilloche_integrity_covers_page2_and_birth_place():
    """P2: whiteout edits on page-2 Issue_organization_ru and page-3 Birth_place_ru are caught."""
    canvas, meta = _make_textured_passport_canvas()
    p2_box = [120, 260, 560, 310, 0.95, 2, 'Issue_organization_ru']
    bp_box = [310, 680, 560, 720, 0.95, 3, 'Birth_place_ru']
    bboxes = list(meta['bbox']) + [p2_box, bp_box]
    assert check_guilloche_integrity(canvas, bboxes)['status'] == OK

    # Wipe page-2 Issue_organization_ru
    tampered_p2 = canvas.copy()
    tampered_p2[260:310, 120:560] = (224, 206, 202)
    cv2.putText(tampered_p2, 'FAKE ORG', (130, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    res_p2 = check_guilloche_integrity(tampered_p2, bboxes)
    assert res_p2['status'] == SUSPECT
    assert res_p2['detail']['worst_field'] == 'Issue_organization_ru'

    # Wipe page-3 Birth_place_ru
    tampered_bp = canvas.copy()
    tampered_bp[680:720, 310:560] = (224, 206, 202)
    cv2.putText(tampered_bp, 'MOSCOW', (320, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    res_bp = check_guilloche_integrity(tampered_bp, bboxes)
    assert res_bp['status'] == SUSPECT
    assert res_bp['detail']['worst_field'] == 'Birth_place_ru'


def test_carrier_spoofing_rejects_nan_inf_and_bool_strict_json():
    """P2: NaN / Inf / bool must not slip into score or break strict JSON serialization."""
    res_nan = check_carrier_spoofing({'PrintSpoofing': float('nan'), 'LCDSpoofing': float('inf')})
    assert res_nan['status'] == NOT_APPLICABLE
    json.dumps(res_nan, allow_nan=False)

    res_bool = check_carrier_spoofing({'PrintSpoofing': False, 'LCDSpoofing': True})
    assert res_bool['status'] == NOT_APPLICABLE
    json.dumps(res_bool, allow_nan=False)

    # Mixed valid + NaN -> uses valid score cleanly
    res_mix = check_carrier_spoofing({'PrintSpoofing': float('nan'), 'LCDSpoofing': 0.02})
    assert res_mix['status'] == WARN
    assert res_mix['score'] == 0.02
    json.dumps(res_mix, allow_nan=False)


def test_stage3_runs_even_when_ocr_is_empty():
    """P1: empty OCR must not suppress Stage 3 visual forgery checks."""
    canvas, meta = _make_textured_passport_canvas()
    tampered = canvas.copy()
    tampered[560:600, 310:560] = (224, 206, 202)
    rep = evaluate_authenticity({}, 'INTPASSPORT_2011', canvas=tampered, text_fields_meta=meta)
    assert rep['checks']['guilloche_integrity']['status'] == SUSPECT
    assert rep['status'] == SUSPECT


def test_ghost_photo_present_on_two_page_extpassport_spread():
    """GitHub issue #30: Face + ghost on the lower half of a stitched 2-page spread still work."""
    page_ok, meta_ok = _make_biometric_extpassport_canvas(with_ghost=True)
    page_no, meta_no = _make_biometric_extpassport_canvas(with_ghost=False)
    blank_upper = np.full_like(page_ok, (238, 226, 220))

    spread_ok = np.vstack([blank_upper, page_ok])
    spread_no = np.vstack([blank_upper, page_no])
    h_off = blank_upper.shape[0]
    shifted_ok = [[b[0], b[1] + h_off, b[2], b[3] + h_off, *b[4:]] for b in meta_ok['bbox']]
    shifted_no = [[b[0], b[1] + h_off, b[2], b[3] + h_off, *b[4:]] for b in meta_no['bbox']]

    assert check_ghost_photo_present(spread_ok, shifted_ok)['status'] == OK
    assert check_ghost_photo_present(spread_no, shifted_no)['status'] == SUSPECT
