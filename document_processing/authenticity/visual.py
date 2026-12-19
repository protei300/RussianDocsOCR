"""Stage 3 visual CV authenticity checks on the rectified document canvas.

Implements the empirically calibrated visual checks of
``docs/plan-document-authenticity.md`` (Stage 3). Thresholds were calibrated on
100 real internal passports (``Passports_Damir``), 80 real biometric external
passports, and controlled synthetic attacks (B&W copies, portrait paste-over,
Photoshop field whiteout, erased ghost photo), enforcing <= 2% false ``suspect``
rate on genuine documents:

- ``grayscale_copy`` (``INTPASSPORT``, ``EXTPASSPORT``, ``DL``): 90th-percentile
  RGB channel spread ``< 10.0`` -> ``warn`` (0.0% FPR / 100.0% TPR); automatically
  gates color-dependent checks to ``not_applicable``.
- ``guilloche_integrity`` (``INTPASSPORT``): ratio of non-ink background
  high-pass texture energy inside key fields vs clean page-3 paper
  (``< 0.45`` -> ``suspect``, ``< 0.65`` -> ``warn``; 0.0% FPR, 96% TPR on flat
  whiteout edits; ``not_applicable`` when image texture is too soft/blurry).
- ``photo_red_pattern`` (``INTPASSPORT``): HSV crimson-ink fraction along the
  top & outer frame of ``Face`` (soft ``warn`` only at ``< 0.055``; gated off on
  grayscale scans or ``Glare='bad'`` so warm lighting/glare never cries ``suspect``).
- ``ghost_photo_present`` (``EXTPASSPORTBIO_2007``): template NCC of main
  ``Face`` against the right-side monochrome ghost portrait zone
  (``< 0.14`` -> ``suspect``, ``< 0.20`` -> ``warn``; 0.0% FPR / 100.0% TPR on
  erased ghost photo; verifies presence, not biometric face identity).
- ``carrier_spoofing`` (``INTPASSPORT``, ``EXTPASSPORT``, ``DL``): surfaces
  high-confidence ``PrintSpoofing`` / ``LCDSpoofing`` alerts (``p_real < 0.05``,
  1.0% union FPR on real passports) as soft ``warn`` (never ``suspect``).

Checks that failed calibration (``page2_stamp_present``: 8% zero-ink on faded
real seals; raw binary ``PrintSpoofing``: 18% FPR) are deliberately omitted.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import cv2
import numpy as np

from ..validation.fields import family as doc_family

OK = 'ok'
WARN = 'warn'
SUSPECT = 'suspect'
NOT_APPLICABLE = 'not_applicable'

# Calibrated thresholds (2026-11-30, 100 real Damir + 80 real ExtBio + attacks)
GRAYSCALE_CHROMA_P90_THR = 10.0
GRAYSCALE_REL_CHROMA_P90_THR = 11.0

GUILLOCHE_MIN_REF_HP = 0.8
GUILLOCHE_SUSPECT_THR = 0.45
GUILLOCHE_WARN_THR = 0.65
GUILLOCHE_P2_WARN_THR = 0.55
_GUILLOCHE_FIELDS_P3 = frozenset({
    'Last_name_ru', 'First_name_ru', 'Middle_name_ru', 'Birth_date', 'Birth_place_ru',
})
_GUILLOCHE_FIELDS_P2 = frozenset({
    'Issue_date', 'Issue_organisation_code', 'Issue_organization_ru',
})
_GUILLOCHE_FIELDS = _GUILLOCHE_FIELDS_P3 | _GUILLOCHE_FIELDS_P2

PHOTO_CRIMSON_WARN_THR = 0.055
PHOTO_CRIMSON_SIDE_MIN = 0.015

GHOST_NCC_SUSPECT_THR = 0.14
GHOST_NCC_WARN_THR = 0.20

SPOOF_P_REAL_WARN_THR = 0.05


def _entry(
    status: str,
    reason: Optional[str] = None,
    *,
    score: Optional[float] = None,
    detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {'status': status}
    if score is not None:
        out['score'] = round(float(score), 4)
    if reason is not None:
        out['reason'] = reason
    if detail is not None:
        out['detail'] = detail
    return out


def _as_rgb(canvas: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if canvas is None or not isinstance(canvas, np.ndarray) or canvas.size == 0:
        return None
    if canvas.ndim == 2:
        return np.stack([canvas, canvas, canvas], axis=2).astype(np.uint8, copy=False)
    if canvas.ndim == 3 and canvas.shape[2] >= 3:
        return canvas[:, :, :3]
    return None


def _extract_bboxes(text_fields_meta: Optional[Mapping[str, Any]]) -> Sequence[Sequence[Any]]:
    if not isinstance(text_fields_meta, Mapping):
        return ()
    raw = text_fields_meta.get('bbox')
    return raw if isinstance(raw, (list, tuple)) else ()


def _best_box(bboxes: Sequence[Sequence[Any]], label: str) -> Optional[Sequence[Any]]:
    matches = [row for row in bboxes if len(row) >= 7 and str(row[6]) == label]
    if not matches:
        return None
    return max(matches, key=lambda r: float(r[4]))


def _hist_percentile(hist: np.ndarray, total: int, q: float) -> float:
    """Exact ``np.percentile(values, q, method='linear')`` from an integer count histogram."""
    if total <= 0:
        return 0.0
    pos = (q / 100.0) * (total - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = int(math.ceil(pos))
    cdf = np.cumsum(hist, dtype=np.int64)
    v_lo = int(np.searchsorted(cdf, lo_idx + 1, side='left'))
    if hi_idx == lo_idx:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, hi_idx + 1, side='left'))
    return v_lo + (pos - lo_idx) * (v_hi - v_lo)


def check_grayscale_copy(canvas: Optional[np.ndarray]) -> Dict[str, Any]:
    """Detect B&W or monochrome-tinted copies via raw & cast-centered RGB spread."""
    rgb = _as_rgb(canvas)
    if rgb is None or rgb.shape[0] < 40 or rgb.shape[1] < 40:
        return _entry(NOT_APPLICABLE, 'нет изображения документа')
    h, w = rgb.shape[:2]
    crop = rgb[int(h * 0.05):int(h * 0.95), int(w * 0.05):int(w * 0.95)]
    if crop.size == 0:
        crop = rgb

    if crop.dtype == np.uint8:
        n_px = int(crop.shape[0] * crop.shape[1])
        r, g, b = cv2.split(crop)
        spread_u8 = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
        hist_sp = cv2.calcHist([spread_u8], [0], None, [256], [0, 256]).ravel().astype(np.int64)
        p90 = _hist_percentile(hist_sp, n_px, 90.0)

        # Exact per-channel medians via 256-bin histograms; doubled medians are exact
        # integers (preserving half-integer medians on even pixel counts). Subtracting
        # a scalar white-balance mean cancels inside channel max - min, so
        # 2 * (max(x - cast) - min(x - cast)) == max(2*x - 2*med) - min(2*x - 2*med)
        # is an exact integer in [0, 1020].
        med2 = []
        for ch in (r, g, b):
            hist_c = cv2.calcHist([ch], [0], None, [256], [0, 256]).ravel().astype(np.int64)
            med2.append(int(round(2.0 * _hist_percentile(hist_c, n_px, 50.0))))

        r16 = cv2.addWeighted(r, 2.0, r, 0.0, -med2[0], dtype=cv2.CV_16S)
        g16 = cv2.addWeighted(g, 2.0, g, 0.0, -med2[1], dtype=cv2.CV_16S)
        b16 = cv2.addWeighted(b, 2.0, b, 0.0, -med2[2], dtype=cv2.CV_16S)

        mx = cv2.subtract(cv2.max(cv2.max(r16, g16), b16), cv2.min(cv2.min(r16, g16), b16))
        hist_rel = np.bincount(mx.ravel(), minlength=1021)
        rel_p90 = 0.5 * _hist_percentile(hist_rel, n_px, 90.0)
    else:
        crop_f = crop.astype(np.float32)
        spread = crop_f.max(axis=2) - crop_f.min(axis=2)
        p90 = float(np.percentile(spread, 90))

        # Subtract global white-balance / sepia color cast to catch warm-tinted B&W scans.
        med = np.median(crop_f.reshape(-1, 3), axis=0)
        cast = med - float(np.mean(med))
        centered = crop_f - cast[None, None, :]
        rel_spread = centered.max(axis=2) - centered.min(axis=2)
        rel_p90 = float(np.percentile(rel_spread, 90))

    detail = {
        'chroma_p90': round(p90, 2),
        'rel_chroma_p90': round(rel_p90, 2),
        'threshold': GRAYSCALE_CHROMA_P90_THR,
        'rel_threshold': GRAYSCALE_REL_CHROMA_P90_THR,
    }
    if p90 < GRAYSCALE_CHROMA_P90_THR:
        return _entry(
            WARN,
            f'чёрно-белый скан или копия (chroma_p90={p90:.1f})',
            score=p90,
            detail=detail,
        )
    if rel_p90 < GRAYSCALE_REL_CHROMA_P90_THR:
        return _entry(
            WARN,
            f'монохромный/тонированный скан или копия (rel_chroma_p90={rel_p90:.1f})',
            score=rel_p90,
            detail=detail,
        )
    return _entry(OK, score=min(p90, rel_p90), detail=detail)


def check_photo_red_pattern(
    canvas: Optional[np.ndarray],
    bboxes: Sequence[Sequence[Any]],
    *,
    is_grayscale: bool = False,
    quality: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Soft check for the crimson security ornament framing the internal passport photo."""
    if is_grayscale:
        return _entry(NOT_APPLICABLE, 'чёрно-белый скан или копия')
    if quality and quality.get('Glare') == 'bad':
        return _entry(NOT_APPLICABLE, 'сильный блик на документе')
    rgb = _as_rgb(canvas)
    if rgb is None:
        return _entry(NOT_APPLICABLE, 'нет изображения документа')

    face_box = _best_box(bboxes, 'Face')
    if face_box is None:
        return _entry(NOT_APPLICABLE, 'рамка фото (Face) не найдена')

    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in face_box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    fw, fh = x2 - x1, y2 - y1
    if fw < 40 or fh < 50:
        return _entry(NOT_APPLICABLE, 'слишком низкое разрешение области фото')

    pad_top = max(10, int(round(fh * 0.18)))
    pad_side = max(8, int(round(fw * 0.14)))
    pad_in_top = max(4, int(round(fh * 0.05)))

    oy1 = max(0, y1 - pad_top)
    oy2 = min(h, y2)
    ox1 = max(0, x1 - pad_side)
    ox2 = min(w, x2 + pad_side)
    patch = rgb[oy1:oy2, ox1:ox2]
    if patch.size < 200:
        return _entry(NOT_APPLICABLE, 'область рамки фото обрезана')

    mask = np.zeros(patch.shape[:2], dtype=bool)
    t_end = min(patch.shape[0], (y1 + pad_in_top) - oy1)
    if t_end > 0:
        mask[:t_end, :] = True
    l_end = max(0, x1 - ox1)
    r_start = min(patch.shape[1], x2 - ox1)
    if l_end > 0:
        mask[:, :l_end] = True
    if r_start < patch.shape[1]:
        mask[:, r_start:] = True

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    hue_all, sat_all, val_all = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    crimson_map = (
        ((hue_all >= 158) | (hue_all <= 7))
        & (sat_all >= 35)
        & (val_all >= 40)
        & (val_all <= 245)
    )
    if int(mask.sum()) < 100:
        return _entry(NOT_APPLICABLE, 'недостаточно пикселей в рамке фото')

    frac = float(crimson_map[mask].mean())

    # Require crimson presence on at least 2 disjoint frame sides (top/left/right)
    # so a single-edge painted pink strip cannot mask a pasted portrait.
    side_ratios: Dict[str, float] = {}
    if t_end > 0 and int(crimson_map[:t_end, :].size) >= 50:
        side_ratios['top'] = round(float(crimson_map[:t_end, :].mean()), 4)
    if l_end > 0 and int(crimson_map[t_end:, :l_end].size) >= 50:
        side_ratios['left'] = round(float(crimson_map[t_end:, :l_end].mean()), 4)
    if r_start < patch.shape[1] and int(crimson_map[t_end:, r_start:].size) >= 50:
        side_ratios['right'] = round(float(crimson_map[t_end:, r_start:].mean()), 4)
    sides_with_crimson = sum(1 for r in side_ratios.values() if r >= PHOTO_CRIMSON_SIDE_MIN)

    detail = {
        'crimson_ratio': round(frac, 4),
        'threshold_warn': PHOTO_CRIMSON_WARN_THR,
        'sides': side_ratios,
    }
    if frac < PHOTO_CRIMSON_WARN_THR:
        return _entry(
            WARN,
            f'слабый или отсутствующий красный узор по краю фото ({frac:.3f})',
            score=frac,
            detail=detail,
        )
    if len(side_ratios) >= 2 and sides_with_crimson < 2:
        return _entry(
            WARN,
            f'красный узор присутствует менее чем на 2 сторонах рамки фото ({side_ratios})',
            score=frac,
            detail=detail,
        )
    return _entry(OK, score=frac, detail=detail)


def check_guilloche_integrity(
    canvas: Optional[np.ndarray],
    bboxes: Sequence[Sequence[Any]],
) -> Dict[str, Any]:
    """Detect wiped/solid-filled guilloche background rectangles inside page-2 and page-3 fields."""
    rgb = _as_rgb(canvas)
    if rgb is None or rgb.shape[0] < 200 or rgb.shape[1] < 200:
        return _entry(NOT_APPLICABLE, 'слишком низкое разрешение для анализа гильоша')

    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = np.abs(gray - cv2.GaussianBlur(gray, (5, 5), 0))

    def _eval_page(
        y_lo: float,
        y_hi: float,
        x_lo: float,
        x_hi: float,
        labels: frozenset[str],
    ) -> tuple[Optional[float], Dict[str, float]]:
        ref_mask = np.zeros((h, w), dtype=bool)
        ref_mask[int(h * y_lo):int(h * y_hi), int(w * x_lo):int(w * x_hi)] = True
        for row in bboxes:
            if len(row) < 4:
                continue
            bx1, by1, bx2, by2 = (int(round(float(v))) for v in row[:4])
            ref_mask[max(0, by1 - 4):min(h, by2 + 4), max(0, bx1 - 4):min(w, bx2 + 4)] = False
        if int(ref_mask.sum()) < 500:
            return None, {}
        ref_hp = float(np.median(hp[ref_mask]))
        if ref_hp < GUILLOCHE_MIN_REF_HP:
            return ref_hp, {}
        page_fields: Dict[str, float] = {}
        for row in bboxes:
            if len(row) < 7:
                continue
            lbl = str(row[6])
            if lbl not in labels:
                continue
            bx1, by1, bx2, by2 = (int(round(float(v))) for v in row[:4])
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(w, bx2), min(h, by2)
            patch_g = gray[by1:by2, bx1:bx2]
            patch_hp = hp[by1:by2, bx1:bx2]
            if patch_g.size < 200:
                continue
            # Background pixels (brighter 45%) exclude dark printed strokes and ink halos.
            thr = float(np.percentile(patch_g, 55))
            bg_hp = patch_hp[patch_g >= thr]
            if bg_hp.size < 50:
                continue
            ratio = float(np.median(bg_hp)) / ref_hp
            prev = page_fields.get(lbl)
            if prev is None or ratio < prev:
                page_fields[lbl] = round(ratio, 4)
        return ref_hp, page_fields

    ref_hp_p3, p3_fields = _eval_page(0.53, 0.84, 0.38, 0.88, _GUILLOCHE_FIELDS_P3)
    ref_hp_p2, p2_fields = _eval_page(0.08, 0.44, 0.12, 0.85, _GUILLOCHE_FIELDS_P2)

    per_field: Dict[str, float] = {}
    per_field.update(p2_fields)
    per_field.update(p3_fields)

    if not per_field:
        refs = [r for r in (ref_hp_p3, ref_hp_p2) if r is not None]
        if refs and max(refs) < GUILLOCHE_MIN_REF_HP:
            return _entry(
                NOT_APPLICABLE,
                'низкая резкость снимка (текстура гильоша неразличима на фоне)',
                detail={'ref_hp': round(max(refs), 3)},
            )
        return _entry(NOT_APPLICABLE, 'ключевые текстовые поля разворота не найдены')

    worst_field, min_ratio = min(per_field.items(), key=lambda kv: kv[1])
    detail: Dict[str, Any] = {
        'ref_hp': round(ref_hp_p3 if ref_hp_p3 is not None else (ref_hp_p2 or 0.0), 3),
        'min_ratio': min_ratio,
        'worst_field': worst_field,
        'fields': per_field,
    }
    if ref_hp_p2 is not None and p2_fields:
        detail['ref_hp_p2'] = round(ref_hp_p2, 3)

    if min_ratio < GUILLOCHE_SUSPECT_THR:
        return _entry(
            SUSPECT,
            f'признаки затирания гильошной сетки в поле {worst_field} (ratio={min_ratio:.2f})',
            score=min_ratio,
            detail=detail,
        )

    warn_hits = [
        (lbl, val)
        for lbl, val in per_field.items()
        if val < (GUILLOCHE_P2_WARN_THR if lbl in _GUILLOCHE_FIELDS_P2 else GUILLOCHE_WARN_THR)
    ]
    if warn_hits:
        w_lbl, w_val = min(warn_hits, key=lambda kv: kv[1])
        return _entry(
            WARN,
            f'пониженная текстура фона в поле {w_lbl} (ratio={w_val:.2f})',
            score=w_val,
            detail=detail,
        )
    return _entry(OK, score=min_ratio, detail=detail)


def check_ghost_photo_present(
    canvas: Optional[np.ndarray],
    bboxes: Sequence[Sequence[Any]],
) -> Dict[str, Any]:
    """Verify presence of the secondary monochrome ghost portrait on ``EXTPASSPORTBIO_2007``.

    Checks structural presence via CLAHE normalized cross-correlation of the main
    ``Face`` against the right-side ghost zone (calibrated on 79 real biometric
    passports vs 50 erased-ghost attacks: 0.0% FPR, 100.0% TPR). Does NOT claim
    biometric facial identity verification.
    """
    rgb = _as_rgb(canvas)
    if rgb is None or rgb.shape[0] < 160 or rgb.shape[1] < 240:
        return _entry(NOT_APPLICABLE, 'слишком низкое разрешение для проверки призрачного фото')

    face_box = _best_box(bboxes, 'Face')
    if face_box is None:
        return _entry(NOT_APPLICABLE, 'основное фото (Face) не найдено')

    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in face_box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    fw, fh = x2 - x1, y2 - y1
    if fw < 30 or fh < 40:
        return _entry(NOT_APPLICABLE, 'слишком мелкое основное фото')

    mx, my = int(fw * 0.12), int(fh * 0.08)
    face_gray = cv2.cvtColor(rgb[y1 + my:y2 - my, x1 + mx:x2 - mx], cv2.COLOR_RGB2GRAY)
    if face_gray.size < 100:
        return _entry(NOT_APPLICABLE, 'пустая область основного фото')

    # Anchor the ghost-portrait search band vertically to Face so it works on
    # both single-page shots and stitched two-page external-passport spreads.
    if w > h * 2.1:
        # Rare horizontal two-page stitch: search the right edge of Face's half
        if (x1 + x2) < w:
            zx1, zx2 = int(w * 0.35), int(w * 0.49)
        else:
            zx1, zx2 = int(w * 0.85), int(w * 0.99)
    else:
        zx1, zx2 = int(w * 0.70), int(w * 0.98)
    zy1 = max(0, y1 - int(fh * 0.25))
    zy2 = min(h, y2 + int(fh * 0.20))
    zone_gray = cv2.cvtColor(rgb[zy1:zy2, zx1:zx2], cv2.COLOR_RGB2GRAY)
    if zone_gray.shape[0] < 40 or zone_gray.shape[1] < 30:
        return _entry(NOT_APPLICABLE, 'область призрачного фото недоступна')

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    face_eq = clahe.apply(face_gray)
    zone_eq = clahe.apply(zone_gray)

    best_ncc = -1.0
    for scale in (0.42, 0.48, 0.54, 0.60, 0.68):
        tw = max(16, int(round(face_eq.shape[1] * scale)))
        th = max(20, int(round(face_eq.shape[0] * scale)))
        if tw >= zone_eq.shape[1] - 2 or th >= zone_eq.shape[0] - 2:
            continue
        tpl = cv2.resize(face_eq, (tw, th), interpolation=cv2.INTER_AREA)
        val = float(cv2.matchTemplate(zone_eq, tpl, cv2.TM_CCOEFF_NORMED).max())
        if val > best_ncc:
            best_ncc = val

    if best_ncc < -0.5:
        return _entry(NOT_APPLICABLE, 'не удалось сопоставить масштаб призрачного фото')

    detail = {
        'ncc': round(best_ncc, 4),
        'threshold_suspect': GHOST_NCC_SUSPECT_THR,
        'threshold_warn': GHOST_NCC_WARN_THR,
    }
    if best_ncc < GHOST_NCC_SUSPECT_THR:
        return _entry(
            SUSPECT,
            f'не обнаружено призрачное (ghost) фото на биометрическом бланке (ncc={best_ncc:.2f})',
            score=best_ncc,
            detail=detail,
        )
    if best_ncc < GHOST_NCC_WARN_THR:
        return _entry(
            WARN,
            f'слабый контраст призрачного фото на биометрическом бланке (ncc={best_ncc:.2f})',
            score=best_ncc,
            detail=detail,
        )
    return _entry(OK, score=best_ncc, detail=detail)


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        return None
    v = float(val)
    return v if math.isfinite(v) else None


def check_carrier_spoofing(
    quality_scores: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Soft spoofing check using calibrated high-confidence Print/LCD scores (P(REAL))."""
    if not isinstance(quality_scores, Mapping):
        return _entry(NOT_APPLICABLE, 'модели спуфинга не запускались')

    p_print = _finite_float(quality_scores.get('PrintSpoofing'))
    p_lcd = _finite_float(quality_scores.get('LCDSpoofing'))
    detail: Dict[str, Any] = {'threshold_p_real_warn': SPOOF_P_REAL_WARN_THR}
    available = []
    triggers = []

    if p_print is not None:
        detail['print_p_real'] = round(p_print, 4)
        available.append(p_print)
        if p_print < SPOOF_P_REAL_WARN_THR:
            triggers.append(f'распечатка (p_real={p_print:.3f})')

    if p_lcd is not None:
        detail['lcd_p_real'] = round(p_lcd, 4)
        available.append(p_lcd)
        if p_lcd < SPOOF_P_REAL_WARN_THR:
            triggers.append(f'экран (p_real={p_lcd:.3f})')

    if not available:
        return _entry(NOT_APPLICABLE, 'оценки PrintSpoofing/LCDSpoofing отсутствуют')

    min_p_real = min(available)
    if triggers:
        return _entry(
            WARN,
            f'признаки пересъёмки носителя: {", ".join(triggers)}',
            score=min_p_real,
            detail=detail,
        )
    return _entry(OK, score=min_p_real, detail=detail)


def evaluate_visual_authenticity(
    canvas: Optional[np.ndarray],
    doc_type: Optional[str],
    *,
    text_fields_meta: Optional[Mapping[str, Any]] = None,
    quality: Optional[Mapping[str, Any]] = None,
    quality_scores: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run all calibrated Stage 3 visual checks applicable to ``doc_type``."""
    fam = doc_family(doc_type)
    upper = (doc_type or '').upper()
    if fam not in ('INTPASSPORT', 'EXTPASSPORT', 'DL'):
        return {}

    checks: Dict[str, Dict[str, Any]] = {}
    bboxes = _extract_bboxes(text_fields_meta)

    is_grayscale = False
    if canvas is not None:
        gs = check_grayscale_copy(canvas)
        checks['grayscale_copy'] = gs
        is_grayscale = gs.get('status') == WARN

        if fam == 'INTPASSPORT':
            checks['photo_red_pattern'] = check_photo_red_pattern(
                canvas, bboxes, is_grayscale=is_grayscale, quality=quality,
            )
            checks['guilloche_integrity'] = check_guilloche_integrity(canvas, bboxes)
        elif upper == 'EXTPASSPORTBIO_2007':
            checks['ghost_photo_present'] = check_ghost_photo_present(canvas, bboxes)

    if quality_scores is not None:
        checks['carrier_spoofing'] = check_carrier_spoofing(quality_scores)

    return checks
