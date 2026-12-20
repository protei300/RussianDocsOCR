"""Deterministic cross-language physical image quality kernel (Stage B).

Designed to be bit-reproducible across Python, Go, .NET 8, and Kotlin/Android
in ~120 lines per port using only standard 8-bit grayscale, a fixed integer
separable binomial 5x5 filter ``K = [1, 4, 6, 4, 1] / 16``, 3x3 signed Sobel,
``int32 -> int64`` squared gradient energy accumulation, and 256-bin histograms.

Key invariants established in the two-professors audit (2026-12-19):
- Aspect-preserving resize with **no upscaling** of small images (``max_side <= 1000``).
- Sharpness metric ``Q_reblur = 1 - E_soft / E_orig`` via **squared** gradient energy
  (L1 sum is invariant to blur on isolated monotonic steps).
- Explicit ``support_cells`` / ``low_energy_cells`` accounting so severely blurred or
  washed-out regions cannot silently vanish from the denominator.
- Layer 2 (post-``TextFields``) evaluates the **actual OCR input crops** directly,
  avoiding coordinate mismatch with ``PageRegistrar`` / ``CardRegistrar``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

# Minimal expected key fields per document family (for missing-field warning without 17 templates).
REQUIRED_FIELDS_BY_FAMILY: Dict[str, Tuple[str, ...]] = {
    "INTPASSPORT": ("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"),
    "EXTPASSPORT": ("Last_name_en", "First_name_en", "Birth_date", "Licence_number", "MRZ"),
    "DL": ("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"),
    "SNILS": ("Last_name_ru", "First_name_ru", "Licence_number"),
    "STS": ("Licence_number",),
    "BIRTHCERT": ("Last_name_ru", "First_name_ru", "Birth_date"),
    "MIGRATIONCARD": ("Last_name_ru", "First_name_ru"),
}


def to_gray_u8(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Convert RGB/RGBA/gray image to contiguous uint8 2D grayscale."""
    if img is None or img.size == 0 or img.ndim < 2:
        return None
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 4:
        g = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    elif img.shape[2] == 1:
        g = img[:, :, 0]
    else:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if g.dtype != np.uint8:
        g = np.clip(np.rint(g), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(g)


def normalize_gray_no_upscale(gray_u8: np.ndarray, max_side: int = 1000) -> np.ndarray:
    """Downscale with INTER_AREA only when ``max(h, w) > max_side``; never upscale."""
    h, w = gray_u8.shape[:2]
    m = max(h, w)
    if m <= max_side or m == 0:
        return gray_u8
    scale = float(max_side) / float(m)
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    return cv2.resize(gray_u8, (nw, nh), interpolation=cv2.INTER_AREA)


_BINOMIAL_5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0


def binomial_blur_5x5_u8(gray_u8: np.ndarray) -> np.ndarray:
    """Separable 5x5 binomial filter ``[1, 4, 6, 4, 1] / 16`` (sigma=1.0) via OpenCV.

    Uses ``BORDER_REPLICATE``; identical OpenCV kernel across Python/Go/.NET/Kotlin.
    """
    h, w = gray_u8.shape[:2]
    if h < 3 or w < 3:
        return gray_u8.copy()
    return cv2.sepFilter2D(gray_u8, cv2.CV_8U, _BINOMIAL_5, _BINOMIAL_5, borderType=cv2.BORDER_REPLICATE)


def sobel3x3_i32(gray_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 3x3 signed Sobel gradients ``(gx, gy)`` widened to ``int32`` with ``BORDER_REPLICATE``."""
    h, w = gray_u8.shape[:2]
    if h < 3 or w < 3:
        z = np.zeros((h, w), dtype=np.int32)
        return z, z
    gx = cv2.Sobel(gray_u8, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int32)
    gy = cv2.Sobel(gray_u8, cv2.CV_16S, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int32)
    return gx, gy


def _hist_quantiles(gray_u8: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Return ``(p05, p50, p95, clip250_frac, bright235_frac)`` from one 256-bin histogram."""
    n = int(gray_u8.size)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    hist = cv2.calcHist([gray_u8], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    cdf = np.cumsum(hist, dtype=np.int64)

    def _pct(q: float) -> float:
        pos = (q / 100.0) * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        v_lo = int(np.searchsorted(cdf, lo + 1, side="left"))
        if hi == lo:
            return float(v_lo)
        v_hi = int(np.searchsorted(cdf, hi + 1, side="left"))
        return v_lo + (pos - lo) * (v_hi - v_lo)

    p05, p50, p95 = _pct(5.0), _pct(50.0), _pct(95.0)
    clip250 = float(hist[250:].sum()) / float(n)
    bright235 = float(hist[235:].sum()) / float(n)
    return p05, p50, p95, clip250, bright235


def compute_early_quality_physics(
    doc_img: Optional[np.ndarray],
    *,
    max_side: int = 1000,
    min_energy_per_px: float = 200.0,
) -> Dict[str, Any]:
    """Layer 1 deterministic physical quality kernel on rectified ``doc_img`` (post-Borders).

    Computes global and 12-cell (``3x4`` portrait / ``4x3`` landscape) squared-gradient
    Reblur sharpness ``Q = 1 - E_soft / E_orig``, explicit ``support_cells`` /
    ``low_energy_cells`` counts, and decoupled local clipping & detail-loss indicators.
    """
    gray0 = to_gray_u8(doc_img)
    if gray0 is None or gray0.shape[0] < 16 or gray0.shape[1] < 16:
        return {"valid": False, "support_cells": 0, "total_cells": 0, "cells": []}

    # Exclude outer 3% border margin (warp/border artifacts)
    h0, w0 = gray0.shape[:2]
    mh, mw = (int(h0 * 0.03), int(w0 * 0.03)) if (h0 > 40 and w0 > 40) else (0, 0)
    inner = gray0[mh:h0 - mh, mw:w0 - mw] if (mh > 0 and mw > 0) else gray0
    gray = normalize_gray_no_upscale(inner, max_side=max_side)
    h, w = gray.shape[:2]

    soft = binomial_blur_5x5_u8(gray)
    gx, gy = sobel3x3_i32(gray)
    sx, sy = sobel3x3_i32(soft)

    # Full-frame squared gradient maps in int32 (max Sobel |g| <= 1020 -> g^2 <= 1,040,400, fits int32),
    # accumulated per cell in int64 to avoid overflow while halving memory traffic.
    e0_x_map = np.multiply(gx, gx, dtype=np.int32)
    e0_y_map = np.multiply(gy, gy, dtype=np.int32)
    e1_x_map = np.multiply(sx, sx, dtype=np.int32)
    e1_y_map = np.multiply(sy, sy, dtype=np.int32)
    e0_map = e0_x_map + e0_y_map
    e1_map = e1_x_map + e1_y_map

    e0_global = int(e0_map.sum(dtype=np.int64))
    e1_global = int(e1_map.sum(dtype=np.int64))
    area_global = max(1, h * w)
    global_energy_per_px = float(e0_global) / float(area_global)
    global_q_reblur = (
        round(1.0 - float(e1_global) / float(e0_global), 4)
        if e0_global > 0 and global_energy_per_px >= min_energy_per_px
        else None
    )

    cols, rows = (3, 4) if h >= w else (4, 3)
    xs = [int(i * w // cols) for i in range(cols + 1)]
    ys = [int(j * h // rows) for j in range(rows + 1)]

    cells: List[Dict[str, Any]] = []
    q_supported: List[float] = []
    q_x_supported: List[float] = []
    q_y_supported: List[float] = []
    low_energy_cells = 0
    low_contrast_cells = 0
    clipped_cells = 0
    max_cell_clip250 = 0.0
    max_cell_bright_loss = 0.0

    for r in range(rows):
        y1, y2 = ys[r], ys[r + 1]
        for c in range(cols):
            x1, x2 = xs[c], xs[c + 1]
            patch = gray[y1:y2, x1:x2]
            area = max(1, (y2 - y1) * (x2 - x1))
            e0 = int(e0_map[y1:y2, x1:x2].sum(dtype=np.int64))
            e1 = int(e1_map[y1:y2, x1:x2].sum(dtype=np.int64))
            e0x = int(e0_x_map[y1:y2, x1:x2].sum(dtype=np.int64))
            e1x = int(e1_x_map[y1:y2, x1:x2].sum(dtype=np.int64))
            e0y = int(e0_y_map[y1:y2, x1:x2].sum(dtype=np.int64))
            e1y = int(e1_y_map[y1:y2, x1:x2].sum(dtype=np.int64))
            epp = float(e0) / float(area)

            p05, p50, p95, clip250, bright235 = _hist_quantiles(patch)
            contrast = p95 - p05

            if epp >= min_energy_per_px and e0 > 0:
                q_val: Optional[float] = 1.0 - float(e1) / float(e0)
                q_supported.append(q_val)
            else:
                q_val = None
                low_energy_cells += 1

            qx = (1.0 - float(e1x) / float(e0x)) if (float(e0x) / area >= min_energy_per_px * 0.4 and e0x > 0) else None
            qy = (1.0 - float(e1y) / float(e0y)) if (float(e0y) / area >= min_energy_per_px * 0.4 and e0y > 0) else None
            if qx is not None:
                q_x_supported.append(qx)
            if qy is not None:
                q_y_supported.append(qy)

            if contrast < 35.0:
                low_contrast_cells += 1
            if clip250 >= 0.08:
                clipped_cells += 1
            if clip250 > max_cell_clip250:
                max_cell_clip250 = clip250

            # Bright low-detail washout indicator (glare/overexposure without assuming p50+45)
            # High clipped/bright fraction paired with collapsed gradient energy relative to document
            rel_e = epp / max(global_energy_per_px, 1.0)
            bright_loss = bright235 * max(0.0, 1.0 - min(1.0, rel_e / 0.35))
            if bright_loss > max_cell_bright_loss:
                max_cell_bright_loss = bright_loss

            cells.append({
                "row": r,
                "col": c,
                "energy_per_px": round(epp, 1),
                "q_reblur": round(q_val, 4) if q_val is not None else None,
                "q_x": round(qx, 4) if qx is not None else None,
                "q_y": round(qy, 4) if qy is not None else None,
                "p50": round(p50, 1),
                "contrast": round(contrast, 1),
                "clip250": round(clip250, 4),
                "bright235": round(bright235, 4),
                "bright_loss": round(bright_loss, 4),
            })

    q_sorted = sorted(q_supported)
    support = len(q_sorted)
    q_median = round(float(np.median(q_sorted)), 4) if support > 0 else None
    q_p25 = round(float(np.percentile(q_sorted, 25)), 4) if support > 0 else None
    q_min = round(q_sorted[0], 4) if support > 0 else None
    q_worst2_mean = (
        round(float(np.mean(q_sorted[:2])), 4) if support >= 2 else q_min
    )

    # Anisotropy between X and Y sharpness (diagnostic for directional motion blur)
    dir_gap: Optional[float] = None
    q_min_axis: Optional[float] = None
    if q_x_supported and q_y_supported:
        med_qx = float(np.median(q_x_supported))
        med_qy = float(np.median(q_y_supported))
        dir_gap = round(abs(med_qx - med_qy), 4)
        q_min_axis = round(min(med_qx, med_qy), 4)

    return {
        "valid": True,
        "grid": [cols, rows],
        "total_cells": cols * rows,
        "support_cells": support,
        "low_energy_cells": low_energy_cells,
        "low_contrast_cells": low_contrast_cells,
        "clipped_cells": clipped_cells,
        "global_energy_per_px": round(global_energy_per_px, 1),
        "global_q_reblur": global_q_reblur,
        "q_reblur_median": q_median,
        "q_reblur_p25": q_p25,
        "q_reblur_worst2": q_worst2_mean,
        "q_reblur_min": q_min,
        "q_dir_gap": dir_gap,
        "q_min_axis": q_min_axis,
        "max_cell_clip250": round(max_cell_clip250, 4),
        "max_cell_bright_loss": round(max_cell_bright_loss, 4),
        "cells": cells,
    }


def _doctype_family(doc_type: Optional[str]) -> Optional[str]:
    if not doc_type:
        return None
    u = doc_type.upper()
    if "INTPASSPORTADDR" in u or "DLBACK" in u or "STSBACK" in u:
        return None
    for fam in REQUIRED_FIELDS_BY_FAMILY:
        if u.startswith(fam):
            return fam
    return None


def evaluate_field_crops_quality(
    field_crops: Mapping[str, Sequence[np.ndarray]],
    *,
    doc_type: Optional[str] = None,
    min_energy_per_px: float = 150.0,
) -> Dict[str, Any]:
    """Layer 2 quality check on the **actual OCR input field crops** (post-TextFields).

    Measures per-field Reblur sharpness, contrast, clipping, and OCR-input crop height,
    plus missing required fields for the detected document family.
    """
    per_field: Dict[str, Dict[str, Any]] = {}
    worst_q: Optional[float] = None
    worst_q_field: Optional[str] = None
    max_clip: float = 0.0
    max_clip_field: Optional[str] = None
    low_detail_fields: List[str] = []

    for label, crops in field_crops.items():
        qs: List[float] = []
        epps: List[float] = []
        contrasts: List[float] = []
        clips: List[float] = []
        heights: List[int] = []
        for crop in crops:
            g = to_gray_u8(crop)
            if g is None or g.shape[0] < 5 or g.shape[1] < 5:
                continue
            heights.append(int(g.shape[0]))
            soft = binomial_blur_5x5_u8(g)
            gx, gy = sobel3x3_i32(g)
            sx, sy = sobel3x3_i32(soft)
            e0 = int((gx.astype(np.int64) ** 2 + gy.astype(np.int64) ** 2).sum())
            e1 = int((sx.astype(np.int64) ** 2 + sy.astype(np.int64) ** 2).sum())
            epp = float(e0) / float(max(1, g.size))
            epps.append(epp)
            if epp >= min_energy_per_px and e0 > 0:
                qs.append(1.0 - float(e1) / float(e0))
            p05, _p50, p95, clip250, _b235 = _hist_quantiles(g)
            contrasts.append(p95 - p05)
            clips.append(clip250)

        if not heights:
            continue
        f_q = round(min(qs), 4) if qs else None
        f_epp = round(min(epps), 1)
        f_contrast = round(min(contrasts), 1)
        f_clip = round(max(clips), 4)
        f_h = min(heights)
        per_field[label] = {
            "q_reblur": f_q,
            "energy_per_px": f_epp,
            "contrast": f_contrast,
            "clip250": f_clip,
            "min_height_px": f_h,
            "support": len(qs),
        }
        if f_q is not None and (worst_q is None or f_q < worst_q):
            worst_q = f_q
            worst_q_field = label
        if f_clip > max_clip:
            max_clip = f_clip
            max_clip_field = label
        if f_q is None or f_contrast < 25.0:
            low_detail_fields.append(label)

    fam = _doctype_family(doc_type)
    required = REQUIRED_FIELDS_BY_FAMILY.get(fam, ()) if fam else ()
    present = set(per_field.keys())
    missing_required = [f for f in required if f not in present]

    return {
        "fields": per_field,
        "worst_q_reblur": worst_q,
        "worst_q_field": worst_q_field,
        "max_field_clip250": round(max_clip, 4),
        "max_clip_field": max_clip_field,
        "low_detail_fields": low_detail_fields,
        "missing_required": missing_required,
    }
