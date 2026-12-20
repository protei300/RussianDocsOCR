"""Layer B document suitability quality gate.

Evaluates the cropped/rectified document (never the raw background frame)
after ``DocumentDetector``, ``DocTypeAngles``, ``Quality`` and ``Borders``,
and before ``Fields`` / ``Words`` / ``OCR``.

Thresholds are empirically calibrated on 297 real documents (``samples/``,
``Passports_Damir``, real migration cards, ``INTPASSPORTADDR`` issue #27) plus
432 controlled synthetic degradation runs (2026-11-24 measurement):

* **Reject-level rules** (5 visual rules + ``low_doc_conf < 0.35``):
  combined false-reject rate ``2/283 (0.71 %)`` on readable real documents
  (``0/148`` on perfect-OCR documents) and ``122/127 (96.1 %)`` recall on
  failing synthetic degradations (``exact < 0.5``).
* **Warn-only rules** (``glare``, ``extreme_perspective``, plus earlier
  advisory thresholds for size/blur/photometry/confidence): surface actionable
  hints without blocking OCR.
* **Info-only rules** (``doc_clipped``): reported with ``severity='info'`` and
  never elevate ``status`` to ``'warn'`` or ``'reject'`` because tight-cropped
  scans routinely touch the frame border (21.9 % of readable real documents).

In ``mode='warn'`` (default) the gate computes and attaches ``quality_gate``
while allowing the pipeline to continue through OCR. In ``mode='reject'`` the
pipeline stops before ``Fields`` / ``OCR`` whenever ``status == 'reject'`` and
sets ``stopped=True``. In ``mode='off'`` the gate is skipped completely.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..pipeline_modules.doc_detector.image_transformation import extract_quad, order_points
from .quality_physics import compute_early_quality_physics

VALID_QUALITY_GATE_MODES: Tuple[str, ...] = ("off", "warn", "reject")
DEFAULT_QUALITY_GATE_MODE: str = "warn"


@dataclass(frozen=True)
class QualityGateThresholds:
    """Calibrated thresholds for Layer B document quality evaluation."""

    # Document size in original-frame pixels (before pipeline resize)
    doc_min_side_reject: float = 250.0
    doc_max_side_reject: float = 350.0
    doc_min_side_warn: float = 380.0
    doc_max_side_warn: float = 550.0

    # Blur & glare: primary detector is QualityNet v2 (0.82 MB aspect-preserving ONNX,
    # 0/217 FRR, 3.7% clean warn, 97.2% severe OCR-failure recall, 87.3% partial recall).
    # Deterministic 12-cell Reblur physics + Laplacian serves as automatic fallback when
    # QualityNet weights are not loaded (e.g. older weight sets or synthetic unit tests).
    qn_blur_reject: float = 0.58
    qn_blur_warn: float = 0.22
    qn_blur_p90_warn: float = 0.32
    qn_glare_warn: float = 0.72
    qn_glare_max_warn: float = 0.82
    # Localized field-aware & specular-spot glare thresholds (calibrated on samples/ + Passports_Damir)
    qn_field_glare_warn: float = 0.48
    field_clip248_warn: float = 0.25
    field_clip_white_paper_median_guard: float = 215.0
    specular_spot_min_gray: float = 235.0
    specular_spot_median_delta: float = 35.0
    specular_spot_frac_warn: float = 0.003
    specular_spot_diff_warn: float = 45.0
    specular_spot_qn_warn: float = 0.45
    missing_field_spot_frac_warn: float = 0.002
    missing_field_spot_diff_warn: float = 30.0
    missing_field_inner_qn_warn: float = 0.45

    reblur_median_reject: float = 0.28
    reblur_median_warn: float = 0.37
    reblur_worst2_warn: float = 0.25
    reblur_worst2_min_support: int = 4
    reblur_dir_gap_reject: float = 0.20
    reblur_dir_gap_warn: float = 0.145
    reblur_min_support_reject: int = 2
    blur_lap_reject: float = 10.0
    blur_lap_warn: float = 25.0
    blur_lap_min_std: float = 12.0
    # Legacy thresholds retained on dataclass for backward compatibility (diagnostic only)
    blur_coef_reject: float = 0.20
    blur_coef_warn: float = 0.50

    # Photometry on inner 94% of rectified document grayscale (0..255)
    dark_median_reject: float = 40.0
    dark_p95_reject: float = 65.0
    dark_median_warn: float = 85.0
    dark_p95_warn: float = 110.0

    bright250_frac_reject: float = 0.75
    bright_dyn_range_reject: float = 40.0
    bright250_frac_warn: float = 0.65
    bright_dyn_range_warn: float = 65.0

    low_contrast_dyn_reject: float = 35.0
    low_contrast_std_reject: float = 12.0
    low_contrast_dyn_warn: float = 50.0
    low_contrast_std_warn: float = 16.0

    # Document type confidence
    doc_conf_reject: float = 0.35
    doc_conf_warn: float = 0.75

    # Glare (warn-only; deterministic local cell clipping on non-white-paper docs + bright washout)
    glare_cell_clip_warn: float = 0.38
    glare_white_paper_median_guard: float = 215.0
    glare_bright_loss_warn: float = 0.15
    # Legacy neural threshold retained for backward compatibility (diagnostic only)
    glare_coef_warn: float = 0.07

    # Perspective distortion of Borders quad (warn-only)
    persp_angle_dev_warn: float = 15.0
    persp_opp_edge_ratio_warn: float = 1.35

    # Edge clipping tolerance on original frame (info-only)
    clipped_tol_px: float = 2.0


DEFAULT_THRESHOLDS = QualityGateThresholds()


def normalize_quality_gate_mode(mode: Optional[str]) -> str:
    """Validate and normalize a quality-gate mode string."""
    if mode is None:
        return DEFAULT_QUALITY_GATE_MODE
    norm = str(mode).strip().lower()
    if norm not in VALID_QUALITY_GATE_MODES:
        raise ValueError(
            f"quality_gate must be one of {VALID_QUALITY_GATE_MODES}, got {mode!r}"
        )
    return norm


def _quad_perspective_metrics(quad: np.ndarray) -> Tuple[float, float]:
    """Return ``(max_angle_dev_deg, max_opposite_edge_ratio)`` for an ordered (4, 2) quad."""
    q = order_points(np.asarray(quad, dtype=np.float32).reshape(4, 2)).astype(np.float64)
    edges = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    eps = 1e-6
    r02 = max(edges[0] / max(edges[2], eps), edges[2] / max(edges[0], eps))
    r13 = max(edges[1] / max(edges[3], eps), edges[3] / max(edges[1], eps))
    opp_edge_ratio = max(r02, r13)

    max_angle_dev = 0.0
    for i in range(4):
        u = q[(i - 1) % 4] - q[i]
        v = q[(i + 1) % 4] - q[i]
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu < eps or nv < eps:
            angle = 0.0
        else:
            cos_a = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
            angle = math.degrees(math.acos(cos_a))
        max_angle_dev = max(max_angle_dev, abs(angle - 90.0))

    return max_angle_dev, opp_edge_ratio


def _clipped_edges_count(quad: np.ndarray, fw: int, fh: int, tol_px: float) -> int:
    """Count full quad edges whose endpoints both lie within ``tol_px`` of the same border."""
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    if len(pts) != 4:
        return 0
    n_edges = 0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        same_border = (
            (x1 <= tol_px and x2 <= tol_px)
            or (y1 <= tol_px and y2 <= tol_px)
            or ((fw - x1) <= tol_px and (fw - x2) <= tol_px)
            or ((fh - y1) <= tol_px and (fh - y2) <= tol_px)
        )
        if same_border:
            n_edges += 1
    return n_edges


def _u8_hist_stats(gray_u8: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Exact ``(p5, p50, p95, std, bright250_frac)`` from a single 256-bin histogram."""
    n_px = int(gray_u8.size)
    hist = cv2.calcHist([gray_u8], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    cdf = np.cumsum(hist, dtype=np.int64)

    def _pct(q: float) -> float:
        pos = (q / 100.0) * (n_px - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        v_lo = int(np.searchsorted(cdf, lo + 1, side="left"))
        if hi == lo:
            return float(v_lo)
        v_hi = int(np.searchsorted(cdf, hi + 1, side="left"))
        return v_lo + (pos - lo) * (v_hi - v_lo)

    p5, p50, p95 = _pct(5.0), _pct(50.0), _pct(95.0)
    bins = np.arange(256, dtype=np.float64)
    mean_v = float(np.dot(hist, bins)) / n_px
    var_v = max(0.0, float(np.dot(hist, bins * bins)) / n_px - mean_v * mean_v)
    std_v = math.sqrt(var_v)
    bright250 = float(hist[250:].sum()) / n_px
    return p5, p50, p95, std_v, bright250


def compute_document_photometry(doc_img: Optional[np.ndarray]) -> Dict[str, float]:
    """Compute inner-94 % grayscale photometry and normalized Laplacian sharpness."""
    if doc_img is None or doc_img.size == 0 or doc_img.ndim < 2:
        return {}
    if doc_img.ndim == 2:
        gray = doc_img
    elif doc_img.shape[2] == 4:
        gray = cv2.cvtColor(doc_img, cv2.COLOR_RGBA2GRAY)
    elif doc_img.shape[2] == 1:
        gray = doc_img[:, :, 0]
    else:
        gray = cv2.cvtColor(doc_img, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape[:2]
    mh, mw = (int(h * 0.03), int(w * 0.03)) if (h > 40 and w > 40) else (0, 0)
    inner = gray[mh : h - mh, mw : w - mw] if (mh > 0 and mw > 0) else gray
    if inner.size == 0:
        inner = gray

    if inner.dtype == np.uint8:
        p5, p50, p95, std_v, bright250 = _u8_hist_stats(inner)
    else:
        p5, p50, p95 = [float(x) for x in np.percentile(inner, [5, 50, 95])]
        std_v = float(inner.std())
        bright250 = float((inner >= 250).mean())

    ih, iw = inner.shape[:2]
    scale1000 = 1000.0 / max(ih, iw, 1)
    nw = max(2, int(round(iw * scale1000)))
    nh = max(2, int(round(ih * scale1000)))
    interp = cv2.INTER_AREA if scale1000 < 1.0 else cv2.INTER_LINEAR
    g1000 = cv2.resize(inner, (nw, nh), interpolation=interp)
    lap_norm1000 = float(cv2.Laplacian(g1000, cv2.CV_64F).var())

    return {
        "photo_median": round(p50, 2),
        "photo_p5": round(p5, 2),
        "photo_p95": round(p95, 2),
        "photo_dyn_range": round(p95 - p5, 2),
        "photo_std": round(std_v, 2),
        "photo_bright250_frac": round(bright250, 4),
        "lap_var_norm1000": round(lap_norm1000, 2),
    }


def _extract_quads(
    segm: Optional[Sequence[Any]],
    pre_borders_geom: Any = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return ``(quads_rot, quads_orig)`` ordered 4-point quads from Borders contours."""
    quads_rot: List[np.ndarray] = []
    quads_orig: List[np.ndarray] = []
    if not segm:
        return quads_rot, quads_orig
    for contour in segm:
        if contour is None or len(contour) < 4:
            continue
        q = extract_quad(contour)
        if q is None:
            continue
        q_ord = order_points(q)
        quads_rot.append(q_ord)
        if pre_borders_geom is not None:
            q_o = pre_borders_geom.to_input(q_ord)
            if q_o is not None:
                quads_orig.append(order_points(q_o))
    return quads_rot, quads_orig


def _reason(code: str, severity: str, value: float | int, threshold: float | int) -> Dict[str, Any]:
    val: float | int = int(value) if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else round(float(value), 4)
    thr: float | int = int(threshold) if isinstance(threshold, (int, np.integer)) and not isinstance(threshold, bool) else round(float(threshold), 4)
    return {
        "code": code,
        "severity": severity,
        "value": val,
        "threshold": thr,
    }


def evaluate_quality_gate(
    *,
    doc_img: Optional[np.ndarray],
    frame_shape: Optional[Tuple[int, int]] = None,
    document_box: Optional[Sequence[float]] = None,
    segm: Optional[Sequence[Any]] = None,
    pre_borders_geom: Any = None,
    doc_conf: Optional[float] = None,
    quality_scores: Optional[Dict[str, float]] = None,
    quality_net: Optional[Dict[str, Any]] = None,
    mode: str = DEFAULT_QUALITY_GATE_MODE,
    thresholds: QualityGateThresholds = DEFAULT_THRESHOLDS,
) -> Dict[str, Any]:
    """Evaluate Layer B suitability signals for one document.

    Args:
        doc_img: Rectified (or rotated) RGB document image.
        frame_shape: ``(height, width)`` of the original input frame before resize.
        document_box: ``[x1, y1, x2, y2]`` of the detected document on the input frame,
            or ``None`` when whole-frame fallback was used.
        segm: Raw ``DocDetector['segm']`` contours on the pre-borders rotated image.
        pre_borders_geom: ``Chain`` geometry mapping pre-borders rotated coordinates
            back to the input frame.
        doc_conf: Metric classifier confidence (``Quality['DocConf']``).
        quality_scores: Numeric model scores (``Blur``, ``Glare``) from ``QualityScores``.
        mode: ``'warn'`` or ``'reject'`` (``'off'`` should skip calling this).
        thresholds: Threshold configuration.

    Returns:
        Structured verdict dict: ``status`` (``'pass' | 'warn' | 'reject'``),
        ``mode``, ``stopped`` (``True`` only when ``mode == 'reject'`` and
        ``status == 'reject'``), ``reasons``, and ``metrics``.
    """
    norm_mode = normalize_quality_gate_mode(mode)
    scores = quality_scores or {}
    blur_coef = float(scores["Blur"]) if scores.get("Blur") is not None else None
    glare_coef = float(scores["Glare"]) if scores.get("Glare") is not None else None
    doc_conf_f = float(doc_conf) if doc_conf is not None else None

    quads_rot, quads_orig = _extract_quads(segm, pre_borders_geom)

    # 1. Effective document dimensions in original-frame pixels (before resize)
    doc_w: Optional[float] = None
    doc_h: Optional[float] = None
    if document_box is not None and len(document_box) == 4:
        x1, y1, x2, y2 = [float(v) for v in document_box]
        doc_w = max(0.0, x2 - x1)
        doc_h = max(0.0, y2 - y1)
    elif quads_orig:
        all_pts = np.vstack(quads_orig)
        doc_w = float(all_pts[:, 0].max() - all_pts[:, 0].min())
        doc_h = float(all_pts[:, 1].max() - all_pts[:, 1].min())
    elif frame_shape is not None and len(frame_shape) >= 2:
        doc_h, doc_w = float(frame_shape[0]), float(frame_shape[1])
    elif doc_img is not None and doc_img.ndim >= 2:
        doc_h, doc_w = float(doc_img.shape[0]), float(doc_img.shape[1])

    doc_min_side = round(min(doc_w, doc_h), 1) if (doc_w is not None and doc_h is not None) else None
    doc_max_side = round(max(doc_w, doc_h), 1) if (doc_w is not None and doc_h is not None) else None

    # 2. Perspective metrics from Borders quads
    persp_quads = quads_orig if quads_orig else quads_rot
    persp_max_angle_dev: Optional[float] = None
    persp_opp_edge_ratio: Optional[float] = None
    if persp_quads:
        pms = [_quad_perspective_metrics(q) for q in persp_quads]
        persp_max_angle_dev = round(max(a for a, _ in pms), 2)
        persp_opp_edge_ratio = round(max(r for _, r in pms), 4)

    # 3. Clipped edges on original frame (info-only)
    clipped_edges: Optional[int] = None
    if quads_orig and frame_shape is not None and len(frame_shape) >= 2:
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        if fh > 0 and fw > 0:
            clipped_edges = sum(
                _clipped_edges_count(q, fw, fh, thresholds.clipped_tol_px)
                for q in quads_orig
            )

    # 4. Photometry + QualityNet v2 (primary) or 12-cell Reblur physics (fallback)
    photo = compute_document_photometry(doc_img)
    use_qn = bool(quality_net and quality_net.get("valid"))
    phys = {} if use_qn else compute_early_quality_physics(doc_img)

    metrics: Dict[str, Any] = {
        "doc_min_side": doc_min_side,
        "doc_max_side": doc_max_side,
        "doc_conf": round(doc_conf_f, 4) if doc_conf_f is not None else None,
        "blur_source": "quality_net" if use_qn else "physics",
        "qn_blur_risk": quality_net.get("blur_risk") if use_qn else None,
        "qn_blur_p90": quality_net.get("blur_p90") if use_qn else None,
        "qn_glare_risk": quality_net.get("glare_risk") if use_qn else None,
        "qn_glare_max": quality_net.get("glare_max") if use_qn else None,
        "qn_info_cells": quality_net.get("info_cells") if use_qn else None,
        "blur_coef": round(blur_coef, 4) if blur_coef is not None else None,
        "glare_coef": round(glare_coef, 4) if glare_coef is not None else None,
        "lap_var_norm1000": photo.get("lap_var_norm1000"),
        "q_reblur_median": phys.get("q_reblur_median"),
        "q_reblur_worst2": phys.get("q_reblur_worst2"),
        "q_dir_gap": phys.get("q_dir_gap"),
        "support_cells": phys.get("support_cells"),
        "low_energy_cells": phys.get("low_energy_cells"),
        "max_cell_clip250": phys.get("max_cell_clip250"),
        "max_cell_bright_loss": phys.get("max_cell_bright_loss"),
        "photo_median": photo.get("photo_median"),
        "photo_p95": photo.get("photo_p95"),
        "photo_std": photo.get("photo_std"),
        "photo_dyn_range": photo.get("photo_dyn_range"),
        "photo_bright250_frac": photo.get("photo_bright250_frac"),
        "persp_max_angle_dev": persp_max_angle_dev,
        "persp_opp_edge_ratio": persp_opp_edge_ratio,
        "quad_clipped_edges": clipped_edges,
    }

    reasons: List[Dict[str, Any]] = []

    # --- Rule 1: doc_too_small ---
    if doc_min_side is not None and doc_max_side is not None:
        if doc_min_side < thresholds.doc_min_side_reject:
            reasons.append(_reason("doc_too_small", "reject", doc_min_side, thresholds.doc_min_side_reject))
        elif doc_max_side < thresholds.doc_max_side_reject:
            reasons.append(_reason("doc_too_small", "reject", doc_max_side, thresholds.doc_max_side_reject))
        elif doc_min_side < thresholds.doc_min_side_warn:
            reasons.append(_reason("doc_too_small", "warn", doc_min_side, thresholds.doc_min_side_warn))
        elif doc_max_side < thresholds.doc_max_side_warn:
            reasons.append(_reason("doc_too_small", "warn", doc_max_side, thresholds.doc_max_side_warn))

    # --- Rule 2: blur (QualityNet v2 primary; deterministic 12-cell Reblur + Laplacian fallback) ---
    lap = photo.get("lap_var_norm1000")
    p_std = photo.get("photo_std")
    if use_qn:
        qn_br = float(quality_net["blur_risk"])
        qn_bp90 = float(quality_net["blur_p90"])
        if qn_br >= thresholds.qn_blur_reject:
            reasons.append(_reason("blur", "reject", qn_br, thresholds.qn_blur_reject))
        elif qn_br >= thresholds.qn_blur_warn:
            reasons.append(_reason("blur", "warn", qn_br, thresholds.qn_blur_warn))
        elif qn_bp90 >= thresholds.qn_blur_p90_warn:
            reasons.append(_reason("blur", "warn", qn_bp90, thresholds.qn_blur_p90_warn))
    else:
        lap_reliable = lap is not None and p_std is not None and p_std >= thresholds.blur_lap_min_std
        q_med = phys.get("q_reblur_median")
        q_w2 = phys.get("q_reblur_worst2")
        q_dir = phys.get("q_dir_gap")
        sup = int(phys.get("support_cells") or 0)
        phys_valid = bool(phys.get("valid"))

        if q_med is not None and q_med < thresholds.reblur_median_reject:
            reasons.append(_reason("blur", "reject", q_med, thresholds.reblur_median_reject))
        elif q_dir is not None and q_dir >= thresholds.reblur_dir_gap_reject:
            reasons.append(_reason("blur", "reject", q_dir, thresholds.reblur_dir_gap_reject))
        elif lap_reliable and lap < thresholds.blur_lap_reject:
            reasons.append(_reason("blur", "reject", lap, thresholds.blur_lap_reject))
        elif phys_valid and sup <= thresholds.reblur_min_support_reject:
            reasons.append(_reason("blur", "reject", sup, thresholds.reblur_min_support_reject))
        elif q_med is not None and q_med < thresholds.reblur_median_warn:
            reasons.append(_reason("blur", "warn", q_med, thresholds.reblur_median_warn))
        elif q_w2 is not None and sup >= thresholds.reblur_worst2_min_support and q_w2 < thresholds.reblur_worst2_warn:
            reasons.append(_reason("blur", "warn", q_w2, thresholds.reblur_worst2_warn))
        elif q_dir is not None and q_dir >= thresholds.reblur_dir_gap_warn:
            reasons.append(_reason("blur", "warn", q_dir, thresholds.reblur_dir_gap_warn))
        elif lap_reliable and lap < thresholds.blur_lap_warn:
            reasons.append(_reason("blur", "warn", lap, thresholds.blur_lap_warn))

    # --- Rule 3: too_dark ---
    p_med = photo.get("photo_median")
    p_95 = photo.get("photo_p95")
    if p_med is not None and p_95 is not None:
        if p_med < thresholds.dark_median_reject and p_95 < thresholds.dark_p95_reject:
            reasons.append(_reason("too_dark", "reject", p_med, thresholds.dark_median_reject))
        elif p_med < thresholds.dark_median_warn:
            reasons.append(_reason("too_dark", "warn", p_med, thresholds.dark_median_warn))
        elif p_95 < thresholds.dark_p95_warn:
            reasons.append(_reason("too_dark", "warn", p_95, thresholds.dark_p95_warn))

    # --- Rule 4: too_bright (gated by dynamic range to protect white-paper scans) ---
    b250 = photo.get("photo_bright250_frac")
    dyn = photo.get("photo_dyn_range")
    if b250 is not None and dyn is not None:
        if b250 > thresholds.bright250_frac_reject and dyn < thresholds.bright_dyn_range_reject:
            reasons.append(_reason("too_bright", "reject", b250, thresholds.bright250_frac_reject))
        elif b250 > thresholds.bright250_frac_warn and dyn < thresholds.bright_dyn_range_warn:
            reasons.append(_reason("too_bright", "warn", b250, thresholds.bright250_frac_warn))

    # --- Rule 5: low_contrast ---
    if dyn is not None and p_std is not None:
        if dyn < thresholds.low_contrast_dyn_reject:
            reasons.append(_reason("low_contrast", "reject", dyn, thresholds.low_contrast_dyn_reject))
        elif p_std < thresholds.low_contrast_std_reject:
            reasons.append(_reason("low_contrast", "reject", p_std, thresholds.low_contrast_std_reject))
        elif dyn < thresholds.low_contrast_dyn_warn:
            reasons.append(_reason("low_contrast", "warn", dyn, thresholds.low_contrast_dyn_warn))
        elif p_std < thresholds.low_contrast_std_warn:
            reasons.append(_reason("low_contrast", "warn", p_std, thresholds.low_contrast_std_warn))

    # --- Rule 6: low_doc_conf (reject < 0.35, warn < 0.75) ---
    if doc_conf_f is not None:
        if doc_conf_f < thresholds.doc_conf_reject:
            reasons.append(_reason("low_doc_conf", "reject", doc_conf_f, thresholds.doc_conf_reject))
        elif doc_conf_f < thresholds.doc_conf_warn:
            reasons.append(_reason("low_doc_conf", "warn", doc_conf_f, thresholds.doc_conf_warn))

    # --- Rule 7: glare (warn-only; QualityNet v2 primary, localized clipping fallback) ---
    if use_qn:
        qn_gr = float(quality_net["glare_risk"])
        qn_gmax = float(quality_net["glare_max"])
        if qn_gr >= thresholds.qn_glare_warn:
            reasons.append(_reason("glare", "warn", qn_gr, thresholds.qn_glare_warn))
        elif qn_gmax >= thresholds.qn_glare_max_warn:
            reasons.append(_reason("glare", "warn", qn_gmax, thresholds.qn_glare_max_warn))
    else:
        m_clip = phys.get("max_cell_clip250")
        m_bloss = phys.get("max_cell_bright_loss")
        if (
            p_med is not None
            and p_med < thresholds.glare_white_paper_median_guard
            and m_clip is not None
            and m_clip >= thresholds.glare_cell_clip_warn
        ):
            reasons.append(_reason("glare", "warn", m_clip, thresholds.glare_cell_clip_warn))
        elif m_bloss is not None and m_bloss >= thresholds.glare_bright_loss_warn:
            reasons.append(_reason("glare", "warn", m_bloss, thresholds.glare_bright_loss_warn))

    # --- Rule 8: extreme_perspective (warn-only) ---
    if persp_max_angle_dev is not None and persp_max_angle_dev > thresholds.persp_angle_dev_warn:
        reasons.append(_reason("extreme_perspective", "warn", persp_max_angle_dev, thresholds.persp_angle_dev_warn))
    elif persp_opp_edge_ratio is not None and persp_opp_edge_ratio > thresholds.persp_opp_edge_ratio_warn:
        reasons.append(_reason("extreme_perspective", "warn", persp_opp_edge_ratio, thresholds.persp_opp_edge_ratio_warn))

    # --- Rule 9: doc_clipped (info-only, never elevates status to warn/reject) ---
    if clipped_edges is not None and clipped_edges > 0:
        reasons.append(_reason("doc_clipped", "info", clipped_edges, 1))

    # Determine overall status (only 'reject' and 'warn' severities elevate status)
    severities = {r["severity"] for r in reasons}
    if "reject" in severities:
        status = "reject"
    elif "warn" in severities:
        status = "warn"
    else:
        status = "pass"

    return {
        "status": status,
        "mode": norm_mode,
        "stopped": bool(norm_mode == "reject" and status == "reject"),
        "reasons": reasons,
        "metrics": metrics,
    }


NON_TEXT_FIELD_LABELS = frozenset({"Face", "Signature", "Stamp", "CoatOfArms"})
SPECULAR_EXCLUDE_LABELS = frozenset({"Face", "CoatOfArms", "Stamp"})

# Core identifying fields expected on clean full-document scans. If one disappears
# alongside a localized specular hotspot or inner QualityNet glare peak, it is a
# strong indicator that glare erased the field before TextFieldsDetector could see it.
REQUIRED_FIELDS_BY_PREFIX: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("INTPASSPORT_", ("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number")),
    ("EXTPASSPORT", ("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number")),
    ("DL_", ("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number")),
    ("SNILS_", ("Last_name_ru", "First_name_ru", "Licence_number")),
    ("STS_", ("Licence_number", "Reg_number")),
)


def _required_fields_for_doctype(doc_type: Optional[str]) -> Tuple[str, ...]:
    if not doc_type:
        return ()
    dt = str(doc_type)
    if dt.startswith("INTPASSPORTADDR"):
        return ()
    for prefix, fields in REQUIRED_FIELDS_BY_PREFIX:
        if dt.startswith(prefix):
            return fields
    return ()


def _hist_median_u8(values: np.ndarray) -> float:
    """Exact median of a non-empty uint8 1D array using a 256-bin histogram (O(N), zero sort)."""
    n = int(values.size)
    if n == 0:
        return 0.0
    hist = np.bincount(values, minlength=256)
    half_lo = (n - 1) // 2
    half_hi = n // 2
    acc = 0
    v_lo = 0
    v_hi = 0
    found_lo = False
    for b in range(256):
        acc += int(hist[b])
        if not found_lo and acc > half_lo:
            v_lo = b
            found_lo = True
        if acc > half_hi:
            v_hi = b
            break
    return 0.5 * (v_lo + v_hi)


def apply_field_glare_check(
    gate_result: Optional[Dict[str, Any]],
    doc_img: Optional[np.ndarray],
    text_bboxes: Optional[Sequence[Sequence[Any]]],
    *,
    glare_map: Optional[np.ndarray] = None,
    doc_type: Optional[str] = None,
    thresholds: QualityGateThresholds = DEFAULT_THRESHOLDS,
) -> Optional[Dict[str, Any]]:
    """Project localized glare signals onto text fields and detect field-erasing specular spots.

    Runs after TextFieldsDetector without extra model calls:
    1. Projects the 32x32 QualityNet glare map (``>= 0.48``) and full-res saturation
       (``gray >= 248``, ``>= 0.25`` when ``photo_median < 215``) onto detected text boxes.
    2. Detects connected specular hotspots (``gray >= max(235, photo_median + 35)``) inside
       the inner document area (excluding outer 5% border and Face/CoatOfArms/Stamp):
       - Strong hotspot confirmed by QualityNet (``frac >= 0.003``, ``diff >= 45``, ``qn >= 0.45``)
         warns even when glare erased a field completely so no text box was detected.
       - Missing required field for ``doc_type`` combined with either a localized hotspot
         (``frac >= 0.002``, ``diff >= 30``) or inner QualityNet glare peak (``>= 0.45``)
         warns and reports the missing field(s) in ``glare_missing_fields``.
    """
    if gate_result is None or doc_img is None or not isinstance(doc_img, np.ndarray):
        return gate_result
    if doc_img.size == 0 or doc_img.ndim < 2:
        return gate_result

    h, w = int(doc_img.shape[0]), int(doc_img.shape[1])
    if h <= 0 or w <= 0:
        return gate_result

    bboxes = text_bboxes or ()
    metrics = gate_result.get("metrics") or {}
    p_med = metrics.get("photo_median")
    allow_clip = p_med is not None and float(p_med) < thresholds.field_clip_white_paper_median_guard

    gray = None
    if allow_clip:
        if doc_img.ndim == 2:
            gray = doc_img
        elif doc_img.shape[2] == 1:
            gray = doc_img[:, :, 0]
        elif doc_img.shape[2] == 4:
            gray = cv2.cvtColor(doc_img, cv2.COLOR_RGBA2GRAY)
        else:
            gray = cv2.cvtColor(doc_img, cv2.COLOR_RGB2GRAY)
    gmap = None
    if glare_map is not None:
        arr = np.asarray(glare_map, dtype=np.float32)
        if arr.shape == (32, 32):
            gmap = arr

    scale = min(1.0, 512.0 / float(max(h, w)))
    max_field_qn = 0.0
    max_field_clip = 0.0
    glared_fields: List[str] = []
    seen_fields: set[str] = set()
    detected_labels: set[str] = set()
    excluded_rects: List[Tuple[int, int, int, int]] = []

    for row in bboxes:
        if len(row) < 7:
            continue
        label = str(row[6])
        if not label:
            continue
        detected_labels.add(label)

        x1_f, y1_f, x2_f, y2_f = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if x2_f <= x1_f or y2_f <= y1_f:
            continue

        if label in SPECULAR_EXCLUDE_LABELS:
            ex1 = max(0, min(w - 1, int(round(x1_f))))
            ey1 = max(0, min(h - 1, int(round(y1_f))))
            ex2 = max(ex1 + 1, min(w, int(round(x2_f))))
            ey2 = max(ey1 + 1, min(h, int(round(y2_f))))
            excluded_rects.append((ex1, ey1, ex2, ey2))

        if label in NON_TEXT_FIELD_LABELS:
            continue

        qn_val = 0.0
        if gmap is not None:
            gx1 = max(0, min(31, int(math.floor(x1_f * scale / 16.0))))
            gy1 = max(0, min(31, int(math.floor(y1_f * scale / 16.0))))
            gx2 = max(gx1, min(31, int(math.floor(max(x1_f, x2_f - 1e-3) * scale / 16.0))))
            gy2 = max(gy1, min(31, int(math.floor(max(y1_f, y2_f - 1e-3) * scale / 16.0))))
            qn_val = float(gmap[gy1 : gy2 + 1, gx1 : gx2 + 1].max())
            if qn_val > max_field_qn:
                max_field_qn = qn_val

        clip_val = 0.0
        if gray is not None:
            ix1 = max(0, min(w - 1, int(round(x1_f))))
            iy1 = max(0, min(h - 1, int(round(y1_f))))
            ix2 = max(ix1 + 1, min(w, int(round(x2_f))))
            iy2 = max(iy1 + 1, min(h, int(round(y2_f))))
            patch = gray[iy1:iy2, ix1:ix2]
            if patch.size > 0:
                clip_val = float((patch >= 248).mean())
                if clip_val > max_field_clip:
                    max_field_clip = clip_val

        if qn_val >= thresholds.qn_field_glare_warn or clip_val >= thresholds.field_clip248_warn:
            if label not in seen_fields:
                seen_fields.add(label)
                glared_fields.append(label)

    # --- Step 2: Box-independent specular hotspot & inner QualityNet glare peak ---
    spot_frac = 0.0
    spot_qn = 0.0
    spot_diff = 0.0
    if gray is not None and p_med is not None:
        my = max(1, int(round(h * 0.05)))
        mx = max(1, int(round(w * 0.05)))
        if h > 2 * my and w > 2 * mx:
            sat_thr = max(
                thresholds.specular_spot_min_gray,
                float(p_med) + thresholds.specular_spot_median_delta,
            )
            sat = (gray >= sat_thr).astype(np.uint8)
            sat[:my, :] = 0
            sat[h - my :, :] = 0
            sat[:, :mx] = 0
            sat[:, w - mx :] = 0
            for ex1, ey1, ex2, ey2 in excluded_rects:
                sat[ey1:ey2, ex1:ex2] = 0

            n_labels, _, stats, _ = cv2.connectedComponentsWithStats(sat, connectivity=8)
            doc_area = float(h * w)
            best_idx = -1
            best_area = 0
            for i in range(1, int(n_labels)):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area > best_area:
                    best_area = area
                    best_idx = i
            if best_idx > 0 and best_area > 0:
                spot_frac = float(best_area) / doc_area
                bx = int(stats[best_idx, cv2.CC_STAT_LEFT])
                by = int(stats[best_idx, cv2.CC_STAT_TOP])
                bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
                if gmap is not None:
                    gx1 = max(0, min(31, int(math.floor(bx * scale / 16.0))))
                    gy1 = max(0, min(31, int(math.floor(by * scale / 16.0))))
                    gx2 = max(gx1, min(31, int(math.floor(max(bx, bx + bw - 1) * scale / 16.0))))
                    gy2 = max(gy1, min(31, int(math.floor(max(by, by + bh - 1) * scale / 16.0))))
                    spot_qn = float(gmap[gy1 : gy2 + 1, gx1 : gx2 + 1].max())
                px1 = max(0, bx - bw)
                py1 = max(0, by - bh)
                px2 = min(w, bx + 2 * bw)
                py2 = min(h, by + 2 * bh)
                ring_gray = gray[py1:py2, px1:px2]
                ring_sat = sat[py1:py2, px1:px2]
                bg = ring_gray[ring_sat == 0]
                fg_patch = gray[by : by + bh, bx : bx + bw]
                fg_mask = sat[by : by + bh, bx : bx + bw]
                fg = fg_patch[fg_mask > 0]
                if bg.size > 0 and fg.size > 0:
                    spot_diff = float(fg.mean()) - _hist_median_u8(bg)

    inner_qn_max = 0.0
    if gmap is not None:
        vh = min(32, max(1, int(round(h * scale / 16.0))))
        vw = min(32, max(1, int(round(w * scale / 16.0))))
        y0, y1 = (1, vh - 1) if vh >= 6 else (0, vh)
        x0, x1 = (1, vw - 1) if vw >= 6 else (0, vw)
        for gy in range(y0, y1):
            cy_doc = (gy + 0.5) * 16.0 / scale
            for gx in range(x0, x1):
                cx_doc = (gx + 0.5) * 16.0 / scale
                if any(ex1 <= cx_doc <= ex2 and ey1 <= cy_doc <= ey2 for ex1, ey1, ex2, ey2 in excluded_rects):
                    continue
                v = float(gmap[gy, gx])
                if v > inner_qn_max:
                    inner_qn_max = v

    # --- Step 3: Missing required fields check ---
    req_fields = _required_fields_for_doctype(doc_type)
    missing_req = [f for f in req_fields if f not in detected_labels] if req_fields else []

    strong_spot_warn = (
        spot_frac >= thresholds.specular_spot_frac_warn
        and spot_diff >= thresholds.specular_spot_diff_warn
        and spot_qn >= thresholds.specular_spot_qn_warn
    )
    missing_field_glare_warn = bool(missing_req) and (
        (
            spot_frac >= thresholds.missing_field_spot_frac_warn
            and spot_diff >= thresholds.missing_field_spot_diff_warn
        )
        or inner_qn_max >= thresholds.missing_field_inner_qn_warn
    )
    glare_missing_fields = list(missing_req) if missing_field_glare_warn else []

    metrics["field_glare_max"] = round(max_field_qn, 4) if gmap is not None else None
    metrics["field_clip248_max"] = round(max_field_clip, 4) if gray is not None else None
    metrics["glared_fields"] = glared_fields
    metrics["specular_spot_frac"] = round(spot_frac, 5) if gray is not None else None
    metrics["specular_spot_qn"] = round(spot_qn, 4) if (gray is not None and gmap is not None) else None
    metrics["specular_spot_diff"] = round(spot_diff, 1) if gray is not None else None
    metrics["inner_glare_max"] = round(inner_qn_max, 4) if gmap is not None else None
    metrics["glare_missing_fields"] = glare_missing_fields

    if glared_fields or strong_spot_warn or missing_field_glare_warn:
        reasons = gate_result.get("reasons") or []
        has_glare = any(r.get("code") == "glare" for r in reasons)
        if not has_glare:
            if glared_fields:
                if max_field_clip >= thresholds.field_clip248_warn and max_field_qn < thresholds.qn_field_glare_warn:
                    reasons.append(_reason("glare", "warn", max_field_clip, thresholds.field_clip248_warn))
                else:
                    reasons.append(_reason("glare", "warn", max_field_qn, thresholds.qn_field_glare_warn))
            elif strong_spot_warn:
                reasons.append(_reason("glare", "warn", spot_qn, thresholds.specular_spot_qn_warn))
            elif inner_qn_max >= thresholds.missing_field_inner_qn_warn:
                reasons.append(_reason("glare", "warn", inner_qn_max, thresholds.missing_field_inner_qn_warn))
            else:
                reasons.append(_reason("glare", "warn", spot_frac, thresholds.missing_field_spot_frac_warn))
            gate_result["reasons"] = reasons
        if gate_result.get("status") == "pass":
            gate_result["status"] = "warn"

    return gate_result
