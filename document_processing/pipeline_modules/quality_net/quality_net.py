"""Compact aspect-preserving multi-head QualityNet v2 (0.82 MB FP32 ONNX).

Evaluates the cropped/rectified document image (RGB uint8) for optical blur
(defocus, directional motion at any angle, uneven DoF, ISP-sharpened blur) and
specular glare (both clipped flash reflections and unclipped window veil),
strictly without upscaling small documents or squashing aspect ratios.

Contract (shared identically across Python, Go, .NET, Kotlin/JVM, Android):
  * Input ``input``: ``float32 [1, 3, 512, 512]`` RGB in ``[0, 1]``.
    Resize with ``INTER_AREA`` only when ``max(h, w) > 512``, preserving aspect
    ratio; place at top-left ``[0:nh, 0:nw]`` of a zero-filled ``512x512`` canvas.
  * Output ``spatial_map``: ``float32 [1, 3, 32, 32]`` sigmoid channels
    ``[info_mask, blur_map, glare_map]``.
  * Output ``global_risk``: ``float32 [1, 2]`` sigmoid ``[blur_risk, glare_risk]``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from ...config import resolve_model_dir

QUALITY_NET_INPUT_SIZE: int = 512
QUALITY_NET_GRID_SIZE: int = 32
QUALITY_NET_INFO_CELL_MIN: float = 0.18


def preprocess_quality_net(doc_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Aspect-preserving ``512x512`` preprocessing without upscaling.

    Args:
        doc_img: Document image (RGB uint8, grayscale, or RGBA).

    Returns:
        ``(tensor, valid_grid)`` where ``tensor`` is contiguous ``float32``
        ``(1, 3, 512, 512)`` RGB in ``[0, 1]`` and ``valid_grid`` is a boolean
        ``(32, 32)`` mask covering the non-padded document area.
    """
    if doc_img.ndim == 2:
        rgb = cv2.cvtColor(doc_img, cv2.COLOR_GRAY2RGB)
    elif doc_img.shape[2] == 4:
        rgb = cv2.cvtColor(doc_img, cv2.COLOR_RGBA2RGB)
    elif doc_img.shape[2] == 1:
        rgb = cv2.cvtColor(doc_img[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        rgb = doc_img

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    h, w = rgb.shape[:2]
    m = max(h, w)
    if m > QUALITY_NET_INPUT_SIZE:
        scale = float(QUALITY_NET_INPUT_SIZE) / float(m)
        nw = max(2, int(round(w * scale)))
        nh = max(2, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nh, nw = h, w
        resized = rgb

    canvas = np.zeros((QUALITY_NET_INPUT_SIZE, QUALITY_NET_INPUT_SIZE, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized

    valid = np.zeros((QUALITY_NET_GRID_SIZE, QUALITY_NET_GRID_SIZE), dtype=bool)
    vh = max(1, min(QUALITY_NET_GRID_SIZE, (nh + 8) // 16))
    vw = max(1, min(QUALITY_NET_GRID_SIZE, (nw + 8) // 16))
    valid[:vh, :vw] = True

    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
    return tensor, valid


def summarize_quality_net_outputs(
    spatial_map: np.ndarray,
    global_risk: np.ndarray,
    valid_grid: np.ndarray,
    *,
    include_maps: bool = False,
) -> Dict[str, Any]:
    """Summarize raw ONNX tensors into calibrated scalar quality metrics."""
    info = spatial_map[0, 0]
    bmap = spatial_map[0, 1]
    gmap = spatial_map[0, 2]

    v_info = valid_grid & (info >= QUALITY_NET_INFO_CELL_MIN)
    if int(v_info.sum()) < 4:
        v_info = valid_grid

    b_vals = bmap[v_info]
    g_vals = gmap[v_info]
    out: Dict[str, Any] = {
        "valid": True,
        "blur_risk": round(float(global_risk[0, 0]), 4),
        "glare_risk": round(float(global_risk[0, 1]), 4),
        "blur_p50": round(float(np.median(b_vals)), 4),
        "blur_p90": round(float(np.percentile(b_vals, 90)), 4),
        "glare_max": round(float(g_vals.max()), 4),
        "glare_p95": round(float(np.percentile(g_vals, 95)), 4),
        "info_cells": int(v_info.sum()),
    }
    if include_maps:
        out["_glare_map"] = np.asarray(gmap, dtype=np.float32).copy()
    return out


class QualityNet:
    """ONNX Runtime wrapper for QualityNet v2 document blur & glare assessment."""

    model_name: str = "QualityNet"

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        device: str = "cpu",
        verbose: bool = False,
        intra_op_num_threads: Optional[int] = 2,
    ) -> None:
        if model_path is None:
            model_dir = resolve_model_dir("QualityNet")
            model_path = model_dir / "ONNX" / "model.onnx"
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        if verbose:
            print(f"[*] Loading model {self.model_name}!")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if device != "gpu" and intra_op_num_threads is not None:
            so.intra_op_num_threads = int(intra_op_num_threads)
            so.inter_op_num_threads = 1

        providers = ["CPUExecutionProvider"]
        if device == "gpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=providers)
        self._input_name = self.session.get_inputs()[0].name

    def predict(
        self,
        doc_img: Optional[np.ndarray],
        *,
        include_maps: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate rectified RGB document image for blur and glare."""
        if doc_img is None or not isinstance(doc_img, np.ndarray) or doc_img.size == 0 or doc_img.ndim < 2:
            return {"valid": False}
        tensor, valid = preprocess_quality_net(doc_img)
        spatial_map, global_risk = self.session.run(None, {self._input_name: tensor})
        return summarize_quality_net_outputs(
            spatial_map, global_risk, valid, include_maps=include_maps
        )
