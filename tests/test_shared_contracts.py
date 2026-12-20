"""Shared cross-language numeric contracts and adversarial image format torture tests.

Verifies two orthogonal properties without PII:
1. Numeric contract parity against ``conformance/contracts/laplacian_photometry.json``
   (the exact same JSON contract read by Go, .NET, and Kotlin/JVM ports).
2. Adversarial image format torture matrix (RGBA 4-ch, Grayscale 1-ch, EXIF
   orientations 3/6/8 via real Pillow/OpenCV decode, odd dimensions 13x17, tiny
   12x12, corrupt JPEG bytes) through production entrypoints.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from document_processing.pipeline.input_guard import validate_encoded_header
from document_processing.pipeline.pipeline import Pipeline
from document_processing.pipeline.quality_gate import (
    compute_document_photometry,
    evaluate_quality_gate,
)
from document_processing.pipeline_modules.quality_net import preprocess_quality_net

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "conformance" / "contracts" / "laplacian_photometry.json"


def _load_contract() -> dict:
    assert CONTRACT_PATH.is_file(), f"Missing shared contract file: {CONTRACT_PATH}"
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_shared_laplacian_and_photometry_contract():
    contract = _load_contract()
    cases = contract["cases"]
    assert len(cases) >= 6, "Expected at least 6 diagnostic contract cases"
    tol = contract["tolerances"]

    for case in cases:
        h, w = int(case["height"]), int(case["width"])
        rgb = np.array(case["rgb_flat"], dtype=np.uint8).reshape(h, w, 3)

        # 1. Raw 3x3 REFLECT_101 Laplacian variance on BT.601 grayscale
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        raw_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        assert raw_lap == pytest.approx(
            case["expected_raw_laplacian_var"], abs=tol["raw_laplacian_var_abs"]
        ), f"{case['id']}: raw_lap={raw_lap} != {case['expected_raw_laplacian_var']}"

        # 2. Independent mathematical properties (catch common reference errors too!)
        props = case.get("math_properties") or {}
        if "raw_laplacian_var_exact" in props:
            assert raw_lap == pytest.approx(props["raw_laplacian_var_exact"], abs=1e-5)

        # 3. Full document photometry contract
        got = compute_document_photometry(rgb)
        exp = case["expected_photometry"]
        for key in ("photo_median", "photo_p5", "photo_p95", "photo_dyn_range", "photo_std"):
            assert got[key] == pytest.approx(exp[key], abs=tol["photo_scalar_abs"]), (
                f"{case['id']} {key}: got {got[key]} != {exp[key]}"
            )
        assert got["photo_bright250_frac"] == pytest.approx(
            exp["photo_bright250_frac"], abs=tol["photo_bright250_abs"]
        )
        assert got["lap_var_norm1000"] == pytest.approx(
            exp["lap_var_norm1000"], rel=tol["lap_var_norm1000_rel"], abs=1e-3
        )


def test_asymmetric_rgb_contract_catches_rgb_bgr_swap():
    """Negative control (Exam #4): swapping RGB -> BGR must fail the asymmetric RGB contract."""
    contract = _load_contract()
    asym = next(c for c in contract["cases"] if c["id"] == "asymmetric_rgb_13x17")
    rgb = np.array(asym["rgb_flat"], dtype=np.uint8).reshape(asym["height"], asym["width"], 3)
    bgr = rgb[:, :, ::-1].copy()

    got_rgb = compute_document_photometry(rgb)
    got_bgr = compute_document_photometry(bgr)
    assert abs(got_rgb["photo_median"] - got_bgr["photo_median"]) > 5.0, (
        "Diagnostic asymmetric RGB image failed to distinguish RGB vs BGR luma"
    )


def test_adversarial_image_channels_and_dimensions_torture():
    """Historical Bug #2 guard: RGBA (4-ch), grayscale (1-ch), odd/tiny shapes never crash."""
    base_rgb = np.full((600, 800, 3), 210, dtype=np.uint8)
    for y in range(60, 540, 40):
        cv2.rectangle(base_rgb, (60, y), (740, y + 14), (30, 30, 30), -1)

    # 4-channel RGBA with opaque alpha (metamorphic equivalence vs RGB!)
    rgba_opaque = np.dstack([base_rgb, np.full((600, 800), 255, dtype=np.uint8)])
    # 4-channel RGBA with partial transparency
    rgba_semi = np.dstack([base_rgb, np.full((600, 800), 128, dtype=np.uint8)])
    # 1-channel grayscale (2D and 3D HxWx1)
    gray_2d = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    gray_3d = gray_2d[:, :, None]
    # Odd dimensions & tiny image
    odd_rgb = base_rgb[:13, :17].copy()
    tiny_rgb = base_rgb[:12, :12].copy()

    photo_rgb = compute_document_photometry(base_rgb)
    photo_rgba = compute_document_photometry(rgba_opaque)
    assert photo_rgba == photo_rgb, "Opaque alpha must preserve exact photometry vs RGB"

    for label, arr in [
        ("rgba_opaque", rgba_opaque),
        ("rgba_semi", rgba_semi),
        ("gray_2d", gray_2d),
        ("gray_3d", gray_3d),
        ("odd_13x17", odd_rgb),
        ("tiny_12x12", tiny_rgb),
    ]:
        gate = evaluate_quality_gate(doc_img=arr, doc_conf=0.95, mode="warn")
        assert gate["status"] in ("pass", "warn", "reject"), f"{label}: invalid status"
        tensor, valid = preprocess_quality_net(arr)
        assert tensor.shape == (1, 3, 512, 512), f"{label}: bad tensor shape {tensor.shape}"
        assert valid.shape == (32, 32) and int(valid.sum()) >= 1, f"{label}: empty valid grid"
        assert np.isfinite(tensor).all(), f"{label}: non-finite values in QualityNet tensor"


def _inject_exif_orientation(jpeg_bytes: bytes, orientation: int) -> bytes:
    """Inject a minimal valid EXIF APP1 segment with Orientation tag (0x0112)."""
    assert jpeg_bytes[:2] == b"\xff\xd8"
    # Little-endian TIFF header + 1 IFD0 entry (Tag 0x0112, SHORT=3, Count=1, Value=orientation)
    tiff = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x0112, 3, 1, orientation)
        + struct.pack("<I", 0)
    )
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return jpeg_bytes[:2] + app1 + jpeg_bytes[2:]


def test_exif_orientations_and_corrupt_bytes_through_real_decoder(tmp_path):
    """Real encoded EXIF JPEG (orientations 1, 3, 6, 8) and corrupt bytes through Pipeline._load_image."""
    # Asymmetric corner marker image (180w x 120h):
    # Top-left=Red, Top-right=Green, Bottom-left=Blue, Bottom-right=Yellow
    img = np.zeros((120, 180, 3), dtype=np.uint8)
    img[:40, :60] = [255, 0, 0]
    img[:40, 120:] = [0, 255, 0]
    img[80:, :60] = [0, 0, 255]
    img[80:, 120:] = [255, 255, 0]
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    base_jpeg = enc.tobytes()

    # Minimal Pipeline stub to invoke the real _load_image implementation without loading weights
    class _StubResults:
        def __init__(self):
            self._meta_results = {}

    pipe = object.__new__(Pipeline)
    pipe.results = _StubResults()

    # Orientation 6 (Rotate 90 CW) and 8 (Rotate 270 CW) swap W and H on decode;
    # Orientation 3 (Rotate 180) keeps W and H but moves Red from top-left to bottom-right.
    expected_shapes = {1: (120, 180, 3), 3: (120, 180, 3), 6: (180, 120, 3), 8: (180, 120, 3)}
    for orient, exp_shape in expected_shapes.items():
        p = tmp_path / f"exif_{orient}.jpg"
        raw = _inject_exif_orientation(base_jpeg, orient)
        p.write_bytes(raw)

        header_dims = validate_encoded_header(raw)
        assert header_dims == (180, 120), f"orient={orient}: raw header dims {header_dims}"

        decoded = pipe._load_image(p)
        assert decoded.shape == exp_shape, f"orient={orient}: decoded shape {decoded.shape} != {exp_shape}"
        # Verify Red marker moved according to EXIF orientation (not silently ignored!)
        if orient == 1:
            assert int(decoded[10, 10, 0]) > 200 and int(decoded[10, 10, 1]) < 40
        elif orient == 3:
            assert int(decoded[-10, -10, 0]) > 200 and int(decoded[-10, -10, 1]) < 40
        elif orient == 6:
            # Top-left (Red) rotates 90 CW -> top-right
            assert int(decoded[10, -10, 0]) > 200 and int(decoded[10, -10, 1]) < 40
        elif orient == 8:
            # Top-left (Red) rotates 270 CW -> bottom-left
            assert int(decoded[-10, 10, 0]) > 200 and int(decoded[-10, 10, 1]) < 40

    # Corrupt / truncated JPEG and empty bytes must fail cleanly with ValueError
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF_CORRUPT")
    with pytest.raises(ValueError, match="Could not decode image"):
        pipe._load_image(corrupt_path)

    empty_path = tmp_path / "empty.jpg"
    empty_path.write_bytes(b"")
    with pytest.raises(ValueError, match="Could not decode image"):
        pipe._load_image(empty_path)
