"""Regression tests for Wave 1A performance optimizations:
1. Exact integer histogram photometry in check_grayscale_copy & compute_document_photometry.
2. Shared 28-tile preparation & lazy RGB->BGR conversion in Blur/Glare QualityChecker.
3. Transparent thread-safe lazy loading of rare Pipeline routes.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from document_processing.authenticity.visual import check_grayscale_copy
from document_processing.pipeline.pipeline import Pipeline
from document_processing.pipeline.quality_gate import compute_document_photometry
from document_processing.pipeline_modules.blur_detector.quality import (
    QualityChecker as BlurQualityChecker,
    prepare_quality_tiles,
)
from document_processing.pipeline_modules.glare_detector.quality import (
    QualityChecker as GlareQualityChecker,
)


def _reference_grayscale_stats(canvas: np.ndarray) -> tuple[float, float]:
    h, w = canvas.shape[:2]
    crop = canvas[int(h * 0.05):int(h * 0.95), int(w * 0.05):int(w * 0.95)]
    if crop.size == 0:
        crop = canvas
    cf = crop.astype(np.float32)
    p90 = float(np.percentile(cf.max(axis=2) - cf.min(axis=2), 90))
    med = np.median(cf.reshape(-1, 3), axis=0)
    cast = med - float(np.mean(med))
    centered = cf - cast[None, None, :]
    rel_p90 = float(np.percentile(centered.max(axis=2) - centered.min(axis=2), 90))
    return round(p90, 2), round(rel_p90, 2)


@pytest.mark.parametrize('shape', [(60, 60, 3), (61, 59, 3), (120, 121, 3)])
def test_grayscale_histogram_matches_float_percentile_exact(shape):
    rng = np.random.default_rng(100 + shape[0])
    # Random full-color image + even-pixel half-integer median edge case
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    ref_p90, ref_rel = _reference_grayscale_stats(img)
    got = check_grayscale_copy(img)['detail']
    assert abs(got['chroma_p90'] - ref_p90) <= 1e-6
    assert abs(got['rel_chroma_p90'] - ref_rel) <= 0.01

    # Explicitly construct half-integer channel medians (50% at 100, 50% at 101)
    h, w = 80, 80
    half = np.zeros((h, w, 3), dtype=np.uint8)
    half[:h // 2] = (100, 110, 120)
    half[h // 2:] = (101, 111, 121)
    ref_p90_h, ref_rel_h = _reference_grayscale_stats(half)
    got_h = check_grayscale_copy(half)['detail']
    assert got_h['chroma_p90'] == ref_p90_h
    assert got_h['rel_chroma_p90'] == ref_rel_h


@pytest.mark.parametrize('shape', [(80, 80, 3), (81, 79, 3)])
def test_photometry_histogram_matches_numpy_exact(shape):
    rng = np.random.default_rng(200 + shape[0])
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    mh, mw = int(h * 0.03), int(w * 0.03)
    inner = gray[mh:h - mh, mw:w - mw]
    p5, p50, p95 = [float(x) for x in np.percentile(inner, [5, 50, 95])]

    got = compute_document_photometry(img)
    assert got['photo_p5'] == round(p5, 2)
    assert got['photo_median'] == round(p50, 2)
    assert got['photo_p95'] == round(p95, 2)
    assert got['photo_std'] == round(float(inner.std()), 2)
    assert got['photo_bright250_frac'] == round(float((inner >= 250).mean()), 4)


def test_prepare_quality_tiles_matches_loop_bit_exact():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(600, 900, 3), dtype=np.uint8)
    batch, coords, tested_rgb = prepare_quality_tiles(img, canvas_size=(7, 4), window_size=128)
    assert batch.shape == (28, 128, 128, 3)
    assert batch.flags['C_CONTIGUOUS']

    ref_rgb = cv2.cvtColor(cv2.resize(img, (7 * 128, 4 * 128)), cv2.COLOR_BGR2RGB)
    assert np.array_equal(tested_rgb, ref_rgb)
    idx = 0
    for xs in range(7):
        for ys in range(4):
            x, y = xs * 128, ys * 128
            assert coords[idx] == ((x, y), (x + 128, y + 128))
            assert np.array_equal(batch[idx], ref_rgb[y:y + 128, x:x + 128])
            idx += 1


def test_quality_checker_precomputed_and_lazy_bgr_annotation():
    rng = np.random.default_rng(9)
    img = rng.integers(0, 256, size=(300, 500, 3), dtype=np.uint8)

    class _FakeModel:
        def __init__(self, label, score):
            self.preprocessings = [SimpleNamespace(image_size=(128, 128, 3), padding_size=(0, 0))]
            self.inference_model = SimpleNamespace(
                predict=lambda tensors: [np.full((len(tensors[0]), 1), score, dtype=np.float32)]
            )
            self.postprocessings = [lambda row: (label, float(row.ravel()[0]))]

    for checker_cls, lbl, score in (
        (BlurQualityChecker, 'NonBlur', 0.99),
        (GlareQualityChecker, 'NO', 0.10),
    ):
        m = _FakeModel(lbl, score)
        c1 = checker_cls(m, (7, 4))
        q1 = c1.check_image_quality(img)
        ann = c1.annotate_image(img, reuse=True)
        assert ann.shape == (512, 896, 3)

        batch, coords, _ = prepare_quality_tiles(img)
        c2 = checker_cls(m, (7, 4))
        q2 = c2.check_image_quality(None, precomputed_tiles=(batch, coords))
        assert q1 == q2


def test_lazy_module_property_thread_safe_and_stub_compatible():
    # Stub created via Pipeline.__new__ (no __init__) supports read & write
    stub = Pipeline.__new__(Pipeline)
    assert stub.address_lines is None
    assert stub.migration_fields is None
    assert stub._has_page_registrar() is False
    stub.address_lines = 'mock_addr'
    assert stub.address_lines == 'mock_addr'

    # Lazy factory runs strictly once even under concurrent access
    calls = []
    p = Pipeline.__new__(Pipeline)
    p._lazy_lock = threading.Lock()
    p._lazy_factories = {'address_lines': lambda: (calls.append(1), 'loaded')[1]}

    results = []
    threads = [threading.Thread(target=lambda: results.append(p.address_lines)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(calls) == 1
    assert results == ['loaded'] * 8
