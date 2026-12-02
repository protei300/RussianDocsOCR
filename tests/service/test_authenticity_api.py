"""Service-layer tests for Stage 1 authenticity: viewmodel, HTTP routes and memory wipe."""
from __future__ import annotations

import contextlib
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from document_processing.pipeline.results import PipelineResults


def _sharp_doc_png() -> bytes:
    img = np.full((300, 400, 3), 215, dtype=np.uint8)
    for y in range(40, 260, 36):
        for x in range(40, 350, 42):
            cv2.rectangle(img, (x, y), (x + 20, y + 12), (35, 35, 35), -1)
    cv2.rectangle(img, (20, 20), (380, 280), (35, 35, 35), 3)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_build_viewmodel_preserves_14_keys_and_adds_json_safe_authenticity():
    from service.ml import transform

    res = PipelineResults()
    res._meta_results["DocType"] = "INTPASSPORT_2011"
    res._meta_results["Quality"] = {
        "DocConf": 0.99, "Glare": "good", "Blur": "good",
        "PrintSpoofing": "REAL", "LCDSpoofing": "REAL",
    }
    res._meta_results["Authenticity"] = {
        "status": "review",
        "doc_type": "INTPASSPORT_2011",
        "checks": {
            "spread_numbers_match": {
                "status": "warn",
                "reason": "расхождение в 1 цифре",
                "score": np.float64(0.91234),
                "detail": {"hamming": np.int64(1), "page2": "1821759688"},
            },
            "series_region_okato": {"status": "ok"},
        },
    }

    res._meta_results["Barcode"] = {
        "format": "PDF417",
        "encoding": "b64_utf8_pipe",
        "byte_length": np.int64(118),
        "parsed": {"licence_number_digits": "9914174662", "categories": ["B", "M"]},
        "position": [[np.int64(10), np.int64(20)], [10, 100], [50, 100], [50, 20]],
    }

    vm_default = transform.build_viewmodel(res, device="cpu")
    assert "authenticity" not in vm_default
    assert "barcode" not in vm_default
    assert len(vm_default) == 14

    vm_with_auth = transform.build_viewmodel(res, device="cpu", include_authenticity=True)
    assert "authenticity" in vm_with_auth
    assert "barcode" in vm_with_auth
    assert vm_with_auth["barcode"]["format"] == "PDF417"
    assert vm_with_auth["barcode"]["byte_length"] == 118
    assert vm_with_auth["barcode"]["parsed"]["licence_number_digits"] == "9914174662"
    auth = vm_with_auth["authenticity"]
    assert auth["status"] == "review"
    assert auth["doc_type"] == "INTPASSPORT_2011"
    assert auth["checks"]["spread_numbers_match"]["detail"]["hamming"] == 1
    assert auth["checks"]["spread_numbers_match"]["score"] == 0.9123
    json.dumps(vm_with_auth)


def test_recognize_and_documents_endpoints_surface_authenticity(app_factory, monkeypatch):
    from service.core.database import get_store
    from service.ml import runtime
    from service.repositories import documents as doc_repo
    from service.repositories import recognitions

    recognitions.reset_for_tests()
    seen: dict[str, object] = {}

    def fake_recognise_image(rgb, *, docconf, img_size, with_canvas, lease_timeout,
                             quality_gate="warn", authenticity="warn"):
        seen["authenticity"] = authenticity
        auth_payload = None if authenticity == "off" else {
            "status": "clean",
            "doc_type": "INTPASSPORT_2011",
            "checks": {"series_region_okato": {"status": "ok"}},
        }
        return {
            "doc_type": "INTPASSPORT_2011",
            "doc_type_base": "INTPASSPORT",
            "doc_type_era": "2011",
            "recognised": True,
            "device": "cpu",
            "canvas": {"width": 400, "height": 300, "is_fallback": False},
            "coord_space": "canvas",
            "coord_space_note": "",
            "boxes": [],
            "fields": [],
            "ocr": {},
            "quality": {"DocConf": 0.95},
            "quality_gate": {"status": "pass", "mode": quality_gate, "stopped": False, "reasons": [], "metrics": {}},
            "authenticity": auth_payload,
            "barcode": None if authenticity == "off" else {
                "format": "PDF417",
                "encoding": "b64_utf8_pipe",
                "parsed": {"licence_number_digits": "9914174662"},
            },
            "address": None,
            "timings": {"total": 0.1},
        }, None

    monkeypatch.setattr(runtime, "recognise_image", fake_recognise_image)
    app = app_factory("pin", PROCESSING_MODE="stored")
    img_bytes = _sharp_doc_png()

    with TestClient(app) as client:
        token = client.post("/api/v1/auth/pin-login", json={"pin": "1234"}).json()["access_token"]
        auth_hdr = {"Authorization": f"Bearer {token}"}
        r_default = client.post("/api/v1/recognize", content=img_bytes,
                                headers={**auth_hdr, "Content-Type": "image/png"})
        assert r_default.status_code == 200
        assert seen["authenticity"] == "warn"
        body = r_default.json()
        assert body["authenticity"]["status"] == "clean"
        assert body["authenticity"]["checks"]["series_region_okato"]["status"] == "ok"
        assert body["barcode"]["format"] == "PDF417"

        r_off = client.post("/api/v1/recognize?authenticity=off", content=img_bytes,
                            headers={**auth_hdr, "Content-Type": "image/png"})
        assert r_off.status_code == 200
        assert seen["authenticity"] == "off"
        assert r_off.json()["authenticity"] is None
        assert r_off.json()["barcode"] is None

        r_bad = client.post("/api/v1/recognize?authenticity=bogus", content=img_bytes,
                            headers={**auth_hdr, "Content-Type": "image/png"})
        assert r_bad.status_code == 400

        db = get_store()
        doc_id = doc_repo.reserve_id(db)
        rec = doc_repo.create(
            db, doc_id=doc_id, filename="sample.png",
            content_type="image/png", size_bytes=len(img_bytes),
            original_ext=".png", original_w=400, original_h=300,
            search_text="sample.png",
        )
        doc_repo.save_result(
            db, rec,
            payload={
                "doc_type": "INTPASSPORT_2011", "recognised": True,
                "ocr": {}, "fields": [], "quality": {"DocConf": 0.95},
                "authenticity": body["authenticity"],
                "barcode": body["barcode"],
                "canvas": {"width": 400, "height": 300, "is_fallback": False},
            },
            search_text="sample.png intpassport_2011",
            processing_ms=42,
        )
        r_doc = client.get(f"/api/v1/documents/{rec.id}", headers=auth_hdr)
        assert r_doc.status_code == 200
        assert r_doc.json()["authenticity"]["status"] == "clean"
        assert r_doc.json()["barcode"]["format"] == "PDF417"


def test_recognise_image_wipes_spread_licence_candidates(monkeypatch):
    """In-memory recognition must zero secondary vertical number crops on pipeline."""
    from service.ml import runtime

    crop = np.full((24, 90, 3), 177, dtype=np.uint8)

    class _FakePipeline:
        device = "cpu"

        def process_img(self, rgb, **kwargs):
            self._spread_licence_candidates = [{"patch": crop, "is_primary": False}]
            res = PipelineResults()
            res._meta_results["DocType"] = "INTPASSPORT_2011"
            res._meta_results["Quality"] = {"DocConf": 0.99}
            res._meta_results["Authenticity"] = {
                "status": "clean", "doc_type": "INTPASSPORT_2011", "checks": {},
            }
            self.results = res
            return res

    fake = _FakePipeline()

    @contextlib.contextmanager
    def _lease(timeout=5.0):
        yield fake

    monkeypatch.setattr(runtime, "lease_pipeline", _lease)
    rgb = np.full((300, 400, 3), 200, dtype=np.uint8)
    payload, png = runtime.recognise_image(rgb, with_canvas=False)
    assert png is None
    assert payload["authenticity"]["status"] == "clean"
    assert fake._spread_licence_candidates is None
    assert int(crop.max()) == 0


def test_build_viewmodel_avoids_meta_results_deepcopy_and_sanitizes_json():
    """P0: build_viewmodel must not call results.meta_results (20 MB unwiped pixel deepcopy)."""
    from service.ml import transform

    class _NoDeepcopyResults(PipelineResults):
        @property
        def meta_results(self):  # pragma: no cover - must never be invoked
            raise AssertionError("build_viewmodel called meta_results deepcopy!")

    res = _NoDeepcopyResults()
    res._meta_results["DocType"] = "INTPASSPORT_2011"
    res._meta_results["OCR"] = {"Last_name_ru": None, "First_name_ru": "ИВАН\x00"}
    res._meta_results["Quality"] = {"DocConf": 0.99, "FlagBool": True}
    res._meta_results["Authenticity"] = {
        "status": "review",
        "doc_type": "INTPASSPORT_2011",
        "checks": {"x": {"status": "warn", "reason": "bad\x00byte" + "a" * 20000}},
    }

    vm = transform.build_viewmodel(res, device="cpu", include_authenticity=True)
    assert vm["ocr"]["Last_name_ru"] == ""
    assert "\x00" not in vm["ocr"]["First_name_ru"]
    assert vm["quality"]["FlagBool"] is True
    reason = vm["authenticity"]["checks"]["x"]["reason"]
    assert "\x00" not in reason
    assert len(reason) <= 16384
    json.dumps(vm, allow_nan=False)


def test_recognise_image_wipes_all_scratch_buffers_and_canvas(monkeypatch):
    """P0: in-memory recognition zeroes _date_lines/_field_lines/_mrz_zone and encodes canvas cleanly."""
    from service.ml import runtime

    date_patch = np.full((20, 60, 3), 123, dtype=np.uint8)
    mrz_patch = np.full((30, 80, 3), 211, dtype=np.uint8)
    canvas = np.full((120, 160, 3), 180, dtype=np.uint8)

    class _FakePipeline:
        device = "cpu"

        def process_img(self, rgb, **kwargs):
            self._date_lines = [date_patch]
            self._mrz_zone = mrz_patch
            res = PipelineResults()
            res._meta_results["DocType"] = "INTPASSPORT_2011"
            res._meta_results["DocDetector"] = {"warped_img": canvas}
            res._meta_results["Quality"] = {"DocConf": 0.99}
            self.results = res
            return res

    fake = _FakePipeline()

    @contextlib.contextmanager
    def _lease(timeout=5.0):
        yield fake

    monkeypatch.setattr(runtime, "lease_pipeline", _lease)
    rgb = np.full((120, 160, 3), 200, dtype=np.uint8)
    payload, png = runtime.recognise_image(rgb, with_canvas=True)
    assert isinstance(png, bytearray)
    assert len(png) > 0
    assert payload["recognised"] is True
    assert fake._date_lines is None
    assert fake._mrz_zone is None
    assert int(date_patch.max()) == 0
    assert int(mrz_patch.max()) == 0
    assert int(canvas.max()) == 0


def test_n6_n11_transform_inf_bbox_np_bool_and_registration_multi_doc_wipe():
    """Round-6 N6 & N11: inf bbox does not crash _int, np.bool_ preserved, multi-doc cut wipes all results."""
    from service.ml import transform
    from service.ml.registration.page import RegistrationReader

    res = PipelineResults()
    res._meta_results["DocType"] = "INTPASSPORT_2011"
    res._meta_results["TextFieldsDetector"] = {
        "bbox": [[float("inf"), 10, 50, float("nan"), 0.9, 0, "Last_name_ru"]],
    }
    res._meta_results["Quality"] = {"DocConf": 0.99, "Blur": np.bool_(True)}
    vm = transform.build_viewmodel(res, device="cpu", include_authenticity=True)
    assert vm["boxes"][0]["x1"] is None
    assert vm["boxes"][0]["y2"] is None
    assert vm["quality"]["Blur"] is True
    json.dumps(vm, allow_nan=False)

    # N11: RegistrationReader.cut zeroes arrays on ALL PipelineResults in multiple_documents frame
    arr0 = np.full((40, 40, 3), 210, dtype=np.uint8)
    arr1 = np.full((40, 40, 3), 190, dtype=np.uint8)
    r0, r1 = PipelineResults(), PipelineResults()
    r0._meta_results["DocType"] = "INTPASSPORTADDR_ALL"
    r0._meta_results["DocDetector"] = {"warped_img": arr0}
    r1._meta_results["DocType"] = "INTPASSPORT_2011"
    r1._meta_results["DocDetector"] = {"warped_img": arr1}

    class _FakePipe:
        def process_frame(self, *args, **kwargs):
            self.results = r1
            return [r0, r1]

    out = RegistrationReader().cut(_FakePipe(), np.zeros((40, 40, 3), dtype=np.uint8))
    assert out["decision"] == "multiple_documents"
    assert int(arr0.max()) == 0
    assert int(arr1.max()) == 0


def test_settings_schema_includes_authenticity_mode():
    import pytest
    from service.core.settings_schema import SCHEMA_BY_KEY, SettingValidationError, coerce

    assert "authenticity_mode" in SCHEMA_BY_KEY
    assert SCHEMA_BY_KEY["authenticity_mode"].default == "warn"
    assert coerce("authenticity_mode", "warn") == "warn"
    assert coerce("authenticity_mode", "off") == "off"
    with pytest.raises(SettingValidationError):
        coerce("authenticity_mode", "strict")
