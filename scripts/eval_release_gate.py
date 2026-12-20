"""Local Release Gate for RussianDocs (Tier B verification).

Runs locally against private/tracked sample corpora before releases, weight
updates, or OCR / preprocessing / QualityGate changes.

Key guarantees (from the 2026-12-20 Testing Charter):
- Never prints or writes raw PII text values (only numeric CER, booleans, scores).
- Never overwrites the baseline automatically (requires explicit ``--accept-baseline``).
- Enforces exact document-set identity vs baseline (unless ``--allow-dataset-change``).
- Reports paired diffs (``fixed``, ``broken``, ``critical_broken``) and worst per-doctype
  metrics so Simpson's paradox cannot mask regressions.
- Explicitly prints ``NOT EVALUATED`` for any check not run (never ``0`` or ``PASS``).

Usage:
    python scripts/eval_release_gate.py                     # check vs baseline
    python scripts/eval_release_gate.py --accept-baseline   # record new baseline
    python scripts/eval_release_gate.py --with-degraded     # also run degraded recall
    python scripts/eval_release_gate.py --strict-models     # fail on stray model.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_quality  # noqa: E402
from document_processing.pipeline.quality_gate import evaluate_quality_gate  # noqa: E402

DEFAULT_SAMPLES_DIR = REPO_ROOT / "samples"
DEFAULT_DAMIR_DIR: Path | None = None
DEFAULT_PINS_PATH = REPO_ROOT / "benchmarks" / "regression_pins.json"
DEFAULT_BASELINE_PATH = REPO_ROOT / "benchmarks" / "release_gate_baseline.json"
DEFAULT_REPORT_PATH = REPO_ROOT / "benchmarks" / "release_gate_last_report.json"

CRITICAL_FIELDS = frozenset({
    "Licence_number",
    "Birth_date",
    "Issue_date",
    "Expiration_date",
    "Issue_organisation_code",
    "MRZ",
    "Last_name_ru",
    "First_name_ru",
    "Middle_name_ru",
})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_provenance() -> tuple[str, bool]:
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return rev, dirty
    except Exception:
        return "unknown", True


def _manifest_hash() -> str:
    lock_path = REPO_ROOT / "document_processing" / "models.lock.json"
    if not lock_path.is_file():
        return "missing"
    return _sha256_bytes(lock_path.read_bytes())


def _find_stray_model_jsons() -> list[str]:
    lock_path = REPO_ROOT / "document_processing" / "models.lock.json"
    models_root = REPO_ROOT / "document_processing" / "models"
    if not lock_path.is_file() or not models_root.is_dir():
        return []
    manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = {Path(e["path"]).as_posix() for e in manifest.get("files", [])}
    strays: list[str] = []
    for p in sorted(models_root.rglob("model.json")):
        rel = p.relative_to(models_root).as_posix()
        if rel not in expected:
            strays.append(rel)
    return strays


def _degrade_image(rgb: np.ndarray, kind: str) -> np.ndarray:
    """Deterministic in-memory degradations for paired negative controls."""
    if kind == "severe_blur":
        # Heavy out-of-focus defocus blur matching severe unreadable captures
        h, w = rgb.shape[:2]
        k = max(31, int(round(max(h, w) * 0.045)) | 1)
        k = min(k, 81)
        return cv2.GaussianBlur(rgb, (k, k), sigmaX=k / 3.0)
    if kind == "severe_glare":
        # Saturated specular washout across the central text region
        out = rgb.copy()
        h, w = out.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h * 0.48, w * 0.50
        ry, rx = h * 0.34, w * 0.38
        dist2 = ((yy - cy) / max(ry, 1.0)) ** 2 + ((xx - cx) / max(rx, 1.0)) ** 2
        spot = np.clip(1.0 - dist2, 0.0, 1.0) ** 0.55
        blended = out.astype(np.float32) * (1.0 - spot[..., None]) + 255.0 * spot[..., None]
        out = np.clip(blended, 0, 255).astype(np.uint8)
        out[dist2 < 0.35] = 255
        return out
    raise ValueError(f"Unknown degradation kind: {kind}")


def _eval_quality_on_rgb(rgb: np.ndarray, quality_net) -> dict[str, Any]:
    qn_out = quality_net.predict(rgb)
    gate = evaluate_quality_gate(
        doc_img=rgb,
        doc_conf=0.95,
        mode="warn",
        quality_net=qn_out,
    )
    return {
        "status": gate["status"],
        "reasons": list(gate.get("reasons", [])),
        "blur_score": round(float(qn_out.get("blur_risk", 0.0)), 4),
        "glare_score": round(float(qn_out.get("glare_risk", 0.0)), 4),
    }


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_samples_evaluation(
    pipeline,
    quality_net,
    samples_root: Path,
    limit: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Evaluate samples/ for both OCR accuracy and Clean QualityGate FRR/Warn."""
    docs: dict[str, Any] = {}
    by_doctype: dict[str, eval_quality.MetricAggregator] = {}
    overall = eval_quality.MetricAggregator()
    dataset_fingerprint_rows: list[str] = []
    clean_total = 0
    clean_warn = 0
    clean_reject = 0

    for folder in sorted(samples_root.iterdir()):
        if not folder.is_dir():
            continue
        agg = by_doctype.setdefault(folder.name, eval_quality.MetricAggregator())
        json_files = sorted(folder.glob("*.json"))
        if limit:
            json_files = json_files[:limit]
        for json_path in json_files:
            image = eval_quality._find_image(json_path)
            if image is None:
                continue
            doc_id = f"{folder.name}/{image.name}"
            dataset_fingerprint_rows.append(
                f"{doc_id}:{image.stat().st_size}:{json_path.stat().st_size}"
            )
            gt = json.loads(json_path.read_text(encoding="utf-8"))

            # 1. Full OCR + production Layer B QualityGate (QualityNet v2 on rectified document)
            exc_msg = None
            try:
                result = pipeline.process_img(
                    str(image), ocr=True, check_quality=False, quality_gate="warn"
                )
            except Exception as exc:  # noqa: BLE001
                result = None
                exc_msg = repr(exc)
                overall.failures.append((doc_id, exc_msg))

            # 2. Extract production QualityGate verdict (fallback to direct QualityNet only if pipeline failed)
            qg = getattr(result, "quality_gate", None) if result is not None else None
            if isinstance(qg, dict) and qg.get("status"):
                metrics = qg.get("metrics") or {}
                q_res = {
                    "status": qg["status"],
                    "reasons": list(qg.get("reasons", [])),
                    "blur_score": round(float(metrics.get("qn_blur_risk") or 0.0), 4),
                    "glare_score": round(float(metrics.get("qn_glare_risk") or 0.0), 4),
                }
            else:
                rgb = _load_rgb(image)
                q_res = _eval_quality_on_rgb(rgb, quality_net)
            clean_total += 1
            if q_res["status"] == "warn":
                clean_warn += 1
            elif q_res["status"] == "reject":
                clean_reject += 1

            if result is None:
                docs[doc_id] = {
                    "expected_doctype": folder.name,
                    "predicted_doctype": None,
                    "doctype_ok": False,
                    "error": exc_msg,
                    "quality_status": q_res["status"],
                    "blur_score": q_res["blur_score"],
                    "glare_score": q_res["glare_score"],
                    "fields": {},
                }
                continue

            doctype_ok = bool(result.doctype == folder.name)
            overall.add_doctype(doctype_ok)
            agg.add_doctype(doctype_ok)
            if not doctype_ok:
                overall.failures.append((doc_id, f"doctype={result.doctype}"))

            predictions = result.ocr or {}
            field_metrics: dict[str, dict[str, Any]] = {}
            for field, gt_value in gt.items():
                val = eval_quality.cer(predictions.get(field, ""), gt_value)
                if val is None:
                    continue
                overall.add_field(field, val)
                agg.add_field(field, val)
                field_metrics[field] = {
                    "cer": round(float(val), 6),
                    "exact": bool(val == 0.0),
                }

            docs[doc_id] = {
                "expected_doctype": folder.name,
                "predicted_doctype": result.doctype,
                "doctype_ok": doctype_ok,
                "error": None,
                "quality_status": q_res["status"],
                "blur_score": q_res["blur_score"],
                "glare_score": q_res["glare_score"],
                "fields": field_metrics,
            }

    doctype_summary = {}
    worst_doctype = None
    worst_cer = -1.0
    for dt, agg in sorted(by_doctype.items()):
        if agg.doc_total == 0:
            continue
        dt_entry = {
            "doc_correct": agg.doc_correct,
            "doc_total": agg.doc_total,
            "doctype_accuracy": round(agg.doctype_accuracy, 4),
            "mean_cer": round(agg.mean_cer, 5),
            "exact_rate": round(agg.exact_rate, 4),
            "n_fields": agg.n_fields,
        }
        doctype_summary[dt] = dt_entry
        if agg.n_fields > 0 and agg.mean_cer > worst_cer:
            worst_cer = agg.mean_cer
            worst_doctype = dt

    dataset_hash = _sha256_bytes("\n".join(sorted(dataset_fingerprint_rows)).encode("utf-8"))
    summary = {
        "doc_total": overall.doc_total,
        "doc_correct": overall.doc_correct,
        "doctype_accuracy": round(overall.doctype_accuracy, 4),
        "n_fields": overall.n_fields,
        "n_exact": overall.n_exact,
        "mean_cer": round(overall.mean_cer, 5),
        "exact_rate": round(overall.exact_rate, 4),
        "worst_doctype": worst_doctype,
        "worst_doctype_cer": round(worst_cer, 5) if worst_doctype else None,
        "by_doctype": doctype_summary,
        "clean_quality": {
            "total": clean_total,
            "warn": clean_warn,
            "reject": clean_reject,
            "warn_rate": round(clean_warn / clean_total, 4) if clean_total else 0.0,
            "frr": round(clean_reject / clean_total, 4) if clean_total else 0.0,
        },
        "docs": docs,
    }
    return summary, dataset_hash


def run_damir_clean_quality(quality_net, damir_root: Path, limit: int = 100) -> dict[str, Any]:
    """Evaluate QualityNet + QualityGate Clean FRR/Warn on real Passports_Damir."""
    images_dir = damir_root / "images"
    if not images_dir.is_dir():
        return {"evaluated": False, "reason": f"directory not found: {images_dir}"}
    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if limit:
        images = images[:limit]
    if not images:
        return {"evaluated": False, "reason": f"no images in {images_dir}"}

    total = 0
    warn = 0
    reject = 0
    for img_path in images:
        rgb = _load_rgb(img_path)
        q_res = _eval_quality_on_rgb(rgb, quality_net)
        total += 1
        if q_res["status"] == "warn":
            warn += 1
        elif q_res["status"] == "reject":
            reject += 1
    return {
        "evaluated": True,
        "total": total,
        "warn": warn,
        "reject": reject,
        "warn_rate": round(warn / total, 4) if total else 0.0,
        "frr": round(reject / total, 4) if total else 0.0,
    }


def run_regression_pins(
    pins_path: Path,
    samples_docs: dict[str, Any],
    quality_net,
) -> dict[str, Any]:
    """Evaluate paired positive + negative regression pins (zero PII logged)."""
    if not pins_path.is_file():
        return {"evaluated": False, "reason": f"missing pins file: {pins_path}"}
    cfg = json.loads(pins_path.read_text(encoding="utf-8"))
    pins = cfg.get("pins", [])
    results = []
    passed = 0
    failed = 0

    for pin in pins:
        pin_id = pin["id"]
        json_path = REPO_ROOT / pin["sample_rel"]
        image_path = eval_quality._find_image(json_path) if json_path.is_file() else None
        failures: list[str] = []

        if image_path is None:
            failures.append(f"sample missing: {pin['sample_rel']}")
        else:
            doc_id = f"{json_path.parent.name}/{image_path.name}"
            doc_rec = samples_docs.get(doc_id)
            if doc_rec is None:
                failures.append(f"doc not evaluated in samples run: {doc_id}")
            else:
                if doc_rec["predicted_doctype"] != pin["expected_doctype"]:
                    failures.append(
                        f"doctype mismatch: got {doc_rec['predicted_doctype']} != {pin['expected_doctype']}"
                    )
                if pin.get("clean_quality_must_not_reject") and doc_rec["quality_status"] == "reject":
                    failures.append(
                        f"clean control falsely rejected by QualityGate "
                        f"(blur={doc_rec['blur_score']}, glare={doc_rec['glare_score']})"
                    )
                for field, max_cer in pin.get("critical_fields_max_cer", {}).items():
                    f_rec = doc_rec["fields"].get(field)
                    if f_rec is None:
                        failures.append(f"missing field {field}")
                    elif f_rec["cer"] > max_cer:
                        failures.append(f"field {field} CER={f_rec['cer']} > {max_cer}")

            # Paired negative controls on the exact same clean image
            rgb = _load_rgb(image_path)
            for neg in pin.get("negative_controls", []):
                deg_kind = neg["degradation"]
                deg_rgb = _degrade_image(rgb, deg_kind)
                q_neg = _eval_quality_on_rgb(deg_rgb, quality_net)
                allowed = neg["expected_quality_in"]
                if q_neg["status"] not in allowed:
                    failures.append(
                        f"negative control {deg_kind} missed: status={q_neg['status']} "
                        f"(expected one of {allowed}, blur={q_neg['blur_score']}, glare={q_neg['glare_score']})"
                    )

        ok = not failures
        if ok:
            passed += 1
        else:
            failed += 1
        results.append({"id": pin_id, "ok": ok, "failures": failures})

    return {
        "evaluated": True,
        "total": len(pins),
        "passed": passed,
        "failed": failed,
        "results": results,
    }


def run_degraded_recall(quality_net, samples_root: Path, max_docs: int = 20) -> dict[str, Any]:
    """Controlled severe-blur & severe-glare recall check across clean sample docs."""
    imgs: list[Path] = []
    for folder in sorted(samples_root.iterdir()):
        if not folder.is_dir():
            continue
        for json_path in sorted(folder.glob("*.json"))[:3]:
            img = eval_quality._find_image(json_path)
            if img is not None:
                imgs.append(img)
    imgs = imgs[:max_docs]
    if not imgs:
        return {"evaluated": False, "reason": "no samples found"}

    blur_hits = 0
    glare_hits = 0
    for img_path in imgs:
        rgb = _load_rgb(img_path)
        qb = _eval_quality_on_rgb(_degrade_image(rgb, "severe_blur"), quality_net)
        qg = _eval_quality_on_rgb(_degrade_image(rgb, "severe_glare"), quality_net)
        if qb["status"] in ("warn", "reject"):
            blur_hits += 1
        if qg["status"] in ("warn", "reject"):
            glare_hits += 1

    n = len(imgs)
    return {
        "evaluated": True,
        "total": n,
        "severe_blur_recall": round(blur_hits / n, 4),
        "severe_glare_recall": round(glare_hits / n, 4),
        "severe_blur_hits": blur_hits,
        "severe_glare_hits": glare_hits,
    }


def compare_with_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    allow_dataset_change: bool = False,
) -> dict[str, Any]:
    """Compute paired diff (fixed / broken / critical_broken) and blocking reasons."""
    cur_docs = current["samples"]["docs"]
    base_docs = baseline["samples"]["docs"]
    cur_ids = set(cur_docs.keys())
    base_ids = set(base_docs.keys())

    missing_docs = sorted(base_ids - cur_ids)
    added_docs = sorted(cur_ids - base_ids)

    fixed: list[str] = []
    broken: list[str] = []
    critical_broken: list[str] = []

    for doc_id in sorted(cur_ids & base_ids):
        c_doc = cur_docs[doc_id]
        b_doc = base_docs[doc_id]
        if b_doc.get("doctype_ok") and not c_doc.get("doctype_ok"):
            msg = f"{doc_id}:doctype ({b_doc.get('predicted_doctype')} -> {c_doc.get('predicted_doctype')})"
            broken.append(msg)
            critical_broken.append(msg)
        elif not b_doc.get("doctype_ok") and c_doc.get("doctype_ok"):
            fixed.append(f"{doc_id}:doctype")

        c_fields = c_doc.get("fields", {})
        b_fields = b_doc.get("fields", {})
        for field in sorted(set(c_fields.keys()) | set(b_fields.keys())):
            cf = c_fields.get(field)
            bf = b_fields.get(field)
            if cf is None or bf is None:
                continue
            b_exact, c_exact = bf["exact"], cf["exact"]
            delta_cer = cf["cer"] - bf["cer"]
            if (b_exact and not c_exact) or delta_cer > 0.05:
                msg = f"{doc_id}:{field} (cer {bf['cer']:.3f} -> {cf['cer']:.3f})"
                broken.append(msg)
                if field in CRITICAL_FIELDS:
                    critical_broken.append(msg)
            elif (not b_exact and c_exact) or delta_cer < -0.05:
                fixed.append(f"{doc_id}:{field} (cer {bf['cer']:.3f} -> {cf['cer']:.3f})")

    blockers: list[str] = []
    if (missing_docs or added_docs) and not allow_dataset_change:
        blockers.append(
            f"dataset doc-set drift without --allow-dataset-change "
            f"(missing={len(missing_docs)}, added={len(added_docs)})"
        )
    if critical_broken:
        blockers.append(f"{len(critical_broken)} critical field/doctype regressions")

    cer_delta = current["samples"]["mean_cer"] - baseline["samples"]["mean_cer"]
    if cer_delta > 0.005:
        blockers.append(f"overall mean CER regressed by +{cer_delta:.4f} (> +0.005)")

    base_worst = baseline["samples"].get("worst_doctype_cer")
    cur_worst = current["samples"].get("worst_doctype_cer")
    if base_worst is not None and cur_worst is not None and (cur_worst - base_worst) > 0.02:
        blockers.append(f"worst per-doctype CER regressed ({base_worst:.4f} -> {cur_worst:.4f})")

    base_frr = baseline["samples"]["clean_quality"]["frr"]
    cur_frr = current["samples"]["clean_quality"]["frr"]
    if cur_frr > max(0.0, base_frr):
        blockers.append(f"samples Clean FRR regressed ({base_frr:.4f} -> {cur_frr:.4f})")

    if (
        current["damir_clean_quality"].get("evaluated")
        and baseline.get("damir_clean_quality", {}).get("evaluated")
    ):
        b_dfrr = baseline["damir_clean_quality"]["frr"]
        c_dfrr = current["damir_clean_quality"]["frr"]
        if c_dfrr > max(0.0, b_dfrr):
            blockers.append(f"Damir Clean FRR regressed ({b_dfrr:.4f} -> {c_dfrr:.4f})")

    return {
        "missing_docs": missing_docs,
        "added_docs": added_docs,
        "fixed": fixed,
        "broken": broken,
        "critical_broken": critical_broken,
        "cer_delta": round(cer_delta, 5),
        "blockers": blockers,
    }


def _apply_fault_simulation(report: dict[str, Any], break_field: str | None, drop_doc: str | None) -> None:
    """In-memory fault injection for Exam #7 (verifying the release gate blocks regressions)."""
    docs = report["samples"]["docs"]
    if drop_doc:
        if drop_doc in docs:
            del docs[drop_doc]
        else:
            raise SystemExit(f"--simulate-drop-doc target not found: {drop_doc}")
    if break_field:
        doc_id, field = break_field.split(":", 1)
        if doc_id not in docs or field not in docs[doc_id]["fields"]:
            raise SystemExit(f"--simulate-break-field target not found: {break_field}")
        docs[doc_id]["fields"][field]["cer"] = 0.5
        docs[doc_id]["fields"][field]["exact"] = False


def main() -> int:
    parser = argparse.ArgumentParser(description="RussianDocs Local Release Gate (Tier B)")
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--damir", type=Path, default=DEFAULT_DAMIR_DIR)
    parser.add_argument("--no-damir", action="store_true", help="Skip Passports_Damir Clean FRR check")
    parser.add_argument("--damir-limit", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Optional per-doctype cap for quick smoke")
    parser.add_argument("--pins", type=Path, default=DEFAULT_PINS_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--accept-baseline", action="store_true", help="Explicitly write/update baseline")
    parser.add_argument("--allow-dataset-change", action="store_true", help="Allow doc-set changes vs baseline")
    parser.add_argument("--with-degraded", action="store_true", help="Also run controlled degraded recall check")
    parser.add_argument("--strict-models", action="store_true", help="Fail if stray untracked model.json exists")
    parser.add_argument("--simulate-break-field", default=None, help="Exam #7 fault probe: <doc_id>:<field>")
    parser.add_argument("--simulate-drop-doc", default=None, help="Exam #7 fault probe: <doc_id>")
    args = parser.parse_args()

    t0 = time.perf_counter()
    import onnxruntime as ort
    from document_processing import Pipeline
    from document_processing.pipeline_modules.quality_net import QualityNet

    pipeline_cfg = {
        "format": "ONNX",
        "device": "cpu",
        "ocr": "accurate",
        "page_registration": True,
        "page_geometry": False,
        "detect_documents": True,
    }
    pipeline = Pipeline(
        model_format=pipeline_cfg["format"],
        device=pipeline_cfg["device"],
        ocr=pipeline_cfg["ocr"],
        verbose=False,
        page_registration=pipeline_cfg["page_registration"],
        page_geometry=pipeline_cfg["page_geometry"],
        detect_documents=pipeline_cfg["detect_documents"],
    )
    quality_net = QualityNet(device="cpu")

    samples_summary, dataset_hash = run_samples_evaluation(
        pipeline, quality_net, args.samples, limit=args.limit
    )

    if args.no_damir or args.damir is None:
        damir_summary = {"evaluated": False, "reason": "not configured (pass --damir DIR)"}
    else:
        damir_summary = run_damir_clean_quality(quality_net, args.damir, limit=args.damir_limit)

    if args.with_degraded:
        degraded_summary = run_degraded_recall(quality_net, args.samples)
    else:
        degraded_summary = {"evaluated": False, "reason": "not requested (pass --with-degraded)"}

    pins_summary = run_regression_pins(args.pins, samples_summary["docs"], quality_net)
    stray_models = _find_stray_model_jsons()
    code_rev, git_dirty = _git_provenance()

    report: dict[str, Any] = {
        "schema_version": 1,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "provenance": {
            "code_revision": code_rev,
            "git_dirty": git_dirty,
            "model_manifest_hash": _manifest_hash(),
            "dataset_manifest_hash": dataset_hash,
            "runtime_ep": f"onnxruntime=={ort.__version__} (CPUExecutionProvider)",
            "pipeline_config_hash": _sha256_bytes(
                json.dumps(pipeline_cfg, sort_keys=True).encode("utf-8")
            ),
            "limit": args.limit,
        },
        "stray_model_jsons": stray_models,
        "samples": samples_summary,
        "damir_clean_quality": damir_summary,
        "degraded_recall": degraded_summary,
        "regression_pins": pins_summary,
    }

    if args.simulate_break_field or args.simulate_drop_doc:
        _apply_fault_simulation(report, args.simulate_break_field, args.simulate_drop_doc)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print concise, PII-free summary
    s = report["samples"]
    cq = s["clean_quality"]
    print("=== RussianDocs Local Release Gate ===")
    print(
        f"Provenance: rev={code_rev[:10]}{'*' if git_dirty else ''} | "
        f"manifest={report['provenance']['model_manifest_hash'][:12]} | "
        f"dataset={dataset_hash[:12]} | {report['provenance']['runtime_ep']}"
    )
    print(
        f"Samples OCR: doctype {s['doc_correct']}/{s['doc_total']} ({100*s['doctype_accuracy']:.1f}%) | "
        f"mean CER={s['mean_cer']:.4f} | exact={s['n_exact']}/{s['n_fields']} ({100*s['exact_rate']:.1f}%) | "
        f"worst doctype={s['worst_doctype']} (CER={s['worst_doctype_cer']})"
    )
    print(
        f"Clean Quality (samples): FRR={cq['reject']}/{cq['total']} ({100*cq['frr']:.2f}%) | "
        f"Warn={cq['warn']}/{cq['total']} ({100*cq['warn_rate']:.2f}%)"
    )
    if damir_summary.get("evaluated"):
        print(
            f"Clean Quality (Damir):   FRR={damir_summary['reject']}/{damir_summary['total']} "
            f"({100*damir_summary['frr']:.2f}%) | Warn={damir_summary['warn']}/{damir_summary['total']} "
            f"({100*damir_summary['warn_rate']:.2f}%)"
        )
    else:
        print(f"Clean Quality (Damir):   NOT EVALUATED ({damir_summary.get('reason')})")

    if degraded_summary.get("evaluated"):
        print(
            f"Degraded Recall:         blur={degraded_summary['severe_blur_hits']}/{degraded_summary['total']} "
            f"({100*degraded_summary['severe_blur_recall']:.1f}%) | "
            f"glare={degraded_summary['severe_glare_hits']}/{degraded_summary['total']} "
            f"({100*degraded_summary['severe_glare_recall']:.1f}%)"
        )
    else:
        print(f"Degraded Recall:         NOT EVALUATED ({degraded_summary.get('reason')})")

    if pins_summary.get("evaluated"):
        print(f"Regression Pins:         {pins_summary['passed']}/{pins_summary['total']} passed")
        for r in pins_summary["results"]:
            if not r["ok"]:
                print(f"  [FAIL PIN] {r['id']}: {'; '.join(r['failures'])}")
    else:
        print(f"Regression Pins:         NOT EVALUATED ({pins_summary.get('reason')})")

    if stray_models:
        print(f"Stray model.json:        {stray_models}")
    else:
        print("Stray model.json:        none")

    blockers: list[str] = []
    if pins_summary.get("evaluated") and pins_summary["failed"] > 0:
        blockers.append(f"{pins_summary['failed']} regression pin(s) failed")
    if args.strict_models and stray_models:
        blockers.append(f"stray model.json present: {stray_models}")
    if cq["reject"] > 0:
        blockers.append(f"samples Clean FRR > 0 ({cq['reject']}/{cq['total']})")
    if damir_summary.get("evaluated") and damir_summary["reject"] > 0:
        blockers.append(f"Damir Clean FRR > 0 ({damir_summary['reject']}/{damir_summary['total']})")

    if args.accept_baseline:
        if args.simulate_break_field or args.simulate_drop_doc:
            print("ERROR: refusing --accept-baseline while fault simulation is active")
            return 2
        if blockers:
            print("BLOCKED (--accept-baseline refused while gate has active blockers):")
            for b in blockers:
                print(f"  - {b}")
            return 1
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Baseline accepted and written to: {args.baseline}")
        return 0

    if not args.baseline.is_file():
        print(f"Baseline:                NOT FOUND ({args.baseline}) — run with --accept-baseline to initialize")
        if blockers:
            print("GATE STATUS: FAILED")
            for b in blockers:
                print(f"  - {b}")
            return 1
        print("GATE STATUS: PASS (no baseline yet)")
        return 0

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    diff = compare_with_baseline(report, baseline, allow_dataset_change=args.allow_dataset_change)
    print(
        f"Paired diff vs baseline: fixed={len(diff['fixed'])} | broken={len(diff['broken'])} | "
        f"critical_broken={len(diff['critical_broken'])} | CER delta={diff['cer_delta']:+.4f}"
    )
    for item in diff["critical_broken"][:10]:
        print(f"  [CRITICAL BROKEN] {item}")
    for item in diff["broken"][:10]:
        if item not in diff["critical_broken"]:
            print(f"  [BROKEN] {item}")

    blockers.extend(diff["blockers"])
    if blockers:
        print("GATE STATUS: BLOCKED (exit 1)")
        for b in blockers:
            print(f"  - {b}")
        return 1

    print(f"GATE STATUS: PASS ({report['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
