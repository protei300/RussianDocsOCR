"""Unit tests for scripts/eval_release_gate.py comparison & blocking logic.

Verifies without PII or weights that:
- paired diffs catch critical field regressions (blocking)
- dataset doc-set drift without --allow-dataset-change blocks (Exam #7)
- Simpson's paradox (worst per-doctype CER regression while overall looks ok) blocks
- Clean FRR regression blocks
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_gate_module():
    spec = importlib.util.spec_from_file_location(
        "eval_release_gate", REPO_ROOT / "scripts" / "eval_release_gate.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_report():
    return {
        "samples": {
            "mean_cer": 0.010,
            "worst_doctype": "INTPASSPORT_2011",
            "worst_doctype_cer": 0.020,
            "clean_quality": {"total": 2, "warn": 0, "reject": 0, "warn_rate": 0.0, "frr": 0.0},
            "docs": {
                "INTPASSPORT_2011/doc1.jpg": {
                    "doctype_ok": True,
                    "predicted_doctype": "INTPASSPORT_2011",
                    "fields": {
                        "Licence_number": {"cer": 0.0, "exact": True},
                        "Issue_organization_ru": {"cer": 0.02, "exact": False},
                    },
                },
                "DL_2020/doc2.jpg": {
                    "doctype_ok": True,
                    "predicted_doctype": "DL_2020",
                    "fields": {
                        "Birth_date": {"cer": 0.0, "exact": True},
                    },
                },
            },
        },
        "damir_clean_quality": {"evaluated": True, "total": 100, "warn": 0, "reject": 0, "frr": 0.0},
    }


def test_identical_reports_pass_with_zero_blockers():
    gate = _load_gate_module()
    base = _sample_report()
    cur = copy.deepcopy(base)
    diff = gate.compare_with_baseline(cur, base)
    assert diff["blockers"] == []
    assert diff["critical_broken"] == []
    assert diff["broken"] == []
    assert diff["fixed"] == []


def test_critical_field_regression_blocks():
    gate = _load_gate_module()
    base = _sample_report()
    cur = copy.deepcopy(base)
    cur["samples"]["docs"]["INTPASSPORT_2011/doc1.jpg"]["fields"]["Licence_number"] = {
        "cer": 0.25,
        "exact": False,
    }
    diff = gate.compare_with_baseline(cur, base)
    assert len(diff["critical_broken"]) == 1
    assert "Licence_number" in diff["critical_broken"][0]
    assert any("critical" in b for b in diff["blockers"])


def test_dropped_document_blocks_without_allow_dataset_change():
    gate = _load_gate_module()
    base = _sample_report()
    cur = copy.deepcopy(base)
    del cur["samples"]["docs"]["DL_2020/doc2.jpg"]

    diff_strict = gate.compare_with_baseline(cur, base, allow_dataset_change=False)
    assert diff_strict["missing_docs"] == ["DL_2020/doc2.jpg"]
    assert any("doc-set drift" in b for b in diff_strict["blockers"])

    diff_allowed = gate.compare_with_baseline(cur, base, allow_dataset_change=True)
    assert not any("doc-set drift" in b for b in diff_allowed["blockers"])


def test_worst_doctype_regression_and_clean_frr_regression_block():
    gate = _load_gate_module()
    base = _sample_report()
    cur = copy.deepcopy(base)
    cur["samples"]["worst_doctype_cer"] = 0.060  # +0.040 > +0.020
    cur["damir_clean_quality"]["reject"] = 2
    cur["damir_clean_quality"]["frr"] = 0.02
    diff = gate.compare_with_baseline(cur, base)
    assert any("worst per-doctype" in b for b in diff["blockers"])
    assert any("Damir Clean FRR" in b for b in diff["blockers"])
