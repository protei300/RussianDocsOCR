"""Mechanical test-suite integrity guard (anti-comfort-test gate).

Catches unambiguous test-theater defects across ``tests/`` via AST inspection:
1. Duplicate ``test_*`` definitions in the same module or class scope (Python
   silently overwrites the earlier test).
2. Obvious tautologies: ``assert True`` or ``assert x == x`` on simple names.
3. Forbidden ``pytest.skip`` / ``@pytest.mark.skip`` inside protected integrity
   and manifest test files (prevents silent skipping of weight shadowing checks).
4. Presence of mandatory core test suites (prevents accidental deletion or
   disabling of critical regression files).
5. Clean-public-tree guard: core unit-test modules must never import private
   ``Melnikov`` packages or assume ``samples/`` exists at import time.

Self-tests at the bottom act as negative controls proving every detector catches
injected violations.
"""
from __future__ import annotations

import ast
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

PROTECTED_NO_SKIP_FILES = {
    "test_models_manifest.py",
    "test_suite_integrity.py",
}

MANDATORY_CORE_TEST_FILES = (
    "test_models_manifest.py",
    "test_suite_integrity.py",
    "test_quality_gate.py",
    "test_input_image_guard.py",
    "test_field_checks.py",
    "test_mrz_validation.py",
    "test_geometry.py",
    "test_words_splitting.py",
    "test_shared_contracts.py",
)

PUBLIC_CLEAN_TEST_FILES = (
    "test_suite_integrity.py",
    "test_quality_gate.py",
    "test_input_image_guard.py",
    "test_field_checks.py",
    "test_mrz_validation.py",
    "test_geometry.py",
    "test_shared_contracts.py",
)


def _iter_test_files(root: Path = TESTS_DIR) -> list[Path]:
    return sorted(
        p for p in root.rglob("test_*.py")
        if "__pycache__" not in p.parts
    )


def find_duplicate_test_names(source: str, filename: str = "<mem>") -> list[str]:
    """Return duplicate ``test_*`` names within the same module or class scope."""
    tree = ast.parse(source, filename=filename)
    issues: list[str] = []

    def _check_body(body: list[ast.stmt], scope: str) -> None:
        seen: dict[str, int] = {}
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                if node.name in seen:
                    issues.append(
                        f"{filename}:{node.lineno}: duplicate test '{scope}{node.name}' "
                        f"(first defined at line {seen[node.name]})"
                    )
                else:
                    seen[node.name] = node.lineno
            elif isinstance(node, ast.ClassDef):
                _check_body(node.body, f"{scope}{node.name}.")

    _check_body(tree.body, "")
    return issues


def find_tautology_asserts(source: str, filename: str = "<mem>") -> list[str]:
    """Detect unambiguous tautological assertions (``assert True``, ``assert x == x``)."""
    tree = ast.parse(source, filename=filename)
    issues: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        # assert True / assert 1
        if isinstance(test, ast.Constant) and bool(test.value) is True:
            issues.append(f"{filename}:{node.lineno}: tautological 'assert {test.value!r}'")
        # assert x == x on identical simple Name
        elif (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.Is))
            and len(test.comparators) == 1
            and isinstance(test.left, ast.Name)
            and isinstance(test.comparators[0], ast.Name)
            and test.left.id == test.comparators[0].id
        ):
            issues.append(f"{filename}:{node.lineno}: tautological self-comparison on '{test.left.id}'")
    return issues


def find_forbidden_skips(source: str, filename: str = "<mem>") -> list[str]:
    """Detect ``pytest.skip(...)`` or ``@pytest.mark.skip`` in protected test files."""
    tree = ast.parse(source, filename=filename)
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "skip":
                if isinstance(fn.value, ast.Name) and fn.value.id == "pytest":
                    issues.append(f"{filename}:{node.lineno}: forbidden pytest.skip() in protected test")
                elif isinstance(fn.value, ast.Attribute) and fn.value.attr == "mark":
                    issues.append(f"{filename}:{node.lineno}: forbidden @pytest.mark.skip in protected test")
        elif isinstance(node, ast.Attribute) and node.attr == "skip":
            if isinstance(node.value, ast.Attribute) and node.value.attr == "mark":
                issues.append(f"{filename}:{node.lineno}: forbidden @pytest.mark.skip in protected test")
    return issues


def find_private_imports(source: str, filename: str = "<mem>") -> list[str]:
    """Detect imports from private ``Melnikov`` or ``Valuev`` workspaces in public tests."""
    tree = ast.parse(source, filename=filename)
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in {"Melnikov", "Valuev"}:
                    issues.append(f"{filename}:{node.lineno}: private import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in {"Melnikov", "Valuev"}:
                issues.append(f"{filename}:{node.lineno}: private import from '{node.module}'")
    return issues


# ---------------------------------------------------------------------------
# Live checks over the repository's tests/ tree
# ---------------------------------------------------------------------------

def test_no_duplicate_test_names_across_suite():
    files = _iter_test_files()
    assert files, "No test files discovered under tests/"
    all_issues: list[str] = []
    for path in files:
        all_issues.extend(find_duplicate_test_names(path.read_text(encoding="utf-8"), path.name))
    assert not all_issues, "Duplicate test definitions found:\n  " + "\n  ".join(all_issues)


def test_no_obvious_tautology_asserts_across_suite():
    files = _iter_test_files()
    assert files, "No test files discovered under tests/"
    all_issues: list[str] = []
    for path in files:
        all_issues.extend(find_tautology_asserts(path.read_text(encoding="utf-8"), path.name))
    assert not all_issues, "Tautological assertions found:\n  " + "\n  ".join(all_issues)


def test_protected_files_have_no_forbidden_skips():
    all_issues: list[str] = []
    for name in sorted(PROTECTED_NO_SKIP_FILES):
        path = TESTS_DIR / name
        assert path.is_file(), f"Protected test file missing: {name}"
        all_issues.extend(find_forbidden_skips(path.read_text(encoding="utf-8"), name))
    assert not all_issues, "Forbidden skips in protected files:\n  " + "\n  ".join(all_issues)


def test_mandatory_core_test_files_exist_and_contain_tests():
    missing: list[str] = []
    empty: list[str] = []
    for name in MANDATORY_CORE_TEST_FILES:
        path = TESTS_DIR / name
        if not path.is_file():
            missing.append(name)
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=name)
        has_test = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
            for n in ast.walk(tree)
        )
        if not has_test:
            empty.append(name)
    assert not missing, f"Mandatory test files missing: {missing}"
    assert not empty, f"Mandatory test files contain zero tests: {empty}"


def test_public_clean_tests_have_no_private_workspace_imports():
    all_issues: list[str] = []
    for name in PUBLIC_CLEAN_TEST_FILES:
        path = TESTS_DIR / name
        assert path.is_file(), f"Public clean test file missing: {name}"
        all_issues.extend(find_private_imports(path.read_text(encoding="utf-8"), name))
    assert not all_issues, "Private imports in public clean tests:\n  " + "\n  ".join(all_issues)


# ---------------------------------------------------------------------------
# Negative-control self-tests (Exam #1: prove each guard actually catches bugs!)
# ---------------------------------------------------------------------------

def test_integrity_guards_catch_injected_violations():
    dup_src = "def test_a():\n    assert 1 == 2\ndef test_a():\n    assert 2 == 3\n"
    assert find_duplicate_test_names(dup_src, "fake.py"), "Duplicate detector missed duplicate test"

    taut_src = "def test_t():\n    x = 5\n    assert True\n    assert x == x\n"
    taut_hits = find_tautology_asserts(taut_src, "fake.py")
    assert len(taut_hits) == 2, f"Expected 2 tautology hits, got {taut_hits}"

    skip_src = "import pytest\ndef test_m():\n    pytest.skip('hide failure')\n"
    assert find_forbidden_skips(skip_src, "fake.py"), "Forbidden skip detector missed pytest.skip"

    priv_src = "from Melnikov.synth_gen import foo\n"
    assert find_private_imports(priv_src, "fake.py"), "Private import detector missed Melnikov import"
