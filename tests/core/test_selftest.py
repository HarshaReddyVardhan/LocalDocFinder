from pathlib import Path

import pytest

from localdoc_finder.entrypoints import selftest
from localdoc_finder.entrypoints.selftest import CheckResult


def test_a_missing_module_is_named_with_its_error() -> None:
    result = selftest.check_import("no_such_native_module")
    assert not result.ok
    assert result.name == "no_such_native_module"
    assert "ModuleNotFoundError" in (result.error or "")


def test_a_loadable_module_passes() -> None:
    assert selftest.check_import("sqlite3").ok


def test_dll_load_failures_are_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_name: str) -> None:
        raise OSError("DLL load failed")

    import importlib

    monkeypatch.setattr(importlib, "import_module", broken)
    result = selftest.check_import("lancedb")
    assert result.error == "OSError: DLL load failed"


def test_format_has_one_line_per_module_and_a_verdict() -> None:
    text = selftest.format_results([CheckResult("a"), CheckResult("b", "OSError: boom")])
    assert text.splitlines() == ["[ok] a", "[FAIL] b: OSError: boom", "selftest FAILED (1 of 2)"]
    assert selftest.format_results([CheckResult("a")]).endswith("selftest passed")


def test_qt_check_runs_only_when_qt_imported() -> None:
    calls: list[str] = []
    ok = lambda: calls.append("qt") or CheckResult("qt")  # noqa: E731
    selftest.run_checks(["sqlite3"], qt_check=ok)
    assert calls == []
    selftest.run_checks(["PySide6.QtWidgets"], qt_check=ok)
    assert calls == ["qt"]


def test_main_exit_code_and_report_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = tmp_path / "report.txt"
    monkeypatch.setattr(selftest, "NATIVE_MODULES", ("sqlite3",))
    monkeypatch.setattr(selftest, "run_checks", lambda: [CheckResult("sqlite3")])
    assert selftest.main(["--report", str(report)]) == 0
    assert "selftest passed" in report.read_text(encoding="utf-8")
    monkeypatch.setattr(selftest, "run_checks", lambda: [CheckResult("x", "boom")])
    assert selftest.main([]) == 1


def test_real_environment_passes() -> None:
    results = selftest.run_checks()
    assert [r for r in results if not r.ok] == []
