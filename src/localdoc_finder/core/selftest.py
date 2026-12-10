"""``LocalDocFinder.exe selftest``: proves every native dependency loads on this machine.

A frozen build that misses a DLL (or a clean PC without the VC++ runtime) fails deep inside some
feature. This imports each one up front and names the culprit, one line per module.
"""

import importlib
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

# Modules with native code that the frozen build must carry.
NATIVE_MODULES: tuple[str, ...] = (
    "lancedb",
    "pyarrow",
    "pymupdf",
    "PySide6.QtWidgets",
    "winrt.windows.media.ocr",
    "winrt.windows.graphics.imaging",
    "tree_sitter_language_pack",
    "velopack",
    "keyring.backends.Windows",
    "sqlite3",
)
REPORT_FLAG = "--report"


@dataclass(frozen=True)
class CheckResult:
    name: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def check_import(name: str) -> CheckResult:
    """Import one module; report any failure (a missing DLL raises OSError, not ImportError)."""
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001  # self-test reports every failure
        return CheckResult(name, f"{type(exc).__name__}: {exc}")
    return CheckResult(name)


def check_qt_application() -> CheckResult:
    """Start a QApplication without a display, as the platform plugin must be bundled too."""
    name = "QApplication (offscreen)"
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        del app
    except Exception as exc:  # noqa: BLE001  # self-test reports every failure
        return CheckResult(name, f"{type(exc).__name__}: {exc}")
    return CheckResult(name)


def run_checks(
    modules: Sequence[str] = NATIVE_MODULES,
    qt_check: Callable[[], CheckResult] = check_qt_application,
) -> list[CheckResult]:
    results = [check_import(name) for name in modules]
    qt_loaded = any(r.name == "PySide6.QtWidgets" and r.ok for r in results)
    if qt_loaded:
        results.append(qt_check())
    return results


def format_results(results: Sequence[CheckResult]) -> str:
    lines = [
        f"[{'ok' if r.ok else 'FAIL'}] {r.name}" + (f": {r.error}" if r.error else "")
        for r in results
    ]
    failed = sum(1 for r in results if not r.ok)
    lines.append(
        "selftest passed" if not failed else f"selftest FAILED ({failed} of {len(results)})"
    )
    return "\n".join(lines)


def main(argv: Sequence[str]) -> int:
    """Exit 0 when everything loads. ``--report FILE`` also writes the text there: the windowed
    exe has no console to print to."""
    results = run_checks()
    text = format_results(results)
    args = list(argv)
    if REPORT_FLAG in args and (index := args.index(REPORT_FLAG) + 1) < len(args):
        Path(args[index]).write_text(text + "\n", encoding="utf-8")
    if sys.stdout is not None:
        sys.stdout.write(text + "\n")
    return 0 if all(r.ok for r in results) else 1
