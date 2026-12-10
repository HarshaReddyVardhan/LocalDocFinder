"""Every error the package defines derives from LdfError."""

import importlib
import inspect
import pkgutil

import localdoc_finder
from localdoc_finder.domain.errors import LdfError

# Control-flow signals, not failures: callers catch them by name on purpose.
NOT_ERRORS = {"localdoc_finder.application.ports.providers.Interrupted"}


def _package_exceptions() -> list[type[BaseException]]:
    found: list[type[BaseException]] = []
    for info in pkgutil.walk_packages(localdoc_finder.__path__, "localdoc_finder."):
        if info.name.endswith("__main__"):
            continue
        module = importlib.import_module(info.name)
        for _, value in inspect.getmembers(module, inspect.isclass):
            if issubclass(value, BaseException) and value.__module__ == info.name:
                found.append(value)
    return found


def test_package_defines_errors() -> None:
    assert len(_package_exceptions()) > 20


def test_every_package_error_is_an_ldf_error() -> None:
    stray = [
        f"{cls.__module__}.{cls.__qualname__}"
        for cls in _package_exceptions()
        if not issubclass(cls, LdfError)
        and f"{cls.__module__}.{cls.__qualname__}" not in NOT_ERRORS
    ]
    assert stray == []


def test_existing_bases_are_kept() -> None:
    from localdoc_finder.application.ports.providers import ProviderError
    from localdoc_finder.application.settings import SettingsError

    assert issubclass(ProviderError, RuntimeError)
    assert issubclass(SettingsError, ValueError)
