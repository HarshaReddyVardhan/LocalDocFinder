import pytest

from localdoc_finder.application.llm.pricing import check_monthly_budget, format_usd, model_label
from localdoc_finder.application.settings import SettingsError


def test_prices_show_cents_or_three_decimals_when_tiny() -> None:
    assert format_usd(0.6) == "$0.60"
    assert format_usd(0.015) == "$0.015"


def test_label_lists_only_the_known_parts() -> None:
    assert model_label("m") == "m"
    assert model_label("m", 128_000, (0.15, 0.6)) == "m · 128k ctx · $0.15 / $0.60 per 1M"
    assert model_label("m", None, (0.0, 0.0)) == "m · free"


def test_budget_must_be_above_zero_or_off() -> None:
    check_monthly_budget(None)
    check_monthly_budget(0.01)
    for bad in (0, -1.0):
        with pytest.raises(SettingsError):
            check_monthly_budget(bad)
