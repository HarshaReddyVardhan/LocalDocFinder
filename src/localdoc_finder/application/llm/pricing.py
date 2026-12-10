"""Plain-text price and budget rules for cloud models."""

from localdoc_finder.application.settings import SettingsError

_CENTS_THRESHOLD_USD = 0.1  # below this a price is shown to three decimals
_TOKENS_PER_K = 1000


def format_usd(amount: float) -> str:
    """``$0.15`` for ordinary prices, ``$0.015`` for tiny ones."""
    return f"${amount:.2f}" if amount >= _CENTS_THRESHOLD_USD else f"${amount:.3f}"


def model_label(
    model_id: str, context: int | None = None, price: tuple[float, float] | None = None
) -> str:
    """``id · 128k ctx · $0.15 / $0.60 per 1M``, with the parts that are known.

    ``price`` is (input, output) in USD per million tokens; ``(0, 0)`` reads as free.
    """
    parts = [model_id]
    if context:
        parts.append(f"{context // _TOKENS_PER_K}k ctx")
    if price == (0.0, 0.0):
        parts.append("free")
    elif price is not None:
        parts.append(f"{format_usd(price[0])} / {format_usd(price[1])} per 1M")
    return " · ".join(parts)


def check_monthly_budget(usd: float | None) -> None:
    """Raise ``SettingsError`` for a budget that is not above zero (``None`` means off)."""
    if usd is not None and usd <= 0:
        raise SettingsError("the monthly budget must be above zero (or off)")
