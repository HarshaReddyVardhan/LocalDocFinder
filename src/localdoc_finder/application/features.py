"""Which optional features (Chat) the user turned on.

Search is always available and needs only the embedder. The others need a chat model, so setup
downloads one only when a feature that uses it is wanted, and the front-ends hide the rest.
"""

from collections.abc import Collection

from localdoc_finder.application.settings import FeatureSettings, Settings

FEATURES: tuple[str, ...] = tuple(FeatureSettings.model_fields)  # chat
FEATURE_TITLES = {
    "chat": "Chat: answers from your files with citations, and follow-ups",
}
# Skills that belong to a feature of another name: Ask is Chat's one-shot form (CLI, MCP).
FEATURE_OF_SKILL = {"ask": "chat"}


def enabled_features(settings: Settings) -> frozenset[str]:
    """Names of the features switched on in ``settings``."""
    return frozenset(name for name in FEATURES if getattr(settings.features, name))


def is_enabled(name: str, enabled: Collection[str]) -> bool:
    """Search and any skill that is not an optional feature are always on."""
    feature = FEATURE_OF_SKILL.get(name, name)
    return feature not in FEATURES or feature in enabled
