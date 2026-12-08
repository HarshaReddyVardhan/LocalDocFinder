"""The popup's cloud model switcher: what to offer, and what picking one changes.

Qt-free, so the choices are testable. A choice is the local model, or a model of a provider that
has a key: the provider's current chat model and the models the user starred. Picking a cloud
model sends Ask and Chat to it; picking the local model brings them back to this PC.
"""

from dataclasses import dataclass

from localdoc_finder.app.settings_controller import SettingsController
from localdoc_finder.core.models.catalog import ROLE_CHAT


@dataclass(frozen=True)
class CloudChoice:
    provider: str
    provider_label: str
    model: str
    current: bool = False  # where Ask and Chat go right now
    local: bool = False  # the local model, not a provider's

    @property
    def text(self) -> str:
        if self.local:
            return LOCAL_TEXT
        return f"{self.provider_label} / {self.model}"


LOCAL_TEXT = "Local model (this PC)"


class CloudSwitcher:
    def __init__(self, controller: SettingsController) -> None:
        self._controller = controller

    def choices(self) -> list[CloudChoice]:
        """Every offered model, the active provider first. A provider without a key is left out:
        a request to it could not be sent."""
        cloud = self._controller.settings().cloud
        providers = cloud.providers
        on_cloud = cloud.policy(ROLE_CHAT) != "local"
        statuses = sorted(self._controller.key_statuses(), key=lambda s: not s.active)
        choices: list[CloudChoice] = []
        for status in statuses:
            provider = providers.get(status.provider)
            if provider is None or not status.has_key:
                continue
            chat_model = provider.models.get(ROLE_CHAT)
            for model in dict.fromkeys([m for m in (chat_model, *provider.favorites) if m]):
                current = on_cloud and status.active and model == chat_model
                choices.append(CloudChoice(status.provider, status.label, model, current))
        if not choices:
            return []  # nothing to switch between: the menu only offers "Manage…"
        local = CloudChoice("", "", "", current=not on_cloud, local=True)
        return [local, *choices]

    def choose(self, choice: CloudChoice) -> None:
        """Send Ask and Chat to ``choice``: the local model, or that cloud model (made the active
        provider's chat model). The consent preview still runs before anything is sent."""
        if choice.local:
            self._controller.set_cloud_routing(ROLE_CHAT, "local")
            return
        self._controller.set_cloud_model(choice.provider, ROLE_CHAT, choice.model)
        self._controller.set_active_provider(choice.provider)
        self._controller.set_cloud_routing(ROLE_CHAT, "cloud")
