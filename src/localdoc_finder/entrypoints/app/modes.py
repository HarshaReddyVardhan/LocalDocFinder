"""The popup's modes (Search, Chat, Compare and any other panel skill) and their on-screen texts."""

import enum
from collections.abc import Collection
from dataclasses import dataclass

from localdoc_finder.application.skills.base import panel_skills

PLACEHOLDERS = {
    "search": "Search your files…   (? to ask, Tab for modes)",
    "chat": "Ask about your files, or chat about pinned ones…  (Enter to send)",
    "compare": "",  # the panel has its own instruction box; the search bar is hidden here
}
CHAT_KEY_HINT = "   Ctrl+T chat"  # dropped from the Search hints while Chat is off
KEY_HINTS = {
    "search": f"↵ open   Ctrl+↵ reveal   Shift+↵ VS Code{CHAT_KEY_HINT}   Esc close",
    "chat": "↵ send   Ctrl+V paste a document   drop files to pin   Esc back to search",
    "compare": "Ctrl+↵ compare   drop files to add   Esc back to search",
}
CHAT_INTRO = "Ask anything about your files. Drop a file here to talk about it."
# Generic on purpose: they show before anything is known about the user's files.
CHAT_EXAMPLES = (
    "What does my latest invoice say?",
    "Summarise the notes from my last meeting",
    "Find the contract that mentions renewal",
)
SKILL_KEY_HINTS = "↵ run   Esc back to search"
ANSWER_PLACEHOLDERS = {
    "chat": (
        "Ask anything about your files: answers come with [n] links to the files they came "
        "from. To chat about particular files, drop them here or press Ctrl+T on a search "
        "result; Ctrl+V pastes a document."
    ),
}


class Mode(enum.Enum):
    SEARCH = "search"
    CHAT = "chat"
    COMPARE = "compare"

    @property
    def title(self) -> str:
        return self.value.capitalize()


@dataclass(frozen=True)
class SkillMode:
    """A mode for any other panel skill in the registry: type, press Enter, read the answer."""

    value: str  # the skill's registry name, like ``Mode.value``
    title: str
    hint: str


AnyMode = Mode | SkillMode
CLOUD_MODES = (Mode.CHAT, Mode.COMPARE)  # modes with a Model menu and a cloud probe


def skill_modes() -> list[SkillMode]:
    """Registered panel skills that have no hand-built mode, in registration order."""
    built_in = {mode.value for mode in Mode}
    return [
        SkillMode(skill.name, skill.title, f"{skill.description}  (Enter to run)")
        for skill in panel_skills()
        if skill.name not in built_in
    ]


def modes_for(*, assistant: bool, compare: bool, skills: list[SkillMode]) -> list[AnyMode]:
    """Every mode a window with these parts can show, switched on or not, in Tab order."""
    modes: list[AnyMode] = [Mode.SEARCH]
    if assistant:
        modes.append(Mode.CHAT)
    if compare:
        modes.append(Mode.COMPARE)
    return modes + skills


def is_on(mode: AnyMode, enabled: Collection[str]) -> bool:
    """Search, Compare and skill modes are always on; Chat follows its feature switch."""
    always_on = mode is Mode.SEARCH or mode is Mode.COMPARE or isinstance(mode, SkillMode)
    return always_on or mode.value in enabled
