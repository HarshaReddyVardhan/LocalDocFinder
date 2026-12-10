"""The drop-down menus under the footer buttons: recent searches, models and earlier chats.

Each blocks in ``QMenu.exec`` and returns what was picked, so the window can fake them in tests.
"""

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QMenu, QPushButton, QWidget

from localdoc_finder.application.skills.chat import SessionSummary
from localdoc_finder.entrypoints.app.cloud_switcher import CloudChoice

CLEAR_HISTORY = ""  # what the recent-searches menu answers for "Clear history" (never a query)
MANAGE_CLOUD = "manage-cloud"  # what the model menu answers for its "Manage…" entry


def _above(button: QPushButton) -> QPoint:
    return button.mapToGlobal(button.rect().topLeft())


def pick_search(parent: QWidget, button: QPushButton, queries: list[str]) -> str | None:
    """An earlier query, ``CLEAR_HISTORY``, or None."""
    menu = QMenu(parent)
    for query in queries:
        action = menu.addAction(query)
        action.setData(query)
    menu.addSeparator()
    clear = menu.addAction("Clear history")
    picked = menu.exec(_above(button))
    if picked is clear:
        return CLEAR_HISTORY
    return str(picked.data()) if picked is not None else None


def pick_model(
    parent: QWidget, button: QPushButton, choices: list[CloudChoice]
) -> CloudChoice | str | None:
    """One of the choices, ``MANAGE_CLOUD``, or None."""
    menu = QMenu(parent)
    for choice in choices:
        action = menu.addAction(choice.text)
        action.setCheckable(True)
        action.setChecked(choice.current)
        action.setData(choice)
    if choices:
        menu.addSeparator()
    manage = menu.addAction("Manage…")
    picked = menu.exec(_above(button))
    if picked is manage:
        return MANAGE_CLOUD
    data = picked.data() if picked is not None else None
    return data if isinstance(data, CloudChoice) else None


def pick_session(
    parent: QWidget, button: QPushButton, sessions: list[SessionSummary]
) -> int | None:
    """The id of an earlier conversation, or None."""
    menu = QMenu(parent)
    for summary in sessions:
        action = menu.addAction(summary.line().strip())
        action.setData(summary.id)
    picked = menu.exec(_above(button))
    return int(picked.data()) if picked is not None else None
