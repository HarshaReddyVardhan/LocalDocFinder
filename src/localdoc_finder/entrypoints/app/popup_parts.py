"""Widget factories for the popup's query row, toolbar, results pane and dock.

The query sits at the top edge, where the eye lands when the hotkey opens the popup. Outside
Search a toolbar under it holds the way back and the conversation's actions as real, labelled
buttons; the modes, Settings, the status and the key hints live in one dock along the bottom.
Each factory returns the widgets it made (and what holds them) so ``SearchWindow`` keeps the
attributes it talks to; the wiring is passed in as callables.
"""

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizeGrip,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.entrypoints.app.mode_bar import ModeBar
from localdoc_finder.entrypoints.app.refine_bar import RefineBar
from localdoc_finder.entrypoints.app.theme import Scheme, settings_icon

DOCK_MARGINS = (20, 8, 10, 4)
TOOLBAR_BUTTON_HEIGHT = 32  # px: big enough to see and hit


@dataclass(frozen=True)
class ResultsPane:
    widget: QWidget
    refine_bar: RefineBar


@dataclass(frozen=True)
class Dock:
    frame: QFrame
    mode_bar: ModeBar
    tab_hint: QFrame
    settings_button: QPushButton
    update_button: QPushButton
    status: QLabel
    hints: QLabel


@dataclass(frozen=True)
class QueryRow:
    layout: QHBoxLayout
    recent_button: QPushButton


@dataclass(frozen=True)
class Toolbar:
    """The bar above the answer outside Search. ``left`` is an empty layout kept for the
    Chat | Sources tabs; the buttons on the right are shown only in the modes they serve."""

    frame: QFrame
    back_button: QPushButton
    left: QHBoxLayout
    new_chat_button: QPushButton
    history_button: QPushButton
    model_button: QPushButton
    cloud_button: QPushButton


def build_query_row(
    query: QWidget, on_close: Callable[[], None], on_recent: Callable[[], None]
) -> QueryRow:
    """The query, as wide as the card, with Recent searches beside it and the close button."""
    close = _header_button("✕", "close", "Close", on_close)
    recent = _toolbar_button("Recent ▾", "Your earlier searches (kept on this PC only)", on_recent)
    recent.setVisible(False)
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addWidget(query, 1)
    row.addWidget(recent, 0, Qt.AlignmentFlag.AlignVCenter)
    row.addWidget(close, 0, Qt.AlignmentFlag.AlignVCenter)
    return QueryRow(row, recent)


def build_toolbar(
    *,
    on_back: Callable[[], None],
    on_new_chat: Callable[[], None],
    on_history: Callable[[], None],
    on_model: Callable[[], None],
    on_answer_better: Callable[[], None],
) -> Toolbar:
    """Back to search on the left; New chat, History, Model and Answer better on the right."""
    back = _toolbar_button("← Back to search", "Return to Search (Esc)", on_back)
    new_chat = _toolbar_button(
        "+ New chat", "Start a fresh conversation (the current one stays in History)", on_new_chat
    )
    history = _toolbar_button("History ▾", "Reopen an earlier conversation", on_history)
    model = _toolbar_button("Model ▾", "Choose the cloud model", on_model)
    cloud = _toolbar_button(
        "☁ Answer better",
        "Ask the cloud model instead; you see what is sent first",
        on_answer_better,
    )
    for button in (new_chat, history, model, cloud):
        button.setVisible(False)
    left = QHBoxLayout()
    left.setSpacing(6)
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addWidget(back)
    row.addLayout(left)
    row.addStretch(1)
    for button in (new_chat, history, model, cloud):
        row.addWidget(button)
    frame = QFrame()
    frame.setObjectName("toolbar")
    row.setContentsMargins(0, 0, 0, 0)
    frame.setLayout(row)
    frame.setVisible(False)
    return Toolbar(frame, back, left, new_chat, history, model, cloud)


def build_dock(
    scheme: Scheme,
    grip_parent: QWidget,
    *,
    on_mode: Callable[[str], None],
    on_settings: Callable[[], None],
    on_restart: Callable[[], None],
) -> Dock:
    """The band along the bottom: the modes and Settings over the status and the key hints."""
    mode_bar = ModeBar()
    mode_bar.setObjectName("modeBar")
    mode_bar.chosen.connect(on_mode)
    tab_hint = _tab_hint()
    settings_button = _header_button("", "settingsButton", "Settings", on_settings)
    settings_button.setIcon(settings_icon(scheme))
    update_button = _header_button("", "updateButton", "", on_restart)  # hidden until downloaded
    update_button.setVisible(False)
    status, hints = _caption("status"), _caption("hints")
    status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    top = QHBoxLayout()
    top.setSpacing(6)
    top.addWidget(mode_bar)
    top.addSpacing(6)
    top.addWidget(tab_hint)
    top.addStretch(1)  # empty dock space is where the card is dragged from
    top.addWidget(update_button)
    top.addWidget(settings_button)
    bottom = QHBoxLayout()
    bottom.setSpacing(8)
    bottom.addWidget(status, 1)
    bottom.addWidget(hints)
    grip = QSizeGrip(grip_parent)
    bottom.addWidget(grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
    frame = QFrame()
    frame.setObjectName("dock")
    column = QVBoxLayout(frame)
    column.setContentsMargins(*DOCK_MARGINS)
    column.setSpacing(2)
    column.addLayout(top)
    column.addLayout(bottom)
    return Dock(
        frame,
        mode_bar,
        tab_hint,
        settings_button,
        update_button,
        status,
        hints,
    )


def _caption(name: str) -> QLabel:
    label = QLabel("")
    label.setObjectName(name)
    return label


def _tab_hint() -> QFrame:
    """A key cap and its meaning, set apart from the mode tabs."""
    chip = QFrame()
    chip.setObjectName("tabHint")
    key = QLabel("Tab")
    key.setObjectName("keyCap")
    text = QLabel("to switch")
    text.setObjectName("tabHintText")
    row = QHBoxLayout(chip)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(key)
    row.addWidget(text)
    return chip


def _header_button(glyph: str, name: str, tip: str, action: Callable[[], None]) -> QPushButton:
    button = QPushButton(glyph)
    button.setObjectName(name)
    button.setToolTip(tip)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # typing stays in the search bar
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.clicked.connect(action)
    return button


def build_results_pane(results: QListWidget, on_refine: Callable[[], None]) -> ResultsPane:
    """The result list under a filter/sort strip that shows only once there are results."""
    refine_bar = RefineBar()
    refine_bar.setVisible(False)
    refine_bar.changed.connect(on_refine)
    widget = QWidget()
    pane = QVBoxLayout(widget)
    pane.setContentsMargins(0, 0, 0, 0)
    pane.setSpacing(6)
    pane.addWidget(refine_bar)
    pane.addWidget(results, 1)
    return ResultsPane(widget, refine_bar)


def _toolbar_button(text: str, tip: str, action: Callable[[], None]) -> QPushButton:
    """A real button: labelled, bordered, 14 px, reachable with the keyboard."""
    button = QPushButton(text)
    button.setObjectName("toolbarButton")
    button.setToolTip(tip)
    button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # keyboard-reachable; a click keeps typing
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setMinimumHeight(TOOLBAR_BUTTON_HEIGHT)
    button.clicked.connect(action)
    return button
