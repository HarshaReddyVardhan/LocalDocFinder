"""Widget factories for the popup's query row, results pane and dock.

The query sits at the top edge, where the eye lands when the hotkey opens the popup; everything
that is not the query (the modes, the menus, Settings, the status and the key hints) lives in one
dock along the bottom. Each factory returns the widgets it made (and what holds them) so
``SearchWindow`` keeps the attributes it talks to; the wiring is passed in as callables.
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
    cloud_button: QPushButton
    model_button: QPushButton
    history_button: QPushButton
    recent_button: QPushButton
    new_chat_button: QPushButton


def build_query_row(query: QWidget, on_close: Callable[[], None]) -> QHBoxLayout:
    """The query, as wide as the card, and the close button at its end."""
    close = _header_button("✕", "close", "Close (Esc)", on_close)
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addWidget(query, 1)
    row.addWidget(close, 0, Qt.AlignmentFlag.AlignVCenter)
    return row


def build_dock(
    scheme: Scheme,
    grip_parent: QWidget,
    *,
    on_mode: Callable[[str], None],
    on_settings: Callable[[], None],
    on_restart: Callable[[], None],
    on_answer_better: Callable[[], None],
    on_model: Callable[[], None],
    on_history: Callable[[], None],
    on_recent: Callable[[], None],
    on_new_chat: Callable[[], None],
) -> Dock:
    """The band along the bottom: the modes and the menus over the status and the key hints."""
    mode_bar = ModeBar()
    mode_bar.setObjectName("modeBar")
    mode_bar.chosen.connect(on_mode)
    tab_hint = _tab_hint()
    settings_button = _header_button("", "settingsButton", "Settings", on_settings)
    settings_button.setIcon(settings_icon(scheme))
    update_button = _header_button("", "updateButton", "", on_restart)  # hidden until downloaded
    update_button.setVisible(False)
    menus = _menu_buttons(on_answer_better, on_model, on_history, on_recent, on_new_chat)
    status, hints = _caption("status"), _caption("hints")
    status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    top = QHBoxLayout()
    top.setSpacing(6)
    top.addWidget(mode_bar)
    top.addSpacing(6)
    top.addWidget(tab_hint)
    top.addStretch(1)  # empty dock space is where the card is dragged from
    for button in (
        menus.recent,
        menus.new_chat,
        menus.history,
        menus.model,
        menus.cloud,
        update_button,
    ):
        top.addWidget(button)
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
        menus.cloud,
        menus.model,
        menus.history,
        menus.recent,
        menus.new_chat,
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


@dataclass(frozen=True)
class _Menus:
    cloud: QPushButton
    model: QPushButton
    history: QPushButton
    recent: QPushButton
    new_chat: QPushButton


def _menu_buttons(
    on_answer_better: Callable[[], None],
    on_model: Callable[[], None],
    on_history: Callable[[], None],
    on_recent: Callable[[], None],
    on_new_chat: Callable[[], None],
) -> _Menus:
    """Quiet text buttons, each shown only in the modes it serves."""
    cloud_button = QPushButton("Answer better ☁")
    cloud_button.clicked.connect(on_answer_better)
    model_button = QPushButton("Model ▾")
    model_button.setToolTip("Choose the cloud model")
    model_button.clicked.connect(on_model)
    history_button = QPushButton("History ▾")
    history_button.setToolTip("Reopen an earlier conversation")
    history_button.clicked.connect(on_history)
    recent_button = QPushButton("Recent ▾")
    recent_button.setToolTip("Your earlier searches (kept on this PC only)")
    recent_button.clicked.connect(on_recent)
    new_chat_button = QPushButton("New chat")
    new_chat_button.setToolTip("Start a fresh conversation (the current one stays in History)")
    new_chat_button.clicked.connect(on_new_chat)
    for button in (cloud_button, model_button, history_button, recent_button, new_chat_button):
        button.setVisible(False)
        button.setObjectName("footerButton")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
    return _Menus(cloud_button, model_button, history_button, recent_button, new_chat_button)
