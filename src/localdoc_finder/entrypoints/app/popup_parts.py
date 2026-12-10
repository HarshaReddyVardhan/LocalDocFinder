"""Widget factories for the popup's header, results pane and footer.

Each returns the widgets it made (and the layout that holds them) so ``SearchWindow`` keeps the
attributes it talks to; the wiring to window behaviour is passed in as callables.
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


@dataclass(frozen=True)
class Header:
    layout: QHBoxLayout
    mode_bar: ModeBar
    tab_hint: QFrame
    settings_button: QPushButton
    update_button: QPushButton


@dataclass(frozen=True)
class ResultsPane:
    widget: QWidget
    refine_bar: RefineBar


@dataclass(frozen=True)
class Footer:
    layout: QHBoxLayout
    status: QLabel
    hints: QLabel
    cloud_button: QPushButton
    model_button: QPushButton
    history_button: QPushButton
    recent_button: QPushButton


def build_header(
    scheme: Scheme,
    *,
    on_mode: Callable[[str], None],
    on_settings: Callable[[], None],
    on_restart: Callable[[], None],
    on_close: Callable[[], None],
) -> Header:
    """Mode pills, a Tab key hint, the Settings gear and a close button."""
    mode_bar = ModeBar()
    mode_bar.chosen.connect(on_mode)
    tab_hint = _tab_hint()
    settings_button = _header_button("", "settingsButton", "Settings", on_settings)
    settings_button.setIcon(settings_icon(scheme))
    update_button = _header_button("", "updateButton", "", on_restart)  # hidden until downloaded
    update_button.setVisible(False)
    close = _header_button("✕", "close", "Close (Esc)", on_close)
    header = QHBoxLayout()
    header.setSpacing(6)
    header.addWidget(mode_bar)
    header.addStretch(1)  # empty header space is where the card is dragged from
    header.addWidget(update_button)
    header.addWidget(tab_hint)
    header.addSpacing(6)
    header.addWidget(settings_button)
    header.addWidget(close)
    return Header(header, mode_bar, tab_hint, settings_button, update_button)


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


def build_footer(
    grip_parent: QWidget,
    *,
    on_answer_better: Callable[[], None],
    on_model: Callable[[], None],
    on_history: Callable[[], None],
    on_recent: Callable[[], None],
) -> Footer:
    """Status, the chat history and "Answer better" buttons, key hints and a resize grip."""
    status = QLabel("")
    status.setObjectName("status")
    status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    hints = QLabel("")
    hints.setObjectName("hints")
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
    for button in (cloud_button, model_button, history_button, recent_button):
        button.setVisible(False)
        button.setObjectName("footerButton")  # quiet text buttons beside the key hints
        button.setCursor(Qt.CursorShape.PointingHandCursor)
    bottom = QHBoxLayout()
    bottom.setSpacing(8)
    bottom.addWidget(status, 1)
    bottom.addWidget(recent_button)
    bottom.addWidget(history_button)
    bottom.addWidget(model_button)
    bottom.addWidget(cloud_button)
    bottom.addWidget(hints)
    grip = QSizeGrip(grip_parent)
    bottom.addWidget(grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
    return Footer(bottom, status, hints, cloud_button, model_button, history_button, recent_button)
