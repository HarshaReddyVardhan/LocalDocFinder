"""When each feature uses the cloud, and a button to withdraw "don't ask again"."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from localdoc_finder.core.models.catalog import ROLE_CHAT, ROLE_MATCH_SCORER

POLICY_CHOICES = (
    ("local", "Only when I press Answer better"),
    ("auto", "When the local model can't"),
    ("cloud", "Always use the cloud"),
)
# Shown while a chat model is chosen but Ask & Chat still run locally: a key and a model alone do
# not send anything, which looked like "the cloud does not answer".
LOCAL_HINT = "{model} is set up, but Ask && Chat still use the local model."


class RoutingBox(QWidget):
    """One policy per feature. Emits ``routing_changed(role, policy)`` when the user picks one."""

    routing_changed = Signal(str, str)
    forget_clicked = Signal()
    fallback_changed = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.chat = _policy_combo()
        self.match = _policy_combo()
        self.fallback = QCheckBox("If the cloud fails, answer with the local model")
        self.forget = QPushButton("Forget \u201cdon\u2019t ask again\u201d")
        self.forget.setToolTip("The next cloud request asks for your consent again")
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.use_cloud = QPushButton("Use it for Ask && Chat")
        self.hint_row = QWidget()
        hint_line = QHBoxLayout(self.hint_row)
        hint_line.setContentsMargins(0, 0, 0, 0)
        hint_line.addWidget(self.hint, 1)
        hint_line.addWidget(self.use_cloud)
        self.hint_row.setVisible(False)
        self._chat_model = ""
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow(self.hint_row)
        form.addRow("Ask && Chat uses the cloud", self.chat)
        form.addRow("Match uses the cloud", self.match)
        form.addRow(self.fallback)
        form.addRow(self.forget)
        self.chat.activated.connect(lambda _i: self._picked(ROLE_CHAT, self.chat))
        self.match.activated.connect(lambda _i: self._picked(ROLE_MATCH_SCORER, self.match))
        self.forget.clicked.connect(self.forget_clicked)
        self.fallback.clicked.connect(self.fallback_changed)
        self.use_cloud.clicked.connect(self._use_cloud)

    def set_fallback(self, enabled: bool) -> None:
        self.fallback.setChecked(enabled)

    def set_policies(self, chat: str, match: str, chat_model: str = "") -> None:
        """Show the saved policies; ``chat_model`` is the provider's chat model, if chosen."""
        self.chat.setCurrentIndex(max(0, self.chat.findData(chat)))
        self.match.setCurrentIndex(max(0, self.match.findData(match)))
        self._chat_model = chat_model
        self._show_hint()

    def _picked(self, role: str, combo: QComboBox) -> None:
        self.routing_changed.emit(role, str(combo.currentData()))
        self._show_hint()

    def _use_cloud(self) -> None:
        self.chat.setCurrentIndex(self.chat.findData("cloud"))
        self._picked(ROLE_CHAT, self.chat)

    def _show_hint(self) -> None:
        local = self.chat.currentData() == "local"
        self.hint.setText(LOCAL_HINT.format(model=self._chat_model))
        self.hint_row.setVisible(bool(self._chat_model) and local)


def _policy_combo() -> QComboBox:
    combo = QComboBox()
    for policy, label in POLICY_CHOICES:
        combo.addItem(label, policy)
    return combo
