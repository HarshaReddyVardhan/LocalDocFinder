"""One checkbox per job the active provider can do: Search, Ask & Chat, Match."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from localdoc_finder.app.cloud_model_picker import ModelPicker
from localdoc_finder.core.models.catalog import ROLE_CHAT, ROLE_MATCH_SCORER

AUTO_TIP = "cloud when this PC can't"
JOB_TIPS = {
    ROLE_CHAT: "Ask, Chat and questions about code are answered by the cloud model",
    ROLE_MATCH_SCORER: "Match scores each requirement with the cloud model",
}
SEARCH_TIP = "The cloud reads your documents and queries to find results; the index is rebuilt"


class JobCheck(QCheckBox):
    """A job's checkbox. Unchecked, checked, or (a saved "when this PC can't") partly checked;
    a click always flips to checked or unchecked, never into the partial state."""

    def nextCheckState(self) -> None:  # noqa: N802
        self.setCheckState(
            Qt.CheckState.Unchecked
            if self.checkState() == Qt.CheckState.Checked
            else Qt.CheckState.Checked
        )

    def show_policy(self, policy: str) -> None:
        """Show a saved routing choice: ``cloud`` checked, ``auto`` partly, ``local`` not."""
        state = {
            "cloud": Qt.CheckState.Checked,
            "auto": Qt.CheckState.PartiallyChecked,
        }.get(policy, Qt.CheckState.Unchecked)
        self.setCheckState(state)
        self.setToolTip(AUTO_TIP if state == Qt.CheckState.PartiallyChecked else "")


class JobsBox(QWidget):
    """Emits what the user ticked; the tab saves it and then redraws every control from disk."""

    job_toggled = Signal(str, bool)  # role, wanted in the cloud
    search_toggled = Signal(bool)
    search_model_chosen = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.title = QLabel("")
        self.search = JobCheck("Search")
        self.chat = JobCheck("Ask && Chat")
        self.match = JobCheck("Match")
        self.search_model = ModelPicker("Search model")
        self.search_model.star.setVisible(False)  # favourites are for chat models
        self.search_hint = QLabel(SEARCH_TIP)
        self.search_hint.setWordWrap(True)
        self.chat.setToolTip(JOB_TIPS[ROLE_CHAT])
        self.match.setToolTip(JOB_TIPS[ROLE_MATCH_SCORER])
        self.search_row = QWidget()  # the picker and its note: only for a provider that embeds
        under = QVBoxLayout(self.search_row)
        under.setContentsMargins(0, 0, 0, 0)
        under.addWidget(self.search_model)
        under.addWidget(self.search_hint)
        checks = QHBoxLayout()
        for box in (self.search, self.chat, self.match):
            checks.addWidget(box)
        checks.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addLayout(checks)
        layout.addWidget(self.search_row)
        self.chat.clicked.connect(lambda: self._clicked(ROLE_CHAT, self.chat))
        self.match.clicked.connect(lambda: self._clicked(ROLE_MATCH_SCORER, self.match))
        self.search.clicked.connect(lambda: self.search_toggled.emit(self._ticked(self.search)))
        self.search_model.chosen.connect(self.search_model_chosen)

    @staticmethod
    def _ticked(box: QCheckBox) -> bool:
        return box.checkState() == Qt.CheckState.Checked

    def _clicked(self, role: str, box: QCheckBox) -> None:
        self.job_toggled.emit(role, self._ticked(box))

    def set_provider(self, label: str) -> None:
        self.title.setText(f"Use {label} for")

    def set_policies(self, chat: str, match: str) -> None:
        self.chat.show_policy(chat)
        self.match.show_policy(match)

    def set_search(
        self,
        *,
        supported: bool,
        enabled: bool,
        unsupported_tip: str = "",
        offered: bool = True,
    ) -> None:
        """Search is greyed out where the provider cannot embed, and hidden when ``offered`` is
        false (the setup wizard has no model manager to switch the embedder with)."""
        self.search.setVisible(offered)
        self.search.setEnabled(supported)
        self.search.setChecked(enabled and supported)
        self.search.setToolTip(SEARCH_TIP if supported else unsupported_tip)
        self.search_row.setVisible(offered and supported)
