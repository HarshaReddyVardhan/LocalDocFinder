"""The hotkey popup: a search bar and an Explorer-style result list, nothing else.

Search : type; Enter opens, Ctrl+Enter reveals, Shift+Enter opens in VS Code, Ctrl+T chats with it
Chat   : start with ``?``, press Tab, or Ctrl+T on a result; with nothing pinned it answers from
         the index with clickable [n] citations; Ctrl+V pastes long text as a scratch document
Compare: Tab again; add documents and say what to look for (starters include resume vs job)
Esc goes back to Search from every other mode and closes the window from Search (unloading
the model); Tab (or a click on a pill) switches the mode. The
window is a rounded card that can be dragged anywhere and resized; Search hides when it loses the
focus, the other modes stay until Esc so an answer can be read beside another app. Models, health
and settings live in the Settings window.
"""

import logging
import os
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import TypeVar

from PySide6.QtCore import (
    QEvent,
    QObject,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QHideEvent,
    QKeySequence,
    QResizeEvent,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.application.documents import DocumentError
from localdoc_finder.application.features import FEATURES
from localdoc_finder.application.llm.citations import CITE_SCHEME, link_citations
from localdoc_finder.application.llm.rag import CODE_KINDS, Source
from localdoc_finder.application.project_guess import guess_project
from localdoc_finder.application.search.result_view import SortOrder, refine
from localdoc_finder.application.settings import SettingsError
from localdoc_finder.application.skills.chat import SessionSummary
from localdoc_finder.application.skills.search import SearchResult
from localdoc_finder.entrypoints.app.answer_render import ThrottledMarkdown
from localdoc_finder.entrypoints.app.assistant import (
    STEP_WRITING,
    AssistantService,
    ChatState,
    CloudPreview,
    Delta,
    Event,
    Failed,
    Finished,
    Step,
)
from localdoc_finder.entrypoints.app.card_window import SHADOW, CardWindow
from localdoc_finder.entrypoints.app.chat_log import (
    FOLLOW_UP_PLACEHOLDER,
    ChatTranscript,
    ModeMemory,
    elapsed_text,
    parse_citation,
)
from localdoc_finder.entrypoints.app.cloud_dialog import CloudAnswer, confirm_cloud_dialog
from localdoc_finder.entrypoints.app.cloud_switcher import CloudChoice, CloudSwitcher
from localdoc_finder.entrypoints.app.compare_controller import CompareController
from localdoc_finder.entrypoints.app.compare_panel import (
    ComparePanel,
    ask_pasted_text,
    ask_path,
    pick_documents,
)
from localdoc_finder.entrypoints.app.controller import (
    Launcher,
    ResultRow,
    SearchOutcome,
    SearchService,
    foreground_title,
    result_rows,
)
from localdoc_finder.entrypoints.app.dropped_files import dropped_files
from localdoc_finder.entrypoints.app.jobs import (
    _CallJob,
    _CloudProbeJob,
    _ConsentJob,
    _PreviewJob,
    _SearchJob,
    _Signals,
    _StreamJob,
    _WarmJob,
)
from localdoc_finder.entrypoints.app.mode_bar import ModeBar, ModeSwitcher
from localdoc_finder.entrypoints.app.modes import (
    ANSWER_PLACEHOLDERS,
    CHAT_EXAMPLES,
    CHAT_INTRO,
    CHAT_KEY_HINT,
    CLOUD_MODES,
    KEY_HINTS,
    PLACEHOLDERS,
    SKILL_KEY_HINTS,
    AnyMode,
    Mode,
    SkillMode,
    is_on,
    modes_for,
    skill_modes,
)
from localdoc_finder.entrypoints.app.popup_menus import (
    MANAGE_CLOUD,
    pick_model,
    pick_search,
    pick_session,
)
from localdoc_finder.entrypoints.app.popup_parts import (
    build_dock,
    build_query_row,
    build_results_pane,
    build_toolbar,
)
from localdoc_finder.entrypoints.app.recent_searches import RecentSearches
from localdoc_finder.entrypoints.app.result_delegate import ROW_ROLE, ResultDelegate
from localdoc_finder.entrypoints.app.reveal_filter import RevealButtonFilter
from localdoc_finder.entrypoints.app.sources_panel import SourcesView, file_source
from localdoc_finder.entrypoints.app.theme import (
    Scheme,
    popup_style,
    search_icon,
    settings_icon,
    style_check_boxes,
)
from localdoc_finder.entrypoints.app.toast import ToastKind, show_toast

logger = logging.getLogger(__name__)

EXPANDED_HEIGHT = 580  # including the shadow margin
POPUP_WIDTH = 860
MIN_WIDTH = 560
PAGE_MARGINS = (20, 14, 20, 14)  # around the query and the results, above the dock
DEBOUNCE_MS = 180
# The keyword-only first page is painted only if the full search is still out after this long:
# a fast local embedder answers sooner (no flicker), a slow cloud one never leaves a blank list.
FIRST_PAINT_MS = 120
_T = TypeVar("_T")
MAINTAIN_MS = 15_000
STREAM_STOP_WAIT_SECONDS = 10.0  # how long ending a chat waits for the answer to stop
SCRATCH_MIN_CHARS = 200  # pasted text longer than this (or multi-line) becomes a scratch document
ANSWER_TAB, SOURCES_TAB = "answer", "sources"  # the toolbar's Chat | Sources (N) tabs
PROGRESS_TICK_MS = 250  # the spinner and the seconds counter while an answer is awaited


class SearchWindow(CardWindow):
    settings_requested = Signal()  # the gear in the header: the app owns the Settings window
    cloud_settings_requested = Signal()  # "Manage…" in the model menu: Settings on its Cloud tab
    restart_requested = Signal()  # "Restart to update" in the header: the app owns the updater
    mode_bar: ModeSwitcher  # the popup's pills, or the workspace's sidebar

    def __init__(
        self,
        service: SearchService,
        launcher: Launcher,
        thumbs_dir: Path,
        assistant: AssistantService | None = None,
        *,
        comparer: CompareController | None = None,
        features: Callable[[], Collection[str]] = lambda: FEATURES,
    ) -> None:
        super().__init__()
        self._service = service
        self._assistant = assistant
        self._comparer = comparer
        self.compare_panel: ComparePanel | None = None  # built with the UI; events may come first
        self._features = features  # asked each time: Settings can switch features on or off
        self._last_text = ""
        self.cloud_confirm: Callable[[CloudPreview], CloudAnswer] = confirm_cloud_dialog
        self.choose_session: Callable[[list[SessionSummary]], int | None] = self._session_menu
        self.choose_search: Callable[[list[str]], str | None] = self._search_menu
        self._launcher = launcher
        self._thumbs_dir = thumbs_dir
        self._generation = 0
        self._dialogs = 0  # dialogs currently open on top of the popup
        self._stream_job: _StreamJob | None = None
        self._results: list[SearchResult] = []  # what the list shows (filtered, sorted)
        self._found: list[SearchResult] = []  # everything the last search returned
        self._sources: list[Source] = []
        self._project: str | None = None
        self._mode: AnyMode = Mode.SEARCH
        self._skill_modes = skill_modes() if assistant is not None else []
        self._chat = ChatState()
        self._transcript = ChatTranscript()  # the conversation on screen; kept across modes
        self._memory = ModeMemory()  # what the query box held in each mode
        self._answer_text = ""  # the answer of a skill mode (Chat keeps its turns in _transcript)
        self._pool = QThreadPool.globalInstance()
        self._signals = _Signals()
        self._signals.done.connect(self._on_outcome)
        self._signals.streamed.connect(self._on_event)
        self._signals.status.connect(self._set_status)
        self._init_cloud_state()
        self._build_ui()
        self._renderer = ThrottledMarkdown(self.answer, self._shown_text, self)
        self._init_progress()
        self._init_search_stages()
        self._recent = RecentSearches(
            service,
            say=self.status.setText,
            choose=lambda queries: self._in_dialog(lambda: self.choose_search(queries)),
            run=self.rerun,
        )
        self._maintain = QTimer(self)
        self._maintain.setInterval(MAINTAIN_MS)
        self._maintain.timeout.connect(self.maintain_model)
        self.input.textChanged.connect(self._on_text)
        self.list.currentRowChanged.connect(self._relayout_rows)
        self.list.itemActivated.connect(lambda _item: self.activate_selected())
        self.sources_list.itemActivated.connect(lambda _item: self.activate_selected())
        self.input.installEventFilter(self)
        self._reveal_filter = RevealButtonFilter(
            self.list,
            lambda: self._mode is Mode.SEARCH,
            self.reveal_selected,
            self.copy_result_path,
        )
        QShortcut(QKeySequence("Esc"), self).activated.connect(self._on_escape)
        QShortcut(QKeySequence("Ctrl+Shift+C"), self).activated.connect(
            lambda: self.copy_result_path(self.list.currentRow())
        )
        self._apply_mode()

    def reload_context(self) -> None:
        """Settings changed: end any chat (its model/route may differ) and rebuild lazily."""
        if self._mode is Mode.CHAT or self._mode not in self.available_modes():
            self.set_mode(Mode.SEARCH)
        elif self._assistant is not None and self._assistant.session_active:
            self._end_chat("settings changed")
        self._reset_chat()  # the new model or route may not fit the old conversation
        self._service.reset()
        if self._assistant is not None:
            self._assistant.reset()
        self._refresh_mode_bar()  # features may have been switched on or off in Settings

    def apply_scheme(self, scheme: Scheme) -> None:
        """Restyle the popup for light or dark (the Settings theme choice changed)."""
        self._scheme = scheme
        self.setStyleSheet(popup_style(scheme))
        style_check_boxes(self, scheme)
        if hasattr(self, "input"):
            self.input.removeAction(self._search_action)
            self._add_search_icon()
        if hasattr(self, "settings_button"):
            self.settings_button.setIcon(settings_icon(scheme))
        self.update()

    def _build_ui(self) -> None:
        self._fitting = False  # a resize of our own, not the user's grip
        self._expanded_height = EXPANDED_HEIGHT
        self.setWindowTitle("LocalDoc Finder")
        self.setMinimumWidth(MIN_WIDTH)
        self.resize(POPUP_WIDTH, EXPANDED_HEIGHT)
        self._build_core_widgets()
        self._build_body()
        self._card = card = QFrame()
        card.setObjectName("card")
        page = QVBoxLayout()
        page.setContentsMargins(*PAGE_MARGINS)
        page.setSpacing(12)
        query_row = build_query_row(self.input, self.dismiss, self.show_recent)
        self.recent_button = query_row.recent_button
        page.addLayout(query_row.layout)
        page.addWidget(self._build_toolbar())
        page.addWidget(self.body, 1)
        inner = QVBoxLayout(card)
        inner.setContentsMargins(1, 1, 1, 1)  # clear of the hairline the window paints
        inner.setSpacing(0)
        inner.addLayout(page, 1)
        inner.addWidget(self._build_dock())
        outer = QVBoxLayout(self)
        outer.setContentsMargins(SHADOW, SHADOW, SHADOW, SHADOW)
        outer.addWidget(card)
        self.apply_scheme(self._scheme)

    def _build_core_widgets(self) -> None:
        """The query box, the result list and the answer page every layout arranges."""
        self.input = QLineEdit()
        self.input.setObjectName("query")
        self.input.setClearButtonEnabled(True)  # the ✕ at the end empties the box in one click
        self._add_search_icon()
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setItemDelegate(ResultDelegate(self._thumbs_dir, self.list))
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.answer = QTextBrowser()
        self.answer.setOpenLinks(False)  # citation links are handled here, not navigated to
        self.answer.anchorClicked.connect(self._on_link)
        self.input.setAcceptDrops(False)  # dropped files go to the window: they pin to a chat
        self.setAcceptDrops(True)

    def _build_body(self) -> None:
        """Results beside the answer, and the Compare panel, stacked in ``self.body``."""
        split = QSplitter()
        split.setHandleWidth(10)
        split.addWidget(self._build_results_pane())
        split.addWidget(self._build_answer_column())
        split.setSizes([320, 680])  # outside Search the answer matters most
        self.body = QStackedWidget()
        self.body.addWidget(split)
        self.compare_panel = self._build_compare_panel()

    def _make_sources_view(self) -> SourcesView:
        """A list of cited files with the actions every file row has."""
        return SourcesView(
            self._thumbs_dir,
            on_open=self.open_source,
            on_copy_path=self.copy_source_path,
            on_show=self.reveal_source,
            on_copy_name=self.copy_source_name,
        )

    def _build_answer_column(self) -> QWidget:
        """The answer, or (the Sources tab) the files it used, in one place."""
        self.sources = self._make_sources_view()
        self.sources_list = self.sources  # the list is the view
        self._answer_column = QStackedWidget()
        self._answer_column.addWidget(self.answer)
        self._answer_column.addWidget(self.sources)
        self._answer_column.addWidget(self._build_empty_chat())
        return self._answer_column

    def _build_empty_chat(self) -> QWidget:
        """What an empty chat shows: one plain line and three questions to click."""
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(18, 24, 18, 18)
        column.setSpacing(10)
        intro = QLabel(CHAT_INTRO)
        intro.setObjectName("emptyChatIntro")
        intro.setWordWrap(True)
        column.addWidget(intro)
        self.example_buttons: list[QPushButton] = []
        for question in CHAT_EXAMPLES:
            button = QPushButton(question)
            button.setObjectName("starterChip")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.clicked.connect(lambda _checked=False, q=question: self.ask_example(q))
            self.example_buttons.append(button)
            column.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
        column.addStretch(1)
        self._empty_chat = page
        return page

    def ask_example(self, question: str) -> None:
        """A clicked example: ask it as if it had been typed."""
        self.input.setText(question)
        self.submit()

    def _build_compare_panel(self) -> ComparePanel | None:
        """The Compare panel, with its dialogs kept on top of the popup."""
        if self._comparer is None:
            return None
        panel = ComparePanel(
            self._comparer,
            pick_files=lambda: self._in_dialog(pick_documents),
            ask_for_path=lambda: self._in_dialog(ask_path),
            ask_for_text=lambda: self._in_dialog(ask_pasted_text),
            open_path=self._launcher.open_path,
            confirm_cloud=lambda preview: self._in_dialog(lambda: self.cloud_confirm(preview)),
            sources_view=self._make_sources_view(),
        )
        panel.status_changed.connect(self._set_status)
        panel.cited_changed.connect(lambda _count: self._refresh_tabs())
        panel.citation_chosen.connect(self._show_compared_file)
        panel.sources_view.itemActivated.connect(lambda _item: self.activate_selected())
        panel.instruction.installEventFilter(self)  # Tab switches modes from the box too
        self.body.addWidget(panel)
        return panel

    def _build_results_pane(self) -> QWidget:
        pane = build_results_pane(self.list, self._show_refined)
        self.refine_bar, self.results_pane = pane.refine_bar, pane.widget
        return pane.widget

    def _add_search_icon(self) -> None:
        self._search_action = self.input.addAction(
            search_icon(self._scheme), QLineEdit.ActionPosition.LeadingPosition
        )

    def _build_toolbar(self) -> QFrame:
        """Back to search and the conversation's actions, above the answer outside Search."""
        bar = build_toolbar(
            on_back=self.back_to_search,
            on_new_chat=self.new_chat,
            on_history=self.show_history,
            on_model=self.show_model_menu,
            on_answer_better=self.answer_better,
        )
        self.toolbar, self.toolbar_left = bar.frame, bar.left
        self.back_button, self.new_chat_button = bar.back_button, bar.new_chat_button
        self.history_button, self.model_button = bar.history_button, bar.model_button
        self.cloud_button = bar.cloud_button
        self.tabs = ModeBar()  # Chat | Sources (N), in the bar's reserved left slot
        self.tabs.chosen.connect(self._choose_tab)
        self.tabs.setVisible(False)
        bar.left.addWidget(self.tabs)
        self._tab = ANSWER_TAB
        return bar.frame

    def _build_dock(self) -> QFrame:
        dock = build_dock(
            self._scheme,
            self,
            on_mode=self._choose_mode,
            on_settings=self.open_settings,
            on_restart=self.restart_requested.emit,
        )
        self.mode_bar, self.tab_hint = dock.mode_bar, dock.tab_hint
        self.settings_button, self.update_button = dock.settings_button, dock.update_button
        self.status, self.hints = dock.status, dock.hints
        return dock.frame

    def _init_search_stages(self) -> None:
        """Timers and state of the search: debounce, then an instant keyword page, then the full
        results."""
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self.run_search)
        self._signals.quick_done.connect(self._on_quick_outcome)
        self._first_paint = QTimer(self)  # the full search's head start over the keyword pass
        self._first_paint.setSingleShot(True)
        self._first_paint.timeout.connect(self._paint_quick)
        self._quick_outcome: SearchOutcome | None = None  # keyword pass, waiting for its moment
        self._full_pending = False  # the full search of the current query has not returned
        self._quick_painted = False  # the list shows the keyword pass, not yet the full results

    def _init_cloud_state(self) -> None:
        self._signals.cloud_checked.connect(self._on_cloud_checked)
        self._signals.preview_ready.connect(self._on_preview)
        self._signals.consent_checked.connect(self._on_consent_checked)
        self._mode_token = 0  # which mode switch a cloud probe answers
        self._cloud_ready = False  # a provider with a key is configured (set by the probe)
        # mode, question, forced ("Answer better") or routed, generation of the request
        self._pending_cloud: tuple[AnyMode, str, bool, int] | None = None
        self.cloud_switcher: CloudSwitcher | None = None  # set by the app: it owns the settings
        self.choose_model: Callable[[list[CloudChoice]], CloudChoice | str | None] = (
            self._model_menu
        )

    def offer_update(self, version: str) -> None:
        """Keep a downloaded update in view until the user restarts (the tray balloon fades)."""
        self.update_button.setText(f"Restart to update to {version}")
        self.update_button.setToolTip("Restart LocalDoc Finder to install the downloaded update")
        self.update_button.setVisible(True)

    def open_settings(self) -> None:
        """Hide the popup (it stays on top) and ask the app for the Settings window."""
        self.dismiss()
        self.settings_requested.emit()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._fitting and self.body.isVisible():  # the user's grip: remember the height
            self._expanded_height = self.height()

    # ------------------------------------------------------------------ modes
    @property
    def mode(self) -> AnyMode:
        return self._mode

    def all_modes(self) -> list[AnyMode]:
        """Every mode this window can show, switched on or not, in Tab order."""
        return modes_for(
            assistant=self._assistant is not None,
            compare=self.compare_panel is not None,
            skills=self._skill_modes,
        )

    def available_modes(self) -> list[AnyMode]:
        """Search and Compare always; Chat only when the user switched it on."""
        enabled = self._features()
        return [m for m in self.all_modes() if is_on(m, enabled)]

    def _has_mode(self, mode: Mode) -> bool:
        return mode in self.available_modes()

    def _next_mode(self) -> AnyMode:
        modes = self.available_modes()
        return modes[(modes.index(self._mode) + 1) % len(modes)]

    def _choose_mode(self, value: str) -> None:
        """A pill was clicked."""
        mode = next((m for m in self.available_modes() if m.value == value), None)
        if mode is not None:
            self.set_mode(mode)
        self.mode_bar.set_current(self._mode.value)  # a refused switch keeps the old pill lit
        self.input.setFocus()

    def set_mode(self, mode: AnyMode) -> None:
        if mode is self._mode:
            return
        if mode not in self.available_modes():
            return
        leaving_chat = self._mode is Mode.CHAT
        self._memory.save(self._mode.value, self.input.text())
        self._timer.stop()  # a pending search belongs to the Search box, not to the next mode
        self._stop_progress()
        if self._mode is Mode.COMPARE and self.compare_panel is not None:
            self.compare_panel.stop()  # a comparison must not keep the model busy unseen
        self._mode = mode
        self._generation += 1  # invalidates anything still streaming
        if not leaving_chat:  # ending a chat cancels the stream itself, and waits for it
            self._cancel_stream()
        self._apply_mode()
        self._set_input_quietly(self._memory.recall(mode.value))
        if leaving_chat:
            self._end_chat("left chat mode")
        if mode is Mode.CHAT:
            self._begin_chat()

    def _apply_mode(self) -> None:
        searching = self._mode is Mode.SEARCH
        mode = self._mode
        self.set_docked(not searching)  # a chat or comparison is a window to come back to
        self._refresh_mode_bar()
        self.status.clear()  # the last mode's message would read as this one's
        self._refresh_placeholder()
        self.body.setCurrentIndex(self._body_index())
        self._check_cloud_async()
        self.results_pane.setVisible(searching)  # elsewhere it lists sources, once there are some
        self._answer_column.setVisible(not searching)
        self.answer.setVisible(not searching)
        self.answer.setPlaceholderText(ANSWER_PLACEHOLDERS.get(mode.value, ""))
        self.toolbar.setVisible(not searching)
        self.history_button.setVisible(mode is Mode.CHAT)
        self.new_chat_button.setVisible(mode is Mode.CHAT)
        self.recent_button.setVisible(searching)
        self._tab = ANSWER_TAB  # every mode opens on its answer
        self._show_tab()
        self._restore_answer()
        self.input.setVisible(mode is not Mode.COMPARE)  # Compare has its own instruction box
        self._fit_height()
        if mode is Mode.COMPARE and self.compare_panel is not None:
            self.compare_panel.refresh()  # the route may have changed since it was last shown
            self.compare_panel.instruction.setFocus()
        else:
            self.input.setFocus()

    def _refresh_placeholder(self) -> None:
        mode = self._mode
        following_up = mode is Mode.CHAT and (self._chat.session_id is not None or self._transcript)
        if following_up:
            text = FOLLOW_UP_PLACEHOLDER
        else:
            text = mode.hint if isinstance(mode, SkillMode) else PLACEHOLDERS[mode.value]
        self.input.setPlaceholderText(text)

    def _restore_answer(self) -> None:
        """Show what this mode last showed: the chat's conversation, otherwise an empty page."""
        if self._mode is Mode.CHAT and self._transcript:
            self._renderer.show(self._transcript.markdown())
            self._sources = self._transcript.latest_sources()
        else:
            self.answer.clear()
            self._answer_text = ""
            self._sources = []
        self._refresh_sources()

    def _set_input_quietly(self, text: str) -> None:
        """Put ``text`` in the query box without starting a search or a ``?`` switch."""
        self.input.blockSignals(True)
        self.input.setText(text)
        self.input.blockSignals(False)

    def _shown_text(self) -> str:
        return self._transcript.markdown() if self._mode is Mode.CHAT else self._answer_text

    def _refresh_mode_bar(self) -> None:
        """Pills and key hints for the modes on; with only Search there is nothing to switch."""
        modes = self.available_modes()
        every = self.all_modes()
        self.mode_bar.set_modes([(m.value, m.title, m in modes) for m in every])
        self.mode_bar.set_current(self._mode.value)
        self.mode_bar.setVisible(len(every) > 1)  # switched-off modes show greyed out
        self.tab_hint.setVisible(len(modes) > 1)  # nothing to switch to with Search alone
        if isinstance(self._mode, SkillMode):
            self.hints.setText(SKILL_KEY_HINTS)
            return
        hint = KEY_HINTS[self._mode.value]
        if self._mode is Mode.SEARCH and not self._has_mode(Mode.CHAT):
            hint = hint.replace(CHAT_KEY_HINT, "")
        self.hints.setText(hint)

    def _fit_height(self) -> None:
        """Search shows only the bar until there is something to list; other modes need room."""
        expanded = self._mode is not Mode.SEARCH or bool(self._found)
        self.body.setVisible(expanded)
        for layout in (self._card.layout(), self.layout()):  # inner first: the outer reads it
            if layout is not None:
                layout.activate()  # drop the stale minimum height before shrinking
        height = self._expanded_height if expanded else self.compact_height()
        self._fitting = True
        try:
            self.resize(self.width(), height)
        finally:
            self._fitting = False

    def compact_height(self) -> int:
        """Just the pills, the search bar and the status line (with the body hidden)."""
        layout = self.layout()
        return layout.sizeHint().height() if layout is not None else EXPANDED_HEIGHT

    def _check_cloud_async(self) -> None:
        """The cloud button shows in Chat when a provider with a key is configured.

        Found out in the background: the answer may need the whole skill context built first.
        """
        self.cloud_button.setVisible(False)
        self.model_button.setVisible(False)
        self._cloud_ready = False
        self._mode_token += 1
        if self._assistant is None or self._mode not in CLOUD_MODES:
            return
        self._pool.start(_CloudProbeJob(self._mode_token, self._assistant, self._signals))

    def _on_cloud_checked(self, token: int, available: bool, destination: str) -> None:
        if token == self._mode_token:  # not a stale answer for a mode we already left
            self._cloud_ready = available and self._mode in CLOUD_MODES
            # Compare has no "Answer better": its model menu and consent preview are enough.
            self.cloud_button.setVisible(self._cloud_ready and self._mode is not Mode.COMPARE)
            self.model_button.setVisible(self._cloud_ready and self.cloud_switcher is not None)
            # Name the model on the button itself, so it shows before any message is sent.
            model = destination.split(" / ", 1)[-1] if destination else ""
            self.model_button.setText(f"Model: {model} ▾" if model else "Model ▾")
            self.model_button.setToolTip(
                f"Choose the cloud model\nNow: {destination}"
                if destination
                else "Choose the cloud model"
            )
            tip = "Ask the cloud model instead; you see what is sent first"
            self.cloud_button.setToolTip(
                f"{tip}\nDestination: {destination}" if destination else tip
            )

    def _body_index(self) -> int:
        if self._mode is Mode.COMPARE:
            return self.body.indexOf(self.compare_panel) if self.compare_panel is not None else 0
        return 0

    def _begin_chat(self) -> None:
        assert self._assistant is not None
        assistant, signals = self._assistant, self._signals

        def prepare() -> str:
            # Off the UI thread: finding the route may reach the model server.
            if assistant.answers_in_cloud():
                return "Ready"  # nothing loads on this PC for a cloud answer
            signals.status.emit("loading the chat model…")
            assistant.begin_chat()
            return "chat model ready"

        self._pool.start(_CallJob(signals, prepare, ""))

    def _start_stream(self, events: Iterator[Event]) -> None:
        self._cancel_stream()
        self._stream_job = _StreamJob(self._generation, events, self._signals)
        self._pool.start(self._stream_job)

    def _cancel_stream(self) -> _StreamJob | None:
        job, self._stream_job = self._stream_job, None
        if job is not None:
            job.cancel()
        return job

    def _end_chat(self, reason: str) -> None:
        self._stop_progress()
        stopping = self._cancel_stream()  # the answer must stop before its model is unloaded
        if self._assistant is not None:
            assistant = self._assistant

            def end() -> None:
                if stopping is not None:
                    stopping.finished.wait(STREAM_STOP_WAIT_SECONDS)
                assistant.end_chat(reason)

            self._pool.start(_CallJob(self._signals, end, ""))
        # The conversation (session, pinned files, transcript) stays: the model is freed, and the
        # next message continues the session, reloading the model on the way.

    def _reset_chat(self) -> None:
        """Forget the conversation: a new session, no pinned files, an empty transcript."""
        self._chat.reset()
        self._transcript.clear()
        self._sources = []
        self._tab = ANSWER_TAB
        self._show_tab()
        self._refresh_sources()

    def new_chat(self) -> None:
        """The "New chat" button: drop the conversation but stay in Chat with the model loaded."""
        if self._mode is not Mode.CHAT:
            return
        self._generation += 1  # whatever is still streaming belongs to the old conversation
        self._cancel_stream()
        self._stop_progress()
        self._reset_chat()
        self._restore_answer()
        self._refresh_placeholder()
        self.status.setText("new chat")
        self.toast("New chat started")
        self.input.setFocus()

    def toast(self, text: str, kind: ToastKind = "info") -> None:
        """A short notice over the popup that fades by itself."""
        show_toast(self._card, text, kind)

    # ------------------------------------------------------------------ progress
    def _init_progress(self) -> None:
        self._progress_step, self._progress_started, self._progress_frame = "", 0.0, 0
        self._progress = QTimer(self)
        self._progress.setInterval(PROGRESS_TICK_MS)
        self._progress.timeout.connect(self._tick_progress)

    def _begin_progress(self, step: str) -> None:
        """Show ``step`` with a spinner and the seconds so far, until the answer starts."""
        self._progress_step = step
        if not self._progress.isActive():
            self._progress_started = time.monotonic()
            self._progress_frame = 0
            self._progress.start()
        self._paint_progress()

    def _tick_progress(self) -> None:
        self._progress_frame += 1
        self._paint_progress()

    def _paint_progress(self) -> None:
        seconds = int(time.monotonic() - self._progress_started)
        self.status.setText(elapsed_text(self._progress_step, seconds, self._progress_frame))

    def _stop_progress(self) -> None:
        self._progress.stop()

    def _set_status(self, text: str) -> None:
        if text:
            self.status.setText(text)

    def maintain_model(self) -> None:
        """Unload the model when idle, unplugged or a fullscreen app starts."""
        if self._assistant is None:
            return
        service = self._assistant
        if not self.isVisible() and not service.session_active:
            self._maintain.stop()  # nothing to watch: no window, no loaded model
            return

        def check() -> str:
            reason = service.maintain()
            return f"chat model unloaded ({reason})" if reason else ""

        self._pool.start(_CallJob(self._signals, check, ""))

    # ------------------------------------------------------------------ show / hide
    def summon(self) -> None:
        self._project = guess_project(foreground_title())
        self._place()
        self.show()
        self.raise_()
        self.activateWindow()
        if self._mode is Mode.COMPARE and self.compare_panel is not None:
            self.compare_panel.instruction.setFocus()
        else:
            self.input.setFocus()
            self.input.selectAll()
        self._maintain.start()
        if self._mode is Mode.SEARCH:
            self._pool.start(_WarmJob(self._service))  # hides the model-load delay while typing
        mode = "  ·  on battery: searching on CPU" if self._on_battery() else ""
        self.status.setText((f"project: {self._project}" if self._project else "") + mode)

    def _on_escape(self) -> None:
        """Esc: from a chat, a comparison or any answer, back to Search; in Search, close."""
        if self._mode is Mode.SEARCH:
            self.dismiss()
        else:
            self.back_to_search()

    def back_to_search(self) -> None:
        """The toolbar's "Back to search" (and Esc): return to Search; the chat is kept."""
        self.set_mode(Mode.SEARCH)
        self.mode_bar.set_current(self._mode.value)
        self.input.setFocus()

    def dismiss(self) -> None:
        """Esc: hide the window and release the chat model. The mode and the conversation stay,
        so the next summon continues where the user left off."""
        self.hide()
        self._maintain.stop()
        if self.compare_panel is not None:
            self.compare_panel.stop()
        if self._assistant is not None:
            self._end_chat("closed")

    def _on_battery(self) -> bool:
        try:
            return self._service.on_battery()
        except Exception:  # noqa: BLE001  # no index or model server yet: the status line is cosmetic
            return False

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        super().hideEvent(event)
        if self._assistant is not None:
            self._assistant.revoke_consent()  # consent never outlives the visible window

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        focus_lost = event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow()
        if focus_lost and self.isVisible():  # hide after a grace period for transient focus
            QTimer.singleShot(150, self._hide_if_inactive)

    def _hide_if_inactive(self) -> None:
        # A dialog opened from here (cloud preview, file picker) takes the focus: the popup must
        # not vanish from under it. Only Search behaves like a launcher; an answer, a chat or a
        # comparison is read beside other windows, so those stay until Esc.
        if self._mode is not Mode.SEARCH:
            return
        if self.isActiveWindow() or self._dialogs or QApplication.activeModalWidget() is not None:
            return
        if QApplication.activePopupWidget() is not None:  # one of our drop-downs is open
            return
        self.hide()  # the chat session (if any) stays; idle timeout unloads it later

    # ------------------------------------------------------------------ search history
    def show_recent(self) -> None:
        """Pick an earlier search from a menu and run it again."""
        self._recent.show()

    def rerun(self, query: str) -> None:
        """Put an earlier query in the bar; typing it fires the usual debounced search."""
        self.input.setText(query)
        self.input.setFocus()
        self._recent.remember(query)

    def _search_menu(self, queries: list[str]) -> str | None:
        return pick_search(self, self.recent_button, queries)

    # ------------------------------------------------------------------ chat history
    def show_history(self) -> None:
        """Pick an earlier conversation from a menu and continue it."""
        if self._assistant is None or self._mode is not Mode.CHAT:
            return
        try:
            sessions = self._assistant.recent_sessions()
        except RuntimeError as exc:
            self.status.setText(f"⚠ {exc}")
            return
        if not sessions:
            self.status.setText("no earlier conversations yet")
            return
        chosen = self._in_dialog(lambda: self.choose_session(sessions))
        if chosen is not None:
            self.reopen_session(chosen)

    def show_model_menu(self) -> None:
        """Pick the cloud model from a menu: each provider with a key, its model and favourites."""
        switcher = self.cloud_switcher
        if switcher is None:
            return
        try:
            choices = switcher.choices()
        except (SettingsError, RuntimeError) as exc:
            self.status.setText(f"⚠ {exc}")
            return
        chosen = self._in_dialog(lambda: self.choose_model(choices))
        if chosen == MANAGE_CLOUD:
            self.dismiss()
            self.cloud_settings_requested.emit()
        elif isinstance(chosen, CloudChoice):
            try:
                switcher.choose(chosen)
            except (SettingsError, RuntimeError) as exc:
                self.status.setText(f"⚠ {exc}")
                return
            self.status.setText(f"chat model: {chosen.text}")
            self._check_cloud_async()  # the tooltip names the new destination
            if self.compare_panel is not None and self._mode is Mode.COMPARE:
                self.compare_panel.refresh()  # its footer names where the comparison now goes

    def _model_menu(self, choices: list[CloudChoice]) -> CloudChoice | str | None:
        return pick_model(self, self.model_button, choices)

    def _session_menu(self, sessions: list[SessionSummary]) -> int | None:
        return pick_session(self, self.history_button, sessions)

    def reopen_session(self, session_id: int) -> None:
        """Show an earlier conversation; the next message continues it."""
        if self._assistant is None:
            return
        self._generation += 1
        self._cancel_stream()
        try:
            transcript = self._assistant.reopen(session_id, self._chat)
        except RuntimeError as exc:
            self.status.setText(f"⚠ {exc}")
            return
        self._stop_progress()
        # Only the pinned files are known again; which passages answered each turn is not stored.
        restored = [file_source(path) for path in self._chat.pinned]
        self._transcript.replace_with_history(transcript, restored)
        self._sources = []
        self._tab = ANSWER_TAB
        self._show_tab()
        self._refresh_sources()
        self._renderer.show(self._transcript.markdown())
        self._refresh_placeholder()
        details = self._chat.describe()
        self.status.setText(f"reopened chat {session_id}" + (f"  ·  {details}" if details else ""))
        self.toast("Chat history reopened")

    def _in_dialog(self, call: Callable[[], _T]) -> _T:
        """Run something that opens a dialog, keeping the popup visible meanwhile."""
        self._dialogs += 1
        try:
            return call()
        finally:
            self._dialogs -= 1
            self.activateWindow()  # the focus returns here when the dialog closes

    def shutdown(self) -> None:
        """The app is quitting: stop any answer and unload every model, now.

        Runs on the UI thread and waits: the process is about to end, so a background job
        would never finish, and the GPU would be left holding the model.
        """
        self._maintain.stop()
        if self.compare_panel is not None:
            self.compare_panel.shutdown()
        job = self._cancel_stream()
        if job is not None:
            job.finished.wait(STREAM_STOP_WAIT_SECONDS)
        if self._assistant is not None:
            self._assistant.end_chat("quitting")
        self._service.release()

    # ------------------------------------------------------------------ input
    def _on_text(self, text: str) -> None:
        if self._mode is Mode.SEARCH and text.startswith("?") and self._has_mode(Mode.CHAT):
            self._set_input_quietly("")  # the "?" was never a search to come back to
            self.set_mode(Mode.CHAT)
            if question := text[1:].lstrip():
                self._set_input_quietly(question)
            return
        if self._mode is Mode.SEARCH:
            self._timer.start()

    def submit(self) -> None:
        """Enter in Chat or a skill mode: send the text to the model."""
        text = self.input.text().strip()
        if not text or self._assistant is None:
            return
        self._generation += 1
        self._last_text = text
        self._begin_progress("thinking…")
        if isinstance(self._mode, SkillMode):
            self._answer_text = ""
            self.answer.clear()
            self._start_stream(self._assistant.run_skill(self._mode.value, text))
            return
        if self._mode is Mode.CHAT:
            self._transcript.begin_turn(text)  # earlier turns stay on screen above it
            self._sources = []  # the Sources tab keeps every earlier turn's files
            self._tab = ANSWER_TAB  # and the new answer is what the user wants to see
            self._show_tab()
            self._refresh_tabs()
            self._renderer.show(self._transcript.markdown())
            self.input.clear()
            self._refresh_placeholder()
        if self._cloud_ready:  # routing may send this to the cloud: find out before asking
            self._pool.start(_ConsentJob(self._generation, self._assistant, self._signals))
        else:
            self._send_locally_routed(text)

    def _send_locally_routed(self, text: str) -> None:
        """Send as the settings route it (the local model, unless routing says otherwise)."""
        assert self._assistant is not None
        self._start_stream(self._assistant.chat(text, self._chat))

    def _on_consent_checked(self, generation: int, needs_consent: bool) -> None:
        if generation != self._generation:  # a newer question replaced this one
            return
        if needs_consent:  # routed to the cloud, and not yet agreed: preview, then ask
            self._start_preview(self._last_text, forced=False)
        else:
            self._send_locally_routed(self._last_text)

    def answer_better(self) -> None:
        """Re-ask the last question in the cloud, after showing exactly what would be sent."""
        if not self._last_text or self._mode is not Mode.CHAT:
            return
        self._start_preview(self._last_text, forced=True)

    def _start_preview(self, question: str, *, forced: bool) -> None:
        """Prepare what a cloud request would send. ``forced`` is the user's "Answer better"; the
        other kind is a request their routing sends to the cloud anyway."""
        assistant = self._assistant
        if assistant is None or self._mode is not Mode.CHAT:
            return
        mode, chat = self._mode, self._chat
        self._pending_cloud = (mode, question, forced, self._generation)
        self._begin_progress("preparing what will be sent…")
        self.cloud_button.setEnabled(False)
        self._pool.start(
            _PreviewJob(
                lambda: assistant.cloud_preview_chat(question, chat, escalate=forced), self._signals
            )
        )

    def _on_preview(self, preview: object, error: str) -> None:
        """The preview is ready: show it, and send only what the user approves."""
        self.cloud_button.setEnabled(True)
        self._stop_progress()
        pending, self._pending_cloud = self._pending_cloud, None
        assistant = self._assistant
        if pending is None or assistant is None:
            return
        mode, question, forced, generation = pending
        if mode is not self._mode or generation != self._generation:
            return  # the user moved on while it was being prepared
        if error:
            self.status.setText(error)
            return
        if preview is None:
            self.status.setText(
                "no cloud provider is configured (add one in Settings → Cloud & Privacy)"
            )
            return
        assert isinstance(preview, CloudPreview)
        if assistant.consent_remembered():  # agreed once already: no dialog, no wait
            answer = CloudAnswer(send=True)
        else:
            answer = self._in_dialog(lambda: self.cloud_confirm(preview))
        if not answer.send:
            self.status.setText("cancelled: nothing was sent")
            return
        self._generation += 1
        self._clear_current_answer()  # "Answer better" replaces the answer it improves
        self._begin_progress(f"asking {preview.destination}…")
        remember = answer.remember
        chat = assistant.chat_escalated if forced else assistant.chat_routed
        self._start_stream(chat(question, self._chat, remember))  # the very request previewed

    def _on_event(self, generation: int, event: Event) -> None:
        if generation != self._generation:
            return
        if isinstance(event, Step):
            self._begin_progress(event.text)
            return
        if self._progress.isActive():  # the first token (or the end) stops the counter
            self._stop_progress()
            self.status.setText(STEP_WRITING)
        if isinstance(event, Delta):
            self._append_answer(event.text)
            self._renderer.schedule()
        elif isinstance(event, Finished):
            self._renderer.flush()
            self._finish_answer(event)
        elif isinstance(event, Failed):
            self._renderer.stop()
            self._set_answer(f"**{event.message}**")
            self._renderer.flush()
            self.status.setText(event.message)

    def _append_answer(self, text: str) -> None:
        if self._mode is Mode.CHAT:
            self._transcript.current.answer += text
        else:
            self._answer_text += text

    def _set_answer(self, text: str) -> None:
        if self._mode is Mode.CHAT:
            self._transcript.current.answer = text
        else:
            self._answer_text = text

    def _clear_current_answer(self) -> None:
        """Empty the answer being written (the question above it stays)."""
        self._set_answer("")
        if self._mode is Mode.CHAT:
            self._transcript.current.sources = []
            self._refresh_sources()
        self._renderer.flush()

    def _finish_answer(self, event: Finished) -> None:
        if event.note:
            self._append_answer(event.note)
        self._sources = event.sources
        if self._mode is Mode.CHAT:
            self._transcript.current.sources = event.sources  # [n] now link, turn by turn
            self._renderer.flush()
        elif event.sources:  # now the [n] markers can link to their sources
            self._renderer.show(link_citations(self._answer_text, event.sources))
        self._refresh_sources()
        self._refresh_placeholder()
        pinned = self._chat.describe() if self._mode is Mode.CHAT else ""
        suffix = f"  ·  {pinned}" if pinned else ""
        self.status.setText("done" + suffix)

    # ------------------------------------------------------------------ search
    def run_search(self) -> None:
        if self._mode is not Mode.SEARCH:
            return  # the box now holds another mode's text
        query = self.input.text().strip()
        self._generation += 1
        self._first_paint.stop()
        self._quick_outcome = None
        self._full_pending = self._quick_painted = False
        if not query:
            self._found = self._results = []
            self.list.clear()
            self.refine_bar.setVisible(False)
            self._fit_height()
            return
        self._full_pending = True
        self._first_paint.start(FIRST_PAINT_MS)
        args = (self._generation, query, self._project, self._service, self._signals)
        self._pool.start(_SearchJob(*args))
        self._pool.start(_SearchJob(*args, quick=True))

    def _on_outcome(self, generation: int, outcome: SearchOutcome) -> None:
        if generation != self._generation or self._mode is not Mode.SEARCH:
            return  # a newer query is already running
        refining = self._quick_painted
        self._full_pending = self._quick_painted = False
        self._first_paint.stop()
        self._quick_outcome = None
        self.show_results(outcome, keep_selection=refining)

    def _on_quick_outcome(self, generation: int, outcome: SearchOutcome) -> None:
        if generation != self._generation or self._mode is not Mode.SEARCH:
            return  # a newer query is already running
        if not self._full_pending:
            return  # the full results got here first: the keyword page is redundant
        self._quick_outcome = outcome
        if not self._first_paint.isActive():  # the full search is already late
            self._paint_quick()

    def _paint_quick(self) -> None:
        """Show the keyword pass while the full search is still out. A failure or an empty page
        is left for the full search to report: it would only flash and be replaced."""
        outcome = self._quick_outcome
        if outcome is None or not self._full_pending or outcome.message or not outcome.results:
            return
        self._quick_outcome = None
        self._quick_painted = True
        self.show_results(outcome)
        self.status.setText(f"{len(outcome.results)} keyword matches  ·  refining…")

    def show_results(self, outcome: SearchOutcome, *, keep_selection: bool = False) -> None:
        """Show a search's results. ``keep_selection`` keeps the highlighted file if it is still
        in the list (the full results replacing the keyword page)."""
        picked = self.selected()
        previous = picked.path if keep_selection and picked is not None else None
        self._found = outcome.results
        self.refine_bar.set_results(self._found)
        self.refine_bar.setVisible(bool(self._found))
        self._fill_list()
        if previous is not None:
            self._reselect(previous)
        self._fit_height()
        if outcome.message:
            self.status.setText(outcome.message)
        elif outcome.results:
            self.status.setText(f"{len(outcome.results)} results in {outcome.milliseconds:.0f} ms")
        else:
            self.status.setText("No results.")

    def _fill_list(self) -> None:
        """Show ``_found`` as the refine bar says. In memory only: no new search."""
        self._results = refine(self._found, self.refine_bar.ext, self.refine_bar.order)
        # "Less relevant" headings only make sense while the search's own order is shown
        divide = self.refine_bar.order is SortOrder.RELEVANCE
        self.list.setUpdatesEnabled(False)  # one repaint for the whole refill
        self.list.clear()
        for row in result_rows(self._results, divide_weak=divide):
            item = QListWidgetItem(f"{row.name}\n{row.path}")  # the delegate draws from ROW_ROLE
            item.setData(ROW_ROLE, row)
            self.list.addItem(item)
        self.list.setUpdatesEnabled(True)
        if self._results:
            self.list.setCurrentRow(0)

    def _reselect(self, path: str) -> None:
        """Put the highlight back on ``path`` if the refreshed list still has it."""
        for row, result in enumerate(self._results):
            if result.path == path:
                self.list.setCurrentRow(row)
                return

    def _show_refined(self) -> None:
        """The user picked another file type or sort order."""
        self._fill_list()
        shown, total = len(self._results), len(self._found)
        self.status.setText(f"{shown} of {total} results" if shown != total else f"{total} results")
        self.input.setFocus()

    def _relayout_rows(self, _row: int) -> None:
        """The selected row grows to show its snippet, so row heights must be recomputed."""
        self.list.scheduleDelayedItemsLayout()

    # ------------------------------------------------------------------ actions
    def selected(self) -> SearchResult | None:
        row = self.list.currentRow()
        return self._results[row] if 0 <= row < len(self._results) else None

    def selected_source(self) -> Source | None:
        return self._sources_view().current_source()

    # ------------------------------------------------------------------ the Sources tab
    def _sources_view(self) -> SourcesView:
        """The list of files the mode in front shows (Compare has its own)."""
        if self._mode is Mode.COMPARE and self.compare_panel is not None:
            return self.compare_panel.sources_view
        return self.sources

    def _refresh_sources(self) -> None:
        """Chat lists every file the conversation used; other modes, the latest answer's."""
        shown = self._transcript.all_sources() if self._mode is Mode.CHAT else self._sources
        self.sources.set_sources(shown)
        self._refresh_tabs()

    def _refresh_tabs(self) -> None:
        """Chat | Sources (N): shown for a chat and a comparison, with the file count."""
        tabbed = self._mode in (Mode.CHAT, Mode.COMPARE)
        self.tabs.setVisible(tabbed)
        if not tabbed:
            return
        first = "Chat" if self._mode is Mode.CHAT else "Answer"
        count = self._sources_view().count()
        self.tabs.set_modes([(ANSWER_TAB, first, True), (SOURCES_TAB, f"Sources ({count})", True)])
        self.tabs.set_current(self._tab)

    def _show_tab(self) -> None:
        wanted = self._tab == SOURCES_TAB
        if self._mode is Mode.COMPARE and self.compare_panel is not None:
            self.compare_panel.show_sources(wanted)
        elif self._mode is Mode.SEARCH:
            return  # the column is hidden; leave its pages as they are
        elif wanted:
            self._answer_column.setCurrentWidget(self.sources)
        elif self._mode is Mode.CHAT and not self._transcript:
            self._answer_column.setCurrentWidget(self._empty_chat)
        else:
            self._answer_column.setCurrentWidget(self.answer)

    def _choose_tab(self, value: str) -> None:
        self._tab = value
        self._show_tab()
        self._refresh_tabs()
        if value == ANSWER_TAB:
            self.input.setFocus()
        else:
            self._sources_view().setFocus()  # Enter opens, Ctrl+C copies, as in Search

    def _show_compared_file(self, path: str) -> None:
        """A clicked [n] in a comparison: switch to its Sources tab and highlight that file."""
        panel = self.compare_panel
        if panel is None:
            return
        self._tab = SOURCES_TAB
        self._show_tab()
        self._refresh_tabs()
        panel.sources_view.select_path(path)
        panel.sources_view.setFocus()

    def show_source(self, source: Source) -> None:
        """A clicked citation: switch to Sources and highlight that file."""
        self._tab = SOURCES_TAB
        self._show_tab()
        self._refresh_tabs()
        self.sources.select_path(source.path)
        self.sources.setFocus()

    def activate_selected(self) -> None:
        """Enter on a list item: open the result, or jump to the cited source."""
        if self._mode is Mode.SEARCH:
            self.open_selected()
        elif (source := self.selected_source()) is not None:
            self.open_source(source)

    def open_source(self, source: Source) -> None:
        """Code opens in the editor at its line; documents (PDF, Word, images) in their app."""
        if source.kind in CODE_KINDS:
            self._launcher.open_at(source.path, source.start_line)
        else:
            self._launcher.open_path(source.path)

    def _on_link(self, url: QUrl) -> None:
        if url.scheme() != CITE_SCHEME:
            return
        cited = parse_citation(url.path())
        if cited is None:
            return
        turn, number = cited
        if self._mode is Mode.CHAT:  # each turn's [n] opens that turn's own sources
            source = self._transcript.source_for(turn, number)
        else:
            source = next((s for s in self._sources if s.n == number), None)
        if source is None:
            return
        if self._mode is Mode.CHAT:
            self.show_source(source)
        else:
            self.open_source(source)

    def copy_source_path(self, source: Source) -> None:
        QGuiApplication.clipboard().setText(os.path.normpath(source.path))
        self.toast("Path copied", "success")

    def copy_source_name(self, source: Source) -> None:
        QGuiApplication.clipboard().setText(Path(source.path).name)
        self.toast("File name copied", "success")

    def reveal_source(self, source: Source) -> None:
        """Show a cited file in Explorer; the popup stays, the answer is read beside it."""
        self._launcher.reveal_path(source.path)

    def open_selected(self) -> None:
        if (result := self.selected()) is not None:
            self._after_launch()
            self._launcher.open_file(result)

    def _after_launch(self) -> None:
        """A file was opened from a result: the launcher steps aside for the app it opened."""
        self.hide()

    def copy_result_path(self, row: int) -> None:
        """Copy the path of result ``row`` (the copy button on a row, or Ctrl+Shift+C)."""
        item = self.list.item(row) if row >= 0 else None
        data = item.data(ROW_ROLE) if item is not None else None
        if self._mode is not Mode.SEARCH or not isinstance(data, ResultRow):
            return
        QGuiApplication.clipboard().setText(os.path.normpath(data.path))
        self.toast("Path copied", "success")

    def reveal_selected(self) -> None:
        if (result := self.selected()) is not None:
            self._after_launch()
            self._launcher.reveal(result)

    def code_selected(self) -> None:
        if (result := self.selected()) is not None:
            self._after_launch()
            self._launcher.open_in_editor(result)

    def chat_with_selected(self) -> None:
        """Ctrl+T on a search result: pin it and switch to Chat mode."""
        result = self.selected()
        if result is None or not self._has_mode(Mode.CHAT) or self._mode is not Mode.SEARCH:
            return
        self._reset_chat()
        self._chat.pinned = [result.path]
        self.set_mode(Mode.CHAT)
        self.status.setText(f"chatting with {Path(result.path).name}")

    # ------------------------------------------------------------------ drag and drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        wanted = self._mode is Mode.COMPARE or self._has_mode(Mode.CHAT)
        if wanted and dropped_files(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        paths = dropped_files(event.mimeData())
        if not paths:
            return
        if self._mode is Mode.COMPARE and self.compare_panel is not None:
            event.acceptProposedAction()
            self.compare_panel.add_files(paths)  # anywhere on the popup adds to the comparison
            return
        if not self._has_mode(Mode.CHAT):
            return
        event.acceptProposedAction()
        self.pin_files(paths)

    def pin_files(self, paths: list[str]) -> None:
        """Files dropped on the popup: chat about them (added to the chat already open)."""
        assert self._assistant is not None
        names = ", ".join(Path(p).name for p in paths)
        if self._mode is not Mode.CHAT:
            if not (self._transcript or self._chat.session_id is not None):
                self._reset_chat()
                self._chat.pinned = list(paths)
                self.set_mode(Mode.CHAT)
                self.status.setText(f"chatting with {names}")
                self.toast(f"Pinned {names}", "success")
                return
            self.set_mode(Mode.CHAT)  # a chat is already open: the files join it
        try:
            self._assistant.pin(paths, self._chat)
        except (DocumentError, RuntimeError) as exc:
            self.status.setText(f"⚠ {exc}")
            self.toast(str(exc), "error")
            return
        self.status.setText(f"pinned {names}  ·  {self._chat.describe()}")
        self.toast(f"Pinned {names}", "success")

    def paste_scratch(self) -> bool:
        """Ctrl+V in Chat mode: long or multi-line text becomes a scratch document."""
        text = QGuiApplication.clipboard().text()
        if self._mode is not Mode.CHAT or not (len(text) > SCRATCH_MIN_CHARS or "\n" in text):
            return False
        self._chat.scratch = text
        self.status.setText(f"pasted document attached ({len(text)} chars)")
        self.toast("Pasted document attached", "success")
        return True

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is self.input and event.type() == QEvent.Type.KeyPress:
            return self._handle_key(event)
        if (
            self.compare_panel is not None
            and obj is self.compare_panel.instruction
            and event.type() == QEvent.Type.KeyPress
            and event.key() == Qt.Key.Key_Tab  # type: ignore[attr-defined]  # KeyPress event
        ):
            self.set_mode(self._next_mode())  # Tab switches modes from the instruction box too
            return True
        return super().eventFilter(obj, event)

    def _handle_key(self, event: object) -> bool:
        key = event.key()  # type: ignore[attr-defined]
        modifiers = event.modifiers()  # type: ignore[attr-defined]
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        if key == Qt.Key.Key_Tab:
            self.set_mode(self._next_mode())
            return True
        if ctrl and key == Qt.Key.Key_T:
            self.chat_with_selected()
            return True
        if ctrl and key == Qt.Key.Key_V:
            return self.paste_scratch()
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            view = self.list if self._mode is Mode.SEARCH else self.sources_list
            row = view.currentRow() + (1 if key == Qt.Key.Key_Down else -1)
            view.setCurrentRow(max(0, min(view.count() - 1, row)))
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return self._handle_enter(ctrl, bool(modifiers & Qt.KeyboardModifier.ShiftModifier))
        return False

    def _handle_enter(self, ctrl: bool, shift: bool) -> bool:
        if self._mode is not Mode.SEARCH:
            if ctrl:
                self.activate_selected()
            else:
                self.submit()
            return True
        self._recent.remember(self.input.text())  # a search the user acted on is worth keeping
        if ctrl:
            self.reveal_selected()
        elif shift:
            self.code_selected()
        else:
            self.open_selected()
        return True
