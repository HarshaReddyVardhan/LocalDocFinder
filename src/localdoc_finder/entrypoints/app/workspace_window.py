"""The workspace layout: the same search, chat and compare as the popup, in a framed window.

A sidebar lists the modes (Ctrl+1..9) and Settings, the middle holds the query and the results or
the answer, and an inspector on the right shows the selected result with its actions (Ctrl+I
hides it). Unlike the popup it is an ordinary window: it stays open when another app takes the
focus or a file is opened, and its close button sends it back to the tray. Chosen in Settings >
General > Appearance; the classic popup stays the default.
"""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import (
    QCloseEvent,
    QCursor,
    QGuiApplication,
    QKeySequence,
    QMouseEvent,
    QPaintEvent,
    QShortcut,
)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.modes import Mode
from localdoc_finder.entrypoints.app.result_delegate import ROW_ROLE
from localdoc_finder.entrypoints.app.theme import Scheme, style_check_boxes
from localdoc_finder.entrypoints.app.window import SearchWindow
from localdoc_finder.entrypoints.app.workspace_parts import (
    UNIT,
    Inspector,
    SideNav,
    build_sidebar,
    build_status_bar,
)
from localdoc_finder.entrypoints.app.workspace_theme import workspace_palette, workspace_style

WORKSPACE_SIZE = (1200, 760)  # px, the first time it opens
MIN_SIZE = (820, 520)
MODE_KEYS = 9  # Ctrl+1 .. Ctrl+9
EMPTY_START = (
    "Type to search your files.\n↑ ↓ move   Enter open   Ctrl+Enter show in folder   ? ask"
)
EMPTY_SEARCHING = "Searching…"
EMPTY_NONE = "No files match “{query}”.\nTry fewer or other words, or start with ? to ask in Chat."


class WorkspaceWindow(SearchWindow):
    """``SearchWindow`` with the workspace's arrangement and an ordinary window's manners."""

    # An ordinary framed window in every mode: a taskbar button, behind other apps when used.
    _LAUNCHER_FLAGS = Qt.WindowType.Window
    _DOCKED_FLAGS = Qt.WindowType.Window

    def _build_ui(self) -> None:
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)  # no card shadow
        self._fitting = False
        self._expanded_height = WORKSPACE_SIZE[1]
        self._inspector_wanted = True
        self.setWindowTitle("LocalDoc Finder")
        self.setMinimumSize(*MIN_SIZE)
        self.resize(*WORKSPACE_SIZE)
        self._build_core_widgets()
        self._build_body()
        sidebar = build_sidebar(on_search=self.focus_search, on_settings=self.open_settings)
        self._nav: SideNav = sidebar.nav
        self.mode_bar, self.tab_hint = sidebar.nav, sidebar.tab_hint
        self.settings_button = sidebar.settings_button
        status_bar = build_status_bar(self.restart_requested.emit)
        self.status, self.hints = status_bar.status, status_bar.hints
        self.update_button = status_bar.update_button
        self.inspector = Inspector(
            [
                ("Open", "Enter", self.open_selected),
                ("Show in folder", "Ctrl+Enter", self.reveal_selected),
                ("Chat about this file", "Ctrl+T", self.chat_with_selected),
                ("Open in VS Code", "Shift+Enter", self.code_selected),
                (
                    "Copy path",
                    "Ctrl+Shift+C",
                    lambda: self.copy_result_path(self.list.currentRow()),
                ),
            ]
        )
        self._build_empty_state()
        centre = QHBoxLayout()
        centre.setContentsMargins(0, 0, 0, 0)
        centre.setSpacing(0)
        centre.addWidget(sidebar.frame)
        centre.addWidget(self._build_main_column(), 1)
        centre.addWidget(self.inspector)
        self._card = root = QFrame()
        root.setObjectName("workspaceRoot")
        column = QVBoxLayout(root)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addLayout(centre, 1)
        column.addWidget(status_bar.frame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(root)
        self._add_shortcuts()
        self.list.currentRowChanged.connect(self._refresh_inspector)
        self.apply_scheme(self._scheme)

    def _build_main_column(self) -> QWidget:
        """The query and the conversation's toolbar in a header band, the body under it."""
        self.recent_button = QPushButton("Recent ▾")
        self.recent_button.setObjectName("toolbarButton")
        self.recent_button.setToolTip("Your earlier searches (kept on this PC only)")
        self.recent_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.recent_button.clicked.connect(self.show_recent)
        query_row = QHBoxLayout()
        query_row.setSpacing(2 * UNIT)
        query_row.addWidget(self.input, 1)
        query_row.addWidget(self.recent_button)
        header = QFrame()
        header.setObjectName("mainHeader")
        header_column = QVBoxLayout(header)
        header_column.setContentsMargins(3 * UNIT, 2 * UNIT, 3 * UNIT, 2 * UNIT)
        header_column.setSpacing(2 * UNIT)
        header_column.addLayout(query_row)
        header_column.addWidget(self._build_toolbar())
        main = QWidget()
        column = QVBoxLayout(main)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(header)
        column.addWidget(self.body, 1)
        return main

    def _build_empty_state(self) -> None:
        """A centred line over the empty result list: how to start, searching, or no match."""
        self.empty_state = QLabel(EMPTY_START, self.list.viewport())
        self.empty_state.setObjectName("emptyState")
        self.empty_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state.setWordWrap(True)
        self.empty_state.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.list.viewport().installEventFilter(self)

    def _add_shortcuts(self) -> None:
        for keys, action in (
            ("Ctrl+K", self.focus_search),
            ("Ctrl+,", self.open_settings),
            ("Ctrl+I", self.toggle_inspector),
            ("Ctrl+N", self._new_chat_here),
        ):
            QShortcut(QKeySequence(keys), self).activated.connect(action)
        for index in range(MODE_KEYS):
            QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self).activated.connect(
                lambda i=index: self.choose_mode_at(i)
            )

    # ------------------------------------------------------------------ look
    def apply_scheme(self, scheme: Scheme) -> None:
        """Repaint in the workspace colours for light or dark."""
        self._scheme = scheme
        self.setPalette(workspace_palette(scheme))
        self.setStyleSheet(workspace_style(scheme))
        style_check_boxes(self, scheme)
        if hasattr(self, "input"):
            self.input.removeAction(self._search_action)
            self._add_search_icon()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        QWidget.paintEvent(self, event)  # the frame and the style sheet paint it, not the card

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        QWidget.mousePressEvent(self, event)  # the title bar moves it

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        QWidget.mouseMoveEvent(self, event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        QWidget.mouseReleaseEvent(self, event)

    # ------------------------------------------------------------------ an ordinary window
    def set_docked(self, docked: bool) -> None:
        """Always docked: a framed window with a taskbar button in every mode."""

    def _place(self) -> None:
        """Centred on the screen under the mouse the first time; where the user left it after."""
        if self._placed:
            return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        frame = self.frameGeometry()
        frame.moveCenter(screen.availableGeometry().center())
        self.move(frame.topLeft())
        self._placed = True

    def _fit_height(self) -> None:
        self.body.setVisible(True)  # the window keeps the size the user gave it

    def _hide_if_inactive(self) -> None:
        """Stays open beside other apps: only Esc or the close button hide it."""

    def _after_launch(self) -> None:
        """Opening a file keeps the workspace open behind the app that opens it."""

    def open_settings(self) -> None:
        self.settings_requested.emit()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """The title bar's close: back to the tray, releasing the model like Esc does."""
        event.ignore()
        self.dismiss()

    def _on_escape(self) -> None:
        """Esc in Search first empties the query; on an empty query it hides the window."""
        if self._mode is Mode.SEARCH and self.input.text():
            self.input.clear()
            return
        super()._on_escape()

    # ------------------------------------------------------------------ keys
    def focus_search(self) -> None:
        """Ctrl+K: to Search, with the query selected for typing over."""
        if self._mode is not Mode.SEARCH:
            self.back_to_search()
        self.input.setFocus()
        self.input.selectAll()

    def choose_mode_at(self, index: int) -> None:
        """Ctrl+N: the Nth mode of the sidebar (a switched-off one is refused)."""
        values = self._nav.values()
        if 0 <= index < len(values):
            self._choose_mode(values[index])

    def toggle_inspector(self) -> None:
        self._inspector_wanted = not self._inspector_wanted
        self._sync_inspector()

    def _new_chat_here(self) -> None:
        if self._mode is Mode.CHAT:
            self.new_chat()

    # ------------------------------------------------------------------ inspector and states
    def _apply_mode(self) -> None:
        super()._apply_mode()
        self._sync_inspector()
        self._sync_empty_state()

    def _fill_list(self) -> None:
        super()._fill_list()
        self._sync_empty_state()
        self._refresh_inspector()

    def run_search(self) -> None:
        super().run_search()
        self._sync_empty_state()
        self._refresh_inspector()

    def _sync_inspector(self) -> None:
        """Shown in Search when wanted; the answer needs the room in the other modes."""
        self.inspector.setVisible(self._inspector_wanted and self._mode is Mode.SEARCH)
        self.inspector.buttons[2].setEnabled(self._has_mode(Mode.CHAT))  # Chat about this file

    def _refresh_inspector(self, _row: int = -1) -> None:
        item = self.list.currentItem()
        row = item.data(ROW_ROLE) if item is not None else None
        self.inspector.show_row(row if isinstance(row, ResultRow) else None)

    def _sync_empty_state(self) -> None:
        query = self.input.text().strip()
        if self._mode is not Mode.SEARCH or self.list.count():
            self.empty_state.hide()
            return
        if not query:
            text = EMPTY_START
        elif self._full_pending:
            text = EMPTY_SEARCHING
        else:
            text = EMPTY_NONE.format(query=query)
        self.empty_state.setText(text)
        self.empty_state.setGeometry(self.list.viewport().rect())
        self.empty_state.show()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is self.list.viewport() and event.type() == QEvent.Type.Resize:
            self.empty_state.setGeometry(self.list.viewport().rect())
        return super().eventFilter(obj, event)
