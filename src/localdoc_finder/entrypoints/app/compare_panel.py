"""Compare panel: write what you want, add any number of documents, read the answer.

All decisions are in ``CompareController``; this wires widgets to it and runs its slow steps
(reading documents, the model) on worker threads. Nothing leaves for a cloud model before the
same "what will be sent" dialog Chat uses.
"""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from PySide6.QtCore import QMimeData, QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QKeySequence,
    QResizeEvent,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStyle,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.application.documents import DocumentError
from localdoc_finder.application.llm.citations import CITE_SCHEME
from localdoc_finder.application.llm.rag import Source
from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.skills.compare import Citation
from localdoc_finder.entrypoints.app.assistant import (
    CloudPreview,
    CompareDone,
    Delta,
    Event,
    Failed,
    PreparedCompare,
    Step,
)
from localdoc_finder.entrypoints.app.cloud_dialog import CloudAnswer, confirm_cloud_dialog
from localdoc_finder.entrypoints.app.compare_controller import (
    STARTER_PROMPTS,
    CompareController,
    link_labels,
    starter_selection,
)
from localdoc_finder.entrypoints.app.flow_layout import FlowBar, is_stacked
from localdoc_finder.entrypoints.app.sources_panel import SourcesView

logger = logging.getLogger(__name__)

RENDER_MS = 80  # streamed text is re-rendered at most this often
MIN_LIST_HEIGHT = 96  # px: room for the drop box when the panel is stacked
SIDE_SIZES = [300, 560]  # documents | answer, side by side
STACKED_SIZES = [200, 400]  # documents / answer, one above the other
INSTRUCTION_MAX_HEIGHT = 84  # px: about three lines, then it scrolls
STOP_WAIT_SECONDS = 10.0  # how long closing the panel waits for the model to stop
INSTRUCTION_PLACEHOLDER = (
    "What do you want to know? For example: Which offer is better for me? (Ctrl+Enter to compare)"
)
DROP_HINT = "1  Add files\n2  Say what you want\n3  Compare\n\nDrop files here, or press Add files…"
_KNOWN_ERRORS = (RuntimeError, ProviderError, DocumentError, OSError)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" + ("" if number == 1 else "s")


def local_files(mime: QMimeData) -> list[str]:
    """The local files (not folders or web links) in a drag."""
    if not mime.hasUrls():
        return []
    paths = (Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile())
    return [str(path) for path in paths if path.is_file()]


def pick_documents() -> list[str]:
    """File dialog for "Add files…": any number of files at once."""
    paths, _ = QFileDialog.getOpenFileNames(None, "Add documents to compare")
    return list(paths)


def ask_path() -> str | None:
    """Small dialog for "Add path…": type or paste where a file is."""
    text, accepted = QInputDialog.getText(None, "Add a file by path", "Path of the file:")
    return text if accepted else None


class PasteTextDialog(QDialog):
    """A name for the text (used in citations) and the text itself."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Paste text to compare")
        self.label = QLineEdit()
        self.label.setPlaceholderText("Name, for example: Email from Sam (optional)")
        self.body = QPlainTextEdit()
        self.body.setPlaceholderText("Paste the text here")
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addWidget(self.body, 1)
        layout.addWidget(buttons)
        self.resize(520, 360)


def ask_pasted_text() -> tuple[str, str] | None:
    """ "Paste text…": returns ``(label, text)``, or ``None`` when cancelled."""
    dialog = PasteTextDialog()
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.label.text(), dialog.body.toPlainText()


class DocumentList(QListWidget):
    """The documents, accepting files dragged in from Explorer."""

    files_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("docList")
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrap(True)
        self.setMinimumHeight(MIN_LIST_HEIGHT)
        # The empty state: a dashed box (the list's border, see the theme) with this text inside.
        self.hint = QLabel(DROP_HINT, self.viewport())
        self.hint.setObjectName("dropHint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setWordWrap(True)
        self.hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        inside = QVBoxLayout(self.viewport())
        inside.setContentsMargins(12, 12, 12, 12)
        inside.addWidget(self.hint)
        self.set_flag("empty", True)

    def set_flag(self, name: str, value: bool) -> None:
        """A style flag (``empty``, ``dragging``) the theme's rules look at."""
        self.setProperty(name, value)
        if name == "empty":
            self.hint.setVisible(value)
        style = self.style()
        style.unpolish(self)
        style.polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if local_files(event.mimeData()):
            event.acceptProposedAction()
            self.set_flag("dragging", True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        self.set_flag("dragging", False)
        super().dragLeaveEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        if local_files(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self.set_flag("dragging", False)
        paths = local_files(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        self.files_dropped.emit(paths)


class _Signals(QObject):
    worked = Signal(str, int, object, str)  # task name, token, result, error text
    streamed = Signal(int, object)  # generation, assistant Event


class _Work(QRunnable):
    """One slow call on a worker thread; the outcome comes back as a signal."""

    def __init__(
        self, name: str, token: int, call: Callable[[], object], signals: _Signals
    ) -> None:
        super().__init__()
        self._args = (name, token, call, signals)

    def run(self) -> None:
        name, token, call, signals = self._args
        try:
            signals.worked.emit(name, token, call(), "")
        except _KNOWN_ERRORS as exc:
            signals.worked.emit(name, token, None, str(exc))
        except Exception as exc:  # unexpected: show it instead of dying in the pool
            logger.exception("compare task %s crashed", name)
            signals.worked.emit(name, token, None, f"{type(exc).__name__}: {exc}")


class _StreamWork(QRunnable):
    """Forwards a comparison's events; ``cancel`` stops it at the next event."""

    def __init__(self, generation: int, events: Iterator[Event], signals: _Signals) -> None:
        super().__init__()
        self._args = (generation, events, signals)
        self._cancelled = False
        self.finished = threading.Event()

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        generation, events, signals = self._args
        try:
            for event in events:
                if self._cancelled:
                    break
                signals.streamed.emit(generation, event)
        except Exception as exc:  # the service reports its own errors as events
            logger.exception("compare stream crashed")
            signals.streamed.emit(generation, Failed(f"{type(exc).__name__}: {exc}"))
        finally:
            close = getattr(events, "close", None)
            if callable(close):
                close()  # ends the model's stream now
            self.finished.set()


class ComparePanel(QWidget):
    status_changed = Signal(str)
    citation_chosen = Signal(str)  # a clicked [n] in the answer: the file's path
    cited_changed = Signal(int)  # how many documents the answer cited, for the Sources tab

    def __init__(
        self,
        controller: CompareController,
        *,
        pick_files: Callable[[], list[str]] = pick_documents,
        ask_for_path: Callable[[], str | None] = ask_path,
        ask_for_text: Callable[[], tuple[str, str] | None] = ask_pasted_text,
        open_path: Callable[[str], None] = lambda _path: None,
        confirm_cloud: Callable[[CloudPreview], CloudAnswer] | None = None,
        pool: QThreadPool | None = None,
        sources_view: SourcesView | None = None,
    ) -> None:
        super().__init__()
        self.sources_view = sources_view or SourcesView(
            Path.home(),  # no thumbnails are drawn from here: only a standalone panel gets this
            on_open=lambda source: open_path(source.path),
            on_copy_path=lambda _source: None,
            on_show=lambda _source: None,
            on_copy_name=lambda _source: None,
        )
        self._controller = controller
        self._pick_files = pick_files
        self._ask_for_path = ask_for_path
        self._ask_for_text = ask_for_text
        self._confirm_cloud = confirm_cloud or confirm_cloud_dialog
        self._pool = pool or QThreadPool.globalInstance()
        self._signals = _Signals()
        self._signals.worked.connect(self._on_worked)
        self._signals.streamed.connect(self._on_event)
        self._generation = 0
        self._review_token = 0
        self._busy = False
        self._job: _StreamWork | None = None
        self._prepared: PreparedCompare | None = None
        self._answer_text = ""
        self._cited: list[Citation] = []
        self._last_render = 0.0
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(RENDER_MS)
        self._render_timer.timeout.connect(self._render)
        self._build()
        self._sync()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self._build_instruction()
        chips = self._build_chips()
        split = self._build_body()
        bottom = self._build_bottom()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.instruction)
        layout.addWidget(chips)
        layout.addWidget(split, 1)
        layout.addLayout(bottom)

    def _build_instruction(self) -> None:
        self.instruction = QPlainTextEdit()
        self.instruction.setObjectName("instruction")
        self.instruction.setPlaceholderText(INSTRUCTION_PLACEHOLDER)
        self.instruction.setMaximumHeight(INSTRUCTION_MAX_HEIGHT)
        self.instruction.setTabChangesFocus(True)
        self.instruction.textChanged.connect(self._instruction_changed)
        QShortcut(QKeySequence("Ctrl+Return"), self.instruction).activated.connect(
            self.start_compare
        )

    def _build_chips(self) -> FlowBar:
        """One pill per starter prompt, each as wide as its text, wrapping onto new rows."""
        bar = FlowBar(elide=True)
        self.chips: list[QPushButton] = []
        for index, (label, _text) in enumerate(STARTER_PROMPTS):
            chip = QPushButton(label)
            chip.setObjectName("starterChip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _checked=False, i=index: self.use_starter(i))
            self.chips.append(chip)
            bar.add(chip)
        return bar

    def _build_toolbar(self) -> FlowBar:
        """The file actions as boxed buttons in a wrapping row."""
        bar = FlowBar()
        self.buttons = {
            name: QPushButton(label)
            for name, label in {
                "add_files": "Add files…",
                "add_path": "Add path…",
                "paste": "Paste text…",
                "remove": "Remove selected",
                "clear": "Clear all",
            }.items()
        }
        for button in self.buttons.values():
            button.setObjectName("toolbarButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            bar.add(button)
        self.buttons["add_files"].clicked.connect(self.pick_and_add)
        self.buttons["add_path"].clicked.connect(self.add_path)
        self.buttons["paste"].clicked.connect(self.paste_text)
        self.buttons["remove"].clicked.connect(self.remove_selected)
        self.buttons["clear"].clicked.connect(self.clear_all)
        return bar

    def _build_body(self) -> QSplitter:
        """The documents with their buttons on the left, the answer on the right."""
        self.documents = DocumentList()
        self.hint = self.documents.hint
        self.documents.files_dropped.connect(self.add_files)
        self.documents.itemSelectionChanged.connect(self._sync)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        left_layout.addWidget(self._build_toolbar())
        left_layout.addWidget(self.documents, 1)

        self.answer = QTextBrowser()
        self.answer.setOpenLinks(False)  # a citation opens its file here, never navigates
        self.answer.anchorClicked.connect(self._on_link)
        self.answer.setPlaceholderText("The answer appears here, with links to the documents.")
        self.answer_stack = QStackedWidget()  # the answer, or (the Sources tab) its documents
        self.answer_stack.addWidget(self.answer)
        self.answer_stack.addWidget(self.sources_view)
        split = QSplitter()
        split.setHandleWidth(10)
        split.addWidget(left)
        split.addWidget(self.answer_stack)
        split.setSizes(SIDE_SIZES)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        self.split = split
        return split

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Narrow: documents above the answer. Wide: side by side."""
        super().resizeEvent(event)
        stacked = is_stacked(event.size().width())
        wanted = Qt.Orientation.Vertical if stacked else Qt.Orientation.Horizontal
        if self.split.orientation() != wanted:
            self.split.setOrientation(wanted)
            self.split.setSizes(STACKED_SIZES if stacked else SIDE_SIZES)

    def _build_bottom(self) -> QHBoxLayout:
        self.compare_button = QPushButton("Compare")
        self.compare_button.setObjectName("compareButton")
        self.compare_button.clicked.connect(self.start_compare)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("toolbarButton")
        self.stop_button.clicked.connect(self.stop)
        self.footer = QLabel("")
        self.footer.setObjectName("status")
        bottom = QHBoxLayout()
        bottom.addWidget(self.compare_button)
        bottom.addWidget(self.stop_button)
        bottom.addWidget(self.footer, 1)
        return bottom

    # ------------------------------------------------------------------ the instruction
    def _instruction_changed(self) -> None:
        self._controller.set_instruction(self.instruction.toPlainText())
        self._sync()

    def use_starter(self, index: int) -> None:
        """A chip: put its prompt in the box; a blank (…) is selected, ready to type over."""
        text = self._controller.use_starter(index)
        self.instruction.setPlainText(text)
        cursor = self.instruction.textCursor()
        if (blank := starter_selection(text)) is not None:
            cursor.setPosition(blank[0])
            cursor.setPosition(blank[1], cursor.MoveMode.KeepAnchor)
        else:
            cursor.movePosition(cursor.MoveOperation.End)
        self.instruction.setTextCursor(cursor)
        self.instruction.setFocus()

    # ------------------------------------------------------------------ the documents
    def pick_and_add(self) -> None:
        self.add_files(self._pick_files())

    def add_files(self, paths: list[str]) -> None:
        """Files from the dialog or dropped in; says what was added and what was not."""
        if self._busy or not paths:
            return
        result = self._controller.add_paths(list(paths))
        notes = [f"added {result.added}"] if result.added else []
        if result.already_there:
            notes.append(f"{result.already_there} already in the list")
        notes += [f"⚠ {problem}" for problem in result.problems]
        self._say("; ".join(notes))
        self._changed()

    def add_path(self) -> None:
        if self._busy:
            return
        text = self._ask_for_path()
        if text is None:
            return
        problem = self._controller.add_path_text(text)
        self._say(f"⚠ {problem}" if problem else "added")
        self._changed()

    def paste_text(self) -> None:
        if self._busy:
            return
        pasted = self._ask_for_text()
        if pasted is None:
            return
        problem = self._controller.add_text(*pasted)
        self._say(f"⚠ {problem}" if problem else "pasted text added")
        self._changed()

    def remove_selected(self) -> None:
        if self._busy:
            return
        rows = [self.documents.row(item) for item in self.documents.selectedItems()]
        if not rows:
            self._say("select the documents to remove first")
            return
        self._controller.remove(rows)
        self._say(f"removed {_count(len(rows), 'document')}")
        self._changed()

    def clear_all(self) -> None:
        if self._busy:
            return
        count = self.documents.count()
        if not count:
            self._say("the list is already empty")
            return
        self._controller.clear()
        self._say(f"cleared {_count(count, 'document')}")
        self._changed()

    def _changed(self) -> None:
        """The list changed: redraw it now, and ask in the background what is wrong with it."""
        self._fill()
        self._sync()
        self.refresh()

    def refresh(self) -> None:
        """Find out (off the UI thread) where a comparison would go and which rows to flag."""
        self._review_token += 1
        self._pool.start(
            _Work("review", self._review_token, self._controller.review, self._signals)
        )

    def _fill(self) -> None:
        self.documents.clear()
        style = self.style()
        warning = style.standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        for row in self._controller.rows():
            item = QListWidgetItem(f"{row.label}\n{row.detail}")
            tip = row.path or "pasted text"
            if row.warning:
                item.setIcon(warning)
                tip = f"{row.warning}\n{tip}"
            item.setToolTip(tip)
            self.documents.addItem(item)
        self.documents.set_flag("empty", self.documents.count() == 0)
        self.footer.setText(self._controller.footer())

    def _sync(self) -> None:
        idle = not self._busy
        self.compare_button.setEnabled(idle and self._controller.can_compare)
        self.stop_button.setVisible(self._busy)
        for name in ("add_files", "add_path", "paste"):
            self.buttons[name].setEnabled(idle)
        self.buttons["clear"].setEnabled(idle and self.documents.count() > 0)
        self.buttons["remove"].setEnabled(idle and bool(self.documents.selectedItems()))
        self.instruction.setReadOnly(self._busy)
        for chip in self.chips:
            chip.setEnabled(idle)
        self.documents.setAcceptDrops(idle)

    def _say(self, text: str) -> None:
        self.status_changed.emit(text)

    # ------------------------------------------------------------------ running
    def start_compare(self) -> None:
        """Read the documents, show the cloud preview when one is needed, then stream the answer."""
        if self._busy or not self._controller.can_compare:
            return
        self._generation += 1
        self._busy = True
        self._prepared = None
        self._answer_text = ""
        self._set_cited([])
        self.answer.clear()
        self._sync()
        self._say("reading the documents…")
        self._pool.start(
            _Work("prepare", self._generation, self._controller.prepare, self._signals)
        )

    def _on_worked(self, name: str, token: int, result: object, error: str) -> None:
        if name == "review":
            if token == self._review_token and not error:
                self._fill()
            elif error and token == self._review_token:
                self.footer.setText(error)
        elif token == self._generation:
            self._on_prepared(result, error)

    def _on_prepared(self, result: object, error: str) -> None:
        if error or not isinstance(result, PreparedCompare):
            self._finish(error or "nothing to compare", failed=True)
            return
        if result.preview is not None:  # a cloud route the user has not agreed to yet
            answer = self._confirm_cloud(result.preview)
            if not answer.send:
                self._finish("cancelled: nothing was sent")
                return
            remember = answer.remember
        else:
            remember = False
        self._prepared = result
        self._say(f"comparing {len(result.run.labels)} documents…")
        events = self._controller.events(result, remember)
        self._job = _StreamWork(self._generation, events, self._signals)
        self._pool.start(self._job)

    def _on_event(self, generation: int, event: Event) -> None:
        if generation != self._generation:
            return
        if isinstance(event, Delta):
            self._answer_text += event.text
            self._schedule_render()
        elif isinstance(event, Step):
            self._say(event.text)
        elif isinstance(event, CompareDone):
            self._set_cited(list(event.cited))
            if event.note:
                self._answer_text += f"\n\n*{event.note}*"
            self._finish("done", render=True)
        elif isinstance(event, Failed):
            self._finish(event.message, failed=True)

    def _finish(self, message: str, *, failed: bool = False, render: bool = False) -> None:
        self._busy = False
        self._job = None
        self._render_timer.stop()
        if failed:
            self.answer.setMarkdown(f"**{message}**")
        elif render or self._answer_text:
            self._render()
        self._say(message)
        self._sync()

    def stop(self) -> None:
        """Stop button: end the request in flight; what was written so far stays on screen."""
        if not self._busy:
            return
        self._generation += 1  # anything still on its way is stale
        if self._prepared is not None:
            self._prepared.run.stop()
        job, self._job = self._job, None
        if job is not None:
            job.cancel()
        self._finish("stopped")

    def shutdown(self) -> None:
        """The popup is closing: stop and wait for the model to let go."""
        job = self._job
        self.stop()
        if job is not None:
            job.finished.wait(STOP_WAIT_SECONDS)

    # ------------------------------------------------------------------ the answer
    def _set_cited(self, cited: list[Citation]) -> None:
        """The documents the answer cited, listed like Search results (pasted text has no file)."""
        self._cited = cited
        files = [
            Source(number, path, "", "file", "", 0, 0, 0, "")
            for number, citation in enumerate(cited, 1)
            if (path := citation.path) is not None
        ]
        self.sources_view.set_sources(files)
        self.cited_changed.emit(len(files))

    def show_sources(self, shown: bool) -> None:
        """The Sources tab: the cited documents instead of the answer."""
        self.answer_stack.setCurrentIndex(1 if shown else 0)

    def _schedule_render(self) -> None:
        """Re-parsing the whole answer as Markdown per token is slow: at most every 80 ms."""
        if time.monotonic() - self._last_render >= RENDER_MS / 1000 and not (
            self._render_timer.isActive()
        ):
            self._render()
        elif not self._render_timer.isActive():
            self._render_timer.start()

    def _render(self) -> None:
        self._last_render = time.monotonic()
        self.answer.setMarkdown(link_labels(self._answer_text, self._cited))
        bar = self.answer.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_link(self, url: QUrl) -> None:
        if url.scheme() != CITE_SCHEME or not url.path().isdigit():
            return
        number = int(url.path())
        if number < len(self._cited) and (path := self._cited[number].path) is not None:
            self.citation_chosen.emit(path)
