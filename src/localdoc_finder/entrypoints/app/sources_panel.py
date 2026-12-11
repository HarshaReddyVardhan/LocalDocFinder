"""The chat's and the comparison's sources: a list of files drawn like Search results.

One row per file (icon, name, folder hint, and the passage when selected), drawn by the same
``ResultDelegate`` Search uses, with the same keys: Enter opens, Ctrl+C copies the path,
Ctrl+Enter shows the file in its folder. The right-click menu adds Copy file name.
"""

import os
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QAction, QContextMenuEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QMenu, QWidget

from localdoc_finder.application.llm.rag import Source
from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.result_delegate import ROW_ROLE, ResultDelegate
from localdoc_finder.entrypoints.app.reveal_filter import RevealButtonFilter

SNIPPET_CHARS = 200

OPEN = "Open"
COPY_PATH = "Copy path"
SHOW = "Show in folder"
COPY_NAME = "Copy file name"


def source_row(source: Source) -> ResultRow:
    """A cited passage as a Search-style row: location as detail, the passage as snippet."""
    return ResultRow(
        name=Path(source.path).name,
        detail=source.location,
        path=source.path,
        project=source.project,
        snippet=" ".join(source.text.split())[:SNIPPET_CHARS],
        tag=source.kind,
        modified="",
        size="",
        is_image=source.kind == "image" and not source.page,
    )


def file_source(path: str) -> Source:
    """A file with no passage (a pinned file restored with a reopened chat)."""
    return Source(0, path, "", "file", "", 0, 0, 0, "")


class SourcesView(QListWidget):
    """The files behind an answer. Rows keep the order they are given."""

    def __init__(
        self,
        thumbs_dir: Path,
        *,
        on_open: Callable[[Source], None],
        on_copy_path: Callable[[Source], None],
        on_show: Callable[[Source], None],
        on_copy_name: Callable[[Source], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._handlers: dict[str, Callable[[Source], None]] = {
            OPEN: on_open,
            COPY_PATH: on_copy_path,
            SHOW: on_show,
            COPY_NAME: on_copy_name,
        }
        self._sources: list[Source] = []
        self.setObjectName("sourcesView")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setItemDelegate(ResultDelegate(thumbs_dir, self))
        self.currentRowChanged.connect(lambda _row: self.scheduleDelayedItemsLayout())
        # The row's own copy and folder buttons, exactly as in Search.
        self._buttons = RevealButtonFilter(
            self, lambda: True, self._show_current, self._copy_row_path
        )
        for keys, action in (("Ctrl+C", self._copy_current), ("Ctrl+Return", self._show_current)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(action)

    # ------------------------------------------------------------------ content
    @property
    def sources(self) -> list[Source]:
        return list(self._sources)

    def set_sources(self, sources: list[Source]) -> None:
        """Show ``sources``; the highlighted file stays highlighted if it is still listed."""
        keep = self.current_source()
        self._sources = list(sources)
        self.setUpdatesEnabled(False)
        self.clear()
        for source in self._sources:
            item = QListWidgetItem(f"{Path(source.path).name}\n{source.path}")
            item.setData(ROW_ROLE, source_row(source))
            self.addItem(item)
        self.setUpdatesEnabled(True)
        if self._sources:
            self.setCurrentRow(0)
            if keep is not None:
                self.select_path(keep.path)

    def current_source(self) -> Source | None:
        row = self.currentRow()
        return self._sources[row] if 0 <= row < len(self._sources) else None

    def select_path(self, path: str) -> bool:
        """Highlight the row for ``path`` (Windows paths compare without case); False if absent."""
        wanted = os.path.normcase(path)
        for row, source in enumerate(self._sources):
            if os.path.normcase(source.path) == wanted:
                self.setCurrentRow(row)
                self.scrollToItem(self.item(row))
                return True
        return False

    # ------------------------------------------------------------------ actions
    def _run(self, label: str) -> None:
        if (source := self.current_source()) is not None:
            self._handlers[label](source)

    def _show_current(self) -> None:
        self._run(SHOW)

    def _copy_current(self) -> None:
        self._run(COPY_PATH)

    def _copy_row_path(self, row: int) -> None:
        self.setCurrentRow(row)
        self._run(COPY_PATH)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        item = self.itemAt(event.pos())
        if item is None:
            return
        self.setCurrentItem(item)
        self._menu(event.globalPos())

    def _menu(self, pos: QPoint) -> None:
        menu = QMenu(self)
        actions: dict[QAction, str] = {}
        for label in (OPEN, COPY_PATH, SHOW, COPY_NAME):
            actions[menu.addAction(label)] = label
        chosen = menu.exec(pos)
        if chosen is not None:
            self._run(actions[chosen])
