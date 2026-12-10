"""The "copy path" and "show in folder" buttons drawn inside each result row: hover, click, tooltip.

The list draws the buttons itself (``ResultDelegate``), so mouse events on its viewport are the only
way to know one was hit.
"""

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QHelpEvent, QMouseEvent
from PySide6.QtWidgets import QListWidget, QToolTip

from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.result_delegate import (
    COPY_KIND,
    COPY_TIP,
    REVEAL_KIND,
    REVEAL_TIP,
    ROW_ROLE,
    ResultDelegate,
)

NO_HIT = (-1, "")


class RevealButtonFilter(QObject):
    """Event filter on a result list's viewport; active only while ``searching()`` is true."""

    def __init__(
        self,
        view: QListWidget,
        searching: Callable[[], bool],
        reveal: Callable[[], None],
        on_copy: Callable[[int], None] = lambda _row: None,
    ) -> None:
        super().__init__(view)
        self._view = view
        self._viewport = view.viewport()  # compared by identity: safe after the C++ side is gone
        self._searching = searching
        self._reveal = reveal  # reveals the list's current row
        self._on_copy = on_copy  # copies the path of the row it is given
        view.setMouseTracking(True)  # the buttons highlight and show a hand cursor on hover
        self._viewport.installEventFilter(self)

    def hit_at(self, pos: QPoint) -> tuple[int, str]:
        """``(row, "copy" or "reveal")`` for the button under ``pos``, else ``(-1, "")``."""
        item = self._view.itemAt(pos)
        row = item.data(ROW_ROLE) if item is not None else None
        if item is None or not self._searching() or not isinstance(row, ResultRow):
            return NO_HIT
        copy_box, reveal_box = ResultDelegate.action_boxes(
            self._view.visualItemRect(item), row, self._view.font()
        )
        if copy_box.contains(pos):
            return self._view.row(item), COPY_KIND
        if reveal_box.contains(pos):
            return self._view.row(item), REVEAL_KIND
        return NO_HIT

    def row_at(self, pos: QPoint) -> int:
        """The row whose "show in folder" button is under ``pos``, or -1."""
        row, kind = self.hit_at(pos)
        return row if kind == REVEAL_KIND else -1

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is not self._viewport:
            return False
        if isinstance(event, QMouseEvent):
            return self._handle_mouse(event)
        if event.type() == QEvent.Type.Leave:
            self._set_hot(NO_HIT)
            return False
        if event.type() == QEvent.Type.ToolTip:
            return self._show_tip(event)  # type: ignore[arg-type]  # a ToolTip event is a QHelpEvent
        return False

    def _set_hot(self, hit: tuple[int, str]) -> None:
        delegate = self._view.itemDelegate()
        if isinstance(delegate, ResultDelegate) and delegate.set_hot_button(
            hit if hit[0] >= 0 else None
        ):
            self._viewport.update()

    def _handle_mouse(self, event: QMouseEvent) -> bool:
        hit = self.hit_at(event.position().toPoint())
        over = hit[0] >= 0
        self._set_hot(hit)
        self._viewport.setCursor(
            Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor
        )
        if not over:
            return False
        if event.type() == QEvent.Type.MouseButtonPress and event.button() == (
            Qt.MouseButton.LeftButton
        ):
            self._view.setCurrentRow(hit[0])
            if hit[1] == COPY_KIND:
                self._on_copy(hit[0])
            else:
                self._reveal()
        return event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        )

    def _show_tip(self, event: QHelpEvent) -> bool:
        hit = self.hit_at(event.pos())
        if hit[0] >= 0:
            tip = COPY_TIP if hit[1] == COPY_KIND else REVEAL_TIP
        else:
            tip = self._path_tip(event.pos())
        if not tip:
            return False
        QToolTip.showText(event.globalPos(), tip, self._view)
        return True

    def _path_tip(self, pos: QPoint) -> str:
        """Over the rest of a result row: the full path (the row only shows its folders)."""
        item = self._view.itemAt(pos)
        row = item.data(ROW_ROLE) if item is not None else None
        if not self._searching() or not isinstance(row, ResultRow):
            return ""
        return row.path
