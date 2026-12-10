"""Draws a search hit as a ruled row: file icon, the name, the full path underneath.

The selected row also shows its snippet. A thin bar under the icon shows the result's relevance;
less relevant results are drawn greyed, and the first of them carries its row's heading.
Rows without a ``ResultRow`` (the source list in Chat mode) fall back to the default
painting.
"""

import time
from collections import OrderedDict
from pathlib import Path
from typing import Generic, TypeVar

from PySide6.QtCore import (
    QFileInfo,
    QModelIndex,
    QPersistentModelIndex,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileIconProvider,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.result_layout import (
    compact_actions,
    place_line,
    stack_right,
)
from localdoc_finder.entrypoints.app.theme import secondary_text
from localdoc_finder.infrastructure.extractors.image import thumbnail_path

_V = TypeVar("_V")
_ICON_CACHE_SIZE = 512
_THUMB_CACHE_SIZE = 256
_RETRY_THUMBNAIL_SECONDS = 5.0  # a thumbnail may appear once the image has been indexed
ROW_ROLE = Qt.ItemDataRole.UserRole
ICON_SIZE = 32
PADDING = 8
LINE_GAP = 2
GAP = 10
ACTION_HEIGHT = 24  # the two boxed buttons at the right end of the row
ACTION_PAD = 8  # inside a button, left and right
ACTION_ICON = 14
ACTION_ICON_GAP = 5  # between a button's icon and its label
ACTION_GAP = 6  # between the two buttons
ACTION_ICON_ONLY_WIDTH = 30
ACTION_RADIUS = 4.0
COPY_LABEL = "Copy path"
REVEAL_LABEL = "Show in folder"
COPY_TIP = "Copy path (Ctrl+Shift+C)"
REVEAL_TIP = "Show in folder (Ctrl+Enter)"
COPY_KIND = "copy"
REVEAL_KIND = "reveal"
EDGE_ALPHA = 90  # button outline, out of 255
EDGE_ALPHA_HOT = 170
FILL_ALPHA_HOT = 40
META_MAX_WIDTH = 170
PATH_STRENGTH = 0.55  # how much of the text colour the path and file details keep
SNIPPET_STRENGTH = 0.75
WEAK_STRENGTH = 0.6  # a less relevant result's name
WEAK_ICON_OPACITY = 0.5
DIVIDER_STRENGTH = 0.5
BAR_HEIGHT = 3
REVEAL_STROKE = 1.3  # the drawn folder outline, in px
BAR_GAP = 3  # between the icon and its relevance bar
# Their icon is part of the file (or differs per file), so one icon per extension would be wrong.
PER_FILE_ICON_EXTS = frozenset({"", ".exe", ".lnk", ".ico", ".msi", ".url", ".appx"})


class _BoundedCache(Generic[_V]):
    """A small least-recently-used cache: a list that is scrolled for hours must not grow."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._items: OrderedDict[str, _V] = OrderedDict()

    def get(self, key: str) -> _V | None:
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key: str, value: _V) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self._limit:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


class ResultDelegate(QStyledItemDelegate):
    def __init__(
        self,
        thumbs_dir: Path,
        parent: QWidget | None = None,
        icons: QFileIconProvider | None = None,
    ) -> None:
        super().__init__(parent)
        self._thumbs_dir = thumbs_dir
        self._icons = icons or QFileIconProvider()
        self._cache: _BoundedCache[QIcon] = _BoundedCache(_ICON_CACHE_SIZE)
        self._thumbs: _BoundedCache[QIcon] = _BoundedCache(_THUMB_CACHE_SIZE)
        self._missing: _BoundedCache[float] = _BoundedCache(_THUMB_CACHE_SIZE)  # path -> when
        self._hot: tuple[int, str] | None = None  # (row, button kind) under the mouse

    def set_hot_button(self, hot: tuple[int, str] | None) -> bool:
        """The button under the mouse (set by the view's event filter); True when it changed."""
        changed = hot != self._hot
        self._hot = hot
        return changed

    # ------------------------------------------------------------------ icons
    def icon_for(self, row: ResultRow) -> QIcon:
        thumb = self._thumbnail(row)
        if thumb is not None:
            return thumb
        suffix = Path(row.path).suffix.lower()
        key = row.path.lower() if suffix in PER_FILE_ICON_EXTS else suffix
        icon = self._cache.get(key)
        if icon is None:
            icon = self._icons.icon(QFileInfo(row.path))
            self._cache.put(key, icon)
        return icon

    def _thumbnail(self, row: ResultRow) -> QIcon | None:
        """The image's thumbnail, loaded once (painting asks again for every visible row)."""
        if not row.is_image:
            return None
        cached = self._thumbs.get(row.path)
        if cached is not None:
            return cached
        tried_at = self._missing.get(row.path)
        if tried_at is not None and time.monotonic() - tried_at < _RETRY_THUMBNAIL_SECONDS:
            return None  # no thumbnail a moment ago: do not hit the disk on every repaint
        try:
            pixmap = QPixmap(str(thumbnail_path(self._thumbs_dir, Path(row.path))))
        except OSError:
            pixmap = QPixmap()
        if pixmap.isNull():
            self._missing.put(row.path, time.monotonic())
            return None
        icon = QIcon(pixmap)
        self._thumbs.put(row.path, icon)
        return icon

    @staticmethod
    def _outline_pen(colour: QColor) -> QPen:
        pen = QPen(colour, REVEAL_STROKE)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        return pen

    @staticmethod
    def _draw_copy_icon(painter: QPainter, box: QRect, colour: QColor) -> None:
        """Two overlapping sheets, outlined in the button's colour."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(ResultDelegate._outline_pen(colour))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        size = box.width() * 0.62
        back = QRectF(box.left() + 1.5, box.top() + 1.0, size, size)
        front = QRectF(box.left() + box.width() - size - 1.5, box.bottom() - size, size, size)
        painter.drawRect(back)
        painter.drawRect(front)
        painter.restore()

    @staticmethod
    def _draw_reveal(painter: QPainter, box: QRect, colour: QColor) -> None:
        """An outlined folder in the button's colour (the stock icon is a glossy blue picture)."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(ResultDelegate._outline_pen(colour))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        left, right = box.left() + 1.0, box.right() - 0.5
        top, bottom = box.top() + 2.5, box.bottom() - 1.5
        tab = left + (right - left) * 0.4
        folder = QPainterPath(QPointF(left, bottom))
        for x, y in (
            (left, top),
            (tab, top),
            (tab + 2, top + 2),
            (right, top + 2),
            (right, bottom),
        ):
            folder.lineTo(QPointF(x, y))
        folder.closeSubpath()
        painter.drawPath(folder)
        painter.restore()

    @staticmethod
    def _name_font(font: QFont) -> QFont:
        name = QFont(font)
        name.setWeight(QFont.Weight.DemiBold)
        return name

    @staticmethod
    def action_boxes(item_rect: QRect, row: ResultRow, font: QFont) -> tuple[QRect, QRect]:
        """The "copy path" and "show in folder" buttons: right end of the row, centred vertically.

        Their width never depends on hover or selection, so the text beside them does not jump.
        Clicks are hit-tested by the view's event filter.
        """
        metrics = QFontMetrics(font)
        compact = compact_actions(item_rect.width())
        widths = [
            ACTION_ICON_ONLY_WIDTH
            if compact
            else 2 * ACTION_PAD + ACTION_ICON + ACTION_ICON_GAP + metrics.horizontalAdvance(label)
            for label in (COPY_LABEL, REVEAL_LABEL)
        ]
        divider = metrics.height() + 2 * LINE_GAP if row.heading else 0
        area = item_rect.adjusted(PADDING, PADDING + divider, -PADDING, -PADDING)
        top = area.top() + (area.height() - ACTION_HEIGHT) // 2
        lefts = stack_right(area.right() + 1, widths, ACTION_GAP)
        copy_box, reveal_box = (
            QRect(left, top, width, ACTION_HEIGHT)
            for left, width in zip(lefts, widths, strict=True)
        )
        return copy_box, reveal_box

    @staticmethod
    def reveal_box(item_rect: QRect, row: ResultRow, font: QFont) -> QRect:
        return ResultDelegate.action_boxes(item_rect, row, font)[1]

    @staticmethod
    def copy_box(item_rect: QRect, row: ResultRow, font: QFont) -> QRect:
        return ResultDelegate.action_boxes(item_rect, row, font)[0]

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _row(index: QModelIndex | QPersistentModelIndex) -> ResultRow | None:
        data = index.data(ROW_ROLE)
        return data if isinstance(data, ResultRow) else None

    def sizeHint(  # noqa: N802
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        row = self._row(index)
        if row is None:
            return super().sizeHint(option, index)
        line = QFontMetrics(option.font).height()
        lines = 2 + (1 if self._selected(option, index) and row.snippet else 0)
        height = max(ICON_SIZE + BAR_GAP + BAR_HEIGHT, lines * line + (lines - 1) * LINE_GAP)
        return QSize(0, height + 2 * PADDING + self._divider_height(option, row))

    @staticmethod
    def _divider_height(option: QStyleOptionViewItem, row: ResultRow) -> int:
        return QFontMetrics(option.font).height() + 2 * LINE_GAP if row.heading else 0

    @staticmethod
    def _selected(option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> bool:
        """Views do not put the selection into the option when asking for sizes, so ask the view."""
        view = option.widget
        if isinstance(view, QAbstractItemView):
            return view.currentIndex() == index
        return bool(option.state & QStyle.StateFlag.State_Selected)

    # ------------------------------------------------------------------ painting
    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        row = self._row(index)
        if row is None:
            super().paint(painter, option, index)
            return
        divider = self._divider_height(option, row)
        if divider:
            self._draw_divider(painter, option, divider, row.heading)
        background = QStyleOptionViewItem(option)
        self.initStyleOption(background, index)
        background.text = ""
        background.icon = QIcon()
        background.rect = option.rect.adjusted(0, divider, 0, 0)  # the heading is not selectable
        style = option.widget.style() if option.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, background, painter, option.widget)

        painter.save()
        area = background.rect.adjusted(PADDING, PADDING, -PADDING, -PADDING)
        icon_box = QRect(area.left(), area.top(), ICON_SIZE, ICON_SIZE)
        if row.weak:
            painter.setOpacity(WEAK_ICON_OPACITY)
        self.icon_for(row).paint(painter, icon_box)
        painter.setOpacity(1.0)
        self._draw_relevance(painter, option, row, icon_box)
        selected = self._selected(option, index)
        self._draw_text(painter, option, row, area, selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            self._draw_actions(painter, option, row, index.row())
        painter.restore()
        self._draw_rule(painter, option)

    @staticmethod
    def _draw_rule(painter: QPainter, option: QStyleOptionViewItem) -> None:
        """A hairline under every row: the results read as a ruled list, not floating cards."""
        painter.save()
        painter.setPen(QPen(option.palette.color(option.palette.ColorRole.Light), 1))
        bottom = option.rect.bottom()
        painter.drawLine(option.rect.left(), bottom, option.rect.right(), bottom)
        painter.restore()

    @staticmethod
    def _draw_divider(
        painter: QPainter, option: QStyleOptionViewItem, height: int, text: str
    ) -> None:
        painter.save()
        box = QRect(option.rect.left() + PADDING, option.rect.top(), option.rect.width(), height)
        painter.setPen(secondary_text(option.palette, DIVIDER_STRENGTH))
        painter.drawText(box, Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()

    @staticmethod
    def _draw_relevance(
        painter: QPainter, option: QStyleOptionViewItem, row: ResultRow, icon_box: QRect
    ) -> None:
        """A thin bar under the icon, as long as the result is relevant."""
        width = round(ICON_SIZE * max(0, min(row.relevance, 100)) / 100)
        if not width:
            return
        colour = (
            secondary_text(option.palette, DIVIDER_STRENGTH)
            if row.weak
            else option.palette.color(option.palette.ColorRole.Highlight)
        )
        bar = QRect(icon_box.left(), icon_box.bottom() + BAR_GAP, width, BAR_HEIGHT)
        painter.fillRect(bar, colour)

    def _draw_text(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        row: ResultRow,
        area: QRect,
        selected: bool,
    ) -> None:
        left = area.left() + ICON_SIZE + GAP
        copy_box, _ = self.action_boxes(option.rect, row, option.font)
        right = copy_box.left() - GAP  # text elides before it reaches the buttons
        bold = self._name_font(option.font)
        bold_metrics, metrics = QFontMetrics(bold), QFontMetrics(option.font)
        meta_width = min(META_MAX_WIDTH, metrics.horizontalAdvance(row.meta)) if row.meta else 0
        first = QRect(
            left, area.top(), max(0, right - left - meta_width - GAP), bold_metrics.height()
        )

        painter.setFont(bold)
        text = option.palette.color(option.palette.ColorRole.Text)
        painter.setPen(secondary_text(option.palette, WEAK_STRENGTH) if row.weak else text)
        title = row.name + (f"  {row.detail}" if row.detail else "")
        painter.drawText(
            first,
            Qt.AlignmentFlag.AlignVCenter,
            bold_metrics.elidedText(title, Qt.TextElideMode.ElideRight, first.width()),
        )

        painter.setFont(option.font)
        if row.meta:
            meta_box = QRect(right - meta_width, area.top(), meta_width, first.height())
            painter.setPen(secondary_text(option.palette, PATH_STRENGTH))
            painter.drawText(
                meta_box, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, row.meta
            )

        second = QRect(left, first.bottom() + LINE_GAP, max(0, right - left), metrics.height())
        painter.setPen(secondary_text(option.palette, PATH_STRENGTH))
        painter.drawText(
            second,
            Qt.AlignmentFlag.AlignVCenter,
            # Left elision keeps the innermost folders: the tail says where the file is.
            metrics.elidedText(
                place_line(row.path, row.project), Qt.TextElideMode.ElideLeft, second.width()
            ),
        )

        if selected and row.snippet:
            third = QRect(left, second.bottom() + LINE_GAP, max(0, right - left), metrics.height())
            painter.setPen(secondary_text(option.palette, SNIPPET_STRENGTH))
            painter.drawText(
                third,
                Qt.AlignmentFlag.AlignVCenter,
                metrics.elidedText(
                    row.snippet.replace("\n", " "), Qt.TextElideMode.ElideRight, third.width()
                ),
            )

    def _draw_actions(
        self, painter: QPainter, option: QStyleOptionViewItem, row: ResultRow, row_number: int
    ) -> None:
        """The two boxed buttons; the one under the mouse is outlined harder and tinted."""
        painter.setFont(option.font)
        compact = compact_actions(option.rect.width())
        boxes = self.action_boxes(option.rect, row, option.font)
        for box, kind, label in zip(
            boxes, (COPY_KIND, REVEAL_KIND), (COPY_LABEL, REVEAL_LABEL), strict=True
        ):
            self._draw_action(
                painter,
                option,
                box,
                kind,
                label="" if compact else label,
                hot=(row_number, kind) == self._hot,
            )

    def _draw_action(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        box: QRect,
        kind: str,
        *,
        label: str,
        hot: bool,
    ) -> None:
        ink = option.palette.color(option.palette.ColorRole.Text)
        edge, fill = QColor(ink), QColor(ink)
        edge.setAlpha(EDGE_ALPHA_HOT if hot else EDGE_ALPHA)
        fill.setAlpha(FILL_ALPHA_HOT if hot else 0)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(edge, 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(
            QRectF(box).adjusted(0.5, 0.5, -0.5, -0.5), ACTION_RADIUS, ACTION_RADIUS
        )
        painter.restore()

        colour = ink if hot else secondary_text(option.palette, PATH_STRENGTH)
        icon_left = (
            box.left() + (box.width() - ACTION_ICON) // 2 if not label else box.left() + ACTION_PAD
        )
        icon_box = QRect(icon_left, box.center().y() - ACTION_ICON // 2, ACTION_ICON, ACTION_ICON)
        if kind == COPY_KIND:
            self._draw_copy_icon(painter, icon_box, colour)
        else:
            self._draw_reveal(painter, icon_box, colour)
        if label:
            text_left = icon_box.right() + 1 + ACTION_ICON_GAP
            painter.setPen(colour)
            painter.drawText(
                QRect(text_left, box.top(), box.right() - ACTION_PAD - text_left + 1, box.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )
