"""A frameless, always-on-top window drawn as a card with a soft shadow, dragged by its background.

Only the chrome lives here; the search popup builds its content inside ``self._card``.
"""

from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QWidget

from localdoc_finder.entrypoints.app.theme import Scheme, card_colours, scheme_in_use

SHADOW = 18  # transparent margin around the card that the soft shadow is painted into
SHADOW_RINGS = 9  # rings of fading shadow; more is smoother and costs nothing noticeable
CARD_RADIUS = 0  # px; a square sheet of paper, as the theme draws every surface
TOP_FRACTION = 0.18  # the card opens this far down the screen, where launchers sit


class CardWindow(QWidget):
    """Draws the shadowed card, lets a press on the bare card drag the window, and places it."""

    _LAUNCHER_FLAGS = (
        Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint
    )
    # A docked card is an ordinary window: a taskbar button, behind other apps when they are used.
    _DOCKED_FLAGS = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window

    def __init__(self) -> None:
        super().__init__(None, self._LAUNCHER_FLAGS)
        self._docked = False
        self._scheme: Scheme = scheme_in_use()
        self._placed = False  # the user dragged the card somewhere: summon keeps it there
        self._drag_from: QPoint | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)  # the card has round corners

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """A faint shadow, then the card: flat paper inside a hairline."""
        colours = card_colours(self._scheme)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        card = QRectF(self.rect()).adjusted(SHADOW, SHADOW, -SHADOW, -SHADOW)
        painter.setPen(Qt.PenStyle.NoPen)
        for ring in range(SHADOW_RINGS, 0, -1):  # outermost and faintest first
            spread = ring * SHADOW / SHADOW_RINGS
            shade = QColor(colours.shadow)
            shade.setAlphaF(colours.shadow.alphaF() * (1 - ring / (SHADOW_RINGS + 1)) / 3)
            painter.setBrush(shade)
            ring_rect = card.adjusted(-spread, -spread * 0.6, spread, spread * 1.2)
            painter.drawRoundedRect(ring_rect, CARD_RADIUS + spread, CARD_RADIUS + spread)
        painter.fillRect(card, colours.paper)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # a crisp 1px hairline
        painter.setPen(QPen(colours.edge, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(card.adjusted(0, 0, -1, -1))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """A press on the card itself (not on a control) drags the window."""
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        # Moved by hand: Windows' move loop (startSystemMove) ignores this frameless tool window.
        self._placed = True
        self._drag_from = event.globalPosition().toPoint() - self.pos()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_from is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_from)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_from = None
        super().mouseReleaseEvent(event)

    def set_docked(self, docked: bool) -> None:
        """Launcher (always on top, no taskbar button) or ordinary window; keeps visibility."""
        if docked == self._docked:
            return
        self._docked = docked
        was_visible = self.isVisible()
        self.setWindowFlags(self._DOCKED_FLAGS if docked else self._LAUNCHER_FLAGS)  # hides it
        if was_visible:
            self.show()

    def _place(self) -> None:
        """Centred near the top of the screen under the mouse, unless the user moved it."""
        if self._placed:
            return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        self.move(
            area.center().x() - self.width() // 2,
            area.top() + round(area.height() * TOP_FRACTION) - SHADOW,
        )
