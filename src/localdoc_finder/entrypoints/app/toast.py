"""A small notice that fades out by itself: ``show_toast(parent, "Path copied")``.

It is a child widget of ``parent`` (not a window), anchored bottom-centre, transparent to the
mouse and never focused, so it cannot steal a keystroke. A new toast replaces the old one.
"""

from typing import Literal

from PySide6.QtCore import QEvent, QObject, QPropertyAnimation, Qt, QTimer
from PySide6.QtWidgets import QGraphicsOpacityEffect, QLabel, QWidget

from localdoc_finder.entrypoints.app.theme import TOKENS, Scheme, scheme_in_use

ToastKind = Literal["info", "success", "error"]
TOAST_MS = 2500  # on screen, fade included
FADE_MS = 400
BOTTOM_OFFSET = 64  # clear of the popup's dock
SIDE_MARGIN = 24


def toast_style(kind: ToastKind, scheme: Scheme) -> str:
    """Style sheet for a toast: info is ink on paper reversed; success and error use the accent
    and danger colours, with text that keeps 4.5:1 against them in both schemes."""
    t = TOKENS[scheme]
    background, text = {
        "info": (t.ink, t.paper),
        "success": (t.accent, t.accent_ink),
        "error": (t.danger, t.accent_ink),
    }[kind]
    return (
        f"QLabel#toast {{ background:{background}; color:{text}; border-radius:6px;"
        f" padding:7px 14px; font-size:13px; }}"
    )


class Toast(QLabel):
    def __init__(self, parent: QWidget, text: str, kind: ToastKind) -> None:
        super().__init__(text, parent)
        self.kind = kind
        self.setObjectName("toast")
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setStyleSheet(toast_style(kind, scheme_in_use()))
        self._effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._effect)
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(FADE_MS)
        self._fade.setStartValue(1.0)
        self._fade.setEndValue(0.0)
        self._fade.finished.connect(self.close_now)
        self._wait = QTimer(self)
        self._wait.setSingleShot(True)
        self._wait.timeout.connect(self._fade.start)
        parent.installEventFilter(self)  # keep the anchor when the parent is resized

    def start(self) -> None:
        self.reposition()
        self.show()
        self.raise_()
        self._wait.start(TOAST_MS - FADE_MS)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.setMaximumWidth(max(80, parent.width() - 2 * SIDE_MARGIN))
        self.adjustSize()
        x = (parent.width() - self.width()) // 2
        y = max(0, parent.height() - self.height() - BOTTOM_OFFSET)
        self.move(x, y)

    def close_now(self) -> None:
        self._wait.stop()
        self._fade.stop()
        parent = self.parentWidget()
        if parent is not None:
            parent.removeEventFilter(self)
        self.hide()
        self.deleteLater()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Resize and obj is self.parentWidget():
            self.reposition()
        return False


def show_toast(parent: QWidget, text: str, kind: ToastKind = "info") -> Toast:
    """Show ``text`` at the bottom-centre of ``parent`` for about 2.5 s, replacing any toast
    already there."""
    for old in parent.findChildren(Toast, options=Qt.FindChildOption.FindDirectChildrenOnly):
        old.close_now()
    toast = Toast(parent, text, kind)
    toast.start()
    return toast
