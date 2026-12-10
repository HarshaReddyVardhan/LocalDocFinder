"""Streamed Markdown rendering that does not re-parse the whole answer for every token."""

import time
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QTextBrowser

RENDER_MS = 80  # streamed text is re-rendered at most this often


class ThrottledMarkdown(QObject):
    """Shows ``text()`` in a browser as Markdown, at most every ``RENDER_MS`` while streaming.

    The first token of a burst shows at once; the rest is flushed by a trailing timer.
    """

    def __init__(
        self, browser: QTextBrowser, text: Callable[[], str], parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._browser = browser
        self._text = text
        self._last_render = 0.0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(RENDER_MS)
        self._timer.timeout.connect(self._render)

    def schedule(self) -> None:
        """A token arrived: render now if it has been a while, else on the trailing timer."""
        if time.monotonic() - self._last_render >= RENDER_MS / 1000 and not self._timer.isActive():
            self._render()
        elif not self._timer.isActive():
            self._timer.start()

    def flush(self) -> None:
        """Render the current text immediately and drop any pending render."""
        self._timer.stop()
        self._render()

    def stop(self) -> None:
        self._timer.stop()

    def show(self, markdown: str) -> None:
        """Show other Markdown (for example with citation links) and scroll to its end."""
        self._browser.setMarkdown(markdown)
        scrollbar = self._browser.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _render(self) -> None:
        self._last_render = time.monotonic()
        self.show(self._text())
