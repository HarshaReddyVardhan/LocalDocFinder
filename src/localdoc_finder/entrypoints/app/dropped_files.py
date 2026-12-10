"""Which files a drag carries; a drop on the popup pins them to a chat or adds them to Compare."""

from pathlib import Path

from PySide6.QtCore import QMimeData


def dropped_files(mime: QMimeData) -> list[str]:
    """The local files (not folders or web links) in a drag."""
    if not mime.hasUrls():
        return []
    paths = (Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile())
    return [str(path) for path in paths if path.is_file()]  # native separators, as indexed
