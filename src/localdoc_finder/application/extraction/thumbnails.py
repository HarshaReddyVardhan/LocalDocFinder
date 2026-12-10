"""Image thumbnail names and cleanup: derived from the manifest, no image library needed."""

import os
from pathlib import Path

import xxhash


def thumbnail_key(path: str | Path, mtime_ns: int, size: int) -> str:
    """Name of an image's thumbnail: its path and version, no file read needed.

    Built from what the manifest already records (mtime and size), so the indexer, the results
    list and the cleanup after a delete all compute the same key without opening the image.
    """
    return xxhash.xxh3_64_hexdigest(f"{os.path.normcase(path)}|{mtime_ns}|{size}".encode())


def remove_thumbnail(thumbs_dir: Path | None, path: str, mtime_ns: int, size: int) -> None:
    """Delete the thumbnail of one version of an image (it was deleted or replaced)."""
    if thumbs_dir is not None:
        (thumbs_dir / f"{thumbnail_key(path, mtime_ns, size)}.jpg").unlink(missing_ok=True)
