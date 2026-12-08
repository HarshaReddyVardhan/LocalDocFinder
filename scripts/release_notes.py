"""Write the release notes (Markdown) for a version from the commits since the last release.

The notes are packed into the release by ``vpk pack --releaseNotes``, which makes them the body of
the GitHub Release and what the app shows in "What's new" when it downloads the update.

    python scripts/release_notes.py 0.4.0 notes.md [Releases/releases.win.json]

The optional feed is the published release list ``vpk download github`` fetched. The notes then
start at the newest *published* version, so a tag whose build failed and was never released does
not swallow its changes. Without a usable feed they start at the previous git tag.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

# commit type -> heading; types not listed (chore, test, ci, build, style) are not user-visible
SECTIONS = {"feat": "New", "fix": "Fixed", "perf": "Faster", "refactor": "Improved"}
SUBJECT = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]*)\))?(?P<breaking>!)?:\s*(?P<text>.+)$")
FALLBACK = "Maintenance release: no user-facing changes."
VERSION = re.compile(r"^\d+(\.\d+)*$")


def parse(subjects: list[str]) -> dict[str, list[str]]:
    """Group commit subjects by section heading, in the order of ``SECTIONS``."""
    grouped: dict[str, list[str]] = {heading: [] for heading in SECTIONS.values()}
    for subject in subjects:
        match = SUBJECT.match(subject.strip())
        if not match or match["type"] not in SECTIONS:
            continue
        text = match["text"].strip()
        grouped[SECTIONS[match["type"]]].append(text[:1].upper() + text[1:])
    return {heading: items for heading, items in grouped.items() if items}


def render(version: str, subjects: list[str]) -> str:
    grouped = parse(subjects)
    lines = [f"# LocalDoc Finder {version}", ""]
    if not grouped:
        return "\n".join([*lines, FALLBACK, ""])
    for heading, items in grouped.items():
        lines += [f"## {heading}", "", *(f"- {item}" for item in items), ""]
    return "\n".join(lines)


def last_published(feed: dict[str, object], current: str) -> str | None:
    """Tag (``vX.Y.Z``) of the newest version in a Velopack feed, other than ``current``."""
    assets = feed.get("Assets")
    if not isinstance(assets, list):
        return None
    versions = {
        str(asset.get("Version", ""))
        for asset in assets
        if isinstance(asset, dict) and VERSION.match(str(asset.get("Version", "")))
    }
    versions.discard(current)
    if not versions:
        return None
    newest = max(versions, key=lambda v: tuple(int(part) for part in v.split(".")))
    return f"v{newest}"


def previous_tag(current: str) -> str | None:
    """The newest tag other than ``current`` that is reachable from HEAD."""
    result = subprocess.run(
        ["git", "describe", "--tags", "--abbrev=0", "--exclude", current, "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def commit_subjects(since: str | None) -> list[str]:
    rev = f"{since}..HEAD" if since else "HEAD"
    result = subprocess.run(
        ["git", "log", "--no-merges", "--format=%s", rev],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def since_tag(version: str, feed_path: Path | None) -> str | None:
    """Where the notes start: the newest published release, else the previous git tag."""
    if feed_path is not None and feed_path.is_file():
        try:
            feed = json.loads(feed_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            feed = None
        if isinstance(feed, dict) and (tag := last_published(feed, version)):
            return tag
    return previous_tag(f"v{version}")


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        sys.stderr.write(__doc__ or "")
        return 2
    version, output = argv[1], Path(argv[2])
    feed_path = Path(argv[3]) if len(argv) == 4 else None
    notes = render(version, commit_subjects(since_tag(version, feed_path)))
    output.write_text(notes, encoding="utf-8")
    sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
