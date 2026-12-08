"""Write the release notes (Markdown) for a version from the commits since the last release.

The notes are packed into the release by ``vpk pack --releaseNotes``, which makes them the body of
the GitHub Release and what the app shows in "What's new" when it downloads the update.

    python scripts/release_notes.py 0.4.0 notes.md [Releases]

The optional folder is where ``vpk download github`` put the latest published package. The notes
then start at the newest *published* version, so a tag whose build failed and was never released
does not swallow its changes. Without a usable folder they start at the previous git tag.
"""

import io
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
_NUPKG = re.compile(r"^.+-(?P<version>\d+(?:\.\d+)*)-full\.nupkg$")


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
    versions = {str(asset.get("Version", "")) for asset in assets if isinstance(asset, dict)}
    return _newest_tag(versions, current)


def previous_tag(current: str) -> str | None:
    """The newest tag other than ``current`` that is reachable from HEAD."""
    result = subprocess.run(
        ["git", "describe", "--tags", "--abbrev=0", "--exclude", current, "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",  # git writes UTF-8; the Windows locale would garble it
        check=False,
    )
    return result.stdout.strip() or None


def commit_subjects(since: str | None) -> list[str]:
    rev = f"{since}..HEAD" if since else "HEAD"
    result = subprocess.run(
        ["git", "log", "--no-merges", "--format=%s", rev],
        capture_output=True,
        text=True,
        encoding="utf-8",  # git writes UTF-8; the Windows locale would garble it
        check=True,
    )
    return result.stdout.splitlines()


def _newest_tag(versions: set[str], current: str) -> str | None:
    versions = {v for v in versions if VERSION.match(v)} - {current}
    if not versions:
        return None
    return "v" + max(versions, key=lambda v: tuple(int(part) for part in v.split(".")))


def published_in(folder: Path, current: str) -> str | None:
    """Newest published version in a release folder, other than ``current``.

    ``vpk download github`` leaves only the latest ``<id>-<version>-full.nupkg`` there (no feed
    file); a folder that also holds a feed (``releases.*.json``) contributes its versions too.
    """
    versions = {m["version"] for p in folder.glob("*-full.nupkg") if (m := _NUPKG.match(p.name))}
    for feed_path in folder.glob("releases.*.json"):
        try:
            feed = json.loads(feed_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(feed, dict) and (tag := last_published(feed, current)):
            versions.add(tag[1:])
    return _newest_tag(versions, current)


def since_tag(version: str, releases: Path | None) -> str | None:
    """Where the notes start: the newest published release, else the previous git tag."""
    if releases is not None and releases.is_dir() and (tag := published_in(releases, version)):
        return tag
    return previous_tag(f"v{version}")


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        sys.stderr.write(__doc__ or "")
        return 2
    version, output = argv[1], Path(argv[2])
    releases = Path(argv[3]) if len(argv) == 4 else None
    notes = render(version, commit_subjects(since_tag(version, releases)))
    output.write_text(notes, encoding="utf-8")
    if isinstance(sys.stdout, io.TextIOWrapper):
        # The build log may be a cp1252 pipe: an arrow in a commit subject must not stop the build.
        sys.stdout.reconfigure(errors="replace")
    sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
