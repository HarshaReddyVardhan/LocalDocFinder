import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "release_notes.py"
spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
assert spec and spec.loader
release_notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_notes)


def test_user_facing_commits_are_grouped_and_housekeeping_is_dropped() -> None:
    notes = release_notes.render(
        "0.4.0",
        [
            "feat(app): show-in-folder button on results",
            "fix(store): survive concurrent index changes",
            "chore: release 0.3.2",
            "docs: update the readme",
            "test: more coverage",
            "perf(search): cache the reranker",
        ],
    )
    assert notes.startswith("# LocalDoc Finder 0.4.0")
    assert "## New\n\n- Show-in-folder button on results" in notes
    assert "## Fixed\n\n- Survive concurrent index changes" in notes
    assert "## Faster" in notes
    assert "release 0.3.2" not in notes
    assert "readme" not in notes


def test_notes_start_at_the_newest_published_version() -> None:
    feed = {
        "Assets": [
            {"Version": "0.3.1", "Type": "Full"},
            {"Version": "0.3.10", "Type": "Delta"},
            {"Version": "0.3.2", "Type": "Full"},
            {"Version": "junk"},
        ]
    }
    assert release_notes.last_published(feed, "0.4.1") == "v0.3.10"  # numeric, not text order


def test_the_version_being_released_is_not_its_own_start() -> None:
    feed = {"Assets": [{"Version": "0.4.1"}, {"Version": "0.3.2"}]}
    assert release_notes.last_published(feed, "0.4.1") == "v0.3.2"


def test_an_empty_or_odd_feed_has_no_published_version() -> None:
    assert release_notes.last_published({}, "0.4.1") is None
    assert release_notes.last_published({"Assets": "x"}, "0.4.1") is None
    assert release_notes.last_published({"Assets": [{"Version": "0.4.1"}]}, "0.4.1") is None


def test_the_downloaded_package_names_the_last_published_version(tmp_path: Path) -> None:
    # what `vpk download github` leaves in CI: the newest full package and nothing else
    (tmp_path / "LocalDocFinder-0.3.2-full.nupkg").touch()
    assert release_notes.since_tag("0.4.1", tmp_path) == "v0.3.2"


def test_packages_and_feed_together_give_the_newest_other_version(tmp_path: Path) -> None:
    (tmp_path / "LocalDocFinder-0.4.1-full.nupkg").touch()  # the one being built
    (tmp_path / "LocalDocFinder-0.3.10-delta.nupkg").touch()  # deltas do not count
    (tmp_path / "LocalDocFinder-0.3.2-full.nupkg").touch()
    (tmp_path / "releases.win.json").write_text(
        '{"Assets": [{"Version": "0.3.9"}]}', encoding="utf-8-sig"
    )
    assert release_notes.published_in(tmp_path, "0.4.1") == "v0.3.9"


def test_an_unusable_folder_falls_back_to_the_previous_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "releases.win.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(release_notes, "previous_tag", lambda current: f"before-{current}")
    assert release_notes.since_tag("1.0.0", tmp_path) == "before-v1.0.0"  # nothing published
    assert release_notes.since_tag("1.0.0", tmp_path / "missing") == "before-v1.0.0"
    assert release_notes.since_tag("1.0.0", None) == "before-v1.0.0"


def test_a_release_without_user_facing_commits_says_so() -> None:
    assert release_notes.FALLBACK in release_notes.render(
        "0.4.0", ["chore: bump", "not conventional"]
    )
