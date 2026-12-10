from localdoc_finder.entrypoints.app.result_layout import (
    COMPACT_BELOW,
    HINT_SEPARATOR,
    compact_actions,
    folder_hint,
    place_line,
    stack_right,
)


def test_hint_lists_the_folders_without_the_drive_or_file_name() -> None:
    path = r"D:\UNT Subjects\ML IA 2024 Spring\Assignment 2b\report.pdf"
    assert folder_hint(path) == HINT_SEPARATOR.join(
        ["UNT Subjects", "ML IA 2024 Spring", "Assignment 2b"]
    )


def test_hint_drops_the_user_profile_prefix() -> None:
    assert (
        folder_hint(r"C:\Users\sam\Documents\Taxes\2025.pdf") == f"Documents{HINT_SEPARATOR}Taxes"
    )


def test_hint_accepts_forward_slashes_and_unc_paths() -> None:
    assert folder_hint("D:/a/b/c.txt") == f"a{HINT_SEPARATOR}b"
    assert folder_hint(r"\\server\share\team\c.txt") == "team"


def test_a_file_at_the_top_has_only_its_drive() -> None:
    assert folder_hint(r"D:\notes.txt") == "D:"
    assert folder_hint(r"C:\Users\sam\notes.txt") == "C:"
    assert folder_hint("notes.txt") == ""


def test_the_project_leads_unless_the_folders_already_name_it() -> None:
    path = r"D:\work\Acme\specs\a.md"
    assert place_line(path, "Beta").startswith("Beta  ")
    assert place_line(path, "acme") == folder_hint(path)
    assert place_line(r"D:\a.md", "Beta") == "Beta  D:"
    assert place_line("a.md", "Beta") == "Beta"


def test_actions_go_icon_only_below_the_threshold() -> None:
    assert compact_actions(COMPACT_BELOW - 1)
    assert not compact_actions(COMPACT_BELOW)


def test_boxes_stack_from_the_right_edge() -> None:
    assert stack_right(100, [30, 20], 6) == [44, 80]
    assert stack_right(100, [], 6) == []
