import os
from pathlib import Path

from localdoc_finder.domain.scope.paths import dir_prefix, is_under, path_key


def test_a_key_is_normalised_and_case_folded() -> None:
    key = path_key("C:/Users//Bob/./Docs/../Docs")
    assert key == os.path.normcase(os.path.normpath("C:/Users/Bob/Docs"))
    assert path_key(Path("C:/Users/Bob/Docs")) == key


def test_a_prefix_ends_in_one_separator_whatever_the_input() -> None:
    expected = path_key("C:/data") + os.sep
    assert dir_prefix("C:/data") == expected
    assert dir_prefix("C:/data/") == expected
    assert dir_prefix("C:/data//") == expected


def test_a_drive_root_prefix_keeps_its_single_separator() -> None:
    assert dir_prefix("C:/") == path_key("C:/")


def test_a_folder_and_what_is_inside_it_are_under_it() -> None:
    assert is_under("C:/data", "C:/data")
    assert is_under("C:/data/a/b.txt", "C:/data")
    assert is_under("C:/data/a/b.txt", "C:/data/")


def test_a_sibling_with_the_same_beginning_is_not_under_it() -> None:
    assert not is_under("C:/data2/a.txt", "C:/data")
    assert not is_under("C:/dat", "C:/data")


def test_the_comparison_ignores_case_and_separator_style_on_windows() -> None:
    if os.name != "nt":
        return  # normcase only folds case and slashes on Windows
    assert is_under("c:\\DATA\\Sub\\f.txt", "C:/data")
