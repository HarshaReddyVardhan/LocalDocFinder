from localdoc_finder.application.project_guess import guess_project


def test_guess_project_from_editor_titles() -> None:
    assert guess_project("a.py - my-proj - Visual Studio Code") == "my-proj"
    assert guess_project("x - repo - Cursor") == "repo"
    assert guess_project("Some random window") is None


def test_a_title_too_short_or_from_another_app_is_not_a_project() -> None:
    assert guess_project("my-proj - Visual Studio Code") is None
    assert guess_project("a.py - my-proj - Notepad") is None
