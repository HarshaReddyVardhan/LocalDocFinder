from collections.abc import Callable

import pytest
from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox

from localdoc_finder.entrypoints.app.assistant import CloudPreview
from localdoc_finder.entrypoints.app.cloud_dialog import (
    REMEMBER_TEXT,
    CloudAnswer,
    confirm_cloud_dialog,
)

PREVIEW = CloudPreview("OpenRouter / m", "badge", "shield", "the exact text")


def press(monkeypatch: pytest.MonkeyPatch, button: str, *, tick: bool) -> list[QMessageBox]:
    """Make the dialog behave as if the user ticked the box (or not) and pressed ``button``."""
    boxes: list[QMessageBox] = []

    def fake_exec(box: QMessageBox) -> int:
        boxes.append(box)
        checkbox = box.checkBox()
        assert isinstance(checkbox, QCheckBox)
        checkbox.setChecked(tick)
        target = next(b for b in box.buttons() if b.text().replace("&", "") == button)
        target.click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    return boxes


@pytest.fixture
def run(qapp: QApplication) -> Callable[[], CloudAnswer]:
    return lambda: confirm_cloud_dialog(PREVIEW)


def test_send_without_the_box_ticked_is_for_this_request_only(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, run: Callable[[], CloudAnswer]
) -> None:
    boxes = press(monkeypatch, "Send to OpenRouter", tick=False)
    assert run() == CloudAnswer(send=True, remember=False)
    box = boxes[0]
    assert box.detailedText() == "the exact text"
    checkbox = box.checkBox()
    assert checkbox is not None
    assert checkbox.text() == REMEMBER_TEXT


def test_send_with_the_box_ticked_remembers(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, run: Callable[[], CloudAnswer]
) -> None:
    press(monkeypatch, "Send to OpenRouter", tick=True)
    assert run() == CloudAnswer(send=True, remember=True)


def test_cancelling_remembers_nothing_even_with_the_box_ticked(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, run: Callable[[], CloudAnswer]
) -> None:
    press(monkeypatch, "Keep on this PC", tick=True)
    assert run() == CloudAnswer(send=False, remember=False)


def test_the_ranking_line_sits_between_the_badge_and_the_shield(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes = press(monkeypatch, "Send to OpenRouter", tick=False)
    preview = CloudPreview("OpenRouter / m", "badge", "shield", "text", "ranks then answers")
    confirm_cloud_dialog(preview)
    assert boxes[0].text() == "badge\nranks then answers\nshield"


def test_the_buttons_say_who_gets_it_and_that_the_other_choice_stays_local(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes = press(monkeypatch, "Keep on this PC", tick=False)
    confirm_cloud_dialog(PREVIEW)
    labels = [b.text().replace("&", "") for b in boxes[0].buttons() if "Details" not in b.text()]
    assert labels == ["Send to OpenRouter", "Keep on this PC"]
    assert "Send to OpenRouter" in boxes[0].informativeText()
