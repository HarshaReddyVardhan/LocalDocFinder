from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QListWidget, QListWidgetItem
from tests.core.app.test_result_delegate import make_row

from localdoc_finder.entrypoints.app.result_delegate import ROW_ROLE, ResultDelegate
from localdoc_finder.entrypoints.app.reveal_filter import NO_HIT, RevealButtonFilter


class Rig:
    def __init__(self, tmp_path: Path) -> None:
        self.view = QListWidget()
        self.delegate = ResultDelegate(tmp_path, self.view)
        self.view.setItemDelegate(self.delegate)
        for name in ("a", "b"):
            item = QListWidgetItem(name)
            item.setData(ROW_ROLE, make_row(name=name))
            self.view.addItem(item)
        self.view.resize(700, 300)
        self.view.show()
        self.revealed: list[int] = []
        self.copied: list[int] = []
        self.searching = True
        self.filter = RevealButtonFilter(
            self.view,
            lambda: self.searching,
            lambda: self.revealed.append(self.view.currentRow()),
            self.copied.append,
        )

    def boxes(self, row: int) -> tuple[QPoint, QPoint]:
        rect = self.view.visualItemRect(self.view.item(row))
        data = self.view.item(row).data(ROW_ROLE)
        copy_box, reveal_box = ResultDelegate.action_boxes(rect, data, self.view.font())
        return copy_box.center(), reveal_box.center()

    def mouse(self, kind: QEvent.Type, pos: QPoint) -> bool:
        event = QMouseEvent(
            kind,
            QPointF(pos),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        return self.filter.eventFilter(self.view.viewport(), event)


@pytest.fixture
def rig(qapp: QApplication, tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def test_each_button_is_hit_separately(rig: Rig) -> None:
    copy_at, reveal_at = rig.boxes(1)
    assert rig.filter.hit_at(copy_at) == (1, "copy")
    assert rig.filter.hit_at(reveal_at) == (1, "reveal")
    assert rig.filter.row_at(reveal_at) == 1 and rig.filter.row_at(copy_at) == -1
    assert rig.filter.hit_at(QPoint(100, rig.boxes(1)[0].y())) == NO_HIT


def test_nothing_is_hit_outside_search_mode(rig: Rig) -> None:
    rig.searching = False
    assert rig.filter.hit_at(rig.boxes(0)[0]) == NO_HIT


def test_clicking_copy_copies_that_row_and_selects_it(rig: Rig) -> None:
    copy_at, _ = rig.boxes(1)
    assert rig.mouse(QEvent.Type.MouseButtonPress, copy_at)
    assert rig.copied == [1] and rig.revealed == [] and rig.view.currentRow() == 1


def test_clicking_show_in_folder_reveals_the_row(rig: Rig) -> None:
    _, reveal_at = rig.boxes(1)
    assert rig.mouse(QEvent.Type.MouseButtonPress, reveal_at)
    assert rig.revealed == [1] and rig.copied == []


def test_a_click_beside_the_buttons_is_left_to_the_list(rig: Rig) -> None:
    assert not rig.mouse(QEvent.Type.MouseButtonPress, QPoint(120, rig.boxes(0)[0].y()))
    assert rig.copied == [] and rig.revealed == []


def test_the_button_under_the_mouse_is_tracked_and_cleared(rig: Rig) -> None:
    copy_at, _ = rig.boxes(0)
    rig.mouse(QEvent.Type.MouseMove, copy_at)
    assert rig.delegate._hot == (0, "copy")
    rig.mouse(QEvent.Type.MouseMove, QPoint(120, copy_at.y()))
    assert rig.delegate._hot is None
    rig.mouse(QEvent.Type.MouseMove, copy_at)
    rig.filter.eventFilter(rig.view.viewport(), QEvent(QEvent.Type.Leave))
    assert rig.delegate._hot is None
