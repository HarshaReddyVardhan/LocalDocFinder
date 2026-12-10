import time
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import QFileInfo, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPalette,
    QPixmap,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import QApplication, QFileIconProvider, QStyle, QStyleOptionViewItem

from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.result_delegate import ICON_SIZE, ROW_ROLE, ResultDelegate
from localdoc_finder.infrastructure.extractors.image import thumbnail_path


def make_row(**overrides: object) -> ResultRow:
    fields: dict[str, object] = {
        "name": "report.pdf",
        "detail": "(page 4)",
        "path": r"D:\docs\report.pdf",
        "project": "docs",
        "snippet": "quarterly revenue grew",
        "tag": "PDF",
        "modified": "2026-09-28",
        "size": "1.2 MB",
        "is_image": False,
    }
    fields.update(overrides)
    return ResultRow(**fields)  # type: ignore[arg-type]


class CountingIcons(QFileIconProvider):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def icon(self, info: object) -> QIcon:  # type: ignore[override]
        assert isinstance(info, QFileInfo)
        self.calls.append(info.filePath())
        return super().icon(QFileIconProvider.IconType.File)


@pytest.fixture
def delegate(qapp: QApplication, tmp_path: Path) -> ResultDelegate:
    return ResultDelegate(tmp_path / "thumbs", icons=CountingIcons())


def index_for(row: object) -> tuple[QStandardItemModel, object]:
    model = QStandardItemModel()
    item = QStandardItem("text")
    item.setData(row, ROW_ROLE)
    item.setBackground(QColor("#1e1f24"))  # the app's dark list background
    model.appendRow(item)
    return model, model.index(0, 0)


def option(selected: bool = False) -> QStyleOptionViewItem:
    opt = QStyleOptionViewItem()
    opt.palette.setColor(QPalette.ColorRole.Text, QColor("#e6e6e6"))
    opt.palette.setColor(QPalette.ColorRole.Base, QColor("#1e1f24"))  # faded text mixes toward it
    opt.palette.setColor(QPalette.ColorRole.Highlight, QColor("#33405a"))  # the app's selection
    opt.rect.setSize(opt.rect.size().expandedTo(opt.rect.size()))
    opt.rect.setWidth(700)
    opt.rect.setHeight(80)
    if selected:
        opt.state |= QStyle.StateFlag.State_Selected
    return opt


def test_icons_are_cached_per_extension(delegate: ResultDelegate) -> None:
    icons = delegate._icons
    assert isinstance(icons, CountingIcons)
    delegate.icon_for(make_row(path=r"D:\a\one.pdf"))
    delegate.icon_for(make_row(path=r"D:\b\two.PDF"))
    delegate.icon_for(make_row(path=r"D:\b\three.txt"))
    assert len(icons.calls) == 2


def test_executables_and_shortcuts_get_their_own_icon(delegate: ResultDelegate) -> None:
    icons = delegate._icons
    assert isinstance(icons, CountingIcons)
    delegate.icon_for(make_row(path=r"D:\a\one.exe"))
    delegate.icon_for(make_row(path=r"D:\a\two.exe"))
    delegate.icon_for(make_row(path=r"D:\a\one.exe"))
    assert len(icons.calls) == 2


def test_whole_images_use_their_thumbnail(delegate: ResultDelegate, tmp_path: Path) -> None:
    picture = tmp_path / "pic.png"
    Image.new("RGB", (200, 100), "red").save(picture)
    thumb = thumbnail_path(tmp_path / "thumbs", picture)
    thumb.parent.mkdir(parents=True)
    Image.new("RGB", (50, 25), "red").save(thumb, format="JPEG")
    icons = delegate._icons
    assert isinstance(icons, CountingIcons)
    icon = delegate.icon_for(make_row(path=str(picture), is_image=True))
    assert not icon.pixmap(ICON_SIZE).isNull()
    assert icons.calls == []  # the thumbnail replaced the file-type icon
    # no thumbnail yet: fall back to the file icon
    delegate.icon_for(make_row(path=str(tmp_path / "gone.png"), is_image=True))
    assert len(icons.calls) == 1


def test_selected_row_is_taller_because_it_shows_the_snippet(delegate: ResultDelegate) -> None:
    _, index = index_for(make_row())
    plain = delegate.sizeHint(option(False), index)  # type: ignore[arg-type]
    selected = delegate.sizeHint(option(True), index)  # type: ignore[arg-type]
    assert selected.height() > plain.height()
    _, quiet = index_for(make_row(snippet=""))
    assert delegate.sizeHint(option(True), quiet).height() == plain.height()  # type: ignore[arg-type]


def test_rows_without_data_use_default_sizing_and_painting(
    delegate: ResultDelegate, qapp: QApplication
) -> None:
    model = QStandardItemModel()
    model.appendRow(QStandardItem("[1] a.py"))
    index = model.index(0, 0)
    assert delegate.sizeHint(option(), index).height() > 0
    canvas = QPixmap(300, 60)
    painter = QPainter(canvas)
    delegate.paint(painter, option(), index)
    painter.end()


def painted(delegate: ResultDelegate, row: ResultRow, selected: bool) -> QImage:
    _, index = index_for(row)
    canvas = QPixmap(700, 80)
    canvas.fill(Qt.GlobalColor.black)
    painter = QPainter(canvas)
    opt = option(selected)
    opt.rect.moveTo(0, 0)
    delegate.paint(painter, opt, index)  # type: ignore[arg-type]
    painter.end()
    return canvas.toImage()


def text_bands(image: QImage) -> int:
    """Number of separate text lines drawn: runs of pixel rows that differ from the background."""
    bands, inside = 0, False
    for y in range(image.height()):
        background = image.pixelColor(46, y).lightness()  # the gap between icon and text
        marked = any(
            abs(image.pixelColor(x, y).lightness() - background) > 40 for x in range(50, 330)
        )
        bands += marked and not inside
        inside = marked
    return bands


def test_paint_draws_name_and_path_lines(delegate: ResultDelegate) -> None:
    assert text_bands(painted(delegate, make_row(), selected=False)) == 2


def test_snippet_line_only_appears_on_the_selected_row(delegate: ResultDelegate) -> None:
    assert text_bands(painted(delegate, make_row(), selected=False)) == 2
    assert text_bands(painted(delegate, make_row(), selected=True)) == 3
    assert text_bands(painted(delegate, make_row(snippet=""), selected=True)) == 2


def test_the_first_weak_row_carries_a_less_relevant_heading(delegate: ResultDelegate) -> None:
    _plain_model, plain = index_for(make_row(weak=True))  # the models must outlive their indexes
    _headed_model, headed = index_for(make_row(weak=True, heading="Less relevant"))
    extra = (
        delegate.sizeHint(option(), headed).height()  # type: ignore[arg-type]
        - delegate.sizeHint(option(), plain).height()  # type: ignore[arg-type]
    )
    assert extra > 0
    canvas = QPixmap(700, 80 + extra)
    canvas.fill(Qt.GlobalColor.black)
    painter = QPainter(canvas)
    opt = option()
    opt.rect.setHeight(80 + extra)
    delegate.paint(painter, opt, headed)  # type: ignore[arg-type]
    painter.end()
    assert text_bands(canvas.toImage()) == 3  # the heading, then name and path


def brightest_title_pixel(image: QImage) -> int:
    return max(image.pixelColor(x, y).lightness() for x in range(50, 300) for y in range(8, 22))


def test_weak_rows_are_drawn_greyed(delegate: ResultDelegate) -> None:
    strong = brightest_title_pixel(painted(delegate, make_row(), selected=False))
    weak = brightest_title_pixel(painted(delegate, make_row(weak=True), selected=False))
    assert weak < strong


def bar_pixels(image: QImage) -> int:
    """Lit pixels on the line where the relevance bar sits, under the 32 px icon."""
    y = 8 + ICON_SIZE + 3 + 1
    return sum(image.pixelColor(x, y).lightness() > 60 for x in range(8, 8 + ICON_SIZE))


def test_the_relevance_bar_grows_with_relevance(delegate: ResultDelegate) -> None:
    none = bar_pixels(painted(delegate, make_row(relevance=0), selected=False))
    half = bar_pixels(painted(delegate, make_row(relevance=50), selected=False))
    full = bar_pixels(painted(delegate, make_row(relevance=100), selected=False))
    assert none == 0
    assert 0 < half < full
    assert full == ICON_SIZE


def test_rows_without_metadata_or_project_still_paint(delegate: ResultDelegate) -> None:
    row = make_row(modified="", size="", project="", detail="")
    assert text_bands(painted(delegate, row, selected=False)) == 2


def test_size_hint_follows_the_views_current_row(qapp: QApplication, tmp_path: Path) -> None:
    from PySide6.QtWidgets import QListWidget, QListWidgetItem

    view = QListWidget()
    delegate = ResultDelegate(tmp_path, view)
    view.setItemDelegate(delegate)
    for name in ("a", "b"):
        item = QListWidgetItem(name)
        item.setData(ROW_ROLE, make_row(name=name))
        view.addItem(item)
    view.setCurrentRow(0)
    view.show()
    qapp.processEvents()
    first, second = view.sizeHintForRow(0), view.sizeHintForRow(1)
    assert first > second  # the current row makes room for its snippet


def test_a_thumbnail_is_read_from_disk_once_not_on_every_paint(
    delegate: ResultDelegate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picture = tmp_path / "pic.png"
    Image.new("RGB", (200, 100), "red").save(picture)
    thumb = thumbnail_path(tmp_path / "thumbs", picture)
    thumb.parent.mkdir(parents=True)
    Image.new("RGB", (50, 25), "red").save(thumb, format="JPEG")
    loads: list[str] = []
    from localdoc_finder.entrypoints.app import result_delegate as module

    original = module.QPixmap
    monkeypatch.setattr(
        module, "QPixmap", lambda path="": loads.append(str(path)) or original(path)
    )
    row = make_row(path=str(picture), is_image=True)
    for _ in range(30):  # a repaint asks for the same rows again and again
        assert not delegate.icon_for(row).pixmap(ICON_SIZE).isNull()
    assert len(loads) == 1


def test_a_missing_thumbnail_is_not_looked_up_on_every_paint_but_is_retried_later(
    delegate: ResultDelegate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from localdoc_finder.entrypoints.app import result_delegate as module

    picture = tmp_path / "later.png"
    Image.new("RGB", (200, 100), "blue").save(picture)
    lookups: list[int] = []
    original = module.thumbnail_path
    monkeypatch.setattr(module, "thumbnail_path", lambda *a: lookups.append(1) or original(*a))
    row = make_row(path=str(picture), is_image=True)
    for _ in range(10):
        delegate.icon_for(row)
    assert len(lookups) == 1  # remembered as missing
    clock = [time.monotonic()]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0] + 60)  # much later
    delegate.icon_for(row)
    assert len(lookups) == 2  # tried again: the image may have been indexed meanwhile


def test_the_icon_caches_are_bounded() -> None:
    from localdoc_finder.entrypoints.app.result_delegate import _BoundedCache

    cache: _BoundedCache[int] = _BoundedCache(3)
    for i in range(10):
        cache.put(f"k{i}", i)
    assert len(cache) == 3
    assert cache.get("k0") is None
    assert cache.get("k9") == 9
    cache.get("k7")  # touching an entry keeps it
    cache.put("k10", 10)
    assert cache.get("k7") == 7
    assert cache.get("k8") is None


def test_action_boxes_sit_at_the_right_end_centred_and_apart(delegate: ResultDelegate) -> None:
    from PySide6.QtCore import QRect

    rect, font = QRect(0, 0, 700, 80), QApplication.font()
    copy_box, reveal_box = ResultDelegate.action_boxes(rect, make_row(), font)
    assert copy_box.right() < reveal_box.left()
    assert reveal_box.right() == 700 - 8 - 1
    assert abs(copy_box.center().y() - 40) <= 1 and copy_box.top() == reveal_box.top()
    assert ResultDelegate.reveal_box(rect, make_row(), font) == reveal_box
    assert ResultDelegate.copy_box(rect, make_row(), font) == copy_box


def test_action_boxes_lose_their_labels_on_a_narrow_row(delegate: ResultDelegate) -> None:
    from PySide6.QtCore import QRect

    font = QApplication.font()
    wide = ResultDelegate.action_boxes(QRect(0, 0, 700, 80), make_row(), font)
    narrow = ResultDelegate.action_boxes(QRect(0, 0, 400, 80), make_row(), font)
    assert narrow[0].width() < wide[0].width() and narrow[1].width() < wide[1].width()


def test_the_buttons_are_painted_only_on_hover_or_selection(delegate: ResultDelegate) -> None:
    from PySide6.QtCore import QRect

    row = make_row()
    box = ResultDelegate.reveal_box(QRect(0, 0, 700, 80), row, QApplication.font())

    def button_pixels(image: QImage) -> int:
        background = image.pixelColor(box.left() + 1, box.top() - 4)
        return sum(
            image.pixelColor(x, y) != background
            for x in range(box.left(), box.right())
            for y in range(box.top(), box.bottom())
        )

    assert button_pixels(painted(delegate, row, selected=False)) == 0
    assert button_pixels(painted(delegate, row, selected=True)) > 0


def test_long_paths_show_their_last_folders_and_never_reach_the_buttons(
    delegate: ResultDelegate,
) -> None:
    from PySide6.QtCore import QRect

    row = make_row(name="x" * 200, path="D:\\a-folder\\" + "b" * 200 + "\\Assignment 2b\\f.pdf")
    copy_box, _ = ResultDelegate.action_boxes(QRect(0, 0, 700, 80), row, QApplication.font())
    image = painted(delegate, row, selected=True)
    for y in range(8, 60):  # nothing but the buttons is drawn at their left edge or beyond
        assert image.pixelColor(copy_box.left() - 4, y) == image.pixelColor(46, y)
