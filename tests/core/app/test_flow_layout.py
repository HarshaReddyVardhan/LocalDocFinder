from PySide6.QtWidgets import QApplication, QPushButton

from localdoc_finder.entrypoints.app.flow_layout import (
    STACK_BELOW,
    FlowBar,
    flow_positions,
    is_stacked,
)


def test_items_wrap_when_the_next_one_does_not_fit() -> None:
    positions, height = flow_positions([(40, 10), (40, 12), (40, 10)], width=100, spacing=5)
    assert positions == [(0, 0), (45, 0), (0, 17)]
    assert height == 27


def test_a_single_item_wider_than_the_row_still_gets_a_row() -> None:
    positions, height = flow_positions([(300, 10), (20, 10)], width=100, spacing=4)
    assert positions == [(0, 0), (0, 14)]
    assert height == 24


def test_no_items_take_no_height() -> None:
    assert flow_positions([], 100, 5) == ([], 0)


def test_the_panel_stacks_only_below_the_threshold() -> None:
    assert is_stacked(STACK_BELOW - 1)
    assert not is_stacked(STACK_BELOW)


def test_bar_height_grows_as_it_narrows(qapp: QApplication) -> None:
    bar = FlowBar()
    for text in ("one fairly long label", "another long label", "third label here"):
        bar.add(QPushButton(text))
    layout = bar.layout()
    assert layout is not None
    assert layout.heightForWidth(150) > layout.heightForWidth(900)


def test_a_chip_longer_than_the_row_is_elided_with_a_tooltip(qapp: QApplication) -> None:
    bar = FlowBar(elide=True)
    chip = QPushButton("Summarise what they agree on and where they conflict, in detail")
    full = chip.text()
    bar.add(chip)
    bar.show()
    bar.resize(120, 40)
    assert chip.text() != full and chip.text().endswith("…")
    assert chip.toolTip() == full
    bar.resize(2000, 40)  # wide enough under any theme font (the app's makes this ~880 px)
    assert chip.text() == full and chip.toolTip() == ""
