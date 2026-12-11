"""The app's light and dark themes: Fusion, one token set, a palette and one style sheet.

Qt follows Windows' dark mode only halfway (light text on parts that stay painted white), so
the app pins the Fusion style and its own palette. The user picks ``system`` (follow Windows),
``light`` or ``dark`` in Settings; the choice applies to every window at once.
"""

import enum
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QLabel,
    QRadioButton,
    QStyleFactory,
    QWidget,
)

THEME_CHOICES = ("system", "light", "dark")
LAYOUT_CHOICES = ("popup", "workspace")  # the classic hotkey card, or the framed workspace


class Scheme(enum.Enum):
    LIGHT = "light"
    DARK = "dark"


# Hallmark · theme: specimen (dealt 3/3, adapted for app screens) · shape: app screen · scope: app
# Critique: oat paper and warm ink with one ink-blue signal; square hairlines, no gloss, no depth.
# The theme's Bodoni Moda and Geist are not on Windows: Sitka (Windows' optical-size serif) sets
# titles and answers, Segoe UI Variable sets every control. Type scale 1.125 from 14 px.


@dataclass(frozen=True)
class Tokens:
    """Every colour the app paints, for one scheme. Hex because style sheets want it.

    The light values are the Specimen theme's OKLCH tokens; dark mirrors them on warm near-black.
    Contrast: ink on paper 17:1 (dark 15:1), muted 5.7:1 (6.8:1), accent 7:1, control edges 3:1.
    """

    paper: str  # window ground
    paper_2: str  # a well, a band, the header of a table
    paper_3: str  # hover on a quiet control
    field: str  # inside inputs, lists and the answer page
    ink: str  # text
    ink_2: str  # secondary heads
    muted: str  # labels, captions, paths
    rule: str  # hairlines between things
    rule_2: str  # the edge of a control (3:1 against paper)
    accent: str  # the primary action, the current selection, focus
    accent_hover: str
    accent_ink: str  # text on the accent
    selected: str  # a selected row
    danger: str  # the close button under the mouse, as in Windows title bars
    disabled: str


TOKENS: dict[Scheme, Tokens] = {
    Scheme.LIGHT: Tokens(
        paper="#f9f3e8",
        paper_2="#f1e8db",
        paper_3="#e4d9ca",
        field="#fdfaf4",
        ink="#130e0a",
        ink_2="#2e2722",
        muted="#665f58",
        rule="#c5bcb1",
        rule_2="#887f73",
        accent="#144bb7",
        accent_hover="#093da1",
        accent_ink="#f9f5ec",
        selected="#d5e2f9",
        danger="#c9302d",
        disabled="#97918a",
    ),
    Scheme.DARK: Tokens(
        paper="#1a1510",
        paper_2="#221d18",
        paper_3="#2d2821",
        field="#110e0a",
        ink="#ede7dc",
        ink_2="#d3cdc2",
        muted="#a49d95",
        rule="#3d3730",
        rule_2="#696259",
        accent="#77a4f6",
        accent_hover="#91b7fe",
        accent_ink="#130e0a",
        selected="#223251",
        danger="#e24942",
        disabled="#68625c",
    ),
}

FONT_BODY = '"Segoe UI Variable Text", "Segoe UI", sans-serif'
FONT_DISPLAY = '"Sitka Heading", "Sitka", Georgia, serif'
FONT_READING = '"Sitka Text", "Sitka", Georgia, serif'
FONT_MONO = '"Cascadia Mono", Consolas, monospace'
# The type scale (px), ratio 1.125 from the 14 px body; a Settings page's name is two steps up.
TEXT_CAPTION, TEXT_BODY, TEXT_LEAD, TEXT_TITLE, TEXT_HEADING, TEXT_DISPLAY = 12, 14, 16, 18, 20, 22
TEXT_PAGE = 28
TEXT_STATUS = 13  # the status line and key hints: readable, quieter than body text


def _palette_colours(t: Tokens) -> dict[QPalette.ColorRole, str]:
    roles = QPalette.ColorRole
    return {
        roles.Window: t.paper,
        roles.WindowText: t.ink,
        roles.Base: t.field,
        roles.AlternateBase: t.paper_2,
        roles.Text: t.ink,
        roles.Button: t.paper_2,
        roles.ButtonText: t.ink,
        roles.ToolTipBase: t.field,
        roles.ToolTipText: t.ink,
        roles.PlaceholderText: t.muted,
        roles.Highlight: t.accent,
        roles.HighlightedText: t.accent_ink,
        roles.Link: t.accent,
        # Fusion draws frames, radio buttons and separators from these; its defaults vanish.
        roles.Light: t.rule,
        roles.Midlight: t.rule,
        roles.Mid: t.rule_2,
        roles.Dark: t.rule_2,
        roles.Shadow: t.ink,
    }


_TICK_SIZE = 15
_CHEVRON_SIZE = 20  # drawn at 2x and shown at 10 px, so it stays sharp on high-DPI screens
_TICK_FILE = "localdoc_finder_tick.png"
# Check boxes and radio buttons, applied to each one too: a check box made after the window was
# styled, or one inside a widget with its own sheet, still gets a frame Fusion would lose.
_CHECKBOX_STYLE = """
QCheckBox, QRadioButton {{ color:{ink}; background:transparent; spacing:8px; }}
QCheckBox:disabled, QRadioButton:disabled {{ color:{disabled}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width:{size}px; height:{size}px;
    border:1px solid {rule_2}; background:{field}; }}
QCheckBox::indicator {{ border-radius:0; }}
QRadioButton::indicator {{ border-radius:{radius}px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color:{ink}; }}
QCheckBox:focus, QRadioButton:focus {{ color:{accent}; }}
QCheckBox::indicator:checked {{ background:{accent}; border-color:{accent}; image:url({tick}); }}
QRadioButton::indicator:checked {{ border-color:{accent};
    background:qradialgradient(cx:.5, cy:.5, radius:.5, fx:.5, fy:.5,
    stop:0 {accent}, stop:.45 {accent}, stop:.55 {field}, stop:1 {field}); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color:{rule};
    background:{paper_2}; }}
"""

# Every window: one recipe per control, square corners, hairlines, the accent only for the primary
# action, the current selection and focus. Focus shows at once as an accent edge (Qt style sheets
# have no :focus-visible; keyboard and mouse focus look the same).
_APP_STYLE = """
QWidget {{ font-family:{body}; font-size:{text_body}px; }}
QToolTip {{ background:{field}; color:{ink}; border:1px solid {rule_2}; padding:4px 8px; }}
QLabel {{ background:transparent; }}
QLabel[role="heading"] {{ font-family:{display}; font-size:{text_heading}px; font-weight:400;
    color:{ink}; padding:12px 0 4px 0; qproperty-indent:0; }}
QLabel[role="pageTitle"] {{ font-family:{display}; font-size:{text_heading}px; font-weight:400;
    color:{ink}; }}
QLabel[role="title"] {{ font-family:{display}; font-size:{text_title}px; color:{ink};
    padding-top:10px; qproperty-indent:0; }}
QLabel[role="hint"] {{ color:{muted}; font-size:{text_caption}px; }}

QPushButton {{ background:{paper_2}; color:{ink}; border:1px solid {rule_2}; border-radius:0;
    padding:6px 14px; min-height:20px; }}
QPushButton:hover {{ background:{paper_3}; }}
QPushButton:pressed {{ background:{rule}; }}
QPushButton:focus {{ border-color:{accent}; }}
QPushButton:disabled {{ color:{disabled}; border-color:{rule}; background:{paper}; }}
QPushButton:default {{ background:{accent}; color:{accent_ink}; border-color:{accent}; }}
QPushButton:default:hover {{ background:{accent_hover}; border-color:{accent_hover}; }}
QPushButton:default:focus {{ border:1px solid {ink}; }}
QPushButton:default:disabled {{ background:{paper_2}; color:{disabled}; border-color:{rule}; }}
QPushButton::menu-indicator {{ image:url({chevron}); subcontrol-position:right center;
    width:10px; height:10px; right:6px; }}
QToolButton {{ background:transparent; border:1px solid transparent; border-radius:0;
    padding:4px; color:{ink}; }}
QToolButton:hover {{ background:{paper_3}; }}
QToolButton:focus {{ border-color:{accent}; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{ background:{field};
    color:{ink}; border:1px solid {rule_2}; border-radius:0; padding:5px 8px;
    selection-background-color:{accent}; selection-color:{accent_ink}; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color:{ink_2}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus,
QTextEdit:focus {{ border-color:{accent}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::down-button {{ subcontrol-origin:border; width:20px; background:{paper_2};
    border-left:1px solid {rule}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-position:top right; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-position:bottom right; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::down-button:hover {{ background:{paper_3}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image:url({chevron_up}); width:8px; height:8px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image:url({chevron}); width:8px; height:8px; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QPlainTextEdit:disabled,
QTextEdit:disabled {{ background:{paper_2}; color:{disabled}; border-color:{rule}; }}

QComboBox {{ background:{field}; color:{ink}; border:1px solid {rule_2}; border-radius:0;
    padding:5px 8px; min-height:20px; }}
QComboBox:hover {{ border-color:{ink_2}; }}
QComboBox:focus, QComboBox:on {{ border-color:{accent}; }}
QComboBox:disabled {{ background:{paper_2}; color:{disabled}; border-color:{rule}; }}
QComboBox::drop-down {{ border:none; width:24px; }}
QComboBox::down-arrow {{ image:url({chevron}); width:10px; height:10px; }}
QComboBox QAbstractItemView {{ background:{field}; color:{ink}; border:1px solid {rule_2};
    selection-background-color:{selected}; selection-color:{ink}; outline:0; padding:2px; }}

QTabWidget::pane {{ border:none; padding-top:14px; }}
QTabBar {{ background:transparent; }}
QTabBar::tab {{ background:{field}; color:{ink_2}; border:1px solid {rule_2}; border-left:none;
    padding:5px 16px; margin:0; }}
QTabBar::tab:first, QTabBar::tab:only-one {{ border-left:1px solid {rule_2}; }}
QTabBar::tab:hover {{ background:{paper_3}; color:{ink}; }}
QTabBar::tab:selected {{ background:{ink}; color:{paper}; border-color:{ink}; }}
QTabBar::tab:focus {{ border-bottom:2px solid {accent}; }}
QTabBar::tab:disabled {{ color:{disabled}; }}

QFrame#sideNav {{ background:{paper_2}; border:none; border-right:1px solid {rule}; }}
QLabel#navWordmark {{ font-family:{display}; font-size:{text_title}px; color:{ink};
    padding:0 10px; }}
QLabel#navVersion {{ color:{muted}; font-size:{text_caption}px; padding:2px 10px 0 10px; }}
QListWidget#navList {{ background:transparent; border:1px solid transparent; outline:0; }}
QListWidget#navList:focus {{ border-color:{accent}; }}
QListWidget#navList::item {{ color:{ink_2}; padding:7px 10px; margin:0; border:none;
    border-left:3px solid transparent; }}
QListWidget#navList::item:hover {{ background:{paper_3}; color:{ink}; }}
QListWidget#navList::item:selected {{ background:{field}; color:{ink};
    border-left:3px solid {accent}; }}
QListWidget#navList::item:disabled {{ color:{muted}; background:transparent;
    padding:16px 10px 4px 10px; }}
QLabel[role="pageHeading"] {{ font-family:{display}; font-size:{text_page}px; font-weight:400;
    color:{ink}; }}
QLabel[role="pageBlurb"] {{ color:{muted}; }}
QFrame#pageRule {{ background:{rule}; border:none; }}

QGroupBox {{ border:none; border-top:1px solid {rule}; margin-top:34px; padding-top:6px;
    font-family:{display}; font-size:{text_title}px; }}
QGroupBox::title {{ subcontrol-origin:margin; subcontrol-position:top left; left:0;
    padding:0 0 6px 0; color:{ink}; }}

QScrollArea, QScrollArea > QWidget > QWidget {{ background:transparent; border:none; }}
QListView, QTreeView, QTableView, QListWidget, QTreeWidget, QTableWidget {{
    background:{field}; color:{ink}; border:1px solid {rule}; border-radius:0;
    selection-background-color:{selected}; selection-color:{ink}; outline:0;
    alternate-background-color:{paper_2}; gridline-color:{rule}; }}
QListView:focus, QTreeView:focus, QTableView:focus {{ border-color:{accent}; }}
QListView::item, QTreeView::item {{ padding:4px 6px; }}
QListView::item:hover, QTreeView::item:hover {{ background:{paper_2}; }}
QListView::item:selected, QTreeView::item:selected {{ background:{selected}; color:{ink}; }}
QHeaderView {{ background:transparent; }}
QHeaderView::section {{ background:{paper_2}; color:{muted}; border:none;
    border-bottom:1px solid {rule_2}; padding:6px 8px; font-size:{text_caption}px; }}
QTableCornerButton::section {{ background:{paper_2}; border:none; }}

QProgressBar {{ background:{paper_3}; border:none; border-radius:0; color:{ink};
    text-align:center; min-height:8px; max-height:8px; }}
QProgressBar::chunk {{ background:{accent}; }}

QSplitter::handle {{ background:{rule}; }}
QScrollBar:vertical {{ background:transparent; width:10px; margin:2px; }}
QScrollBar:horizontal {{ background:transparent; height:10px; margin:2px; }}
QScrollBar::handle {{ background:{rule}; min-height:28px; min-width:28px; }}
QScrollBar::handle:hover {{ background:{rule_2}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QMenu {{ background:{field}; color:{ink}; border:1px solid {rule_2}; padding:4px 0; }}
QMenu::item {{ padding:6px 18px; }}
QMenu::item:selected {{ background:{selected}; }}
QMenu::item:disabled {{ color:{disabled}; }}
QMenu::separator {{ height:1px; background:{rule}; margin:4px 0; }}
QTextBrowser {{ background:{field}; color:{ink}; border:1px solid {rule}; }}
#stepRail {{ background:{paper_2}; border-right:1px solid {rule}; }}
#stepRail QLabel[step] {{ color:{muted}; padding:7px 10px; border-left:3px solid transparent; }}
#stepRail QLabel[step="done"] {{ color:{ink_2}; }}
#stepRail QLabel[step="current"] {{ color:{ink}; background:{field};
    border-left-color:{accent}; }}
#healthView {{ font-family:{mono}; font-size:{text_caption}px; }}
QLabel#settingsStatus {{ color:{muted}; font-size:{text_caption}px; }}
"""

# The search popup, on top of the app style: the query owns the top edge as the page's headline;
# a dock band along the bottom holds the modes (one segmented control), the menus, Settings, the
# status and the key hints. Results and the answer sit on the field with hairlines.
_POPUP_STYLE = """
QFrame#card {{ background:transparent; }}
QLineEdit#query {{ background:transparent; border:none; border-bottom:2px solid transparent;
    padding:4px 4px 6px 2px; font-family:{display}; font-size:{text_display}px; color:{ink}; }}
QLineEdit#query:hover {{ border-bottom-color:{rule}; }}
QLineEdit#query:focus {{ border-bottom-color:{accent}; }}
QFrame#dock {{ background:{paper_2}; border:none; border-top:1px solid {rule}; }}
QPushButton#modePill {{ background:{field}; color:{ink_2}; border:1px solid {rule_2};
    border-left:none; border-radius:0; padding:3px 14px; min-height:0; }}
QPushButton#modePill[first="true"] {{ border-left:1px solid {rule_2}; }}
QPushButton#modePill:hover {{ background:{paper_3}; color:{ink}; }}
QPushButton#modePill:pressed {{ background:{rule}; }}
QPushButton#modePill:checked {{ background:{ink}; color:{paper}; border-color:{ink}; }}
QPushButton#modePill:disabled {{ background:{paper_2}; color:{disabled}; }}
QPushButton#close, QPushButton#settingsButton {{ background:transparent;
    border:1px solid transparent; color:{muted}; padding:0; min-width:28px; min-height:28px; }}
QPushButton#settingsButton {{ icon-size:16px; }}
QPushButton#settingsButton:hover {{ background:{paper_3}; color:{ink}; }}
QPushButton#settingsButton:pressed {{ background:{rule}; }}
QPushButton#close:hover {{ background:{danger}; color:{accent_ink}; border-color:{danger}; }}
QPushButton#close:pressed {{ background:{danger}; color:{accent_ink}; }}
QPushButton#close:focus, QPushButton#settingsButton:focus {{ border-color:{accent}; }}
QPushButton#updateButton {{ background:{accent}; color:{accent_ink}; border:1px solid {accent};
    padding:4px 12px; font-size:{text_caption}px; min-height:0; }}
QPushButton#updateButton:hover {{ background:{accent_hover}; }}
QPushButton#updateButton:focus {{ border-color:{ink}; }}
QFrame#tabHint {{ background:transparent; border:none; }}
QLabel#keyCap {{ background:{field}; color:{ink_2}; border:1px solid {rule_2};
    border-bottom-width:2px; padding:0 5px; font-family:{mono}; font-size:{text_caption}px;
    max-height:18px; }}
QFrame#toolbar {{ background:transparent; border:none; }}
QPushButton#toolbarButton {{ background:{field}; color:{ink};
    border:1px solid {rule_2}; border-radius:4px; padding:4px 12px; min-height:24px;
    font-size:{text_body}px; }}
QPushButton#toolbarButton:hover {{ background:{paper_3}; }}
QPushButton#toolbarButton:pressed {{ background:{rule}; }}
QPushButton#toolbarButton:focus {{ border-color:{accent}; }}
QPushButton#toolbarButton:disabled {{ background:{paper_2};
    color:{disabled}; border-color:{rule}; }}
QPushButton#starterChip {{ background:transparent; border:1px solid {rule_2}; color:{ink_2};
    border-radius:12px; padding:3px 12px; min-height:0; font-size:{text_caption}px; }}
QPushButton#starterChip:hover {{ background:{paper_3}; color:{ink}; }}
QPushButton#starterChip:pressed {{ background:{rule}; }}
QPushButton#starterChip:focus {{ border-color:{accent}; }}
QPushButton#starterChip:disabled {{ color:{disabled}; border-color:{rule}; }}
QPushButton#compareButton {{ background:{accent}; color:{accent_ink}; border:1px solid {accent};
    padding:5px 22px; font-weight:600; }}
QPushButton#compareButton:hover {{ background:{accent_hover}; border-color:{accent_hover}; }}
QPushButton#compareButton:focus {{ border-color:{ink}; }}
QPushButton#compareButton:disabled {{ background:{paper_2}; color:{disabled};
    border-color:{rule}; }}
QListWidget#docList {{ background:{field}; border:1px solid {rule_2}; border-radius:4px; }}
QListWidget#docList[empty="true"] {{ background:{paper_2}; border:1px dashed {rule_2}; }}
QListWidget#docList[dragging="true"] {{ background:{paper_3}; border:2px dashed {accent}; }}
QLabel#dropHint {{ background:transparent; color:{muted}; font-size:{text_caption}px; }}
QPlainTextEdit#instruction {{ background:{field}; border:1px solid {rule}; padding:6px 10px;
    font-family:{reading}; font-size:{text_lead}px; }}
QPlainTextEdit#instruction:focus {{ border-color:{accent}; }}
QLabel#emptyChatIntro {{ color:{ink_2}; font-size:{text_lead}px; }}
QLabel#tabHintText, QLabel#refineLabel {{ color:{muted}; font-size:{text_caption}px; }}
QLabel#status, QLabel#hints {{ color:{ink_2}; font-size:{text_status}px; }}
QListWidget {{ background:transparent; border:none; border-top:1px solid {rule}; outline:0; }}
QListWidget::item {{ padding:6px 8px; margin:0; border-radius:0; }}
QListWidget::item:hover {{ background:{paper_2}; }}
QListWidget::item:selected {{ background:{selected}; color:{ink}; }}
QTextBrowser {{ background:{field}; border:1px solid {rule}; padding:14px 18px;
    font-family:{reading}; font-size:{text_lead}px; }}
"""


@dataclass(frozen=True)
class CardColours:
    """What the popup paints itself: flat paper, a hairline edge and a faint shadow.

    The theme wants no depth; the faint shadow only lifts a frameless window off the desktop.
    """

    paper: QColor
    edge: QColor
    shadow: QColor  # the darkest shadow ring; outer rings fade from it


_SHADOW_ALPHA = {Scheme.LIGHT: 26, Scheme.DARK: 110}


def card_colours(scheme: Scheme) -> CardColours:
    t = TOKENS[scheme]
    return CardColours(QColor(t.paper), QColor(t.rule_2), QColor(0, 0, 0, _SHADOW_ALPHA[scheme]))


def search_icon(scheme: Scheme, size: int = 18) -> QIcon:
    """A magnifier drawn at the screen's resolution, so it stays crisp at any scaling."""
    screen = QGuiApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen is not None else 1.0
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(TOKENS[scheme].muted), 1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawEllipse(QRectF(2.5, 2.5, size * 0.55, size * 0.55))
    end = size - 2.5
    start = 2.5 + size * 0.55 * 0.85
    painter.drawLine(QPointF(start, start), QPointF(end, end))
    painter.end()
    return QIcon(pixmap)


def settings_icon(scheme: Scheme, size: int = 18) -> QIcon:
    """A gear drawn at the screen's resolution, crisper than the "Segoe UI Symbol" glyph."""
    screen = QGuiApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen is not None else 1.0
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(TOKENS[scheme].muted))
    centre = QPointF(size / 2, size / 2)
    outer, inner, hub = size * 0.48, size * 0.34, size * 0.18
    tooth_count, tooth_half_angle = 8, math.radians(18)
    path = QPainterPath()
    for tooth in range(tooth_count):
        mid = tooth * (2 * math.pi / tooth_count)
        for angle, radius in (
            (mid - tooth_half_angle, inner),
            (mid - tooth_half_angle * 0.4, outer),
            (mid + tooth_half_angle * 0.4, outer),
            (mid + tooth_half_angle, inner),
        ):
            point = QPointF(
                centre.x() + radius * math.cos(angle), centre.y() + radius * math.sin(angle)
            )
            path.lineTo(point) if tooth or angle != mid - tooth_half_angle else path.moveTo(point)
    path.closeSubpath()
    painter.drawPath(path)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    painter.drawEllipse(centre, hub, hub)
    painter.end()
    return QIcon(pixmap)


def system_scheme() -> Scheme:
    """Windows' current light/dark choice (light when Qt cannot tell)."""
    hints = QGuiApplication.styleHints()
    if hints is not None and hints.colorScheme() == Qt.ColorScheme.Dark:
        return Scheme.DARK
    return Scheme.LIGHT


def resolve_scheme(choice: str) -> Scheme:
    """``system`` follows Windows; ``light`` and ``dark`` are fixed."""
    if choice == "light":
        return Scheme.LIGHT
    if choice == "dark":
        return Scheme.DARK
    return system_scheme()


def palette_for(scheme: Scheme, tokens: Tokens | None = None) -> QPalette:
    """The palette for ``scheme``; ``tokens`` paints it in another colour set (the workspace)."""
    t = tokens or TOKENS[scheme]
    palette = QPalette(QColor(t.paper_2), QColor(t.paper))  # derives the frame/shadow shades
    for role, colour in _palette_colours(t).items():
        palette.setColor(role, QColor(colour))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.disabled))
    return palette


def scheme_in_use() -> Scheme:
    """The scheme the application palette currently shows."""
    window = QApplication.palette().color(QPalette.ColorRole.Window)
    return Scheme.DARK if window.lightness() < 128 else Scheme.LIGHT


def _style_values(scheme: Scheme, tokens: Tokens | None = None) -> dict[str, object]:
    t = tokens or TOKENS[scheme]
    return {
        **vars(t),
        "body": FONT_BODY,
        "display": FONT_DISPLAY,
        "reading": FONT_READING,
        "mono": FONT_MONO,
        "text_caption": TEXT_CAPTION,
        "text_status": TEXT_STATUS,
        "text_body": TEXT_BODY,
        "text_lead": TEXT_LEAD,
        "text_title": TEXT_TITLE,
        "text_heading": TEXT_HEADING,
        "text_display": TEXT_DISPLAY,
        "text_page": TEXT_PAGE,
        "chevron": _chevron_image(scheme, t.muted),
        "chevron_up": _chevron_image(scheme, t.muted, up=True),
    }


def app_style(scheme: Scheme, tokens: Tokens | None = None) -> str:
    """The style sheet every window shares (set once on the application)."""
    return _APP_STYLE.format(**_style_values(scheme, tokens)) + _checkbox_style(scheme)


def popup_style(scheme: Scheme, tokens: Tokens | None = None) -> str:
    """The search popup's own rules, on top of ``app_style``."""
    return _POPUP_STYLE.format(**_style_values(scheme, tokens))


def _chevron_image(scheme: Scheme, colour: str, *, up: bool = False) -> str:
    """A small chevron for combo and spin boxes (a styled one draws no arrow of its own)."""
    name = f"localdoc_finder_chevron_{'up_' if up else ''}{scheme.value}.png"
    path = Path(tempfile.gettempdir()) / name
    pixmap = QPixmap(_CHEVRON_SIZE, _CHEVRON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(colour), 2.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    third = _CHEVRON_SIZE / 3
    edge, tip = (third * 2.1, third * 1.1) if up else (third * 1.1, third * 2.1)
    painter.drawPolyline(
        [
            QPointF(third * 0.6, edge),
            QPointF(_CHEVRON_SIZE / 2, tip),
            QPointF(_CHEVRON_SIZE - third * 0.6, edge),
        ]
    )
    painter.end()
    pixmap.save(str(path))
    return path.as_posix()


def section_title(text: str) -> QLabel:
    """A section's name in the serif title style (``QLabel[role="title"]`` in the app style)."""
    label = QLabel(text)
    label.setProperty("role", "title")
    return label


def secondary_text(palette: QPalette, strength: float) -> QColor:
    """Text colour faded toward the background: ``strength`` 1 is full text, 0 is invisible."""
    text = palette.color(QPalette.ColorRole.Text)
    base = palette.color(QPalette.ColorRole.Base)
    mix = [
        round(t * strength + b * (1 - strength))
        for t, b in zip(
            (text.red(), text.green(), text.blue()),
            (base.red(), base.green(), base.blue()),
            strict=True,
        )
    ]
    return QColor(*mix)


def _tick_image() -> str:
    """A white check mark drawn once into the temp folder (style sheets can only load files)."""
    path = Path(tempfile.gettempdir()) / _TICK_FILE
    pixmap = QPixmap(_TICK_SIZE, _TICK_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#ffffff"), 2))
    painter.drawPolyline([QPoint(3, 8), QPoint(6, 11), QPoint(12, 4)])
    painter.end()
    pixmap.save(str(path))
    return path.as_posix()


def _checkbox_style(scheme: Scheme) -> str:
    t = TOKENS[scheme]
    return _CHECKBOX_STYLE.format(
        **vars(t), size=_TICK_SIZE, radius=_TICK_SIZE // 2, tick=_tick_image()
    )


def style_check_boxes(widget: QWidget, scheme: Scheme) -> None:
    """Give every check box and radio button inside ``widget`` an explicit frame for ``scheme``."""
    sheet = _checkbox_style(scheme)
    for box in (*widget.findChildren(QCheckBox), *widget.findChildren(QRadioButton)):
        box.setStyleSheet(sheet)


def apply_theme(app: QApplication, choice: str) -> Scheme:
    """Pin Fusion, the palette and the shared style sheet for ``choice`` on the app."""
    fusion = QStyleFactory.create("Fusion")
    if fusion is not None:
        app.setStyle(fusion)
    scheme = resolve_scheme(choice)
    app.setPalette(palette_for(scheme))
    app.setStyleSheet(app_style(scheme))
    for widget in app.topLevelWidgets():
        style_check_boxes(widget, scheme)
    return scheme
