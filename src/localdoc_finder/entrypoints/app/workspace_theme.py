"""Colours and rules of the workspace layout: neutral greys, hairlines and one indigo accent.

The classic popup keeps the Specimen theme in ``theme.py``; the workspace paints the same widgets
from its own token set, so switching layouts never touches the other's look.
"""

from PySide6.QtGui import QPalette

from localdoc_finder.entrypoints.app.theme import (
    FONT_BODY,
    FONT_MONO,
    Scheme,
    Tokens,
    app_style,
    palette_for,
    popup_style,
)

# Contrast (light): ink on paper 17:1, muted 6.2:1 on white and 5.7:1 on the sidebar, accent 6.3:1,
# control edges 3.3:1. Dark: ink 16:1, muted 7.6:1, accent 6.6:1, control edges 3.1:1.
WORKSPACE_TOKENS: dict[Scheme, Tokens] = {
    Scheme.LIGHT: Tokens(
        paper="#ffffff",
        paper_2="#f4f4f5",
        paper_3="#e9e9ec",
        field="#ffffff",
        ink="#18181b",
        ink_2="#3f3f46",
        muted="#5f5f68",
        rule="#e5e7eb",
        rule_2="#8e8e96",
        accent="#4f46e5",
        accent_hover="#4338ca",
        accent_ink="#ffffff",
        selected="#eef0ff",
        danger="#dc2626",
        disabled="#a1a1aa",
    ),
    Scheme.DARK: Tokens(
        paper="#18181b",
        paper_2="#111113",
        paper_3="#27272a",
        field="#18181b",
        ink="#f4f4f5",
        ink_2="#d4d4d8",
        muted="#a1a1aa",
        rule="#2a2a2e",
        rule_2="#6b6b73",
        accent="#818cf8",
        accent_hover="#a5b4fc",
        accent_ink="#111113",
        selected="#252645",
        danger="#ef4444",
        disabled="#52525b",
    ),
}

UI_TEXT = 13  # px: labels, buttons, list rows
SMALL_TEXT = 11  # px: key caps and the status bar

_WORKSPACE_STYLE = """
QFrame#workspaceRoot {{ background:{paper}; }}
QFrame#sidebar {{ background:{paper_2}; border:none; border-right:1px solid {rule}; }}
QFrame#inspector {{ background:{paper_2}; border:none; border-left:1px solid {rule}; }}
QFrame#mainHeader {{ background:{paper}; border:none; border-bottom:1px solid {rule}; }}
QFrame#statusBar {{ background:{paper_2}; border:none; border-top:1px solid {rule}; }}
QWidget {{ font-family:{body}; font-size:{ui}px; }}
QLabel#appName {{ color:{ink}; font-weight:600; }}
QLabel#sectionLabel {{ color:{muted}; font-size:{small}px; font-weight:600; }}
QLabel#keyCap {{ background:transparent; color:{muted}; border:1px solid {rule_2};
    border-radius:4px; border-bottom-width:1px; padding:0 4px; font-family:{mono};
    font-size:{small}px; max-height:16px; }}
QLabel#keyCap[active="true"] {{ color:{accent}; border-color:{accent}; }}
QLabel#keyCap[onAccent="true"] {{ color:{accent_ink}; border-color:{accent_ink}; }}
QLabel#buttonText {{ color:{ink}; }}
QLabel#buttonText[active="true"] {{ color:{accent}; font-weight:600; }}
QLabel#buttonText[onAccent="true"] {{ color:{accent_ink}; font-weight:600; }}
QLabel#buttonText:disabled {{ color:{disabled}; }}
QPushButton#navItem, QPushButton#searchTrigger, QPushButton#inspectorAction {{
    background:transparent; border:1px solid transparent; border-radius:6px; padding:0;
    min-height:28px; max-height:28px; text-align:left; }}
QPushButton#searchTrigger {{ background:{paper}; border-color:{rule}; min-height:32px;
    max-height:32px; }}
QPushButton#navItem:hover, QPushButton#searchTrigger:hover,
QPushButton#inspectorAction:hover {{ background:{paper_3}; }}
QPushButton#navItem:checked {{ background:{selected}; }}
QPushButton#navItem:focus, QPushButton#inspectorAction:focus,
QPushButton#searchTrigger:focus {{ border-color:{accent}; }}
QPushButton#inspectorPrimary {{ background:{accent}; border:1px solid {accent};
    border-radius:6px; padding:0; min-height:30px; max-height:30px; }}
QPushButton#inspectorPrimary:hover {{ background:{accent_hover}; border-color:{accent_hover}; }}
QPushButton#inspectorPrimary:focus {{ border-color:{ink}; }}
QLineEdit#query {{ background:{field}; border:1px solid {rule_2}; border-radius:6px;
    padding:4px 8px; font-family:{body}; font-size:14px; color:{ink}; }}
QLineEdit#query:hover {{ border-color:{ink_2}; }}
QLineEdit#query:focus {{ border-color:{accent}; }}
QLabel#inspectorName {{ color:{ink}; font-size:14px; font-weight:600; }}
QLabel#inspectorPath, QLabel#fieldKey {{ color:{muted}; font-size:12px; }}
QLabel#fieldValue {{ color:{ink}; font-size:12px; }}
QLabel#inspectorSnippet {{ color:{ink_2}; }}
QLabel#emptyState {{ color:{muted}; background:transparent; }}
QLabel#status, QLabel#hints {{ color:{muted}; font-size:{small}px; }}
QListWidget {{ border-top:none; }}
QListWidget::item:hover {{ background:{paper_2}; }}
QTextBrowser {{ border:none; border-left:1px solid {rule}; padding:12px 16px;
    font-family:{body}; font-size:14px; }}
QPushButton#toolbarButton {{ border-radius:6px; padding:2px 10px; min-height:22px;
    font-size:{ui}px; }}
"""


def workspace_style(scheme: Scheme) -> str:
    """The shared rules and the popup's, repainted in the workspace colours, then its own."""
    tokens = WORKSPACE_TOKENS[scheme]
    own = _WORKSPACE_STYLE.format(
        **vars(tokens), body=FONT_BODY, mono=FONT_MONO, ui=UI_TEXT, small=SMALL_TEXT
    )
    return app_style(scheme, tokens) + popup_style(scheme, tokens) + own


def workspace_palette(scheme: Scheme) -> QPalette:
    return palette_for(scheme, WORKSPACE_TOKENS[scheme])
