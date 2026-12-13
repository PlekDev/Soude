"""
neurolock/ui/theme.py — colores y hoja de estilo de la app.
"""


class Colors:
    BG_DEEP    = "#080808"
    BG_PANEL   = "#111111"
    ACCENT     = "#b4ff00"
    ACCENT2    = "#5a5a5a"
    SUCCESS    = "#7ecb00"
    DANGER     = "#cc2222"
    TEXT_HI    = "#f0f0f0"
    TEXT_LO    = "#606060"
    BORDER     = "#242424"


SOUDE_STYLESHEET = f"""
QMainWindow {{
    background-color: {Colors.BG_DEEP};
}}

QScrollBar:vertical {{
    background: {Colors.BG_PANEL};
    width: 6px;
    border: none;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {Colors.BORDER};
    border-radius: 3px;
    min-height: 20px;
}}
QScrollBar::handle:vertical:hover {{
    background: {Colors.TEXT_LO};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar:horizontal {{
    background: {Colors.BG_PANEL};
    height: 6px;
    border: none;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {Colors.BORDER};
    border-radius: 3px;
    min-width: 20px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {Colors.TEXT_LO};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QMessageBox {{
    background-color: {Colors.BG_PANEL};
}}
QMessageBox QLabel {{
    color: {Colors.TEXT_HI};
    font-size: 13px;
}}

QToolTip {{
    background-color: {Colors.BG_PANEL};
    color: {Colors.TEXT_HI};
    border: 1px solid {Colors.BORDER};
    font-size: 11px;
    padding: 4px 8px;
}}
"""
