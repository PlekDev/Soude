"""
tools/debug_viewer/style.py — colores y etiquetas del visor.
"""
import logging

from PyQt6.QtWidgets import QLabel

logger = logging.getLogger(__name__)

# ── Colour palette ─────────────────────────────────────────────────────────────
class C:
    BG_DEEP   = "#060a10"
    BG_PANEL  = "#0d1520"
    BG_CARD   = "#101828"
    ACCENT    = "#00e5ff"
    SUCCESS   = "#00e676"
    DANGER    = "#ff1744"
    WARN      = "#ffab40"
    TEXT_HI   = "#e8f4fd"
    TEXT_LO   = "#4a6478"
    BORDER    = "#1a2e42"
    TARGET    = "#00e676"
    NONTARGET = "#ff5252"

CH_COLORS = ["#00e5ff", "#7c4dff", "#00e676", "#ff5252",
             "#ffab40", "#ea80fc", "#40c4ff", "#b2ff59"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def mono_label(text: str, size: int = 10, color: str = C.TEXT_LO) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color:{color}; font-family:'Share Tech Mono','Courier New',monospace;"
        f"font-size:{size}px; background:transparent; border:none;"
    )
    return lbl


def section_header(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color:{C.ACCENT}; font-family:'Share Tech Mono','Courier New',monospace;"
        f"font-size:10px; letter-spacing:3px; background:transparent; border:none;"
        f"padding:4px 0;"
    )
    return lbl
