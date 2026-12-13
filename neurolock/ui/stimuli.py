"""
neurolock/ui/stimuli.py — imágenes del paradigma: catálogo y dibujo.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPixmap

from neurolock.ui.config import ASSETS_DIR

IMAGES_DIR = ASSETS_DIR / "images"
IMAGE_COUNT = 20   # IDs 0–19

# ══════════════════════════════════════════════════════════════════════════════
#  STIMULUS CONFIGURATION  — edit this block to change images or password
#
#  DEFAULT_PASSWORD_IDS  : which image IDs the user must mentally focus on.
#                          Always pick exactly 3.
#
#  STIMULUS_CATALOG      : one entry per image (index = image ID).
#                          Each tuple: (bg_color_hex, big_symbol, label)
#                          • Password images  → vivid color + large symbol + word
#                          • Distractor images → dark grey, small ID number only
#
#  If  assets/images/<id:02d>.png  exists for a given ID, that file is shown
#  instead of the generated placeholder — so you can swap in real pictures
#  without touching any other code.
# ══════════════════════════════════════════════════════════════════════════════
DEFAULT_PASSWORD_IDS = [0, 1, 2]   # ← IDs the user focuses on (must match catalog)

STIMULUS_CATALOG = [
    # ══════════════════════════════════════════════════════════════════════════
    # ALL 20 images share the SAME background (#2E2E2E) and font size so that
    # no low-level visual difference (luminance, colour) drives the ERP.
    # The ONLY discriminating feature between images is their unique symbol —
    # which only triggers a cognitive P300 in the user who chose that symbol.
    #
    # This eliminates Visual Evoked Potentials (VEP) that would grant access
    # to anyone regardless of which images they are mentally attending to.
    # ══════════════════════════════════════════════════════════════════════════
    # (bg_color,    symbol, label      )
    ("#2E2E2E",     "★",    "STAR"     ),  # 0
    ("#2E2E2E",     "♦",    "DIAMOND"  ),  # 1
    ("#2E2E2E",     "●",    "CIRCLE"   ),  # 2
    ("#2E2E2E",     "▲",    "TRIANGLE" ),  # 3
    ("#2E2E2E",     "♠",    "SPADE"    ),  # 4
    ("#2E2E2E",     "♥",    "HEART"    ),  # 5
    ("#2E2E2E",     "♣",    "CLUB"     ),  # 6
    ("#2E2E2E",     "⬟",    "PENTA"    ),  # 7
    ("#2E2E2E",     "✦",    "SPARK"    ),  # 8
    ("#2E2E2E",     "⬡",    "HEX"      ),  # 9
    ("#2E2E2E",     "⊕",    "TARGET"   ),  # 10
    ("#2E2E2E",     "⊗",    "CROSS"    ),  # 11
    ("#2E2E2E",     "⬤",    "DOT"      ),  # 12
    ("#2E2E2E",     "▼",    "DOWN"     ),  # 13
    ("#2E2E2E",     "◆",    "RHOMBUS"  ),  # 14
    ("#2E2E2E",     "■",    "SQUARE"   ),  # 15
    ("#2E2E2E",     "✿",    "FLOWER"   ),  # 16
    ("#2E2E2E",     "⬢",    "BLOCK"    ),  # 17
    ("#2E2E2E",     "☽",    "MOON"     ),  # 18
    ("#2E2E2E",     "⬠",    "PENT2"    ),  # 19
]


def render_stimulus_pixmap(img_id: int, size: int, with_label: bool = True) -> QPixmap:
    """
    Single source for stimulus rendering: uses assets/images/<id:02d>.png when it
    exists, otherwise paints the STIMULUS_CATALOG symbol on the shared background.
    Used by both StimulusScreen (full size) and EnrollmentScreen (thumbnails).
    """
    path = IMAGES_DIR / f"{img_id:02d}.png"
    if path.exists():
        return QPixmap(str(path)).scaled(
            size, size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    # All 20 generated images: SAME background, SAME font size, SAME colour.
    # Only the symbol/label differ, so the target vs non-target ERP difference
    # is purely cognitive (P300), not a low-level VEP to brightness or colour.
    bg_hex, symbol, label = STIMULUS_CATALOG[img_id]
    px = QPixmap(size, size)
    px.fill(QColor(bg_hex))
    painter = QPainter(px)
    painter.setPen(QColor(255, 255, 255))
    if with_label:
        painter.setFont(QFont("Segoe UI Symbol", 150, QFont.Weight.Bold))
        painter.drawText(
            0, 20, size, 300,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            symbol,
        )
        painter.setFont(QFont("Arial", 54, QFont.Weight.Bold))
        painter.setPen(QColor(255, 255, 255, 210))
        painter.drawText(
            0, 320, size, 120,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            label,
        )
    else:
        painter.setFont(QFont("Segoe UI Symbol", 36, QFont.Weight.Bold))
        painter.drawText(px.rect(), Qt.AlignmentFlag.AlignCenter, symbol)
    painter.end()
    return px
