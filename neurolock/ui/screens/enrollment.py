"""
neurolock/ui/screens/enrollment.py — elección de las 3 imágenes de la contraseña.
"""

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from neurolock.stimulus_runner import TOTAL_IMAGES
from neurolock.ui.stimuli import render_stimulus_pixmap
from neurolock.ui.theme import Colors
from neurolock.ui.widgets import GlowButton, NeuralDivider


class EnrollmentScreen(QWidget):
    """
    Shows all 20 stimulus images in a grid.  User clicks exactly 3 to set as
    their mental password, then clicks CONFIRM.
    """
    sig_confirmed = pyqtSignal(list)   # emits list of 3 selected image IDs
    sig_biometric = pyqtSignal(list)   # same, then run biometric enrollment blocks

    _THUMB = 110    # thumbnail size (px)
    _COLS  = 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")
        self._selected: list[int] = []
        self._buttons: dict[int, QPushButton] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 30, 40, 30)
        layout.setSpacing(14)

        title = QLabel("ENROLLMENT — Choose Your 3 Password Images", self)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {Colors.ACCENT}; font-size: 18px; font-weight: 700; "
            f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
        )
        layout.addWidget(title)

        self._hint = QLabel("Click 3 images to select your password  (0 / 3 selected)", self)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 12px; font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(self._hint)
        layout.addWidget(NeuralDivider())

        # ── Image grid ────────────────────────────────────────────────────────
        grid = QGridLayout()
        grid.setSpacing(8)
        for img_id in range(TOTAL_IMAGES):
            btn = QPushButton(self)
            btn.setFixedSize(self._THUMB, self._THUMB)
            btn.setCheckable(True)
            px = self._make_thumb(img_id)
            btn.setIcon(px)
            btn.setIconSize(QSize(self._THUMB - 4, self._THUMB - 4))
            btn.setStyleSheet(self._btn_style(False))
            btn.clicked.connect(lambda checked, i=img_id: self._toggle(i))
            self._buttons[img_id] = btn
            grid.addWidget(btn, img_id // self._COLS, img_id % self._COLS)
        layout.addLayout(grid)

        layout.addWidget(NeuralDivider())

        row = QHBoxLayout()
        self._btn_confirm = GlowButton("CONFIRM SELECTION", Colors.SUCCESS)
        self._btn_confirm.setEnabled(False)
        self._btn_confirm.clicked.connect(self._confirm)
        self._btn_biometric = GlowButton("CONFIRM + BIOMETRIC ENROLLMENT", Colors.ACCENT)
        self._btn_biometric.setEnabled(False)
        self._btn_biometric.setToolTip(
            "Runs several scan blocks with these images and creates an encrypted "
            "biometric template (needs SOUDE_TEMPLATE_KEY)."
        )
        self._btn_biometric.clicked.connect(
            lambda: self.sig_biometric.emit(list(self._selected)))
        row.addStretch()
        row.addWidget(self._btn_biometric)
        row.addWidget(self._btn_confirm)
        layout.addLayout(row)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_thumb(self, img_id: int) -> QIcon:
        return QIcon(render_stimulus_pixmap(img_id, self._THUMB, with_label=False))

    @staticmethod
    def _btn_style(selected: bool) -> str:
        if selected:
            return (f"QPushButton {{ border: 3px solid {Colors.SUCCESS}; "
                    f"border-radius: 6px; background: {Colors.SUCCESS}22; }}")
        return (f"QPushButton {{ border: 2px solid {Colors.BORDER}; "
                f"border-radius: 6px; background: {Colors.BG_PANEL}; }}"
                f"QPushButton:hover {{ border-color: {Colors.ACCENT}; }}")

    def _toggle(self, img_id: int):
        if img_id in self._selected:
            self._selected.remove(img_id)
            self._buttons[img_id].setStyleSheet(self._btn_style(False))
        elif len(self._selected) < 3:
            self._selected.append(img_id)
            self._buttons[img_id].setStyleSheet(self._btn_style(True))
        n = len(self._selected)
        self._hint.setText(
            f"Click 3 images to select your password  ({n} / 3 selected)"
        )
        self._btn_confirm.setEnabled(n == 3)
        self._btn_biometric.setEnabled(n == 3)

    def _confirm(self):
        self.sig_confirmed.emit(list(self._selected))

    def reset(self):
        """Clear selection (call before showing screen again)."""
        for img_id in list(self._selected):
            self._buttons[img_id].setStyleSheet(self._btn_style(False))
        self._selected.clear()
        self._hint.setText("Click 3 images to select your password  (0 / 3 selected)")
        self._btn_confirm.setEnabled(False)
        self._btn_biometric.setEnabled(False)
