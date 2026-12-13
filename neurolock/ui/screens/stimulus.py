"""
neurolock/ui/screens/stimulus.py — pantalla de estímulos.
"""

from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from neurolock.stimulus_runner import TOTAL_IMAGES
from neurolock.ui.stimuli import render_stimulus_pixmap
from neurolock.ui.theme import Colors

# ── Stimulus Flash Screen ──────────────────────────────────────────────────────

class StimulusScreen(QWidget):
    """
    Full-screen display optimised for zero-lag image rendering.
    Maintains a pixmap cache so QLabel.setPixmap() is instantaneous.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

        self._img_label = QLabel(self)
        self._img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_label.setMinimumSize(600, 600)
        self._layout.addWidget(self._img_label)


        self._status = QLabel("Preparing…", self)
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 13px; "
            f"font-family: 'Share Tech Mono', monospace; letter-spacing: 2px;"
        )
        self._layout.addWidget(self._status)

        # Pre-load image cache
        self._cache: dict[int, QPixmap] = {}
        self._preload_images()

    def _preload_images(self):
        for img_id in range(TOTAL_IMAGES):
            self._cache[img_id] = render_stimulus_pixmap(img_id, 480)

    @pyqtSlot(int, bool)
    def show_image(self, image_id: int, is_target: bool):
        """Called from ParadigmWorker signal — renders image immediately."""
        px = self._cache.get(image_id)
        if px:
            self._img_label.setPixmap(px)
        self._status.setText(f"[ {image_id:02d} ]")
        # Force synchronous repaint — don't wait for the next event-loop cycle
        self._img_label.repaint()

    @pyqtSlot()
    def show_blank(self):
        self._img_label.clear()
        self._status.setText("")
        self._img_label.repaint()

    def set_status(self, text: str, color: str = Colors.TEXT_LO):
        self._status.setText(text)
        self._status.setStyleSheet(
            f"color: {color}; font-size: 13px; "
            f"font-family: 'Share Tech Mono', monospace; letter-spacing: 2px;"
        )
