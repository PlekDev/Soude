"""
neurolock/ui/widgets.py — widgets comunes: botón, fondo, divisor y barra de título.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap, QRadialGradient
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from neurolock.ui.config import ASSETS_DIR
from neurolock.ui.theme import Colors


class GlowButton(QPushButton):
    def __init__(self, text: str, accent: str = Colors.ACCENT, parent=None):
        super().__init__(text, parent)
        self.setFixedHeight(46)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(12)
        shadow.setColor(QColor(accent))
        shadow.setOffset(0, 0)
        self.setGraphicsEffect(shadow)
        self.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1px solid {accent};
                border-radius: 3px;
                color: {accent};
                font-family: 'Share Tech Mono', 'Courier New', monospace;
                font-size: 11px;
                letter-spacing: 3px;
                padding: 0 28px;
            }}
            QPushButton:hover {{
                background: {accent}16;
                color: {Colors.TEXT_HI};
            }}
            QPushButton:pressed {{
                background: {accent}28;
            }}
            QPushButton:disabled {{
                border-color: {Colors.BORDER};
                color: {Colors.BORDER};
            }}
        """)


class ScanlineWidget(QWidget):
    """Static home-screen background: dot grid and a soft glow at the top."""

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # Near-black background
        painter.fillRect(0, 0, w, h, QColor(Colors.BG_DEEP))

        # Subtle dot grid
        pen = QPen(QColor(255, 255, 255, 10))
        pen.setWidth(1)
        painter.setPen(pen)
        spacing = 40
        for x in range(0, w + spacing, spacing):
            for y in range(0, h + spacing, spacing):
                painter.drawPoint(x, y)

        # Soft lime-green radial glow at top-center
        grad = QRadialGradient(w * 0.5, 0, h * 0.55)
        grad.setColorAt(0, QColor(180, 255, 0, 20))
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        painter.fillRect(0, 0, w, h, grad)
        painter.end()


class NeuralDivider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setStyleSheet(f"background: {Colors.BORDER};")


# ── Custom Title Bar ─────────────────────────────────────────────────────────────────────────

class TitleBar(QWidget):
    """Frameless window title bar: logo, app name, minimize / maximize / close."""

    def __init__(self, parent):
        super().__init__(parent)
        self._win      = parent
        self._drag_pos = None
        self.setFixedHeight(34)
        self.setStyleSheet(
            f"background: {Colors.BG_PANEL}; "
            f"border-bottom: 1px solid {Colors.BORDER};"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 6, 0)
        lay.setSpacing(8)

        _icon_path = ASSETS_DIR / "logo.png"
        if _icon_path.exists():
            ico = QLabel(self)
            ico.setPixmap(
                QPixmap(str(_icon_path)).scaled(
                    18, 18,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            ico.setStyleSheet("background: transparent; border: none;")
            lay.addWidget(ico)

        name = QLabel("SOUDE", self)
        name.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 10px; letter-spacing: 4px; "
            f"font-family: 'Share Tech Mono', monospace; "
            f"background: transparent; border: none;"
        )
        lay.addWidget(name)
        lay.addStretch()

        _btn = (
            f"QPushButton {{ background: transparent; border: none; "
            f"color: {Colors.TEXT_LO}; font-size: 14px; "
            f"min-width: 34px; max-width: 34px; min-height: 34px; max-height: 34px; }}"
            f"QPushButton:hover {{ color: {Colors.TEXT_HI}; "
            f"background: rgba(255,255,255,0.06); }}"
        )
        _close = (
            f"QPushButton {{ background: transparent; border: none; "
            f"color: {Colors.TEXT_LO}; font-size: 14px; "
            f"min-width: 34px; max-width: 34px; min-height: 34px; max-height: 34px; }}"
            f"QPushButton:hover {{ color: #ffffff; background: {Colors.DANGER}; }}"
        )

        btn_min = QPushButton("−", self)   # − minus
        btn_min.setStyleSheet(_btn)
        btn_min.clicked.connect(parent.showMinimized)
        lay.addWidget(btn_min)

        self._btn_max = QPushButton("□", self)  # □ square
        self._btn_max.setStyleSheet(_btn)
        self._btn_max.clicked.connect(self._toggle_max)
        lay.addWidget(self._btn_max)

        btn_close = QPushButton("✕", self)  # x close
        btn_close.setStyleSheet(_close)
        btn_close.clicked.connect(parent.close)
        lay.addWidget(btn_close)

    def _toggle_max(self):
        if self._win.isMaximized():
            self._win.showNormal()
            self._btn_max.setText("□")
        else:
            self._win.showMaximized()
            self._btn_max.setText("▣")  # filled square = restore

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self._drag_pos and not self._win.isMaximized():
            delta = event.globalPosition().toPoint() - self._drag_pos
            self._win.move(self._win.pos() + delta)
            self._drag_pos = event.globalPosition().toPoint()

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._toggle_max()
