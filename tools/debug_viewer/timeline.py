"""
tools/debug_viewer/timeline.py — línea de tiempo de estímulos e histograma de ISI.
"""
import logging
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from neurolock.stimulus_runner import STIMULUS_PERIOD_S
from tools.debug_viewer.model import SessionData
from tools.debug_viewer.style import C

logger = logging.getLogger(__name__)

# ── Timeline Widget ───────────────────────────────────────────────────────────

class TimelineWidget(QWidget):
    """
    Horizontal scrollable timeline showing all stimulus events.
    Each event is a vertical coloured tick.  Click a tick to select its epoch.
    """

    TICK_H     = 60
    LABEL_H    = 20
    TOTAL_H    = TICK_H + LABEL_H + 40    # ticks + labels + ISI row
    MARGIN_L   = 40
    MARGIN_R   = 20
    PX_PER_S   = 10.0          # pixels per second (will auto-fit to width)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session: Optional[SessionData] = None
        self._selected: int = -1
        self._callbacks: list = []
        self.setMinimumHeight(self.TOTAL_H)
        self.setMinimumWidth(800)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(f"background:{C.BG_PANEL};")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_session(self, session: SessionData) -> None:
        self._session = session
        self._selected = -1
        self._update_scale()
        self.update()

    def on_select(self, cb) -> None:
        self._callbacks.append(cb)

    def _update_scale(self) -> None:
        if self._session and self._session.markers:
            duration = self._session.duration_s + 2.0
            available = self.width() - self.MARGIN_L - self.MARGIN_R
            self.PX_PER_S = max(6.0, available / duration)

    def _t_to_x(self, t: float) -> float:
        if not self._session or not self._session.markers:
            return self.MARGIN_L
        t0 = self._session.markers[0].timestamp
        return self.MARGIN_L + (t - t0) * self.PX_PER_S

    def resizeEvent(self, event):
        self._update_scale()
        super().resizeEvent(event)

    def mousePressEvent(self, event):
        if not self._session:
            return
        mx = event.position().x()
        best_dist = 12.0
        best_idx  = -1
        for m in self._session.markers:
            x = self._t_to_x(m.timestamp)
            if abs(mx - x) < best_dist:
                best_dist = abs(mx - x)
                best_idx  = m.index
        if best_idx != self._selected:
            self._selected = best_idx
            self.update()
            for cb in self._callbacks:
                cb(best_idx)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        painter.fillRect(0, 0, w, h, QColor(C.BG_PANEL))

        if not self._session or not self._session.markers:
            painter.setPen(QPen(QColor(C.TEXT_LO)))
            painter.setFont(QFont("Share Tech Mono", 10))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No session loaded")
            painter.end()
            return

        t0     = self._session.markers[0].timestamp
        tick_y = 30
        isi_y  = tick_y + self.TICK_H + 4

        # Background ISI row
        painter.fillRect(0, isi_y - 4, w, 20, QColor(C.BG_CARD))

        # Expected ISI line
        expected_isi = STIMULUS_PERIOD_S   # 575 ms
        painter.setFont(QFont("Share Tech Mono", 7))
        painter.setPen(QPen(QColor(C.ACCENT), 1, Qt.PenStyle.DashLine))
        # (no horizontal line — too cluttered; just label the expected value)

        # Draw each event
        for m in self._session.markers:
            x = self._t_to_x(m.timestamp)
            if x < 0 or x > w:
                continue

            color = QColor(C.TARGET if m.is_target else C.NONTARGET)
            is_sel = (m.index == self._selected)

            # Selection highlight
            if is_sel:
                hl = QColor(color)
                hl.setAlpha(30)
                painter.fillRect(int(x) - 6, tick_y - 4,
                                 12, self.TICK_H + 28, hl)

            # Tick line
            pen = QPen(color, 3 if is_sel else 1.5)
            painter.setPen(pen)
            painter.drawLine(int(x), tick_y, int(x), tick_y + self.TICK_H)

            # Symbol label (only for every 5th or selected to avoid clutter)
            if is_sel or m.index % 5 == 0:
                painter.setFont(QFont("Segoe UI Symbol", 9 if is_sel else 7))
                painter.setPen(QPen(color))
                painter.drawText(int(x) - 8, tick_y - 2, m.symbol)

            # ISI badge below tick (red if > 650 ms jitter)
            if m.isi_s > 0:
                isi_ms = m.isi_s * 1000
                isi_color = QColor(C.DANGER) if abs(isi_ms - expected_isi * 1000) > 75 else QColor(C.TEXT_LO)
                painter.setPen(QPen(isi_color))
                painter.setFont(QFont("Share Tech Mono", 6))
                painter.drawText(int(x) - 10, isi_y + 13, f"{isi_ms:.0f}")

        # Target/nontarget legend
        painter.setFont(QFont("Share Tech Mono", 8))
        painter.setPen(QPen(QColor(C.TARGET)))
        painter.drawText(w - 140, tick_y + self.TICK_H // 2, "▌ Target")
        painter.setPen(QPen(QColor(C.NONTARGET)))
        painter.drawText(w - 80,  tick_y + self.TICK_H // 2, "▌ Non-target")

        # Time axis
        duration = self._session.duration_s
        painter.setPen(QPen(QColor(C.BORDER)))
        painter.drawLine(self.MARGIN_L, tick_y + self.TICK_H,
                         int(self._t_to_x(t0 + duration + 1)),
                         tick_y + self.TICK_H)
        painter.setFont(QFont("Share Tech Mono", 7))
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        for t_sec in range(0, int(duration) + 2, 5):
            x = self._t_to_x(t0 + t_sec)
            painter.drawLine(int(x), tick_y + self.TICK_H,
                             int(x), tick_y + self.TICK_H + 4)
            painter.drawText(int(x) - 10, tick_y + self.TICK_H + 16, f"{t_sec}s")

        # ISI label
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        painter.setFont(QFont("Share Tech Mono", 7))
        painter.drawText(2, isi_y + 13, "ISI ms↓")

        painter.end()


# ── ISI Histogram ─────────────────────────────────────────────────────────────

class ISIWidget(QWidget):
    """Mini histogram of inter-stimulus intervals."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._isis: list[float] = []
        self.setMinimumSize(200, 100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:{C.BG_CARD};")

    def set_isis(self, isis_ms: list[float]) -> None:
        self._isis = isis_ms
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(C.BG_CARD))

        if not self._isis:
            painter.end()
            return

        ML, MR, MT, MB = 10, 10, 16, 22
        plot_w = w - ML - MR
        plot_h = h - MT - MB

        # Histogram bins: 400–800 ms range
        bins    = np.arange(400, 810, 25)
        counts, edges = np.histogram(self._isis, bins=bins)
        max_c   = max(counts) or 1
        n_bins  = len(counts)
        bar_w   = plot_w / n_bins
        EXPECTED_MS = 575.0

        for i, c in enumerate(counts):
            x       = ML + i * bar_w
            bar_h   = (c / max_c) * plot_h
            # Color: green if within ±25ms of expected, warn if >75ms off
            center_ms = (edges[i] + edges[i + 1]) / 2
            dist    = abs(center_ms - EXPECTED_MS)
            col     = QColor(C.SUCCESS if dist < 25 else C.WARN if dist < 75 else C.DANGER)
            col.setAlpha(200)
            painter.fillRect(int(x) + 1, MT + plot_h - int(bar_h),
                             max(1, int(bar_w) - 2), int(bar_h), col)

        # Expected line
        ex = ML + (EXPECTED_MS - 400) / (800 - 400) * plot_w
        painter.setPen(QPen(QColor(C.ACCENT), 1, Qt.PenStyle.DashLine))
        painter.drawLine(int(ex), MT, int(ex), MT + plot_h)

        # Stats text
        arr = np.array(self._isis)
        painter.setFont(QFont("Share Tech Mono", 7))
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        painter.drawText(ML + 2, MT - 2,
                         f"ISI  μ={arr.mean():.0f}ms  σ={arr.std():.0f}ms  "
                         f"min={arr.min():.0f}  max={arr.max():.0f}")

        # X axis labels
        for t_ms in [400, 500, 575, 700, 800]:
            x = ML + (t_ms - 400) / 400 * plot_w
            painter.drawLine(int(x), MT + plot_h, int(x), MT + plot_h + 3)
            painter.drawText(int(x) - 12, MT + plot_h + 13, str(t_ms))

        painter.end()
