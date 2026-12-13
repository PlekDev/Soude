"""
tools/debug_viewer/plots.py — inspector de época y panel de ERP.
"""
import logging
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from neurolock.hardware import CHANNEL_NAMES as CH_NAMES
from neurolock.hardware import P300_CHANNELS as P300_CH
from neurolock.signal_processing import EPOCH_SAMPLES, P300_OFFSET_S, P300_ONSET_S
from tools.debug_viewer.model import MarkerRow
from tools.debug_viewer.style import CH_COLORS, C

logger = logging.getLogger(__name__)

P300_ONSET_MS = P300_ONSET_S * 1000
P300_OFFSET_MS = P300_OFFSET_S * 1000


# ── Epoch Inspector Widget ────────────────────────────────────────────────────

class EpochWidget(QWidget):
    """
    Shows a single epoch (200 samples × 8 channels).
    Channels are stacked; P300 channels highlighted; P300 window in cyan.
    The grand-average ERP for the same class can be overlaid.
    """

    ML, MR, MT, MB = 38, 12, 14, 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self._marker: Optional[MarkerRow] = None
        self._erp_avg: Optional[np.ndarray] = None   # (200, 8) grand average
        self._t_ms = np.linspace(0, 800, EPOCH_SAMPLES)
        self.setMinimumSize(420, 280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:{C.BG_PANEL};")

    def set_marker(self, marker: MarkerRow,
                   erp_avg: Optional[np.ndarray] = None) -> None:
        self._marker  = marker
        self._erp_avg = erp_avg
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        ML, MR, MT, MB = self.ML, self.MR, self.MT, self.MB

        painter.fillRect(0, 0, w, h, QColor(C.BG_PANEL))

        if self._marker is None:
            painter.setPen(QPen(QColor(C.TEXT_LO)))
            painter.setFont(QFont("Share Tech Mono", 10))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Click a stimulus event\nto inspect its epoch")
            painter.end()
            return

        m = self._marker
        epoch = m.epoch   # (200, 8) or None

        plot_w = w - ML - MR
        plot_h = h - MT - MB
        ch_h   = plot_h / 8

        # P300 zone highlight
        x_p300_on  = ML + (P300_ONSET_MS  / 800.0) * plot_w
        x_p300_off = ML + (P300_OFFSET_MS / 800.0) * plot_w
        p300_fill  = QColor(0, 229, 255, 15)
        painter.fillRect(int(x_p300_on), MT, int(x_p300_off - x_p300_on), plot_h,
                         p300_fill)
        pen_p300 = QPen(QColor(0, 229, 255, 50), 1, Qt.PenStyle.DashLine)
        painter.setPen(pen_p300)
        painter.drawLine(int(x_p300_on),  MT, int(x_p300_on),  MT + plot_h)
        painter.drawLine(int(x_p300_off), MT, int(x_p300_off), MT + plot_h)

        # Border
        painter.setPen(QPen(QColor(C.BORDER)))
        painter.drawRect(ML, MT, plot_w, plot_h)

        for ch in range(8):
            y_top    = MT + ch * ch_h
            y_center = y_top + ch_h / 2.0

            # Lane separator
            if ch > 0:
                painter.setPen(QPen(QColor(C.BORDER)))
                painter.drawLine(ML, int(y_top), ML + plot_w, int(y_top))

            is_p300 = ch in P300_CH
            ch_color = QColor(CH_COLORS[ch])
            if is_p300:
                ch_color.setAlpha(255)
            else:
                ch_color.setAlpha(160)

            # Channel label
            painter.setPen(QPen(ch_color))
            painter.setFont(QFont("Share Tech Mono", 7))
            label = CH_NAMES[ch] + ("*" if is_p300 else "")
            painter.drawText(2, int(y_center) + 4, label)

            # Zero line
            painter.setPen(QPen(QColor(26, 46, 66, 60)))
            painter.drawLine(ML, int(y_center), ML + plot_w, int(y_center))

            # ── Draw epoch signal ───────────────────────────────────────────
            if epoch is not None:
                signal = epoch[:, ch]
                # Remove DC offset (hardware outputs ~200,000 µV baseline)
                signal = signal - signal.mean()
                scale  = (ch_h * 0.42) / max(float(np.std(signal)) * 3.0, 5.0)

                path = QPainterPath()
                for i in range(EPOCH_SAMPLES):
                    x = ML + (i / (EPOCH_SAMPLES - 1)) * plot_w
                    y = y_center - signal[i] * scale
                    y = max(y_top + 1.0, min(y_top + ch_h - 1.0, y))
                    if i == 0:
                        path.moveTo(x, y)
                    else:
                        path.lineTo(x, y)

                pen = QPen(ch_color, 1.5 if is_p300 else 1.0)
                painter.setPen(pen)
                painter.drawPath(path)

            # ── Grand average ERP overlay (dashed) ─────────────────────────
            if self._erp_avg is not None:
                avg_sig = self._erp_avg[:, ch]
                avg_sig = avg_sig - avg_sig.mean()
                avg_scale = (ch_h * 0.42) / max(float(np.std(avg_sig)) * 3.0, 1.0)

                avg_path = QPainterPath()
                for i in range(EPOCH_SAMPLES):
                    x = ML + (i / (EPOCH_SAMPLES - 1)) * plot_w
                    y = y_center - avg_sig[i] * avg_scale
                    y = max(y_top + 1.0, min(y_top + ch_h - 1.0, y))
                    if i == 0:
                        avg_path.moveTo(x, y)
                    else:
                        avg_path.lineTo(x, y)

                avg_color = QColor(ch_color)
                avg_color.setAlpha(80)
                avg_pen = QPen(avg_color, 1.0, Qt.PenStyle.DashLine)
                painter.setPen(avg_pen)
                painter.drawPath(avg_path)

        # ── Header label ───────────────────────────────────────────────────
        color_str = C.TARGET if m.is_target else C.NONTARGET
        epoch_status = "✓ EPOCH ACCEPTED" if m.epoch is not None else "✗ NO EPOCH"
        painter.setPen(QPen(QColor(color_str)))
        painter.setFont(QFont("Share Tech Mono", 9))
        painter.drawText(ML + 4, MT - 2,
                         f"#{m.index:03d}  {m.symbol} {m.label}"
                         f"  {'TARGET' if m.is_target else 'NON-TARGET'}"
                         f"  |  t={m.timestamp:.3f}s  |  {epoch_status}")

        # Time axis
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        painter.setFont(QFont("Share Tech Mono", 7))
        for t_ms in [0, 100, 200, 250, 300, 400, 500, 600, 700, 800]:
            x = ML + (t_ms / 800.0) * plot_w
            painter.drawLine(int(x), MT + plot_h, int(x), MT + plot_h + 3)
            painter.drawText(int(x) - 12, MT + plot_h + 13, f"{t_ms}")
        painter.drawText(ML + plot_w // 2 - 20, h - 1, "Time (ms)")

        painter.end()


# ── ERP Panel ─────────────────────────────────────────────────────────────────

class ERPPanel(QWidget):
    """Static ERP display fed from auth_result.json erp_data."""

    ML, MR, MT, MB = 44, 16, 20, 32

    def __init__(self, parent=None):
        super().__init__(parent)
        self._erp: Optional[dict] = None
        self._y_min = -8.0
        self._y_max = 12.0
        self.setMinimumSize(340, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:{C.BG_CARD};")

    def set_erp(self, erp_data: Optional[dict]) -> None:
        self._erp = erp_data
        if erp_data:
            all_vals = (erp_data.get("target", []) +
                        erp_data.get("nontarget", []))
            if all_vals:
                lo = min(all_vals) - 1
                hi = max(all_vals) + 1
                self._y_min = min(lo, -3.0)
                self._y_max = max(hi,  5.0)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        ML, MR, MT, MB = self.ML, self.MR, self.MT, self.MB

        painter.fillRect(0, 0, w, h, QColor(C.BG_CARD))

        if not self._erp:
            painter.setPen(QPen(QColor(C.TEXT_LO)))
            painter.setFont(QFont("Share Tech Mono", 9))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No ERP data")
            painter.end()
            return

        plot_w = w - ML - MR
        plot_h = h - MT - MB
        t_ms  = self._erp.get("t_ms", [])
        target = self._erp.get("target", [])
        nont   = self._erp.get("nontarget", [])
        sem    = self._erp.get("target_sem", [])
        p_on   = self._erp.get("p300_onset_ms", 250.0)
        p_off  = self._erp.get("p300_offset_ms", 500.0)

        if not t_ms:
            painter.end()
            return

        def to_px(t, amp):
            x = ML + (t - t_ms[0]) / (t_ms[-1] - t_ms[0]) * plot_w
            y = MT + (1 - (amp - self._y_min) / (self._y_max - self._y_min)) * plot_h
            return x, y

        # P300 zone
        x1, _ = to_px(p_on,  0)
        x2, _ = to_px(p_off, 0)
        painter.fillRect(int(x1), MT, int(x2 - x1), plot_h, QColor(0, 229, 255, 15))
        dpen = QPen(QColor(0, 229, 255, 60), 1, Qt.PenStyle.DashLine)
        painter.setPen(dpen)
        painter.drawLine(int(x1), MT, int(x1), MT + plot_h)
        painter.drawLine(int(x2), MT, int(x2), MT + plot_h)

        # Grid
        painter.setPen(QPen(QColor(C.BORDER)))
        for amp in np.arange(np.ceil(self._y_min), np.floor(self._y_max) + 1, 2):
            _, y = to_px(0, amp)
            painter.drawLine(ML, int(y), ML + plot_w, int(y))

        # Zero line
        painter.setPen(QPen(QColor("#2a4060"), 1))
        _, y0 = to_px(0, 0.0)
        painter.drawLine(ML, int(y0), ML + plot_w, int(y0))

        # Axes
        painter.setPen(QPen(QColor(C.BORDER)))
        painter.drawLine(ML, MT, ML, MT + plot_h)
        painter.drawLine(ML, MT + plot_h, ML + plot_w, MT + plot_h)

        # Y labels
        painter.setFont(QFont("Share Tech Mono", 7))
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        for amp in np.arange(np.ceil(self._y_min), np.floor(self._y_max) + 1, 2):
            _, y = to_px(0, amp)
            painter.drawText(2, int(y) + 4, f"{amp:.0f}")

        # SEM ribbon
        if sem and len(sem) == len(t_ms) and target:
            from PyQt6.QtCore import QPointF
            from PyQt6.QtGui import QPolygonF
            poly = []
            for t, a, s in zip(t_ms, target, sem):
                x, y = to_px(t, a + s)
                poly.append(QPointF(x, y))
            for t, a, s in zip(reversed(t_ms), reversed(target), reversed(sem)):
                x, y = to_px(t, a - s)
                poly.append(QPointF(x, y))
            painter.setBrush(QBrush(QColor(0, 230, 118, 35)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF(poly))

        # Non-target waveform
        if nont:
            path = QPainterPath()
            for i, (t, a) in enumerate(zip(t_ms, nont)):
                x, y = to_px(t, a)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(QColor("#ff5252"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        # Target waveform
        if target:
            path = QPainterPath()
            for i, (t, a) in enumerate(zip(t_ms, target)):
                x, y = to_px(t, a)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(QColor(C.TARGET), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        # Legend
        lx, ly = ML + 8, MT + 12
        painter.setPen(QPen(QColor(C.TARGET), 2))
        painter.drawLine(lx, ly, lx + 18, ly)
        painter.setFont(QFont("Share Tech Mono", 8))
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        painter.drawText(lx + 22, ly + 4, "Target (P300 chs avg)")
        painter.setPen(QPen(QColor("#ff5252"), 2))
        painter.drawLine(lx + 150, ly, lx + 168, ly)
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        painter.drawText(lx + 172, ly + 4, "Non-target")

        # X labels
        painter.setPen(QPen(QColor(C.TEXT_LO)))
        painter.setFont(QFont("Share Tech Mono", 7))
        for t_tick in [0, 100, 200, 300, 400, 500, 600, 700, 800]:
            if t_tick <= t_ms[-1]:
                x, _ = to_px(t_tick, 0)
                painter.drawText(int(x) - 12, MT + plot_h + 16, str(t_tick))
        painter.drawText(ML + plot_w // 2 - 20, h - 2, "Time (ms)")

        # Y unit
        painter.save()
        painter.translate(12, MT + plot_h // 2)
        painter.rotate(-90)
        painter.drawText(-12, 0, "µV")
        painter.restore()

        painter.end()
