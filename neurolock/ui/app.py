"""
app.py — Soude Main Application (PyQt6)
High-speed stimulus display, enrollment wizard, and vault screen.
Sub-team 3 (UX/UI) owns this file.
"""


try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed — env vars set manually or via shell
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from PyQt6.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QObject, pyqtSlot, QPropertyAnimation,
    QEasingCurve, QSize,
)
from PyQt6.QtGui import (
    QFont, QFontDatabase, QPixmap, QPainter, QColor,
    QRadialGradient, QPen, QIcon,
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStackedWidget, QFrame, QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect, QGridLayout, QProgressBar, QMessageBox, QSizePolicy,
    QInputDialog,
)

from neurolock.brain_engine import BrainEngine, MockUnicorn, SAMPLE_RATE, N_CHANNELS, CHANNEL_NAMES
from neurolock.signal_processing import AuthenticationPipeline, AuthResult, EPOCH_DURATION_S
from neurolock.stimulus_runner import StimulusRunner, ParadigmConfig
from neurolock.data_logger import SessionLogger
from neurolock.signal_quality import ImpedanceChecker
from neurolock.ui.erp_viewer import ERPViewer

# Extra crash diagnostics (faulthandler, Qt debug logging) only when requested.
SOUDE_DEBUG = os.environ.get("SOUDE_DEBUG", "").strip().lower() not in ("", "0", "false")
if SOUDE_DEBUG:
    import faulthandler
    faulthandler.enable()

logger = logging.getLogger(__name__)

# ── Asset directory ────────────────────────────────────────────────────────────
# assets/ vive en la raíz del repo (dos niveles arriba de neurolock/ui/)
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
IMAGE_COUNT = 20   # IDs 0–19

UNICORN_SERIAL = os.environ.get("UNICORN_SERIAL", "")  # set to "" for mock
# Plantilla biométrica cifrada (tools/enroll.py).  Vacío = regla baseline.
SOUDE_TEMPLATE = os.environ.get("SOUDE_TEMPLATE", "")
# Bloques del enrolamiento biométrico desde la app.  Mínimo 3: con 2, la
# validación cruzada entrena K con un solo bloque y en el simulador no
# llegó a aceptar ningún bloque retenido (0/2); con 3 aceptó 3/3.
try:
    ENROLL_BLOCKS = max(3, int(os.environ.get("SOUDE_ENROLL_BLOCKS", "3")))
except ValueError:
    ENROLL_BLOCKS = 3
TEMPLATES_DIR = Path("data/templates")


def _load_template_from_env():
    """Carga la plantilla de SOUDE_TEMPLATE con la clave de SOUDE_TEMPLATE_KEY.

    Devuelve (template, error).  Si SOUDE_TEMPLATE está configurada y la carga
    falla, NO se cae a la regla baseline: la autenticación queda bloqueada
    (error != None).  Caer en silencio a una regla más débil sería una rebaja
    de seguridad.
    """
    if not SOUDE_TEMPLATE:
        return None, None
    try:
        from neurolock.biometrics import key_from_env, load_template
        template = load_template(SOUDE_TEMPLATE, key_from_env())
        logger.info("Biometric template loaded for subject %s", template.subject_id)
        return template, None
    except Exception as exc:
        logger.error("Could not load biometric template: %s — authentication blocked.", exc)
        return None, str(exc)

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


# ── Color Palette ──────────────────────────────────────────────────────────────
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


# ── Worker Thread for one Enrollment Block ────────────────────────────────────
class EnrollmentBlockWorker(QObject):
    """Runs one enrollment block off the main thread (same stimulus display
    signals as ParadigmWorker) and emits the resulting EnrollmentBlock."""
    sig_show_image = pyqtSignal(int, bool)
    sig_show_blank = pyqtSignal()
    sig_done       = pyqtSignal(object)    # EnrollmentBlock, or Exception on failure

    def __init__(self, engine: BrainEngine, password_ids: list[int]):
        super().__init__()
        self._engine = engine
        self._password_ids = list(password_ids)

    def run(self) -> None:
        from neurolock.enrollment import run_enrollment_block
        try:
            block = run_enrollment_block(
                self._engine, self._password_ids,
                on_show=lambda i, t: self.sig_show_image.emit(i, t),
                on_blank=lambda: self.sig_show_blank.emit(),
                total_images=IMAGE_COUNT,
            )
            self.sig_done.emit(block)
        except Exception as exc:          # never let it escape the Qt slot
            logger.exception("Enrollment block failed: %s", exc)
            self.sig_done.emit(exc)


# ── Worker Thread for Paradigm ─────────────────────────────────────────────────
class ParadigmWorker(QObject):
    """
    Runs the stimulus sequence off the main thread, emitting Qt signals for
    UI updates (image show, blank, completion).
    """
    sig_show_image  = pyqtSignal(int, bool)    # image_id, is_target
    sig_show_blank  = pyqtSignal()
    sig_completed   = pyqtSignal(object)       # AuthResult

    def __init__(self, engine: BrainEngine, password_ids: list[int], template=None):
        super().__init__()
        self._engine       = engine
        self._password_ids = password_ids
        if template is not None and set(template.target_ids) != set(password_ids):
            # MainWindow prevents this; never fall back to a weaker rule here.
            raise ValueError("Password images differ from the enrolled template")
        self._pipeline     = AuthenticationPipeline(engine, template=template)
        self._pipeline.set_targets(password_ids)

        cfg = ParadigmConfig(
            total_images=IMAGE_COUNT,
            n_targets=len(password_ids),
        )
        self._runner = StimulusRunner(engine, cfg)
        self._runner.set_password_ids(password_ids)
        self._runner.set_callbacks(
            on_show     = lambda img_id, is_tgt: self.sig_show_image.emit(img_id, is_tgt),
            on_blank    = lambda: self.sig_show_blank.emit(),
            on_complete = self._on_complete,
        )

    def run(self) -> None:
        try:
            self._runner.run_sync()
        except Exception as exc:
            # Sin esto, una excepción escaparía del slot de Qt (abort/cuelgue
            # con la UI congelada en SCANNING). Se reporta como resultado
            # fallido para que la pantalla de resultado y el retry funcionen.
            logger.exception("Paradigm run failed: %s", exc)
            self.sig_completed.emit(AuthResult(
                granted=False,
                target_peak_uv=0.0,
                nontarget_peak_uv=0.0,
                snr_db=-999.0,
                message=f"Paradigm error: {exc}",
                decision="RETRY",
            ))

    def _on_complete(self, events) -> None:
        # Wait for the last epoch's post-stimulus data to arrive in the buffer
        time.sleep(EPOCH_DURATION_S + 0.1)
        result = self._pipeline.evaluate()
        # Re-stamp is_target on all markers now that the full sequence is done.
        # (set_targets was called at __init__ before any markers existed.)
        self._engine.set_targets(self._password_ids)
        # Write session log.  SOUDE_SESSION_TYPE=impostor marca sesiones de
        # ataque controlado (para FAR) sin mezclarlas con las genuinas.
        try:
            session = SessionLogger(
                session_type=os.environ.get("SOUDE_SESSION_TYPE", "genuine")
            )
            markers = self._engine.get_markers()
            for m in markers:
                epoch = self._engine.get_epoch(m)
                session.log_marker(m, epoch)
            session.log_auth_result(result, self._pipeline.get_erp_data())
            session.flush()
            logger.info("Session saved to %s", session.session_dir)
        except Exception as exc:
            logger.warning("Session logging failed: %s", exc)
        self.sig_completed.emit(result)

    def erp_data(self) -> dict:
        return self._pipeline.get_erp_data()

    @property
    def pipeline(self) -> AuthenticationPipeline:
        return self._pipeline


# ── Custom Widgets ─────────────────────────────────────────────────────────────

class GlowButton(QPushButton):
    def __init__(self, text: str, accent: str = Colors.ACCENT, parent=None):
        super().__init__(text, parent)
        self._accent = accent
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
    """Background widget that draws an animated neural-net / scanline effect."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)   # ~30 fps background

    def _tick(self):
        self._phase += 0.005
        self.update()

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


# ── Live Signal Visualizer ─────────────────────────────────────────────────────

class LiveSignalVisualizerWidget(QWidget):
    """
    Continuously paints the last WINDOW_S seconds of raw EEG directly from the
    ring buffer.  All 8 Unicorn channels are drawn as stacked lanes, each
    auto-scaled to ±3σ so spikes on one channel don't crush the others.

    Uses read_from() instead of snapshot() — reads only 1 000 samples (4 s ×
    250 Hz) per refresh instead of the full 30 000-sample ring buffer, so there
    is no performance impact on the acquisition thread.
    """

    CH_NAMES  = CHANNEL_NAMES
    CH_COLORS = [
        "#a8e600", "#d4f566", "#f0f0f0", "#8a8a8a",
        "#7ecb00", "#c0c0c0", "#5a9900", "#e0e0e0",
    ]
    WINDOW_S  = 4
    N_SAMPLES = SAMPLE_RATE * WINDOW_S   # 1 000 samples @ 250 Hz

    def __init__(self, engine: BrainEngine, parent=None):
        super().__init__(parent)
        self._engine = engine
        self._data:   Optional[np.ndarray] = None   # shape (N_SAMPLES, 8)

        self.setMinimumSize(480, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: transparent;")

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._fetch)
        self._timer.start(50)   # 20 fps

    # ── Data fetch ────────────────────────────────────────────────────────────

    def _fetch(self) -> None:
        try:
            buf   = self._engine.buffer
            total = buf.total_written
            n     = self.N_SAMPLES
            if total < n:
                return
            data = buf.read_eeg_from(total - n, n)
            if data is not None:
                self._data = data
                self.update()
        except Exception as exc:
            logger.debug("Live visualizer fetch failed: %s", exc)

    def start(self) -> None:
        self._timer.start(50)

    def stop(self) -> None:
        self._timer.stop()

    # ── Painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, event):
        data = self._data
        if data is None or len(data) == 0:
            # Draw empty panel while waiting for data
            painter = QPainter(self)
            painter.fillRect(0, 0, self.width(), self.height(), QColor(Colors.BG_PANEL))
            painter.setPen(QPen(QColor(Colors.TEXT_LO)))
            painter.setFont(QFont("Share Tech Mono", 10))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for EEG data…")
            painter.end()
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        ml        = 38          # left margin for channel labels
        mr        = 8
        mt        = 6
        mb        = 22          # bottom margin for time axis
        plot_w    = w - ml - mr
        plot_h    = h - mt - mb
        ch_h      = plot_h / N_CHANNELS
        n_samples = len(data)

        # Panel background
        painter.fillRect(0, 0, w, h, QColor(Colors.BG_PANEL))

        # Outer border
        border_pen = QPen(QColor(Colors.BORDER))
        border_pen.setWidth(1)
        painter.setPen(border_pen)
        painter.drawRect(ml, mt, plot_w, plot_h)

        font_label = QFont("Share Tech Mono", 8)
        painter.setFont(font_label)

        for ch in range(N_CHANNELS):
            y_top    = mt + ch * ch_h
            y_center = y_top + ch_h / 2

            # Lane separator
            if ch > 0:
                sep_pen = QPen(QColor(Colors.BORDER))
                sep_pen.setWidth(1)
                painter.setPen(sep_pen)
                painter.drawLine(ml, int(y_top), ml + plot_w, int(y_top))

            # Channel label (left gutter)
            painter.setPen(QPen(QColor(self.CH_COLORS[ch])))
            painter.drawText(2, int(y_center) + 4, self.CH_NAMES[ch])

            # Baseline rule
            base_pen = QPen(QColor(40, 40, 40, 100))
            base_pen.setWidth(1)
            painter.setPen(base_pen)
            painter.drawLine(ml, int(y_center), ml + plot_w, int(y_center))

            # Signal trace — remove the DC offset first: the real Unicorn sits
            # at ~200,000 µV baseline and would pin the trace to the lane edge
            # (the mock is zero-mean, which hid this).
            signal = data[:, ch] - float(np.mean(data[:, ch]))
            std    = float(np.std(signal)) or 1.0
            scale  = (ch_h * 0.42) / (3.0 * std)   # 3-sigma fills ~42 % of lane

            sig_pen = QPen(QColor(self.CH_COLORS[ch]))
            sig_pen.setWidth(1)
            painter.setPen(sig_pen)

            for i in range(1, n_samples):
                x1 = ml + (i - 1) / n_samples * plot_w
                x2 = ml + i       / n_samples * plot_w
                y1 = y_center - signal[i - 1] * scale
                y2 = y_center - signal[i]     * scale
                # Clamp to this lane's bounds
                y1 = max(y_top + 1,        min(y_top + ch_h - 1, y1))
                y2 = max(y_top + 1,        min(y_top + ch_h - 1, y2))
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))

        # Time-axis ticks: -4s … now
        painter.setPen(QPen(QColor(Colors.TEXT_LO)))
        painter.setFont(QFont("Share Tech Mono", 7))
        for t_s in range(self.WINDOW_S + 1):
            x = ml + t_s / self.WINDOW_S * plot_w
            painter.drawLine(int(x), mt + plot_h, int(x), mt + plot_h + 4)
            lbl = f"-{self.WINDOW_S - t_s}s" if t_s < self.WINDOW_S else "now"
            painter.drawText(int(x) - 12, mt + plot_h + 16, lbl)

        painter.end()


# ── Signal Monitor Screen ──────────────────────────────────────────────────────

class SignalMonitorScreen(QWidget):
    """
    Full-screen panel that shows the live raw EEG visualizer.
    Sits at index 5 in the QStackedWidget.
    """
    sig_back = pyqtSignal()

    def __init__(self, engine: BrainEngine, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 32, 24)
        layout.setSpacing(12)

        # ── Header ────────────────────────────────────────────────────────────
        header = QHBoxLayout()
        title = QLabel("LIVE EEG SIGNAL MONITOR", self)
        title.setStyleSheet(
            f"color: {Colors.ACCENT}; font-size: 16px; font-weight: 700; "
            f"font-family: 'Share Tech Mono', monospace; letter-spacing: 4px;"
        )
        shadow = QGraphicsDropShadowEffect(title)
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(Colors.ACCENT))
        shadow.setOffset(0, 0)
        title.setGraphicsEffect(shadow)
        header.addWidget(title)
        header.addStretch()

        self._sample_lbl = QLabel(f"{SAMPLE_RATE} Hz  ·  {N_CHANNELS} ch  ·  4 s window", self)
        self._sample_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        header.addWidget(self._sample_lbl)
        layout.addLayout(header)
        layout.addWidget(NeuralDivider())

        # ── Visualizer ────────────────────────────────────────────────────────
        self.visualizer = LiveSignalVisualizerWidget(engine, self)
        layout.addWidget(self.visualizer, stretch=1)

        layout.addWidget(NeuralDivider())

        # ── Footer ────────────────────────────────────────────────────────────
        footer = QHBoxLayout()
        hint = QLabel(
            "Each channel auto-scaled to ±3σ  •  Traces refresh at 20 Hz  •  "
            "No raw data is written to disk from this view",
            self,
        )
        hint.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 10px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        footer.addWidget(hint)
        footer.addStretch()

        btn_back = GlowButton("←  BACK", Colors.ACCENT2)
        btn_back.setFixedWidth(180)
        btn_back.clicked.connect(self.sig_back)
        footer.addWidget(btn_back)
        layout.addLayout(footer)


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

        self._progress = QProgressBar(self)
        self._progress.setFixedHeight(4)
        self._progress.setRange(0, 100)
        self._progress.setTextVisible(False)
        self._progress.setStyleSheet(f"""
            QProgressBar {{
                background: {Colors.BG_PANEL};
                border: 1px solid rgba(180, 255, 0, 0.2);
                border-radius: 3px;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4dff00, stop:1 {Colors.ACCENT});
                border-radius: 3px;
            }}
        """)
        self._layout.addWidget(self._progress)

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
        for img_id in range(IMAGE_COUNT):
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

    def set_progress(self, value: int):
        self._progress.setValue(value)

    def set_status(self, text: str, color: str = Colors.TEXT_LO):
        self._status.setText(text)
        self._status.setStyleSheet(
            f"color: {color}; font-size: 13px; "
            f"font-family: 'Share Tech Mono', monospace; letter-spacing: 2px;"
        )


# ── Result Screen ──────────────────────────────────────────────────────────────

class ResultScreen(QWidget):
    sig_retry      = pyqtSignal()
    sig_back       = pyqtSignal()
    sig_open_vault = pyqtSignal()   # emitted only when granted

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")

        # ── Main layout: verdict panel left, ERP plot right ────────────────────
        outer = QHBoxLayout(self)
        outer.setContentsMargins(40, 30, 40, 30)
        outer.setSpacing(32)

        # ── Left: verdict ──────────────────────────────────────────────────────
        left = QVBoxLayout()
        left.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        left.setSpacing(18)

        self._icon = QLabel("", self)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon.setStyleSheet(
            f"font-size: 64px; font-weight: 700; "
            f"font-family: 'Segoe UI Symbol', 'Segoe UI', sans-serif;"
        )
        left.addWidget(self._icon)

        self._title = QLabel("", self)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setStyleSheet(
            f"font-size: 32px; font-weight: 700; color: {Colors.TEXT_HI}; "
            f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
        )
        left.addWidget(self._title)

        self._detail = QLabel("", self)
        self._detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._detail.setWordWrap(True)
        self._detail.setMaximumWidth(340)
        self._detail.setStyleSheet(
            f"font-size: 12px; color: {Colors.TEXT_LO}; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        left.addWidget(self._detail)

        left.addWidget(NeuralDivider())

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self._btn_retry      = GlowButton("RETRY", Colors.ACCENT)
        self._btn_back       = GlowButton("BACK", Colors.TEXT_LO)
        self._btn_open_vault = GlowButton("OPEN VAULT", Colors.SUCCESS)
        self._btn_retry.clicked.connect(self._on_retry)
        self._btn_back.clicked.connect(self._on_back)
        self._btn_open_vault.clicked.connect(self._on_open_vault)
        btn_row.addWidget(self._btn_back)
        btn_row.addWidget(self._btn_retry)
        btn_row.addWidget(self._btn_open_vault)
        left.addLayout(btn_row)

        outer.addLayout(left, stretch=0)

        # ── Vertical divider ───────────────────────────────────────────────────
        vdiv = QFrame(self)
        vdiv.setFixedWidth(1)
        vdiv.setStyleSheet(f"background: {Colors.BORDER};")
        outer.addWidget(vdiv)

        # ── Right: live ERP viewer ─────────────────────────────────────────────
        self._erp_viewer = ERPViewer(parent=self)
        outer.addWidget(self._erp_viewer, stretch=1)

    # ── Internal slot wrappers — stop ERP refresh before emitting nav signals ──

    def _on_retry(self):
        self._erp_viewer.stop_live()
        self.sig_retry.emit()

    def _on_back(self):
        self._erp_viewer.stop_live()
        self.sig_back.emit()

    def _on_open_vault(self):
        self._erp_viewer.stop_live()
        self.sig_open_vault.emit()

    # ── Public API ─────────────────────────────────────────────────────────────

    def show_result(self, result: AuthResult, pipeline=None):
        """Populate the verdict panel and kick the ERP display."""
        if result.granted:
            self._icon.setText("✓")
            self._icon.setStyleSheet(
                f"font-size: 64px; font-weight: 700; color: {Colors.SUCCESS}; "
                f"font-family: 'Segoe UI Symbol', 'Segoe UI', sans-serif;"
            )
            self._title.setText("ACCESS GRANTED")
            self._title.setStyleSheet(
                f"font-size: 32px; font-weight: 700; color: {Colors.SUCCESS}; "
                f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
            )
            self._btn_open_vault.setVisible(True)
            self._btn_retry.setVisible(False)
        else:
            self._icon.setText("✗")
            self._icon.setStyleSheet(
                f"font-size: 64px; font-weight: 700; color: {Colors.DANGER}; "
                f"font-family: 'Segoe UI Symbol', 'Segoe UI', sans-serif;"
            )
            # RETRY = calidad insuficiente: no es un rechazo, no se decidió.
            self._title.setText("RETRY — SIGNAL QUALITY"
                                if getattr(result, "decision", "") == "RETRY"
                                else "ACCESS DENIED")
            self._title.setStyleSheet(
                f"font-size: 32px; font-weight: 700; color: {Colors.DANGER}; "
                f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
            )
            self._btn_open_vault.setVisible(False)
            self._btn_retry.setVisible(True)

        self._detail.setText(
            f"{result.message}\n\n"
            f"Target: {result.target_peak_uv:.2f} µV  |  "
            f"Non-target: {result.nontarget_peak_uv:.2f} µV\n"
            f"SNR: {result.snr_db:.1f} dB"
        )

        # Wire up and start the live ERP plot (refreshes every 400 ms so the
        # waveform appears to "settle" cinematically after the scan ends)
        if pipeline is not None:
            self._erp_viewer.set_pipeline(pipeline)
            self._erp_viewer.start_live(interval_ms=400)

# ── Vault Screen ───────────────────────────────────────────────────────────────

class VaultScreen(QWidget):
    """
    Displayed after a successful P300 authentication.
    Shows a grid of password cards; each card has an eye-button to reveal/hide
    the stored credential.
    """
    sig_lock = pyqtSignal()   # emitted when user locks vault and returns to home

    # ── Example password vault entries ─────────────────────────────────────────
    VAULT_ENTRIES = [
        ("GitHub",         "Gr4p3_P1ck3r!2024"),
        ("Gmail",          "S0lar_Fl4re#99"),
        ("LinkedIn",       "ProN3tw0rk@2024"),
        ("AWS Console",    "Cl0ud9!AWS_Root"),
        ("Online Banking", "S3cur3B4nk#Vault"),
        ("Netflix",        "B!ng3W4tch_2024"),
        ("Wi-Fi Router",   "H0m3N3t_Adm1n!"),
        ("Crypto Wallet",  "B1tc0in$H0DL999"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(60, 36, 60, 36)
        layout.setSpacing(14)

        # ── Header ─────────────────────────────────────────────────────────────
        header_row = QHBoxLayout()
        accent_bar = QFrame(self)
        accent_bar.setFixedSize(4, 36)
        accent_bar.setStyleSheet(f"background: {Colors.SUCCESS}; border-radius: 2px;")
        header_row.addWidget(accent_bar)
        header_row.addSpacing(12)

        title_lbl = QLabel("VAULT UNLOCKED", self)
        title_lbl.setStyleSheet(
            f"color: {Colors.SUCCESS}; font-size: 30px; font-weight: 800; "
            f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 6px;"
        )
        shadow = QGraphicsDropShadowEffect(title_lbl)
        shadow.setBlurRadius(28)
        shadow.setColor(QColor(Colors.SUCCESS))
        shadow.setOffset(0, 0)
        title_lbl.setGraphicsEffect(shadow)
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        layout.addLayout(header_row)

        sub_lbl = QLabel(
            "Neural identity confirmed  —  your credentials are displayed below.", self
        )
        sub_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 12px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(sub_lbl)
        layout.addWidget(NeuralDivider())
        layout.addSpacing(4)

        # ── Password card grid (2 columns) ────────────────────────────────────
        grid = QGridLayout()
        grid.setSpacing(10)
        for idx, (service, password) in enumerate(self.VAULT_ENTRIES):
            card = self._make_card(service, password)
            grid.addWidget(card, idx // 2, idx % 2)
        layout.addLayout(grid)

        layout.addStretch()
        layout.addWidget(NeuralDivider())

        # ── Footer ─────────────────────────────────────────────────────────────
        footer_row = QHBoxLayout()
        hint = QLabel("Click SHOW to reveal  •  Vault auto-locks on close", self)
        hint.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        footer_row.addWidget(hint)
        footer_row.addStretch()

        btn_lock = GlowButton("LOCK VAULT", Colors.DANGER)
        btn_lock.setFixedWidth(220)
        btn_lock.clicked.connect(self.sig_lock)
        footer_row.addWidget(btn_lock)
        layout.addLayout(footer_row)

    # ── Card builder ───────────────────────────────────────────────────────────

    def _make_card(self, service: str, password: str) -> QFrame:
        card = QFrame(self)
        card.setStyleSheet(
            f"QFrame {{ background: {Colors.BG_PANEL}; "
            f"border: 1px solid {Colors.BORDER}; border-radius: 8px; }}"
        )
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 12, 16, 12)
        cl.setSpacing(6)

        svc_lbl = QLabel(service, card)
        svc_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace; border: none; background: transparent;"
        )
        cl.addWidget(svc_lbl)

        pw_row = QHBoxLayout()
        pw_lbl = QLabel("••••••••••••••••", card)
        pw_lbl.setStyleSheet(
            f"color: {Colors.TEXT_HI}; font-size: 14px; font-weight: 600; "
            f"font-family: 'Share Tech Mono', monospace; letter-spacing: 2px; "
            f"border: none; background: transparent;"
        )
        pw_row.addWidget(pw_lbl, stretch=1)

        eye_btn = QPushButton("SHOW", card)
        eye_btn.setFixedSize(48, 26)
        eye_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid {Colors.BORDER}; "
            f"border-radius: 3px; color: {Colors.TEXT_LO}; font-size: 9px; "
            f"font-family: 'Share Tech Mono', monospace; letter-spacing: 1px; }}"
            f"QPushButton:hover {{ border-color: {Colors.ACCENT}; color: {Colors.ACCENT}; }}"
        )
        # Closure-safe toggle
        revealed = [False]
        def _toggle(_, lbl=pw_lbl, pw=password, state=revealed, btn=eye_btn):
            state[0] = not state[0]
            lbl.setText(pw if state[0] else "••••••••••••••••")
            btn.setText("HIDE" if state[0] else "SHOW")
        eye_btn.clicked.connect(_toggle)
        pw_row.addWidget(eye_btn)

        cl.addLayout(pw_row)
        return card


# ── Enrollment Screen ──────────────────────────────────────────────────────────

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
        for img_id in range(IMAGE_COUNT):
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


# ── Home Screen ────────────────────────────────────────────────────────────────

class HomeScreen(QWidget):
    sig_start_auth = pyqtSignal()
    sig_enroll     = pyqtSignal()
    sig_monitor    = pyqtSignal()   # open live signal monitor

    _CH_NAMES = CHANNEL_NAMES

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bg = ScanlineWidget(self)
        self._bg.setGeometry(0, 0, self.width(), self.height())

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(16)
        layout.setContentsMargins(80, 60, 80, 60)

        logo = QLabel(self)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _logo_path = ASSETS_DIR / "logo.png"
        if _logo_path.exists():
            _px = QPixmap(str(_logo_path)).scaled(
                120, 120,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo.setPixmap(_px)
        else:
            logo.setText("NL")
            logo.setStyleSheet(
                f"color: {Colors.ACCENT}; font-size: 52px; font-weight: 800; "
                f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
            )
        layout.addWidget(logo)

        self._logo_opacity = QGraphicsOpacityEffect(logo)
        logo.setGraphicsEffect(self._logo_opacity)
        self._pulse_anim = QPropertyAnimation(self._logo_opacity, b"opacity", self)
        self._pulse_anim.setDuration(3200)
        self._pulse_anim.setStartValue(0.55)
        self._pulse_anim.setKeyValueAt(0.5, 1.0)
        self._pulse_anim.setEndValue(0.55)
        self._pulse_anim.setLoopCount(-1)
        self._pulse_anim.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._pulse_anim.start()

        title = QLabel("SOUDE", self)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {Colors.ACCENT}; font-size: 48px; font-weight: 800; "
            f"font-family: 'Orbitron', 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 8px;"
        )
        shadow = QGraphicsDropShadowEffect(title)
        shadow.setBlurRadius(32)
        shadow.setColor(QColor(Colors.ACCENT))
        shadow.setOffset(0, 0)
        title.setGraphicsEffect(shadow)
        layout.addWidget(title)

        sub = QLabel("BRAINWAVE PASSWORD MANAGER", self)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 13px; letter-spacing: 4px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(sub)

        layout.addSpacing(16)
        layout.addWidget(NeuralDivider())
        layout.addSpacing(10)

        # ── Device status ─────────────────────────────────────────────────────
        self._status_lbl = QLabel("DEVICE: CONNECTING…", self)
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setStyleSheet(
            f"color: {Colors.ACCENT2}; font-size: 12px; letter-spacing: 3px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(self._status_lbl)

        # ── Signal quality bar (8 channels) ──────────────────────────────────
        self._sq_frame = QFrame(self)
        self._sq_frame.setStyleSheet(
            f"QFrame {{ background: {Colors.BG_PANEL}; border: 1px solid {Colors.BORDER}; "
            f"border-radius: 6px; }}"
        )
        sq_layout = QHBoxLayout(self._sq_frame)
        sq_layout.setContentsMargins(12, 8, 12, 8)
        sq_layout.setSpacing(10)
        sq_lbl = QLabel("SIGNAL:", self._sq_frame)
        sq_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 10px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace; border: none; background: transparent;"
        )
        sq_layout.addWidget(sq_lbl)
        self._ch_dots: list[QLabel] = []
        for ch in self._CH_NAMES:
            dot = QLabel(ch, self._sq_frame)
            dot.setFixedSize(38, 22)
            dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dot.setStyleSheet(
                f"background: {Colors.TEXT_LO}; border-radius: 4px; "
                f"color: #000; font-size: 9px; font-weight: bold; border: none;"
            )
            sq_layout.addWidget(dot)
            self._ch_dots.append(dot)
        sq_layout.addStretch()
        layout.addWidget(self._sq_frame)

        # ── Password preview ──────────────────────────────────────────────────
        self._pw_lbl = QLabel("PASSWORD: ★ STAR  ♦ DIAMOND  ● CIRCLE", self)
        self._pw_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pw_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(self._pw_lbl)

        # ── Decision mode (biometric template or baseline rule) ──────────────
        self._tpl_lbl = QLabel("", self)
        self._tpl_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tpl_lbl.setWordWrap(True)
        layout.addWidget(self._tpl_lbl)

        layout.addSpacing(8)

        self._btn_auth = GlowButton("BEGIN NEURAL SCAN", Colors.ACCENT)
        self._btn_auth.setFixedWidth(360)
        self._btn_auth.clicked.connect(self.sig_start_auth)
        self._btn_auth.setEnabled(False)
        layout.addWidget(self._btn_auth, alignment=Qt.AlignmentFlag.AlignCenter)

        self._btn_enroll = GlowButton("SET PASSWORD IMAGES", Colors.ACCENT2)
        self._btn_enroll.setFixedWidth(360)
        self._btn_enroll.clicked.connect(self.sig_enroll)
        layout.addWidget(self._btn_enroll, alignment=Qt.AlignmentFlag.AlignCenter)

        self._btn_monitor = GlowButton("SIGNAL MONITOR", Colors.TEXT_LO)
        self._btn_monitor.setFixedWidth(360)
        self._btn_monitor.clicked.connect(self.sig_monitor)
        layout.addWidget(self._btn_monitor, alignment=Qt.AlignmentFlag.AlignCenter)

        hint = QLabel(
            "Focus on the images you chose as your password.\n"
            "Keep still. Blink minimally during the scan.", self
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        hint.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; font-style: italic;"
        )
        layout.addWidget(hint)

    def set_device_ready(self, ready: bool, label: str = ""):
        if ready:
            self._status_lbl.setText(f"DEVICE: READY  —  {label}")
            self._status_lbl.setStyleSheet(
                f"color: {Colors.SUCCESS}; font-size: 12px; letter-spacing: 3px; "
                f"font-family: 'Share Tech Mono', monospace;"
            )
            self._btn_auth.setEnabled(True)
        else:
            self._status_lbl.setText(f"DEVICE: {label.upper() or 'CONNECTING…'}")
            self._btn_auth.setEnabled(False)

    def set_template_status(self, subject: Optional[str], error: Optional[str] = None):
        if error:
            text, color = f"TEMPLATE ERROR — AUTHENTICATION BLOCKED: {error[:80]}", Colors.DANGER
        elif subject:
            text, color = f"BIOMETRIC TEMPLATE: {subject}  (knowledge + identity)", Colors.SUCCESS
        else:
            text, color = "NO BIOMETRIC TEMPLATE — amplitude rule only (enroll to enable)", Colors.ACCENT2
        self._tpl_lbl.setText(text)
        self._tpl_lbl.setStyleSheet(
            f"color: {color}; font-size: 11px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )

    def set_password_preview(self, password_ids: list[int]):
        parts = []
        for pid in password_ids:
            _, sym, lbl = STIMULUS_CATALOG[pid]
            parts.append(f"{sym} {lbl}" if sym else str(pid))
        self._pw_lbl.setText("PASSWORD:  " + "   ".join(parts))

    def update_signal_quality(self, channel_statuses: list[dict]):
        color_map = {"OK": Colors.SUCCESS, "POOR": Colors.DANGER, "SATURATED": "#ffaa00"}
        for i, ch in enumerate(channel_statuses[:len(self._ch_dots)]):
            c = color_map.get(ch["status"], Colors.TEXT_LO)
            self._ch_dots[i].setStyleSheet(
                f"background: {c}; border-radius: 4px; "
                f"color: #000; font-size: 9px; font-weight: bold; border: none;"
            )

    def resizeEvent(self, event):
        self._bg.setGeometry(0, 0, self.width(), self.height())
        super().resizeEvent(event)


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


# ── Main Window ──────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("Soude")
        self.setMinimumSize(1024, 768)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")
        _icon_path = ASSETS_DIR / "logo.png"
        if _icon_path.exists():
            self.setWindowIcon(QIcon(str(_icon_path)))

        if UNICORN_SERIAL:
            self._engine = BrainEngine(serial=UNICORN_SERIAL)
        else:
            logger.info("No UNICORN_SERIAL set — using MockUnicorn.")
            self._engine = BrainEngine(device=MockUnicorn())

        self._template, self._template_error = _load_template_from_env()
        self._password_ids = (list(self._template.target_ids) if self._template
                              else list(DEFAULT_PASSWORD_IDS))

        self._stack = QStackedWidget(self)

        # Wrap stack with custom title bar
        _container = QWidget(self)
        _container.setStyleSheet(f"background: {Colors.BG_DEEP};")
        _vlay = QVBoxLayout(_container)
        _vlay.setContentsMargins(0, 0, 0, 0)
        _vlay.setSpacing(0)
        self._title_bar = TitleBar(self)
        _vlay.addWidget(self._title_bar)
        _vlay.addWidget(self._stack, stretch=1)
        self.setCentralWidget(_container)

        self._home_screen          = HomeScreen(self)
        self._stimulus_screen      = StimulusScreen(self)
        self._result_screen        = ResultScreen(self)
        self._vault_screen         = VaultScreen(self)
        self._enrollment_screen    = EnrollmentScreen(self)
        self._signal_monitor_screen = SignalMonitorScreen(self._engine, self)

        self._stack.addWidget(self._home_screen)            # 0
        self._stack.addWidget(self._stimulus_screen)        # 1
        self._stack.addWidget(self._result_screen)          # 2
        self._stack.addWidget(self._vault_screen)           # 3
        self._stack.addWidget(self._enrollment_screen)      # 4
        self._stack.addWidget(self._signal_monitor_screen)  # 5

        self._home_screen.sig_start_auth.connect(self._start_authentication)
        self._home_screen.sig_enroll.connect(self._go_enrollment)
        self._home_screen.sig_monitor.connect(self._go_signal_monitor)
        self._result_screen.sig_retry.connect(self._start_authentication)
        self._result_screen.sig_back.connect(self._go_home)
        self._result_screen.sig_open_vault.connect(self._open_vault)
        self._vault_screen.sig_lock.connect(self._go_home)
        self._enrollment_screen.sig_confirmed.connect(self._on_enrollment_done)
        self._enrollment_screen.sig_biometric.connect(self._start_biometric_enrollment)
        self._home_screen.set_password_preview(self._password_ids)
        self._refresh_template_status()
        self._signal_monitor_screen.sig_back.connect(self._go_home)

        self._impedance_checker = ImpedanceChecker()
        self._sq_timer = QTimer(self)
        self._sq_timer.timeout.connect(self._update_signal_quality)
        self._sq_timer.start(1500)

        self._paradigm_thread: Optional[QThread] = None
        self._worker: Optional[ParadigmWorker]   = None
        self._enroll_thread: Optional[QThread] = None
        self._enroll_worker: Optional[EnrollmentBlockWorker] = None
        self._enroll_state: Optional[dict] = None

        QTimer.singleShot(200, self._init_engine)

    def _init_engine(self):
        try:
            self._engine.start()
            label = (UNICORN_SERIAL if UNICORN_SERIAL else "SIMULATOR")
            self._home_screen.set_device_ready(True, label)
        except Exception as exc:
            logger.exception("Failed to start BrainEngine: %s", exc)
            self._home_screen.set_device_ready(False, str(exc)[:40])
            QMessageBox.critical(
                self, "Device Error",
                f"Could not connect to Unicorn device:\n{exc}\n\nFalling back to simulator.",
            )
            self._engine = BrainEngine(device=MockUnicorn())
            self._engine.start()
            self._home_screen.set_device_ready(True, "SIMULATOR (fallback)")

    def _go_home(self):
        # Pause the signal visualizer if it was running to save CPU
        self._signal_monitor_screen.visualizer.stop()
        self._stack.setCurrentIndex(0)

    def _go_signal_monitor(self):
        self._signal_monitor_screen.visualizer.start()
        self._stack.setCurrentIndex(5)

    def _open_vault(self):
        self._stack.setCurrentIndex(3)

    def _go_enrollment(self):
        self._enrollment_screen.reset()
        self._stack.setCurrentIndex(4)

    def _refresh_template_status(self):
        self._home_screen.set_template_status(
            self._template.subject_id if self._template else None,
            self._template_error,
        )

    def _on_enrollment_done(self, selected_ids: list):
        if self._template is not None and set(selected_ids) != set(self._template.target_ids):
            # The template is bound to its images.  Changing them without
            # re-enrolling would silently drop to the weaker amplitude rule.
            reply = QMessageBox.question(
                self, "Biometric template active",
                f"The biometric template of {self._template.subject_id} was enrolled "
                f"with other images.\n\nChanging the password requires a new "
                f"biometric enrollment. Enroll now with the new images?\n\n"
                f"(No = keep the current password and template.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._start_biometric_enrollment(list(selected_ids))
            else:
                self._stack.setCurrentIndex(0)
            return
        self._password_ids = selected_ids
        self._home_screen.set_password_preview(selected_ids)
        logger.info("Password enrolled: image IDs %s", selected_ids)
        self._stack.setCurrentIndex(0)

    # ── Biometric enrollment (multi-block) ────────────────────────────────────
    @pyqtSlot(list)
    def _start_biometric_enrollment(self, selected_ids: list):
        from neurolock.biometrics import KEY_ENV_VAR, key_from_env
        try:
            key = key_from_env()
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(
                self, "Biometric enrollment",
                f"{exc}\n\nGenerate a key with:\n"
                f"python -c \"from neurolock.biometrics import generate_key; print(generate_key())\"\n"
                f"and put it in {KEY_ENV_VAR} in your .env, then restart the app.",
            )
            return
        try:
            self._engine.check_health()
        except RuntimeError as exc:
            QMessageBox.critical(self, "Device Error", f"EEG device error:\n{exc}")
            return

        subject, ok = QInputDialog.getText(
            self, "Biometric enrollment",
            "Participant pseudonym (e.g. P01 — never a real name):",
        )
        subject = subject.strip()
        if not ok or not subject:
            return
        if not subject.replace("_", "").replace("-", "").isalnum():
            QMessageBox.warning(self, "Biometric enrollment",
                                "Use only letters, digits, '-' or '_' in the pseudonym.")
            return

        self._enroll_state = {"ids": list(selected_ids), "subject": subject,
                              "key": key, "blocks": []}
        self._sq_timer.stop()
        QMessageBox.information(
            self, "Biometric enrollment",
            f"{ENROLL_BLOCKS} scan blocks (~1 min each) will run with your 3 images.\n\n"
            "Focus on your password images every time they appear.\n"
            "Keep still and blink as little as possible.",
        )
        self._run_enrollment_block()

    def _run_enrollment_block(self):
        st = self._enroll_state
        n = len(st["blocks"]) + 1
        self._stimulus_screen.set_status(f"ENROLLMENT BLOCK {n}/{ENROLL_BLOCKS} — PREPARING…",
                                         Colors.TEXT_LO)
        self._stack.setCurrentIndex(1)

        self._enroll_worker = EnrollmentBlockWorker(self._engine, st["ids"])
        self._enroll_thread = QThread()
        self._enroll_worker.moveToThread(self._enroll_thread)
        self._enroll_worker.sig_show_image.connect(self._stimulus_screen.show_image)
        self._enroll_worker.sig_show_blank.connect(self._stimulus_screen.show_blank)
        self._enroll_worker.sig_done.connect(self._on_enrollment_block_done)
        self._enroll_thread.started.connect(self._enroll_worker.run)
        self._enroll_thread.start()
        self._enroll_thread.setPriority(QThread.Priority.TimeCriticalPriority)
        self._stimulus_screen.set_status(
            f"ENROLLMENT BLOCK {n}/{ENROLL_BLOCKS} — FOCUS ON YOUR KEY IMAGES", Colors.ACCENT)

    @pyqtSlot(object)
    def _on_enrollment_block_done(self, outcome):
        if self._enroll_thread:
            self._enroll_thread.quit()
            self._enroll_thread.wait()
        st = self._enroll_state
        if isinstance(outcome, Exception):
            QMessageBox.critical(self, "Biometric enrollment", f"Block failed:\n{outcome}")
            self._finish_enrollment()
            return

        st["blocks"].append(outcome)
        n = len(st["blocks"])
        problem = outcome.quality_problem()
        quality = (f"{outcome.n_target} target / {outcome.n_nontarget} non-target clean epochs, "
                   f"{outcome.n_rejected} rejected")
        if problem:
            quality += f"\n\n⚠ This block will be DISCARDED: {problem}"

        if n < ENROLL_BLOCKS:
            reply = QMessageBox.question(
                self, "Biometric enrollment",
                f"Block {n}/{ENROLL_BLOCKS} finished.\n{quality}\n\n"
                "Rest for a moment. Continue with the next block?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._run_enrollment_block()
            else:
                self._finish_enrollment()
            return

        self._complete_enrollment(quality)

    def _complete_enrollment(self, last_quality: str):
        from neurolock.biometrics import enroll, save_template
        st = self._enroll_state
        try:
            report = enroll(st["blocks"], st["subject"], st["ids"])
            path = TEMPLATES_DIR / f"{st['subject']}.tpl"
            if path.exists():
                reply = QMessageBox.question(
                    self, "Biometric enrollment",
                    f"{path} already exists. Overwrite it?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    self._finish_enrollment()
                    return
            save_template(report.template, path, st["key"])
        except Exception as exc:
            logger.exception("Biometric enrollment failed: %s", exc)
            QMessageBox.critical(self, "Biometric enrollment",
                                 f"Last block: {last_quality}\n\nEnrollment failed:\n{exc}")
            self._finish_enrollment()
            return

        # Active for this run; SOUDE_TEMPLATE makes it persist across restarts.
        self._template = report.template
        self._template_error = None
        self._password_ids = list(st["ids"])
        self._home_screen.set_password_preview(self._password_ids)
        self._refresh_template_status()

        warnings = []
        if report.template.b_threshold <= 0.0:
            warnings.append("Identity similarity between your own blocks is very low; "
                            "the identity factor will barely filter. Consider re-enrolling.")
        if report.cv_k_accepts < report.cv_k_blocks:
            warnings.append("Not every held-out block was accepted; expect some false rejections.")
        text = (
            f"Template saved (encrypted) to:\n{path}\n\n"
            f"Blocks used: {report.used_blocks}   discarded: {len(report.discarded_blocks)}\n"
            f"Cross-validated knowledge score (SPRT) accepted {report.cv_k_accepts}/{report.cv_k_blocks}\n"
            f"Identity score B per block: {', '.join(f'{b:.2f}' for b in report.cv_b_scores)}"
            f"   (threshold {report.template.b_threshold:.2f})\n\n"
            f"The template is active now. To load it on every start, set\n"
            f"SOUDE_TEMPLATE={path}  in your .env"
        )
        if warnings:
            text += "\n\n⚠ " + "\n⚠ ".join(warnings)
        QMessageBox.information(self, "Biometric enrollment complete", text)
        self._finish_enrollment()

    def _finish_enrollment(self):
        if self._enroll_state is not None:
            self._enroll_state["key"] = None      # don't keep the key around
        self._enroll_state = None
        self._sq_timer.start(1500)
        self._stack.setCurrentIndex(0)

    def _update_signal_quality(self):
        try:
            snap = self._engine.buffer.snapshot()
            snap = snap.eeg
            report = self._impedance_checker.check(snap)
            self._home_screen.update_signal_quality(report)
        except Exception as exc:
            logger.debug("Signal-quality update failed: %s", exc)

    @pyqtSlot()
    def _start_authentication(self):
        if self._template_error:
            QMessageBox.critical(
                self, "Authentication blocked",
                f"SOUDE_TEMPLATE is set but the template could not be loaded:\n"
                f"{self._template_error}\n\nFix the key/file or remove SOUDE_TEMPLATE.",
            )
            return
        if self._template is not None and set(self._password_ids) != set(self._template.target_ids):
            QMessageBox.critical(self, "Authentication blocked",
                                 "Password images do not match the biometric template.")
            return
        try:
            self._engine.check_health()
        except RuntimeError as exc:
            QMessageBox.critical(self, "Device Error", f"EEG device error:\n{exc}")
            return

        # Stop signal-quality timer — its 1.9 MB snapshot every 1.5 s on the main
        # thread competes with stimulus rendering and causes timing jitter.
        self._sq_timer.stop()

        self._engine.clear_markers()
        self._stimulus_screen.set_status("PREPARING NEURAL SCAN…", Colors.TEXT_LO)
        self._stack.setCurrentIndex(1)

        self._worker = ParadigmWorker(self._engine, self._password_ids, self._template)
        self._paradigm_thread = QThread()
        self._worker.moveToThread(self._paradigm_thread)

        self._worker.sig_show_image.connect(self._stimulus_screen.show_image)
        self._worker.sig_show_blank.connect(self._stimulus_screen.show_blank)
        self._worker.sig_completed.connect(self._on_paradigm_done)

        self._paradigm_thread.started.connect(self._worker.run)
        self._paradigm_thread.start()
        # setPriority must be called AFTER start() — thread must be running
        self._paradigm_thread.setPriority(QThread.Priority.TimeCriticalPriority)

        self._stimulus_screen.set_status("SCANNING…  FOCUS ON YOUR KEY IMAGES", Colors.ACCENT)

    @pyqtSlot(object)
    def _on_paradigm_done(self, result: AuthResult):
        if self._paradigm_thread:
            self._paradigm_thread.quit()
            self._paradigm_thread.wait()
        # Restart signal-quality polling now that the paradigm is done
        self._sq_timer.start(1500)
        # Pass the pipeline so ResultScreen can drive the live ERP plot
        pipeline = self._worker.pipeline if self._worker else None
        self._result_screen.show_result(result, pipeline=pipeline)
        self._stack.setCurrentIndex(2)

    def closeEvent(self, event):
        self._sq_timer.stop()
        for thread in (self._paradigm_thread, self._enroll_thread):
            if thread and thread.isRunning():
                thread.quit()
                thread.wait(2000)
        self._engine.stop()
        super().closeEvent(event)


# ── Entry Point ──────────────────────────────────────────────────────────────────────────────

def main():
    if SOUDE_DEBUG:
        os.environ["QT_LOGGING_RULES"] = "*.debug=true"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    # ── Windows: set timer resolution to 1 ms ─────────────────────────────────
    # Default Windows timer granularity is 15.6 ms, which causes large scheduling
    # jitter in the stimulus timing thread.  timeBeginPeriod(1) requests 1 ms
    # resolution for the lifetime of this process.
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
        logger.info("Windows timer resolution set to 1 ms.")
    except Exception:
        pass   # Non-Windows or call not available — acceptable

    # Reuse the QApplication if a launcher (run.py) already created one —
    # constructing a second QApplication raises RuntimeError in PyQt6.
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Soude")
    _app_icon = ASSETS_DIR / "logo.png"
    if _app_icon.exists():
        app.setWindowIcon(QIcon(str(_app_icon)))
    try:
        for font_path in (ASSETS_DIR / "fonts").glob("*.ttf"):
            QFontDatabase.addApplicationFont(str(font_path))
    except Exception:
        pass
    app.setStyleSheet(SOUDE_STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

