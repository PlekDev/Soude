"""
monitor.py — Signal Monitor (similar en espíritu a la Unicorn Suite).

  • Fuente: el dispositivo de la app o un stream LSL de la red (con un stream
    opcional de marcadores ``Soude_Markers`` para el ERP remoto).
  • Trazas filtradas (pasa-banda + notch) con escala fija en µV, ventana de
    tiempo, pausa y calidad por canal.
  • Espectro por canal (Welch).
  • ERP/P300 en vivo: target vs non-target (promedio Cz/Pz/Oz), con el mismo
    procesamiento que la autenticación.

Embebido en la app (pantalla SIGNAL MONITOR) o solo, p. ej. en la máquina
que recibe por LSL:

    python -m neurolock.ui.monitor          # elige la fuente en la ventana
"""
from __future__ import annotations

import logging
import sys
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from neurolock.brain_engine import CHANNEL_NAMES, N_CHANNELS, SAMPLE_RATE
from neurolock.monitor_core import (
    BANDPASS_PRESETS,
    NOTCH_PRESETS,
    QUALITY_FLAT,
    QUALITY_LINE,
    QUALITY_NOISY,
    QUALITY_OK,
    ERPAccumulator,
    LocalSource,
    LSLSource,
    SignalRecorder,
    channel_quality,
    filter_for_display,
    list_lsl_streams,
    spectrum,
)
from neurolock.ui.erp_viewer import ERPViewer

logger = logging.getLogger(__name__)

# Misma paleta que app.py (no se importa de ahí para evitar un ciclo).
BG_DEEP, BG_PANEL, ACCENT, TEXT_HI, TEXT_LO, BORDER = (
    "#080808", "#111111", "#b4ff00", "#f0f0f0", "#606060", "#242424")
DANGER, WARN, SUCCESS = "#cc2222", "#e0a000", "#7ecb00"
CH_COLORS = ["#a8e600", "#d4f566", "#f0f0f0", "#8a8a8a",
             "#7ecb00", "#c0c0c0", "#5a9900", "#e0e0e0"]
QUALITY_COLORS = {QUALITY_OK: SUCCESS, QUALITY_LINE: WARN,
                  QUALITY_NOISY: DANGER, QUALITY_FLAT: DANGER}
SCALES_UV = [10, 25, 50, 100, 200, 500, 1000]
WINDOWS_S = [2, 5, 10]
MONO = "font-family: 'Share Tech Mono', monospace;"


def _label(text: str, size: int = 11, color: str = TEXT_LO) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(f"color: {color}; font-size: {size}px; {MONO}")
    return lbl


def _combo(items: list[str], current: str) -> QComboBox:
    c = QComboBox()
    c.addItems(items)
    c.setCurrentText(current)
    c.setStyleSheet(
        f"QComboBox {{ background: {BG_PANEL}; color: {TEXT_HI}; border: 1px solid {BORDER}; "
        f"padding: 3px 8px; {MONO} font-size: 11px; }}"
        f"QComboBox QAbstractItemView {{ background: {BG_PANEL}; color: {TEXT_HI}; }}")
    return c


def _button(text: str, accent: str = ACCENT) -> QPushButton:
    b = QPushButton(text)
    b.setStyleSheet(
        f"QPushButton {{ background: transparent; border: 1px solid {accent}; color: {accent}; "
        f"padding: 4px 14px; {MONO} font-size: 11px; letter-spacing: 2px; }}"
        f"QPushButton:hover {{ background: {accent}22; color: {TEXT_HI}; }}"
        f"QPushButton:checked {{ background: {accent}33; }}"
        f"QPushButton:disabled {{ border-color: {BORDER}; color: {BORDER}; }}")
    return b


# ── Trazas ────────────────────────────────────────────────────────────────────
class TracesWidget(QWidget):
    """8 carriles con escala fija: ±scale µV ocupa medio carril."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._data: Optional[np.ndarray] = None
        self._quality: list[dict] = []
        self._scale_uv = 50.0
        self._window_s = 5

    def set_view(self, data: Optional[np.ndarray], quality: list[dict],
                 scale_uv: float, window_s: int) -> None:
        self._data, self._quality = data, quality
        self._scale_uv, self._window_s = scale_uv, window_s
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        ml, mr, mt, mb = 140, 8, 6, 22
        pw, ph = w - ml - mr, h - mt - mb
        lane = ph / N_CHANNELS
        p.fillRect(0, 0, w, h, QColor(BG_PANEL))
        p.setPen(QPen(QColor(BORDER)))
        p.drawRect(ml, mt, pw, ph)
        p.setFont(QFont("Share Tech Mono", 8))

        data = self._data
        for ch in range(N_CHANNELS):
            top = mt + ch * lane
            mid = top + lane / 2
            if ch:
                p.setPen(QPen(QColor(BORDER)))
                p.drawLine(ml, int(top), ml + pw, int(top))
            p.setPen(QPen(QColor(CH_COLORS[ch])))
            p.drawText(4, int(mid) + 4, CHANNEL_NAMES[ch])
            if ch < len(self._quality):
                q = self._quality[ch]
                p.setPen(QPen(QColor(QUALITY_COLORS.get(q["state"], TEXT_LO))))
                p.drawText(40, int(mid) + 4, f"{q['state']:<5} σ{q['sigma_uv']:5.1f}µV")
            if data is None:
                continue
            sig = data[:, ch]
            n = len(sig)
            # Decimar a ~2 puntos por píxel (mín/máx por columna): rápido y
            # sin perder picos.
            cols = max(1, min(pw, n // 2))
            edges = np.linspace(0, n, cols + 1).astype(int)
            path = QPainterPath()
            k = (lane / 2) / self._scale_uv
            first = True
            for c in range(cols):
                seg = sig[edges[c]:max(edges[c + 1], edges[c] + 1)]
                x = ml + c / cols * pw
                for v in (seg.min(), seg.max()):
                    y = min(max(mid - v * k, top + 1), top + lane - 1)
                    if first:
                        path.moveTo(x, y)
                        first = False
                    else:
                        path.lineTo(x, y)
            p.setPen(QPen(QColor(CH_COLORS[ch]), 1))
            p.drawPath(path)

        p.setPen(QPen(QColor(TEXT_LO)))
        p.setFont(QFont("Share Tech Mono", 7))
        for s in range(self._window_s + 1):
            x = ml + s / self._window_s * pw
            p.drawLine(int(x), mt + ph, int(x), mt + ph + 4)
            p.drawText(int(x) - 10, mt + ph + 16, f"-{self._window_s - s}s" if s < self._window_s else "now")
        p.drawText(ml + pw - 120, mt + 12, f"±{self._scale_uv:g} µV / lane")
        if data is None:
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for EEG data…")
        p.end()


# ── Espectro ──────────────────────────────────────────────────────────────────
class SpectrumWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 260)
        self._f: Optional[np.ndarray] = None
        self._psd: Optional[np.ndarray] = None

    def set_data(self, f, psd) -> None:
        self._f, self._psd = f, psd
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        ml, mr, mt, mb = 50, 90, 10, 26
        pw, ph = w - ml - mr, h - mt - mb
        p.fillRect(0, 0, w, h, QColor(BG_PANEL))
        p.setPen(QPen(QColor(BORDER)))
        p.drawRect(ml, mt, pw, ph)
        p.setFont(QFont("Share Tech Mono", 8))
        if self._f is None:
            p.setPen(QPen(QColor(TEXT_LO)))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for EEG data…")
            p.end()
            return
        logp = np.log10(np.maximum(self._psd, 1e-6))
        lo, hi = float(np.floor(logp.min())), float(np.ceil(logp.max()))
        hi = max(hi, lo + 1)
        fmax = float(self._f[-1])
        def xy(f, v):
            return ml + f / fmax * pw, mt + ph - (v - lo) / (hi - lo) * ph
        p.setPen(QPen(QColor(TEXT_LO)))
        for f in range(0, int(fmax) + 1, 10):
            x, _ = xy(f, lo)
            p.drawLine(int(x), mt + ph, int(x), mt + ph + 4)
            p.drawText(int(x) - 8, mt + ph + 16, f"{f}")
        for d in range(int(lo), int(hi) + 1):
            _, y = xy(0, d)
            p.drawText(4, int(y) + 4, f"1e{d}")
        p.drawText(ml + pw // 2 - 30, h - 2, "Hz   (µV²/Hz)")
        for ch in range(logp.shape[1]):
            path = QPainterPath()
            for i, (f, v) in enumerate(zip(self._f, logp[:, ch])):
                x, y = xy(f, v)
                path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
            p.setPen(QPen(QColor(CH_COLORS[ch]), 1))
            p.drawPath(path)
            p.drawText(ml + pw + 10, mt + 14 + ch * 14, CHANNEL_NAMES[ch])
        p.end()


# ── Pantalla ──────────────────────────────────────────────────────────────────
class SignalMonitorScreen(QWidget):
    sig_back = pyqtSignal()

    def __init__(self, engine=None, parent=None, standalone: bool = False):
        super().__init__(parent)
        self._engine = engine
        self._source = None
        self._erp: Optional[ERPAccumulator] = None
        self._lsl_data: list = []
        self._lsl_markers: list = []
        self._paused = False
        self._quality: list[dict] = []
        self._recorder: Optional[SignalRecorder] = None
        self.setStyleSheet(f"background: {BG_DEEP};")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(8)

        # Fuente
        row = QHBoxLayout()
        row.addWidget(_label("SIGNAL MONITOR", 15, ACCENT))
        row.addSpacing(16)
        row.addWidget(_label("Source"))
        self._src_combo = _combo([], "")
        self._src_combo.setMinimumWidth(260)
        row.addWidget(self._src_combo)
        row.addWidget(_label("Markers"))
        self._mk_combo = _combo([], "")
        self._mk_combo.setMinimumWidth(180)
        row.addWidget(self._mk_combo)
        self._btn_scan = _button("SCAN LSL")
        self._btn_scan.clicked.connect(self._scan_lsl)
        row.addWidget(self._btn_scan)
        self._btn_connect = _button("CONNECT")
        self._btn_connect.clicked.connect(self._connect)
        row.addWidget(self._btn_connect)
        row.addStretch()
        root.addLayout(row)

        self._status = _label("Not connected")
        root.addWidget(self._status)

        # Visualización
        row = QHBoxLayout()
        row.addWidget(_label("Band-pass"))
        self._band = _combo(list(BANDPASS_PRESETS), "1–30 Hz")
        row.addWidget(self._band)
        row.addWidget(_label("Notch"))
        self._notch = _combo(list(NOTCH_PRESETS), "60 Hz")
        row.addWidget(self._notch)
        row.addWidget(_label("Scale"))
        self._scale = _combo([f"±{s} µV" for s in SCALES_UV], "±50 µV")
        row.addWidget(self._scale)
        row.addWidget(_label("Window"))
        self._window = _combo([f"{s} s" for s in WINDOWS_S], "5 s")
        row.addWidget(self._window)
        self._btn_pause = _button("PAUSE")
        self._btn_pause.setCheckable(True)
        self._btn_pause.toggled.connect(self._toggle_pause)
        row.addWidget(self._btn_pause)
        row.addSpacing(24)
        self._rec_label = QLineEdit()
        self._rec_label.setPlaceholderText("label, e.g. P01_rest")
        self._rec_label.setMaxLength(40)
        self._rec_label.setFixedWidth(170)
        self._rec_label.setStyleSheet(f"background: {BG_PANEL}; color: {TEXT_HI}; "
                                      f"border: 1px solid {BORDER}; padding: 3px 6px; {MONO}")
        row.addWidget(self._rec_label)
        self._btn_rec = _button("● REC", DANGER)
        self._btn_rec.setCheckable(True)
        self._btn_rec.setToolTip("Record the continuous signal (8 channels + markers) to "
                                 "logs/monitor/. Not a study session.")
        self._btn_rec.toggled.connect(self._toggle_record)
        row.addWidget(self._btn_rec)
        self._rec_info = _label("")
        row.addWidget(self._rec_info)
        row.addStretch()
        root.addLayout(row)

        self._tabs = QTabWidget()
        self._tabs.setStyleSheet(
            f"QTabWidget::pane {{ border: 1px solid {BORDER}; }}"
            f"QTabBar::tab {{ background: {BG_PANEL}; color: {TEXT_LO}; padding: 6px 16px; {MONO} }}"
            f"QTabBar::tab:selected {{ color: {ACCENT}; }}")
        self._traces = TracesWidget()
        self._spectrum = SpectrumWidget()
        erp_page = QWidget()
        erp_lay = QVBoxLayout(erp_page)
        erp_lay.setContentsMargins(0, 0, 0, 0)
        erp_row = QHBoxLayout()
        self._erp_info = _label("Run a scan (or receive Soude_Markers over LSL) to build the ERP.")
        erp_row.addWidget(self._erp_info)
        erp_row.addStretch()
        self._btn_erp_reset = _button("RESET ERP")
        self._btn_erp_reset.clicked.connect(self._reset_erp)
        erp_row.addWidget(self._btn_erp_reset)
        erp_lay.addLayout(erp_row)
        self._erp_view = ERPViewer(parent=erp_page)
        erp_lay.addWidget(self._erp_view, stretch=1)
        self._tabs.addTab(self._traces, "TRACES")
        self._tabs.addTab(self._spectrum, "SPECTRUM")
        self._tabs.addTab(erp_page, "ERP / P300")
        root.addWidget(self._tabs, stretch=1)

        row = QHBoxLayout()
        row.addWidget(_label("Quality: OK · LINE = mains interference · NOISY = poor contact / "
                             "movement · FLAT = no signal.   Only ● REC writes to disk (logs/monitor/).", 10))
        row.addStretch()
        if not standalone:
            back = _button("←  BACK", TEXT_LO)
            back.clicked.connect(self._on_back)
            row.addWidget(back)
        root.addLayout(row)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._slow = 0
        self._fill_sources()

    # ── Fuentes ───────────────────────────────────────────────────────────────
    def _fill_sources(self):
        self._src_combo.clear()
        if self._engine is not None:
            self._src_combo.addItem("Local device (this app)")
        for info in self._lsl_data:
            self._src_combo.addItem(f"LSL: {info.name()} @ {info.hostname()} "
                                    f"({info.channel_count()} ch, {info.nominal_srate():g} Hz)")
        self._mk_combo.clear()
        self._mk_combo.addItem("None")
        for info in self._lsl_markers:
            self._mk_combo.addItem(f"{info.name()} @ {info.hostname()}")
        self._btn_connect.setEnabled(self._src_combo.count() > 0)

    def _scan_lsl(self):
        self._status.setText("Scanning the network for LSL streams…")
        QApplication.processEvents()
        try:
            self._lsl_data, self._lsl_markers = list_lsl_streams(wait_s=1.5)
        except Exception as exc:
            self._status.setText(f"LSL scan failed: {exc}")
            return
        self._fill_sources()
        self._status.setText(f"Found {len(self._lsl_data)} data and "
                             f"{len(self._lsl_markers)} marker stream(s).")

    def _connect(self):
        self._disconnect()
        i = self._src_combo.currentIndex()
        offset = 1 if self._engine is not None else 0
        if self._engine is not None and i == 0:
            self._source = LocalSource(self._engine)
        elif i - offset >= 0:
            mk = self._mk_combo.currentIndex() - 1
            self._source = LSLSource(self._lsl_data[i - offset],
                                     self._lsl_markers[mk] if mk >= 0 else None)
        else:
            return
        self._source.start()
        self._erp = ERPAccumulator(self._source)
        self._erp_view.set_pipeline(self._erp)
        self._btn_connect.setText("RECONNECT")

    def _disconnect(self):
        self._finish_recording()
        if self._source is not None:
            self._source.stop()
        self._source = None
        self._erp = None

    def _reset_erp(self):
        if self._erp:
            self._erp.reset()

    # ── Ciclo de refresco ─────────────────────────────────────────────────────
    def start(self):
        """Llamar al mostrar la pantalla."""
        if self._source is None and self._engine is not None:
            self._connect()                     # por defecto: dispositivo local
        self._timer.start(66)                    # ~15 fps
        self._erp_view.start_live(interval_ms=500)

    def stop(self):
        """Llamar al salir: no se gasta CPU con la pantalla oculta.  Una
        grabación en curso se guarda (fuera de la pantalla no se lee la fuente)."""
        self._finish_recording()
        self._timer.stop()
        self._erp_view.stop_live()

    def shutdown(self):
        self.stop()
        self._disconnect()

    def _on_back(self):
        self.stop()
        self.sig_back.emit()

    # ── Grabación ─────────────────────────────────────────────────────────────
    def _toggle_record(self, on: bool):
        if on:
            if self._source is None:
                self._btn_rec.setChecked(False)
                self._rec_info.setText("Connect a source first")
                return
            self._recorder = SignalRecorder(self._source, self._rec_label.text())
            self._rec_label.setEnabled(False)
            self._btn_rec.setText("■ STOP")
            self._rec_info.setText("recording…")
        else:
            self._finish_recording()

    def _finish_recording(self):
        rec, self._recorder = self._recorder, None
        if rec is None:
            return
        try:
            out = rec.stop()
            msg = (f"saved {rec.duration_s:.0f} s → {out}" if out else "nothing recorded")
            if rec.lost_samples:
                msg += f"  (⚠ {rec.lost_samples} samples lost)"
        except Exception as exc:
            logger.exception("Recording failed: %s", exc)
            msg = f"⚠ recording NOT saved: {exc}"
        self._rec_info.setText(msg)
        self._rec_label.setEnabled(True)
        self._btn_rec.blockSignals(True)
        self._btn_rec.setChecked(False)
        self._btn_rec.blockSignals(False)
        self._btn_rec.setText("● REC")

    def _toggle_pause(self, on: bool):
        self._paused = on
        self._btn_pause.setText("RESUME" if on else "PAUSE")

    def _tick(self):
        src = self._source
        if src is None:
            return
        new_markers = self._erp.update() if self._erp else []    # aunque esté en pausa
        if self._recorder is not None:
            self._recorder.add_markers(new_markers)
            self._recorder.poll()
            d = self._recorder.duration_s
            self._rec_info.setText(f"● {int(d // 60):02d}:{int(d % 60):02d}  "
                                   f"{self._recorder.n_samples} samples"
                                   + (f"  ⚠ {self._recorder.lost_samples} lost"
                                      if self._recorder.lost_samples else ""))
        if self._erp:
            erp = self._erp.get_erp_data()
            self._erp_info.setText(f"Target epochs {erp['n_target']}  ·  non-target "
                                   f"{erp['n_nontarget']}  ·  rejected {self._erp.n_rejected}  "
                                   f"(avg Cz/Pz/Oz, 1–10 Hz, baseline 100 ms)")
        self._slow += 1
        if self._slow % 8 == 0:
            self._update_status(src.status())
        if self._paused:
            return
        window_s = WINDOWS_S[self._window.currentIndex()]
        n = window_s * SAMPLE_RATE
        pad = SAMPLE_RATE                        # margen para los bordes del filtro
        total = src.total_written
        if total < SAMPLE_RATE:
            self._traces.set_view(None, [], SCALES_UV[self._scale.currentIndex()], window_s)
            return
        take = min(total, n + pad)
        raw = src.read(total - take, take)
        if raw is None:
            return
        band = BANDPASS_PRESETS[self._band.currentText()]
        notch = NOTCH_PRESETS[self._notch.currentText()]
        shown = filter_for_display(raw, band, notch)[-n:]
        if self._slow % 4 == 0 or not self._quality:
            self._quality = channel_quality(raw[-2 * SAMPLE_RATE:], line_freq=notch or 60.0)
        self._traces.set_view(shown, self._quality, SCALES_UV[self._scale.currentIndex()], window_s)
        if self._tabs.currentIndex() == 1 and self._slow % 4 == 0:
            spec_raw = raw[-min(len(raw), 4 * SAMPLE_RATE):]
            self._spectrum.set_data(*spectrum(spec_raw))

    def _update_status(self, st: dict):
        parts = [self._source.name if self._source else "",
                 f"{st['rate']:.0f} samples/s (nominal {SAMPLE_RATE})"]
        if st.get("latency_ms") is not None:
            parts.append(f"latency {st['latency_ms']:.0f} ms")
        parts.append(f"dropouts {st['dropouts']}")
        parts.append("markers: yes" if st.get("markers") else "markers: none (no ERP)")
        if st.get("error"):
            parts.append(f"ERROR: {st['error']}")
        ok = st.get("connected") and not st.get("error")
        self._status.setText("   ·   ".join(parts))
        self._status.setStyleSheet(f"color: {SUCCESS if ok else DANGER}; font-size: 11px; {MONO}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    app = QApplication.instance() or QApplication(sys.argv)
    w = SignalMonitorScreen(engine=None, standalone=True)
    w.setWindowTitle("Soude — Signal Monitor (LSL)")
    w.resize(1280, 800)
    w.show()
    w._scan_lsl()
    w.start()
    code = app.exec()
    w.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
