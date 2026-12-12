"""
monitor_core.py — Lógica del Signal Monitor, sin Qt (testeable con pytest).

  • Fuentes de datos con una interfaz común:
      - ``LocalSource``: el BrainEngine de la propia app (casco o simulador).
      - ``LSLSource``: un stream LSL de la red (p. ej. ``Unicorn_EEG`` que
        emite otra máquina con tools/lsl_sender.py o con la app), más un
        stream opcional de marcadores ``Soude_Markers`` para el ERP.
  • ``filter_for_display``: pasa-banda + notch de fase cero sobre la ventana.
  • ``channel_quality``: plano / ruido excesivo / ruido de red / OK por canal.
  • ``ERPAccumulator``: promedia épocas target / non-target a partir de los
    marcadores, con el mismo filtrado, línea base y rechazo de artefactos
    que el pipeline de autenticación.  Expone ``get_erp_data()`` con el
    contrato de ``ERPViewer``.

Sincronía en LSL: cada muestra EEG y cada marcador llevan su timestamp LSL
(corregido con ``time_correction``) y el marcador se ubica en la muestra
más cercana.  El emisor sella los bloques de 4 muestras al publicarlos, así
que el ERP remoto puede llevar un desfase sistemático de unos ~16 ms frente
al local; sirve para ver la P300, no para medir latencias finas.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos, welch

from neurolock.brain_engine import CHANNEL_NAMES, N_CHANNELS, P300_CHANNELS, SAMPLE_RATE

logger = logging.getLogger(__name__)

MARKER_STREAM_NAME = "Soude_Markers"
MARKER_STREAM_TYPE = "Markers"


# ── Marcadores ────────────────────────────────────────────────────────────────
@dataclass
class MonitorMarker:
    sample_index: int          # índice absoluto en el búfer de la fuente
    image_id: int
    is_target: bool


def encode_marker(image_id: int, is_target: bool) -> str:
    return f"{image_id},{1 if is_target else 0}"


def decode_marker(text: str) -> Optional[tuple[int, bool]]:
    try:
        a, b = text.split(",")
        return int(a), b.strip() == "1"
    except (ValueError, AttributeError):
        return None


# ── Fuentes ───────────────────────────────────────────────────────────────────
class _RateMeter:
    """Muestras por segundo efectivas a partir del contador de muestras."""

    def __init__(self):
        self._last_t: Optional[float] = None
        self._last_n = 0
        self.rate = 0.0

    def update(self, total: int) -> float:
        now = time.monotonic()
        if self._last_t is None:
            self._last_t, self._last_n = now, total
        elif now - self._last_t >= 1.0:
            inst = (total - self._last_n) / (now - self._last_t)
            self.rate = inst if self.rate == 0.0 else 0.6 * self.rate + 0.4 * inst
            self._last_t, self._last_n = now, total
        return self.rate


class LocalSource:
    """El BrainEngine de la app."""

    def __init__(self, engine):
        self._engine = engine
        self._rate = _RateMeter()
        self._markers_seen = 0

    @property
    def name(self) -> str:
        return f"Local device ({type(self._engine._device).__name__})"

    def start(self) -> None:
        self._markers_seen = len(self._engine.get_markers())   # solo los nuevos

    def stop(self) -> None:
        pass

    @property
    def total_written(self) -> int:
        return self._engine.buffer.total_written

    def read(self, start: int, n: int) -> Optional[np.ndarray]:
        return self._engine.buffer.read_eeg_from(start, n)

    def read_stamps(self, start: int, n: int) -> Optional[np.ndarray]:
        return None                    # the local buffer has no per-sample time

    @property
    def buffer_samples(self) -> int:
        from neurolock.brain_engine import BUFFER_SAMPLES
        return BUFFER_SAMPLES

    def new_markers(self) -> list[MonitorMarker]:
        markers = self._engine.get_markers()
        if len(markers) < self._markers_seen:      # se limpiaron (nuevo escaneo)
            self._markers_seen = 0
        targets = self._engine.target_ids
        out = [MonitorMarker(m.buffer_index, m.image_id, m.image_id in targets)
               for m in markers[self._markers_seen:]]
        self._markers_seen = len(markers)
        return out

    def status(self) -> dict:
        return {"connected": True, "rate": self._rate.update(self.total_written),
                "latency_ms": None, "dropouts": 0, "markers": True}


class _SampleRing:
    """Búfer circular (muestras × canales) + timestamps, índice absoluto."""

    def __init__(self, seconds: int = 120, n_channels: int = N_CHANNELS):
        self.size = SAMPLE_RATE * seconds
        self._data = np.zeros((self.size, n_channels))
        self._ts = np.zeros(self.size)
        self.total = 0
        self._lock = threading.Lock()

    def write(self, samples: np.ndarray, stamps: np.ndarray) -> None:
        with self._lock:
            for row, t in zip(samples, stamps):
                i = self.total % self.size
                self._data[i] = row
                self._ts[i] = t
                self.total += 1

    def read(self, start: int, n: int) -> Optional[np.ndarray]:
        with self._lock:
            if start < 0 or n <= 0 or start + n > self.total or start < self.total - self.size:
                return None
            idx = np.arange(start, start + n) % self.size
            return self._data[idx].copy()

    def read_stamps(self, start: int, n: int) -> Optional[np.ndarray]:
        with self._lock:
            if start < 0 or n <= 0 or start + n > self.total or start < self.total - self.size:
                return None
            return self._ts[np.arange(start, start + n) % self.size].copy()

    def index_at(self, t: float) -> Optional[int]:
        """Índice absoluto de la muestra con timestamp más cercano a t."""
        with self._lock:
            n = min(self.total, self.size)
            if n == 0:
                return None
            first = self.total - n
            idx = np.arange(first, self.total)
            ts = self._ts[idx % self.size]
            k = int(np.searchsorted(ts, t))
            k = min(max(k, 0), n - 1)
            if k > 0 and abs(ts[k - 1] - t) < abs(ts[k] - t):
                k -= 1
            if abs(ts[k] - t) > 1.0:                 # fuera de lo almacenado
                return None
            return first + k


def list_lsl_streams(wait_s: float = 1.0) -> tuple[list, list]:
    """(streams de datos, streams de marcadores) visibles en la red."""
    from pylsl import resolve_streams
    data, markers = [], []
    for info in resolve_streams(wait_time=wait_s):
        if info.type() == MARKER_STREAM_TYPE or info.nominal_srate() == 0:
            markers.append(info)
        elif info.channel_count() >= 1:
            data.append(info)
    return data, markers


class LSLSource:
    """Stream LSL de la red.  Toma los primeros 8 canales como EEG
    (el stream ``Unicorn_EEG`` de Soude manda 8 EEG + IMU + batería)."""

    def __init__(self, data_info, marker_info=None):
        self._data_info = data_info
        self._marker_info = marker_info
        self._ring = _SampleRing()
        self._rate = _RateMeter()
        self._markers: list[MonitorMarker] = []
        self._pending_markers: list[tuple[float, str]] = []
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latency_ms: Optional[float] = None
        self._dropouts = 0
        self._last_ts: Optional[float] = None
        self._error: Optional[str] = None
        self.srate = data_info.nominal_srate() or SAMPLE_RATE

    @property
    def name(self) -> str:
        info = self._data_info
        mk = f" + {self._marker_info.name()}" if self._marker_info else ""
        return f"LSL {info.name()} @ {info.hostname()}{mk}"

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="Monitor-LSL", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        from pylsl import StreamInlet, local_clock
        try:
            inlet = StreamInlet(self._data_info, max_buflen=30)
            m_inlet = StreamInlet(self._marker_info) if self._marker_info else None
            offset = inlet.time_correction(timeout=5.0)
            m_offset = m_inlet.time_correction(timeout=5.0) if m_inlet else 0.0
        except Exception as exc:
            self._error = str(exc)
            logger.error("LSL monitor could not open the stream: %s", exc)
            return
        n_eeg = min(N_CHANNELS, self._data_info.channel_count())
        expected_dt = 1.0 / self.srate
        last_corr = time.monotonic()
        while self._running:
            try:
                if time.monotonic() - last_corr > 5.0:   # re-estimar el reloj
                    offset = inlet.time_correction(timeout=0.5)
                    if m_inlet:
                        m_offset = m_inlet.time_correction(timeout=0.5)
                    last_corr = time.monotonic()
                samples, stamps = inlet.pull_chunk(timeout=0.1, max_samples=512)
                if samples:
                    arr = np.asarray(samples, dtype=np.float64)[:, :n_eeg]
                    if n_eeg < N_CHANNELS:
                        arr = np.pad(arr, ((0, 0), (0, N_CHANNELS - n_eeg)))
                    ts = np.asarray(stamps) + offset
                    if self._last_ts is not None and ts[0] - self._last_ts > 3 * expected_dt + 0.05:
                        self._dropouts += 1
                    self._last_ts = float(ts[-1])
                    self._ring.write(arr, ts)
                    self._latency_ms = (local_clock() - ts[-1]) * 1000.0
                if m_inlet:
                    m_samples, m_stamps = m_inlet.pull_chunk(timeout=0.0)
                    with self._lock:
                        for s, t in zip(m_samples, m_stamps):
                            self._pending_markers.append((t + m_offset, s[0]))
                self._resolve_markers()
            except Exception as exc:   # stream perdido: lo dice status()
                self._error = str(exc)
                logger.warning("LSL monitor stream error: %s", exc)
                time.sleep(0.5)

    def _resolve_markers(self) -> None:
        with self._lock:
            still = []
            for t, text in self._pending_markers:
                idx = self._ring.index_at(t)
                decoded = decode_marker(text)
                if decoded is None:
                    continue
                if idx is None or (self._last_ts is not None and t > self._last_ts):
                    still.append((t, text))           # aún no llegan esas muestras
                    continue
                self._markers.append(MonitorMarker(idx, *decoded))
            self._pending_markers = still[-200:]

    @property
    def total_written(self) -> int:
        return self._ring.total

    def read(self, start: int, n: int) -> Optional[np.ndarray]:
        return self._ring.read(start, n)

    def read_stamps(self, start: int, n: int) -> Optional[np.ndarray]:
        """LSL timestamps (local clock, time-corrected) of each sample."""
        return self._ring.read_stamps(start, n)

    @property
    def buffer_samples(self) -> int:
        return self._ring.size

    def new_markers(self) -> list[MonitorMarker]:
        with self._lock:
            out, self._markers = self._markers, []
        return out

    def status(self) -> dict:
        return {"connected": self._error is None and self._running,
                "rate": self._rate.update(self.total_written),
                "latency_ms": self._latency_ms, "dropouts": self._dropouts,
                "markers": self._marker_info is not None, "error": self._error}


# ── Filtrado y calidad ────────────────────────────────────────────────────────
BANDPASS_PRESETS = {
    "Off": None,
    "0.5–40 Hz": (0.5, 40.0),
    "1–30 Hz": (1.0, 30.0),
    "1–10 Hz (P300)": (1.0, 10.0),
    "8–30 Hz (mu/beta)": (8.0, 30.0),
}
NOTCH_PRESETS = {"Off": None, "50 Hz": 50.0, "60 Hz": 60.0}


def _sos_chain(band: Optional[tuple[float, float]], notch: Optional[float]) -> list:
    chain = []
    if notch:
        b, a = iirnotch(notch / (SAMPLE_RATE / 2.0), 30.0)
        chain.append(tf2sos(b, a))
    if band:
        chain.append(butter(4, list(band), btype="bandpass", fs=SAMPLE_RATE, output="sos"))
    return chain


def filter_for_display(data: np.ndarray, band, notch) -> np.ndarray:
    """Quita la media y aplica notch + pasa-banda de fase cero (sobre la
    ventana entera: sin desfase visual).  ``data``: (n, canales)."""
    out = data - data.mean(axis=0, keepdims=True)
    for sos in _sos_chain(band, notch):
        if len(out) > 3 * (2 * len(sos) + 1):
            out = sosfiltfilt(sos, out, axis=0)
    return out


QUALITY_OK, QUALITY_FLAT, QUALITY_NOISY, QUALITY_LINE = "OK", "FLAT", "NOISY", "LINE"
FLAT_UV = 0.5           # σ por debajo → electrodo sin señal / puenteado
NOISY_UV = 50.0         # σ (1–30 Hz) por encima → mal contacto o movimiento
LINE_RATIO = 4.0        # potencia en 50/60 Hz vs 20–45 Hz


def channel_quality(raw: np.ndarray, line_freq: float = 60.0) -> list[dict]:
    """Calidad por canal a partir de ~2 s de señal cruda (n, canales)."""
    out = []
    if raw is None or len(raw) < SAMPLE_RATE:
        return [{"channel": c, "state": "—", "sigma_uv": 0.0} for c in CHANNEL_NAMES]
    band = filter_for_display(raw, (1.0, 30.0), None)
    freqs, psd = welch(raw - raw.mean(axis=0), fs=SAMPLE_RATE, nperseg=min(len(raw), SAMPLE_RATE), axis=0)
    line = (freqs > line_freq - 2) & (freqs < line_freq + 2)
    ref = (freqs > 20) & (freqs < 45) & ~line
    for ch in range(raw.shape[1]):
        sigma = float(np.std(band[:, ch]))
        raw_sigma = float(np.std(raw[:, ch]))
        ratio = float(psd[line, ch].mean() / max(psd[ref, ch].mean(), 1e-12))
        if raw_sigma < FLAT_UV:
            state = QUALITY_FLAT
        elif sigma > NOISY_UV:
            state = QUALITY_NOISY
        elif ratio > LINE_RATIO:
            state = QUALITY_LINE
        else:
            state = QUALITY_OK
        out.append({"channel": CHANNEL_NAMES[ch], "state": state,
                    "sigma_uv": sigma, "line_ratio": ratio})
    return out


def spectrum(raw: np.ndarray, fmax: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """PSD de Welch (µV²/Hz) por canal hasta fmax."""
    freqs, psd = welch(raw - raw.mean(axis=0), fs=SAMPLE_RATE,
                       nperseg=min(len(raw), SAMPLE_RATE), axis=0)   # 1 Hz, more averages
    keep = (freqs >= 0.5) & (freqs <= fmax)
    return freqs[keep], psd[keep]


# ── ERP en vivo ───────────────────────────────────────────────────────────────
class ERPAccumulator:
    """Promedia épocas target / non-target de una fuente, con el mismo
    procesamiento que ``AuthenticationPipeline`` (filtro P300, línea base de
    100 ms, rechazo > 100 µV p-p)."""

    def __init__(self, source):
        from neurolock.signal_processing import (
            BASELINE_SAMPLES, EPOCH_DURATION_S, EPOCH_SAMPLES, P300_OFFSET_S, P300_ONSET_S,
        )
        self._source = source
        self._pending: list[MonitorMarker] = []
        self._sum = {True: np.zeros((EPOCH_SAMPLES, N_CHANNELS)),
                     False: np.zeros((EPOCH_SAMPLES, N_CHANNELS))}
        self._sumsq_t = np.zeros((EPOCH_SAMPLES, N_CHANNELS))
        self._n = {True: 0, False: 0}
        self.n_rejected = 0
        self._pre = BASELINE_SAMPLES
        self._len = EPOCH_SAMPLES
        self._dur_s = EPOCH_DURATION_S
        self._win = (P300_ONSET_S * 1000, P300_OFFSET_S * 1000)

    def reset(self) -> None:
        for k in (True, False):
            self._sum[k][:] = 0
            self._n[k] = 0
        self._sumsq_t[:] = 0
        self.n_rejected = 0
        self._pending.clear()

    def update(self) -> list[MonitorMarker]:
        """Procesa las épocas completas; devuelve los marcadores nuevos que
        tomó de la fuente (para quien más los necesite, p. ej. el grabador)."""
        from neurolock.signal_processing import baseline_correct, filter_epoch, is_artifact
        new = self._source.new_markers()
        self._pending.extend(new)
        total = self._source.total_written
        still = []
        for m in self._pending:
            if m.sample_index + self._len > total:
                still.append(m)                       # época aún incompleta
                continue
            raw = self._source.read(m.sample_index - self._pre, self._pre + self._len)
            if raw is None:
                continue
            ep = baseline_correct(filter_epoch(raw), self._pre)[self._pre:]
            if is_artifact(ep):
                self.n_rejected += 1
                continue
            self._sum[m.is_target] += ep
            self._n[m.is_target] += 1
            if m.is_target:
                self._sumsq_t += ep ** 2
        self._pending = still
        return new

    def _avg(self, target: bool) -> Optional[np.ndarray]:
        n = self._n[target]
        return self._sum[target] / n if n else None

    def get_erp_data(self) -> dict:
        t = np.linspace(0, self._dur_s * 1000, self._len)
        def p300(avg):
            return (avg[:, P300_CHANNELS].mean(axis=1) if avg is not None
                    else np.zeros(self._len)).tolist()
        tgt = self._avg(True)
        sem = np.zeros(self._len)
        n = self._n[True]
        if n > 1:
            var = self._sumsq_t / n - tgt ** 2
            sem = np.sqrt(np.clip(var, 0, None) / n)[:, P300_CHANNELS].mean(axis=1)
        return {"t_ms": t.tolist(), "target": p300(tgt), "nontarget": p300(self._avg(False)),
                "target_sem": sem.tolist(), "p300_onset_ms": self._win[0],
                "p300_offset_ms": self._win[1], "n_target": self._n[True],
                "n_nontarget": self._n[False]}


# ── Grabación continua desde el monitor ───────────────────────────────────────
def _safe_label(text: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())[:40].strip("_")


class SignalRecorder:
    """Graba la señal continua de una fuente del monitor (local o LSL), con
    sus marcadores, para revisar calidad, colocación, reposo, etc.

    No es una sesión del estudio: se guarda aparte, en
    ``logs/monitor/<YYYYmmdd_HHMMSS>[_<etiqueta>]/``:

        recording.npz  eeg (n, 8) µV, first_sample_index, sample_rate,
                       channels, marker_* (y lsl_timestamps si la fuente es LSL)
        eeg.csv        sample_index, time_s, 8 canales, stimulus, is_target
                       (+ lsl_time con LSL)
        meta.json      fuente, inicio/fin, duración, muestras perdidas,
                       calidad por canal de toda la grabación, versión

    ``poll()`` se llama en cada refresco del monitor; si se atrasa más que el
    búfer de la fuente, las muestras perdidas se cuentan (``lost_samples``),
    no se inventan.
    """

    def __init__(self, source, label: str = "", root=None):
        from datetime import datetime
        from neurolock.data_logger import LOG_DIR
        self._source = source
        self.label = _safe_label(label)
        self._root = Path(root) if root is not None else LOG_DIR / "monitor"
        self._started = datetime.now()
        self._start = self._pos = source.total_written
        self._eeg: list[np.ndarray] = []
        self._stamps: list[np.ndarray] = []
        self._markers: list[MonitorMarker] = []
        self.lost_samples = 0
        self._gaps: list[tuple[int, int]] = []        # (first lost index, count)

    @property
    def n_samples(self) -> int:
        return sum(len(c) for c in self._eeg)

    @property
    def duration_s(self) -> float:
        return self.n_samples / SAMPLE_RATE

    def poll(self) -> None:
        total = self._source.total_written
        oldest = total - self._source.buffer_samples + SAMPLE_RATE   # margen de seguridad
        if self._pos < oldest:
            self._gaps.append((self._pos, oldest - self._pos))
            self.lost_samples += oldest - self._pos
            self._pos = oldest
        n = total - self._pos
        if n <= 0:
            return
        chunk = self._source.read(self._pos, n)
        if chunk is None:
            return
        stamps = self._source.read_stamps(self._pos, n)
        self._eeg.append(chunk)
        if stamps is not None:
            self._stamps.append(stamps)
        self._pos += n

    def add_markers(self, markers: list[MonitorMarker]) -> None:
        self._markers += [m for m in markers if m.sample_index >= self._start]

    def stop(self) -> Optional[Path]:
        """Escribe la grabación y devuelve su carpeta (None si está vacía)."""
        import csv
        from datetime import datetime, timezone
        self.poll()
        if not self._eeg:
            return None
        eeg = np.concatenate(self._eeg)
        # Índice absoluto de cada muestra guardada (los huecos se saltan)
        idx = np.concatenate([np.arange(p, p + len(c)) for p, c in self._chunk_starts()])
        stamps = np.concatenate(self._stamps) if len(self._stamps) == len(self._eeg) else None
        name = self._started.strftime("%Y%m%d_%H%M%S") + (f"_{self.label}" if self.label else "")
        out = self._root / name
        n = 2
        while out.exists():
            out = self._root / f"{name}_{n}"
            n += 1
        out.mkdir(parents=True)
        mk = self._markers
        arrays = dict(eeg=eeg, sample_index=idx, first_sample_index=np.array(self._start),
                      sample_rate=np.array(SAMPLE_RATE), channels=np.array(CHANNEL_NAMES),
                      marker_sample_index=np.array([m.sample_index for m in mk], dtype=np.int64),
                      marker_image_id=np.array([m.image_id for m in mk], dtype=np.int64),
                      marker_is_target=np.array([m.is_target for m in mk], dtype=bool))
        if stamps is not None:
            arrays["lsl_timestamps"] = stamps
        from neurolock import secure_io as sio
        sio.save_npz(out / "recording.npz", **arrays)

        stim = {m.sample_index: m for m in mk}
        if sio.encrypting():
            stim = None                  # no plaintext copy when data are encrypted
        if stim is not None:
            with open(out / "eeg.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sample_index", "time_s", *CHANNEL_NAMES, "stimulus", "is_target"]
                           + (["lsl_time"] if stamps is not None else []))
                for k, (s, row) in enumerate(zip(idx, eeg)):
                    m = stim.get(int(s))
                    w.writerow([int(s), f"{(s - self._start) / SAMPLE_RATE:.4f}",
                                *(f"{v:.3f}" for v in row),
                                m.image_id if m else "", int(m.is_target) if m else ""]
                               + ([f"{stamps[k]:.6f}"] if stamps is not None else []))

        from neurolock.session_schema import software_info
        quality = channel_quality(eeg) if len(eeg) >= SAMPLE_RATE else []
        meta = {
            "kind": "monitor_recording",
            "note": "Signal Monitor recording — not a study session.",
            "label": self.label,
            "source": self._source.name,
            "started_at": self._started.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
            "ended_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "duration_s": round(len(eeg) / SAMPLE_RATE, 3),
            "n_samples": int(len(eeg)), "sample_rate": SAMPLE_RATE,
            "channels": list(CHANNEL_NAMES),
            "first_sample_index": int(self._start),
            "lost_samples": int(self.lost_samples),
            "gaps": [{"first_sample_index": int(a), "n_samples": int(b)} for a, b in self._gaps],
            "n_markers": len(mk),
            "lsl_timestamps": stamps is not None,
            "quality": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}
                        for q in quality],
            "software": software_info(),
        }
        sio.write_json(out / "meta.json", meta)
        logger.info("Monitor recording saved: %s (%.1f s)", out, meta["duration_s"])
        return out

    def _chunk_starts(self):
        """(índice inicial, bloque) de cada lectura, reconstruido con los huecos."""
        pos, gaps = self._start, list(self._gaps)
        for c in self._eeg:
            while gaps and gaps[0][0] == pos:
                pos += gaps.pop(0)[1]
            yield pos, c
            pos += len(c)
