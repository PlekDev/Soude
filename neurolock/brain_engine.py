"""
neurolock/brain_engine.py — controlador de adquisición: ciclo de vida del
dispositivo (neurolock/devices.py), búfer circular y marcadores de estímulo
sincronizados con la señal.
"""
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from pylsl import StreamInfo, StreamOutlet

from neurolock.devices import FreeUnicorn, LSLUnicorn, MockUnicorn, RealUnicorn, UnicornInterface
from neurolock.hardware import GETDATA_BLOCK, LSL_TOTAL_COLS, SAMPLE_RATE, UnicornDataPacket

logger = logging.getLogger(__name__)

BUFFER_SECONDS = 120       # Ring buffer duration
BUFFER_SAMPLES = SAMPLE_RATE * BUFFER_SECONDS

# Marker → sample assignment.  "arrival-clock": the sample due at the
# stimulus time, from the packet-arrival clock (removes the read-block
# quantization); "received": samples received so far (old behaviour).
MARKER_ASSIGNMENT = os.environ.get("SOUDE_MARKER_ASSIGNMENT", "arrival-clock").strip() or \
    "arrival-clock"
MARKER_CLOCK_WINDOW_S = 5
MARKER_CLOCK_MIN_PACKETS = 50      # ~0.8 s of packets before the clock is trusted


@dataclass
class StimulusMarker:
    """Records a single stimulus event with its buffer position and wall-clock time."""
    image_id: int
    buffer_index: int          # sample assigned to the stimulus (see BrainEngine.mark_stimulus)
    timestamp: float           # time.perf_counter() value for external alignment
    is_target: bool = False
    received_index: Optional[int] = None   # samples received at flash time (block-quantized)


# ── Ring Buffer ────────────────────────────────────────────────────────────────
class RingBuffer:
    """
    Thread-safe circular buffer for continuous EEG + auxiliary data.
    Stores all 15 dimensions: shape (BUFFER_SAMPLES, 15).
    """

    def __init__(self):
        self._buf = np.zeros((BUFFER_SAMPLES, LSL_TOTAL_COLS), dtype=np.float64)
        self._write_head = 0
        self._total_written = 0
        self._lock = threading.RLock()

    @property
    def total_written(self) -> int:
        return self._total_written

    def write_packet(self, packet: UnicornDataPacket) -> None:
        """Escribe un UnicornDataPacket serializándolo internamente."""
        matrix = packet.to_matrix()
        n = len(matrix)
        with self._lock:
            end = self._write_head + n
            if end <= BUFFER_SAMPLES:
                self._buf[self._write_head:end] = matrix
            else:
                first = BUFFER_SAMPLES - self._write_head
                self._buf[self._write_head:] = matrix[:first]
                self._buf[:n - first] = matrix[first:]
            self._write_head = end % BUFFER_SAMPLES
            self._total_written += n

    def read_from(self, start_index: int, n_samples: int) -> Optional[UnicornDataPacket]:
        """Extrae n_samples en un UnicornDataPacket estructurado."""
        with self._lock:
            oldest = 0 if self._total_written <= BUFFER_SAMPLES else self._total_written - BUFFER_SAMPLES
            if start_index < oldest or start_index + n_samples > self._total_written:
                return None
            idx = (start_index + np.arange(n_samples)) % BUFFER_SAMPLES
            chunk = self._buf[idx]
            return UnicornDataPacket.from_matrix(chunk)

    def read_eeg_from(self, start_index: int, n_samples: int) -> Optional[np.ndarray]:
        """Atajo para algoritmos que sólo necesitan los canales EEG (n_samples, 8)."""
        packet = self.read_from(start_index, n_samples)
        return packet.eeg if packet is not None else None

    def snapshot(self) -> UnicornDataPacket:
        """Copia ordenada cronológicamente de todo el búfer."""
        with self._lock:
            rolled = np.roll(self._buf.copy(), -self._write_head, axis=0)
            return UnicornDataPacket.from_matrix(rolled)

# ── Brain Engine ───────────────────────────────────────────────────────────────
class BrainEngine:
    """High-level controller."""

    def __init__(
        self,
        serial: Optional[str] = None,
        device: Optional[UnicornInterface] = None,
    ):
        if device is not None:
            self._device = device
        elif serial is not None and serial.upper() == "LSL":
            logger.info("UNICORN_SERIAL=LSL — using LSLUnicorn (network receiver mode).")
            self._device = LSLUnicorn()
        elif serial is not None and (serial.upper().startswith("COM") or serial.startswith("/dev/")):
            logger.info("Puerto serial detectado (%s) — using FreeUnicorn (Direct Serial).", serial)
            self._device = FreeUnicorn(port=serial)
        elif serial is not None:
            logger.info("Serial de hardware detectado (%s) — using RealUnicorn (UnicornPy).", serial)
            self._device = RealUnicorn(serial)
        else:
            logger.info("No serial or device provided — using MockUnicorn.")
            self._device = MockUnicorn()

        self._buffer = RingBuffer()
        self._markers: list[StimulusMarker] = []
        self._markers_lock = threading.Lock()
        self._target_ids: set[int] = set()

        # Optional LSL marker stream for remote ERP monitoring.  Each marker
        # says whether the image is a password image, so broadcasting it
        # REVEALS THE PASSWORD to anyone on the network: opt-in only.
        self._marker_outlet = None
        if os.environ.get("SOUDE_LSL_MARKERS", "").strip().lower() in ("1", "true", "yes"):
            try:
                from neurolock.monitor_core import MARKER_STREAM_NAME, MARKER_STREAM_TYPE
                self._marker_outlet = StreamOutlet(StreamInfo(
                    name=MARKER_STREAM_NAME, type=MARKER_STREAM_TYPE, channel_count=1,
                    nominal_srate=0, channel_format='string', source_id='soude_markers'))
                logger.warning("SOUDE_LSL_MARKERS=1: stimulus markers (incl. which images "
                               "are the password) are broadcast on the network.")
            except Exception as exc:
                logger.error("Could not create the LSL marker stream: %s", exc)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._acq_error: Optional[Exception] = None

        # Transmission diagnostics: sample-counter gaps (buffer index of the
        # first sample after the gap, samples lost) and packet arrival times
        # (perf_counter, total samples written) for tools/measure_sync.py.
        self._diag_lock = threading.Lock()
        self._gaps: list[tuple[int, int]] = []
        self._last_counter: Optional[int] = None
        self._arrivals: deque = deque(maxlen=60 * 60 * SAMPLE_RATE // GETDATA_BLOCK)
        # Arrival-clock offsets t − k/fs of recent packets (marker assignment)
        self._offsets: deque = deque(maxlen=MARKER_CLOCK_WINDOW_S * SAMPLE_RATE // GETDATA_BLOCK)

    def _record_packet(self, packet: "UnicornDataPacket", first_index: int) -> None:
        now = time.perf_counter()
        with self._diag_lock:
            k = first_index + len(packet.eeg)
            self._arrivals.append((now, k))
            self._offsets.append(now - k / SAMPLE_RATE)
            if packet.counter is None or len(packet.counter) == 0:
                return
            c = np.asarray(packet.counter, dtype=np.int64)
            prev = np.r_[self._last_counter if self._last_counter is not None else c[0] - 1,
                         c[:-1]]
            for i in np.nonzero(c - prev > 1)[0]:
                lost = int(c[i] - prev[i] - 1)
                self._gaps.append((first_index + int(i), lost))
                # after a loss the sample index ↔ time relation shifts: restart
                self._offsets.clear()
                self._offsets.append(now - k / SAMPLE_RATE)
                logger.warning("%d sample(s) lost in transmission before buffer index %d",
                               lost, first_index + int(i))
            self._last_counter = int(c[-1])

    def lost_samples_in(self, start: int, end: int) -> int:
        """Samples lost inside the buffer window [start, end) (a gap at index
        i lies between samples i−1 and i)."""
        with self._diag_lock:
            return sum(n for i, n in self._gaps if start < i < end)

    @property
    def lost_samples(self) -> int:
        with self._diag_lock:
            return sum(n for _, n in self._gaps)

    def arrivals(self) -> list[tuple[float, int]]:
        """(perf_counter at packet arrival, total samples written after it)."""
        with self._diag_lock:
            return list(self._arrivals)

    def start(self) -> None:
        self._device.open()
        self._running = True
        self._thread = threading.Thread(
            target=self._acquisition_loop,
            name="EEG-Acquisition",
            daemon=True,
        )
        self._thread.start()
        try:
            import ctypes
            handle = ctypes.windll.kernel32.OpenThread(0x0020, False, self._thread.ident)
            ctypes.windll.kernel32.SetThreadPriority(handle, 2)
            ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            pass
        logger.info("BrainEngine acquisition started.")

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._device.close()
        logger.info("BrainEngine stopped.")

    def check_health(self) -> None:
        if self._acq_error is not None:
            raise self._acq_error

    def _acquisition_loop(self) -> None:
        outlet = None
        if not isinstance(self._device, LSLUnicorn):
            # Transmitimos 15 canales: 8 EEG + 3 Acc + 3 Gyro + 1 Battery
            info = StreamInfo(
                name='Unicorn_EEG',
                type='Multimodal',
                channel_count=LSL_TOTAL_COLS,
                nominal_srate=SAMPLE_RATE,
                channel_format='float32',
                source_id=self._device.serial if hasattr(self._device, 'serial') else 'soude_mock',
            )
            outlet = StreamOutlet(info)
            logger.info("LSL broadcast started with %d channels.", LSL_TOTAL_COLS)

        consecutive_errors = 0
        while self._running:
            try:
                # Ahora devuelve un UnicornDataPacket normalizado
                packet: UnicornDataPacket = self._device.get_data(GETDATA_BLOCK)
                
                # Almacena en el búfer circular
                first = self._buffer.total_written
                self._buffer.write_packet(packet)
                self._record_packet(packet, first)

                # Transmite por LSL
                if outlet is not None:
                    outlet.push_chunk(packet.to_matrix().tolist())
                
                consecutive_errors = 0
            except RuntimeError as exc:
                consecutive_errors += 1
                logger.error("Acquisition error #%d: %s", consecutive_errors, exc)
                if consecutive_errors >= 10:
                    self._acq_error = exc
                    self._running = False
                    logger.critical("Too many consecutive errors. Stopping acquisition.")
                    return
                time.sleep(0.01)

    def assign_sample(self, ts: float, received: int) -> int:
        """Sample index due at perf_counter time ``ts``.

        ``received`` (samples received so far) lags the stimulus by the read
        block (4 samples = 16 ms) and transmission jitter.  Instead, the
        arrival clock: packets that arrived fastest in the last
        MARKER_CLOCK_WINDOW_S give t = a + k / fs with a = min(t − k/fs), so
        the sample due at ``ts`` is (ts − a)·fs.  A constant transmission
        latency remains (the same for every block).  Falls back to
        ``received`` until enough packets have arrived."""
        with self._diag_lock:
            if len(self._offsets) < MARKER_CLOCK_MIN_PACKETS:
                return received
            a = min(self._offsets)
        return max(received, int(round((ts - a) * SAMPLE_RATE)))

    def mark_stimulus(self, image_id: int) -> StimulusMarker:
        ts = time.perf_counter()
        received = self._buffer.total_written
        buf_idx = self.assign_sample(ts, received) if MARKER_ASSIGNMENT == "arrival-clock" \
            else received

        marker = StimulusMarker(
            image_id=image_id,
            buffer_index=buf_idx,
            timestamp=ts,
            received_index=received,
        )
        with self._markers_lock:
            self._markers.append(marker)

        # Simulator: inject the P300 aligned to this exact stimulus.  The
        # buffer index equals the mock's absolute sample count (the buffer is
        # written only by the acquisition loop, starting at 0).
        if isinstance(self._device, MockUnicorn) and image_id in self._target_ids:
            self._device.notify_target(at_sample=buf_idx)

        if self._marker_outlet is not None:
            from pylsl import local_clock
            from neurolock.monitor_core import encode_marker
            self._marker_outlet.push_sample(
                [encode_marker(image_id, image_id in self._target_ids)], local_clock())

        logger.debug("Stimulus marked: id=%d  buf=%d  t=%.6f", image_id, buf_idx, ts)
        return marker

    def set_targets(self, target_ids: list[int]) -> None:
        """Label existing markers and remember the targets for new ones.

        (Before, the simulator was notified here for every target marker at
        once — after the sequence had ended — so in the app all P300s were
        injected together at the end instead of after each stimulus.)
        """
        with self._markers_lock:
            self._target_ids = set(target_ids)
            for m in self._markers:
                m.is_target = m.image_id in target_ids

    @property
    def target_ids(self) -> set[int]:
        with self._markers_lock:
            return set(self._target_ids)

    def get_markers(self) -> list[StimulusMarker]:
        with self._markers_lock:
            return list(self._markers)

    def wait_for_signal(self, seconds: float = 2.0, timeout: float = 10.0) -> bool:
        """Block until at least ``seconds`` of EEG are in the buffer, so the
        first stimulus has samples (and a pre-stimulus baseline) to align to.
        Returns False on timeout (no signal: the quality gate will ABORT)."""
        need = int(seconds * SAMPLE_RATE)
        deadline = time.monotonic() + timeout
        while self._buffer.total_written < need:
            if time.monotonic() > deadline:
                logger.warning("No EEG signal after %.0f s", timeout)
                return False
            time.sleep(0.05)
        return True

    def clear_markers(self) -> None:
        with self._markers_lock:
            self._markers.clear()

    @property
    def buffer(self) -> RingBuffer:
        return self._buffer
