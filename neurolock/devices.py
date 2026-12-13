"""
neurolock/devices.py — fuentes de EEG con la misma interfaz: el casco por
UnicornPy (RealUnicorn) o por puerto serie (FreeUnicorn), un stream LSL
(LSLUnicorn) y el simulador (MockUnicorn).
"""
import logging
import os
import struct
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from neurolock.hardware import (
    LSL_TOTAL_COLS, N_CHANNELS, P300_CHANNELS, SAMPLE_RATE, UNICORN_TOTAL_COLS, UnicornDataPacket,
)

logger = logging.getLogger(__name__)


class UnicornInterface(ABC):
    """Abstract base so MockUnicorn, RealUnicorn, and LSLUnicorn share the same contract."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def get_data(self, n_samples: int) -> UnicornDataPacket:
        """Returns normalized UnicornDataPacket containing EEG, kinematics, and battery."""


# ── Real Device With API ────────────────────────────────────────────────────────────────
class RealUnicorn(UnicornInterface):
    """Wrapper around UnicornPy mapping the raw 17 columns to UnicornDataPacket."""

    def __init__(self, serial: str):
        self.serial = serial
        self._device = None

    def open(self) -> None:
        try:
            sdk_path = os.environ.get("UNICORN_SDK_PATH", "").strip()
            if sdk_path and sdk_path not in sys.path:
                sys.path.append(sdk_path)
            import UnicornPy  # type: ignore
            available = UnicornPy.GetAvailableDevices(True)
            if self.serial not in available:
                raise RuntimeError(
                    f"Device {self.serial} not found. Available: {available}"
                )
            self._device = UnicornPy.Unicorn(self.serial)
            self._device.StartAcquisition(False)
            logger.info("Unicorn %s acquisition started.", self.serial)
        except ImportError:
            raise RuntimeError(
                "UnicornPy is not available. Install the g.tec Unicorn Suite and set "
                "UNICORN_SDK_PATH in your .env, or leave UNICORN_SERIAL empty to use MockUnicorn."
            )

    def close(self) -> None:
        if self._device is not None:
            try:
                self._device.StopAcquisition()
            except Exception as exc:
                logger.warning("Error stopping acquisition: %s", exc)
            finally:
                del self._device
                self._device = None
                logger.info("Unicorn device released.")

    def get_data(self, n_samples: int) -> UnicornDataPacket:
        import UnicornPy  # type: ignore
        raw = bytearray(n_samples * UNICORN_TOTAL_COLS * 4)
        try:
            self._device.GetData(n_samples, raw, len(raw))
        except UnicornPy.DeviceException as exc:
            raise RuntimeError(f"Unicorn GetData failed: {exc}") from exc

        arr = np.frombuffer(raw, dtype=np.float32).reshape(n_samples, UNICORN_TOTAL_COLS)
        
        return UnicornDataPacket(
            eeg=arr[:, 0:8].astype(np.float64),
            accelerometer=arr[:, 8:11].astype(np.float64),
            gyroscope=arr[:, 11:14].astype(np.float64),
            battery=arr[:, 14].astype(np.float64),
            counter=arr[:, 15].astype(np.int64),
        )

# ── Real Device With FREEAPI (Direct Serial) ──────────────────────────────────
class FreeUnicorn(UnicornInterface):
    """
    Controlador directo vía puerto serie (UART/Bluetooth) sin dependencia de UnicornPy.
    Parsea tramas binarias de 45 bytes (1 muestra por trama a 250 Hz).
    """

    START_ACQ = bytes([0x61, 0x7C, 0x87])
    STOP_ACQ  = bytes([0x63, 0x5C, 0xC5])
    FRAME_LEN = 45

    def __init__(self, port: str, baudrate: int = 115200):
        self.port = port
        self.serial = port
        self.baudrate = baudrate
        self.device = None  # serial.Serial, creado en open()

    def open(self) -> None:
        try:
            import serial  # pyserial: solo necesario para este backend
            self.device = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=2.0
            )
            self.device.reset_input_buffer()
            self.device.reset_output_buffer()

            # Comando de inicio de adquisición
            self.device.write(self.START_ACQ)
            response = self.device.read(3)

            if response != b'\x00\x00\x00':
                logger.warning(
                    "FreeUnicorn (%s): Respuesta de inicio no estándar: %s",
                    self.port, response.hex()
                )
            logger.info("FreeUnicorn en %s iniciado correctamente.", self.port)
        except Exception as exc:
            if self.device and self.device.is_open:
                self.device.close()
            self.device = None
            raise RuntimeError(f"Error al abrir Unicorn en puerto serie {self.port}: {exc}") from exc

    def close(self) -> None:
        if self.device is not None:
            try:
                if self.device.is_open:
                    self.device.write(self.STOP_ACQ)
                    time.sleep(0.05)
                    self.device.close()
                logger.info("FreeUnicorn (%s) cerrado.", self.port)
            except Exception as exc:
                logger.warning("Error cerrando FreeUnicorn: %s", exc)
            finally:
                self.device = None

    def _read_exact(self, n_bytes: int) -> bytes:
        """Lee exactamente n_bytes bloqueando hasta completarlos o dar timeout."""
        data = bytearray()
        while len(data) < n_bytes:
            chunk = self.device.read(n_bytes - len(data))
            if not chunk:
                raise TimeoutError("Timeout en lectura serie de FreeUnicorn.")
            data.extend(chunk)
        return bytes(data)

    def _read_frame(self) -> bytes:
        """Sincroniza y extrae una trama válida de 45 bytes (0xC0 0x00 ... 0x0D 0x0A)."""
        while True:
            # Buscar byte de cabecera 0xC0
            b = self.device.read(1)
            if not b:
                raise TimeoutError("Timeout buscando cabecera de trama Unicorn.")
            if b == b'\xC0':
                b2 = self.device.read(1)
                if b2 == b'\x00':
                    # Cabecera confirmada; leer los 43 bytes restantes del payload
                    rest = self._read_exact(self.FRAME_LEN - 2)
                    payload = b'\xC0\x00' + rest
                    # Verificar pie de paquete (0x0D 0x0A -> CR LF)
                    if payload[43:45] == b'\x0D\x0A':
                        return payload
                    # Si el footer no coincide, se perdió sincronización; continúa el escaneo

    def get_data(self, n_samples: int) -> UnicornDataPacket:
        if self.device is None or not self.device.is_open:
            raise RuntimeError("Dispositivo FreeUnicorn no está abierto.")

        eeg_arr   = np.zeros((n_samples, 8), dtype=np.float64)
        accel_arr = np.zeros((n_samples, 3), dtype=np.float64)
        gyro_arr  = np.zeros((n_samples, 3), dtype=np.float64)
        batt_arr  = np.zeros(n_samples, dtype=np.float64)

        for s in range(n_samples):
            payload = self._read_frame()

            # Batería (nibble bajo de byte 2, rango 0..15 -> 0..100%)
            batt_arr[s] = 100.0 * float(payload[2] & 0x0F) / 15.0

            # 8 Canales EEG (3 bytes cada uno en Big-Endian con signo)
            for ch in range(8):
                idx = 3 + ch * 3
                raw_bytes = b'\x00' + payload[idx:idx + 3]
                val = struct.unpack('>i', raw_bytes)[0]
                if val & 0x00800000:
                    val -= 0x01000000
                # Conversión de cuentas del ADC a µV
                eeg_arr[s, ch] = float(val) * 4500000.0 / 50331642.0

            # Acelerómetro (Little-Endian, 16-bit signed, escala ±8g -> 4096 LSB/g)
            accel_arr[s, 0] = float(struct.unpack('<h', payload[27:29])[0]) / 4096.0
            accel_arr[s, 1] = float(struct.unpack('<h', payload[29:31])[0]) / 4096.0
            accel_arr[s, 2] = float(struct.unpack('<h', payload[31:33])[0]) / 4096.0

            # Giroscopio (Little-Endian, 16-bit signed, escala ±1000 deg/s -> 32.8 LSB/(deg/s))
            gyro_arr[s, 0] = float(struct.unpack('<h', payload[33:35])[0]) / 32.8
            gyro_arr[s, 1] = float(struct.unpack('<h', payload[35:37])[0]) / 32.8
            gyro_arr[s, 2] = float(struct.unpack('<h', payload[37:39])[0]) / 32.8

        return UnicornDataPacket(
            eeg=eeg_arr,
            accelerometer=accel_arr,
            gyroscope=gyro_arr,
            battery=batt_arr,
        )

# ── Mock Device ────────────────────────────────────────────────────────────────
class MockUnicorn(UnicornInterface):
    """Generates synthetic EEG + kinematics + battery with P300 injection capabilities."""

    # Realistic P300 shape: broad positive wave peaking ~350 ms, σ 60 ms
    # (visible ~200–550 ms).  The old σ 40 ms bump at 300 ms was so narrow
    # that 1–10 Hz filtering turned it biphasic and the 250–500 ms window
    # mean kept only ~20 % of its peak.
    _P300_LATENCY_SAMPLES = int(0.35 * SAMPLE_RATE)
    _P300_SIGMA_SAMPLES   = 0.06 * SAMPLE_RATE
    _P300_WIDTH_SAMPLES   = int(3 * _P300_SIGMA_SAMPLES)   # support: ±3σ
    _P300_AMPLITUDE_UV    = 8.0

    # Background noise scale.  PROVISIONAL ASSUMPTION, not calibrated on
    # valid data: with 1.4 the pre-stimulus σ of the averaged target−non-target
    # difference (Cz/Pz/Oz, 15 targets) is ≈0.7 µV and the raw σ ≈7 µV.
    # (6.0, the old value, gives ≈3.0 µV once the AR(1) noise is continuous.)
    # Recalibrate with recordings from the new protocol.
    _NOISE_SCALE = 1.4

    def __init__(self, p300_amplitude_uv: float = _P300_AMPLITUDE_UV,
                 noise_scale: float = _NOISE_SCALE):
        self._amplitude = p300_amplitude_uv
        self._noise_scale = noise_scale
        self._rng = np.random.default_rng(seed=42)
        self._pending_p300: list[int] = []
        self._lock = threading.Lock()
        self._t0: Optional[float] = None
        self._served = 0
        self._chunk_start = 0          # absolute index of the next sample to generate
        self._noise_state = np.zeros(N_CHANNELS)   # AR(1) state, kept across chunks
        self._simulated_battery = 95.0
        self._counter_next = 1             # device sample counter
        self._pending_loss = 0

    def schedule_loss(self, n_samples: int) -> None:
        """Test hook: the next chunk's counter jumps by ``n_samples``, as if
        that many samples were lost in transmission (the signal itself stays
        continuous, so marker alignment in the simulator is unaffected)."""
        with self._lock:
            self._pending_loss += int(n_samples)

    def open(self) -> None:
        logger.info("MockUnicorn opened (simulation mode).")

    def close(self) -> None:
        logger.info("MockUnicorn closed.")

    def notify_target(self, at_sample: Optional[int] = None) -> None:
        """Schedule a P300 peaking _P300_LATENCY_SAMPLES after the stimulus.

        at_sample: absolute sample index of the stimulus (the marker's
        buffer_index, as BrainEngine.mark_stimulus passes it).  Without it the
        stimulus is taken to be the next sample to be generated.
        """
        with self._lock:
            onset = self._chunk_start if at_sample is None else at_sample
            self._pending_p300.append(onset + self._P300_LATENCY_SAMPLES)

    def get_data(self, n_samples: int) -> UnicornDataPacket:
        if self._t0 is None:
            self._t0 = time.monotonic()
        self._served += n_samples
        delay = self._t0 + self._served / SAMPLE_RATE - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        # Red-ish (AR(1), ~1/f²) background EEG.  The filter state must carry
        # over between chunks: it used to restart at 0 on every 4-sample
        # chunk, which made the "pink" noise almost white.
        white = self._rng.standard_normal((n_samples, N_CHANNELS)) * self._noise_scale
        eeg_out = np.zeros_like(white)
        prev = self._noise_state
        for i in range(n_samples):
            eeg_out[i] = white[i] + 0.98 * prev
            prev = eeg_out[i]
        self._noise_state = prev.copy()

        # Inject P300s (pending entries are absolute sample indices of the peak)
        with self._lock:
            start = self._chunk_start
            still_pending = []
            for peak in self._pending_p300:
                for s in range(n_samples):
                    dist = abs(start + s - peak)
                    if dist < self._P300_WIDTH_SAMPLES:
                        sigma = self._P300_SIGMA_SAMPLES
                        amp = self._amplitude * np.exp(-0.5 * (dist / sigma) ** 2)
                        for ch in P300_CHANNELS:
                            eeg_out[s, ch] += amp
                if peak - (start + n_samples) > -self._P300_WIDTH_SAMPLES:
                    still_pending.append(peak)
            self._pending_p300 = still_pending
            self._chunk_start = start + n_samples

        # Synthetic Accelerometer (gravity on Z ~1.0g + small tremor)
        accel = np.zeros((n_samples, 3), dtype=np.float64)
        accel[:, 2] = 1.0
        accel += self._rng.normal(0.0, 0.02, size=(n_samples, 3))

        # Synthetic Gyroscope (rest state ~0 deg/s + micro-movements)
        gyro = self._rng.normal(0.0, 0.1, size=(n_samples, 3))

        # Synthetic Battery (slow drain)
        self._simulated_battery = max(0.0, self._simulated_battery - 0.0001 * n_samples)
        battery = np.full(n_samples, self._simulated_battery, dtype=np.float64)

        with self._lock:
            self._counter_next += self._pending_loss
            self._pending_loss = 0
            counter = np.arange(self._counter_next, self._counter_next + n_samples, dtype=np.int64)
            self._counter_next += n_samples

        return UnicornDataPacket(
            eeg=eeg_out,
            accelerometer=accel,
            gyroscope=gyro,
            battery=battery,
            counter=counter,
        )

# ── LSL Network Receiver ──────────────────────────────────────────────────────
class LSLUnicorn(UnicornInterface):
    """Receives normalized streams (15 channels) over LSL."""

    LSL_STREAM_NAME  = "Unicorn_EEG"
    RESOLVE_TIMEOUT  = 15.0
    PULL_TIMEOUT     = 0.05
    GET_DATA_TIMEOUT = 5.0

    def __init__(self):
        self._inlet = None
        self._pending: list[list[float]] = []
        self._lock = threading.Lock()

    def open(self) -> None:
        from pylsl import resolve_byprop, StreamInlet
        logger.info(
            "LSLUnicorn: searching for '%s' on the network (timeout %.0f s)…",
            self.LSL_STREAM_NAME, self.RESOLVE_TIMEOUT,
        )
        streams = resolve_byprop(
            "name", self.LSL_STREAM_NAME, timeout=self.RESOLVE_TIMEOUT
        )
        if not streams:
            raise RuntimeError(
                f"No LSL stream named '{self.LSL_STREAM_NAME}' found on the network."
            )
        self._inlet = StreamInlet(streams[0])
        info = self._inlet.info()
        logger.info(
            "LSLUnicorn connected: name='%s' channels=%d rate=%.0f Hz",
            info.name(), info.channel_count(), info.nominal_srate(),
        )

    def close(self) -> None:
        if self._inlet is not None:
            try:
                self._inlet.close_stream()
            except Exception as exc:
                logger.debug("Error closing LSL inlet: %s", exc)
            self._inlet = None
        logger.info("LSLUnicorn: stream closed.")

    def get_data(self, n_samples: int) -> UnicornDataPacket:
        deadline = time.monotonic() + self.GET_DATA_TIMEOUT
        with self._lock:
            while len(self._pending) < n_samples:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"LSLUnicorn timeout: waited {self.GET_DATA_TIMEOUT}s for "
                        f"{n_samples} samples. Check sender status."
                    )
                chunk, _ = self._inlet.pull_chunk(
                    max_samples=n_samples - len(self._pending),
                    timeout=self.PULL_TIMEOUT,
                )
                if chunk:
                    self._pending.extend(chunk)

            out = np.array(self._pending[:n_samples], dtype=np.float64)
            self._pending = self._pending[n_samples:]

        # Si el stream LSL tiene 15 canales, parseamos el paquete completo
        if out.shape[1] >= LSL_TOTAL_COLS:
            return UnicornDataPacket.from_matrix(out[:, :LSL_TOTAL_COLS])
        else:
            # Compatibilidad fallback: si un emisor legacy solo manda 8 canales EEG
            return UnicornDataPacket(
                eeg=out[:, :N_CHANNELS],
                accelerometer=np.zeros((n_samples, 3), dtype=np.float64),
                gyroscope=np.zeros((n_samples, 3), dtype=np.float64),
                battery=np.zeros(n_samples, dtype=np.float64),
            )
