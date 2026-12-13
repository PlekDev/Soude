"""
neurolock/hardware.py — Unicorn Hybrid Black: frecuencia de muestreo, montaje,
columnas del flujo y el paquete de datos que entregan todas las fuentes.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

SAMPLE_RATE = 250          # Unicorn Hybrid Black native sample rate (Hz)
N_CHANNELS = 8             # EEG channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8)

# Channel indices (0-based) matching the Unicorn Hybrid Black layout
CH_FZ, CH_C3, CH_CZ, CH_C4, CH_PZ, CH_PO7, CH_OZ, CH_PO8 = range(N_CHANNELS)
CHANNEL_NAMES = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
P300_CHANNELS = [CH_CZ, CH_PZ, CH_OZ]

GETDATA_BLOCK = 4          # samples pulled per call (~16 ms at 250 Hz)

# Unicorn Hybrid Black native stream layout (17 cols):
# 0..7: EEG (8) | 8..10: Accel (3) | 11..13: Gyro (3) | 14: Battery (1) | 15: Counter (1) | 16: Validation (1)
UNICORN_TOTAL_COLS = 17

# LSL stream layout for all kinematic + physiological data (15 channels):
LSL_TOTAL_COLS = 15  # 8 EEG + 3 Accel + 3 Gyro + 1 Battery


# ── Estructuras de Datos Estandarizadas ────────────────────────────────────────

@dataclass
class UnicornDataPacket:
    """
    Estructura estándar que encapsula un bloque de adquisición de n_samples.
    
    Attributes:
        eeg:           Array (n_samples, 8) en µV.
        accelerometer: Array (n_samples, 3) en g (X, Y, Z).
        gyroscope:     Array (n_samples, 3) en deg/s (X, Y, Z).
        battery:       Array (n_samples,) porcentaje [0.0, 100.0].
        counter:       Array (n_samples,) contador de muestras del dispositivo,
                       o None si la fuente no lo da.  Un salto > 1 = muestras
                       perdidas en la transmisión (no viaja por LSL).
    """
    eeg: np.ndarray
    accelerometer: np.ndarray
    gyroscope: np.ndarray
    battery: np.ndarray
    counter: Optional[np.ndarray] = None

    def to_matrix(self) -> np.ndarray:
        """Serializa a array 2D shape (n_samples, 15) para red (LSL) o almacenamiento plano."""
        return np.column_stack([
            self.eeg,
            self.accelerometer,
            self.gyroscope,
            self.battery[:, np.newaxis]
        ])

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "UnicornDataPacket":
        """Reconstruye un UnicornDataPacket a partir de un array 2D de 15 columnas."""
        return cls(
            eeg=matrix[:, :8],
            accelerometer=matrix[:, 8:11],
            gyroscope=matrix[:, 11:14],
            battery=matrix[:, 14],
        )
