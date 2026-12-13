"""
filters.py

Construcción de filtros digitales (Butterworth + Notch) en formato SOS.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, tf2sos

from neurolock.brain_engine import SAMPLE_RATE

# Filtros individuales

def build_bandpass_sos(
    low: float = 1.0,
    high: float = 10.0,
    order: int = 4,
    fs: float = SAMPLE_RATE,
) -> np.ndarray:
    return butter(order, [low, high], btype="bandpass", fs=fs, output="sos")

def build_notch_sos(
    freq: float = 60.0,
    quality: float = 30.0,
    fs: float = SAMPLE_RATE,
) -> np.ndarray:
    b, a = iirnotch(freq / (fs / 2.0), quality)
    return tf2sos(b, a)


# Cadenas preconfiguradas

def build_p300_chain(
    notch_freq: float = 60.0,
    bp_low: float = 1.0,
    bp_high: float = 10.0,
) -> list[np.ndarray]:

    return [
        build_notch_sos(freq=notch_freq),
        build_bandpass_sos(low=bp_low, high=bp_high),
    ]
