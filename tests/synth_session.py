"""Sesiones sintéticas deterministas (sin hilos ni tiempo real) para tests:
registros por estímulo con la ventana cruda, como los produce el pipeline."""
import numpy as np

from neurolock.hardware import SAMPLE_RATE
from neurolock.devices import MockUnicorn
from neurolock.brain_engine import StimulusMarker
from neurolock.signal_processing import BASELINE_SAMPLES, EPOCH_SAMPLES

TARGETS = [3, 11, 17]
SOA = int(0.575 * SAMPLE_RATE)


def synth_records(seed, p300_uv=8.0):
    """Marker records with raw windows, as the live pipeline produces them."""
    rng = np.random.default_rng(seed)
    m = MockUnicorn(p300_amplitude_uv=0.0)
    m._rng, m._t0 = np.random.default_rng(seed + 1000), -1e9
    ids = TARGETS * 5 + [i for i in range(20) if i not in TARGETS] * 5
    rng.shuffle(ids)
    n = BASELINE_SAMPLES + SOA * len(ids) + EPOCH_SAMPLES + 8
    eeg = np.concatenate([m.get_data(4).eeg for _ in range(n // 4 + 1)])[:n] + 2e5   # Unicorn DC
    t = np.arange(EPOCH_SAMPLES)
    bump = p300_uv * np.exp(-0.5 * ((t - MockUnicorn._P300_LATENCY_SAMPLES) /
                                    MockUnicorn._P300_SIGMA_SAMPLES) ** 2)
    recs = []
    for i, img in enumerate(ids):
        s = BASELINE_SAMPLES + i * SOA
        if img in TARGETS:
            eeg[s:s + EPOCH_SAMPLES, [2, 4, 6]] += bump[:, None]
        recs.append({"marker": StimulusMarker(img, s, 100.0 + s / SAMPLE_RATE, img in TARGETS),
                     "image_id": img, "is_target": img in TARGETS, "reason": ""})
    for r in recs:
        s = r["marker"].buffer_index
        r["raw"] = eeg[s - BASELINE_SAMPLES:s + EPOCH_SAMPLES].copy()
    return recs


