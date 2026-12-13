"""The calibration recovers a known noise scale from simulated 'real' EEG."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from calibrate_mock_noise import band_sigma, simulated_sigma, split_windows  # noqa: E402

from neurolock.hardware import SAMPLE_RATE  # noqa: E402
from neurolock.devices import MockUnicorn  # noqa: E402


def test_recovers_known_scale():
    m = MockUnicorn(p300_amplitude_uv=0.0, noise_scale=3.0)
    m._rng, m._t0 = np.random.default_rng(42), -1e9
    eeg = np.concatenate([m.get_data(4).eeg for _ in range(120 * SAMPLE_RATE // 4)])
    real = band_sigma(split_windows(eeg + 200_000.0))   # Unicorn-like DC offset
    estimate = 1.4 * real / simulated_sigma(1.4)
    assert abs(estimate - 3.0) < 0.3
