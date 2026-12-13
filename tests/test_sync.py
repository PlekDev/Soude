"""tests/test_sync.py — análisis de sincronía y detección de muestras perdidas."""
import time

import numpy as np
import pytest

from neurolock import sync
from neurolock.hardware import SAMPLE_RATE
from neurolock.devices import MockUnicorn
from neurolock.brain_engine import BrainEngine


def test_soa_and_delay_stats():
    t = np.arange(10) * 0.575 + np.r_[0, 0.002, 0, 0, 0, 0, 0, 0, 0, 0]
    s = sync.soa_stats(t, 0.575)
    assert s["n"] == 9 and s["max_abs_ms"] == pytest.approx(2.0)
    assert sync.delay_stats([0.001, 0.003, None])["mean_ms"] == pytest.approx(2.0)


def test_clock_fit_and_marker_alignment():
    rng = np.random.default_rng(0)
    k = np.arange(4, 4000, 4)
    t = 10 + k / 250.0 + 0.005 + rng.exponential(0.002, len(k))      # transport + jitter
    clock = sync.fit_sample_clock(list(zip(t, k)))
    assert clock["fs_hz"] == pytest.approx(250, rel=1e-3)
    # markers whose buffer_index is exactly the sample due at their time → ~0 error
    tm = 10 + np.array([100, 900, 2000]) / 250.0 + 0.005
    a = sync.marker_alignment([100, 900, 2000], tm, clock)
    assert abs(a["mean_ms"]) < 4 and a["sd_ms"] < 1


def test_vep_latency_finds_injected_peak():
    rng = np.random.default_rng(1)
    n = 250 * 120
    eeg = rng.normal(0, 3, (n, 8))
    onsets = np.arange(500, n - 500, 180)
    lat = int(0.11 * SAMPLE_RATE)
    w = np.exp(-0.5 * (np.arange(-25, 26) / 6) ** 2) * 6
    for o in onsets:
        eeg[o + lat - 25:o + lat + 26, 5:8] += w[:, None]
    r = sync.vep_latency(eeg, 0, onsets)
    assert r["evaluated"] and r["latency_ms"] == pytest.approx(110, abs=8)
    assert r["split_half_diff_ms"] <= 8


def test_lost_samples_detected_and_epochs_rejected():
    from neurolock.signal_processing import EpochExtractor
    mock = MockUnicorn()
    eng = BrainEngine(device=mock)
    eng.start()
    try:
        assert eng.wait_for_signal(1.5)
        m1 = eng.mark_stimulus(1)                         # epoch before the loss
        time.sleep(1.0)
        mock.schedule_loss(3)
        time.sleep(0.4)                                   # > 100 ms baseline window
        m2 = eng.mark_stimulus(2)                         # epoch after the loss
        time.sleep(1.0)
    finally:
        eng.stop()
    assert eng.lost_samples == 3
    ext = EpochExtractor(eng)
    assert ext.read_raw(m1)[1] == ""
    assert ext.read_raw(m2)[1] == ""                      # gap before its window: fine
    gap_index = eng._gaps[0][0]
    mid = type(m1)(image_id=3, buffer_index=gap_index - 50, timestamp=0.0)
    assert ext.read_raw(mid) == (None, "lost_samples")    # gap inside the window


def test_assign_sample_uses_arrival_clock():
    """Sample due at the stimulus time from the fastest arrivals, never
    behind what was already received; falls back until the clock is trusted."""
    from neurolock.brain_engine import MARKER_CLOCK_MIN_PACKETS
    eng = BrainEngine(device=MockUnicorn())
    assert eng.assign_sample(5.0, 123) == 123                         # no packets yet
    for j in range(1, MARKER_CLOCK_MIN_PACKETS + 10):
        k = 4 * j
        jitter = 0.0 if j % 5 == 0 else 0.006                         # some packets late
        eng._offsets.append((100.0 + k / SAMPLE_RATE + 0.02 + jitter) - k / SAMPLE_RATE)
    # min offset = 100.02 → the sample due at t = 100.02 + 1000/250 is 1000
    assert eng.assign_sample(100.02 + 1000 / SAMPLE_RATE, 996) == 1000
    assert eng.assign_sample(100.02 + 1000 / SAMPLE_RATE, 1004) == 1004   # never behind received


def test_live_markers_are_not_block_quantized():
    eng = BrainEngine(device=MockUnicorn())
    eng.start()
    try:
        assert eng.wait_for_signal(1.5)
        ms = []
        for _ in range(40):
            ms.append(eng.mark_stimulus(1))
            time.sleep(0.023)
    finally:
        eng.stop()
    assigned = np.array([m.buffer_index for m in ms])
    received = np.array([m.received_index for m in ms])
    assert (assigned >= received).all()
    assert (received % 4 == 0).all() and (assigned % 4 != 0).any()    # block-quantized vs not
