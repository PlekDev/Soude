"""
tests/test_monitor_core.py — núcleo del Signal Monitor (sin Qt).
"""
import time

import numpy as np
import pytest

from neurolock.brain_engine import BrainEngine, MockUnicorn, SAMPLE_RATE, N_CHANNELS
from neurolock.monitor_core import (
    ERPAccumulator, LocalSource, QUALITY_FLAT, QUALITY_LINE, QUALITY_NOISY, QUALITY_OK,
    _SampleRing, channel_quality, decode_marker, encode_marker, filter_for_display, spectrum,
)


def _sine(freq, amp, n=4 * SAMPLE_RATE):
    t = np.arange(n) / SAMPLE_RATE
    return amp * np.sin(2 * np.pi * freq * t)


def test_marker_codec():
    assert decode_marker(encode_marker(7, True)) == (7, True)
    assert decode_marker(encode_marker(12, False)) == (12, False)
    assert decode_marker("garbage") is None


def test_display_filter_removes_line_noise_and_drift():
    x = np.stack([_sine(10, 10) + _sine(60, 50) + 500.0] * N_CHANNELS, axis=1)
    y = filter_for_display(x, (1.0, 30.0), 60.0)
    mid = slice(SAMPLE_RATE, 3 * SAMPLE_RATE)          # skip filter edges
    assert abs(y[mid].mean()) < 1.0                    # DC gone
    f, p = spectrum(y[mid])
    assert p[np.argmin(abs(f - 60)), 0] < p[np.argmin(abs(f - 10)), 0] / 100


def test_channel_quality_states():
    rng = np.random.default_rng(0)
    n = 2 * SAMPLE_RATE
    good = rng.normal(0, 8, n)
    raw = np.stack([
        good,                                   # OK
        np.full(n, 3.0),                        # flat
        rng.normal(0, 200, n),                  # noisy
        good + _sine(60, 80, n),                # mains interference
    ] + [rng.normal(0, 8, n)] * 4, axis=1)
    states = [q["state"] for q in channel_quality(raw, line_freq=60.0)]
    assert states[:4] == [QUALITY_OK, QUALITY_FLAT, QUALITY_NOISY, QUALITY_LINE]


def test_ring_index_at_and_bounds():
    ring = _SampleRing(seconds=1)
    ts = 100.0 + np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    ring.write(np.zeros((len(ts), N_CHANNELS)), ts)
    assert ring.index_at(ts[400]) == 400
    assert ring.index_at(ts[400] + 0.001) == 400
    assert ring.read(0, 10) is None                    # overwritten
    assert ring.read(ring.total - 10, 10).shape == (10, N_CHANNELS)


def test_erp_accumulator_local_source():
    """Markers from the running engine → averaged P300 in the monitor."""
    engine = BrainEngine(device=MockUnicorn(p300_amplitude_uv=15.0, noise_scale=1.0))
    engine.start()
    try:
        src = LocalSource(engine)
        src.start()
        acc = ERPAccumulator(src)
        engine.set_targets([5])
        time.sleep(0.3)
        for i in range(12):
            engine.mark_stimulus(5 if i % 3 == 0 else 9)
            time.sleep(0.3)
        time.sleep(1.0)
        acc.update()
        erp = acc.get_erp_data()
        assert erp["n_target"] == 4 and erp["n_nontarget"] == 8
        t = np.array(erp["t_ms"])
        diff = np.array(erp["target"]) - np.array(erp["nontarget"])
        win = (t >= 250) & (t <= 500)
        assert diff[win].mean() > 3.0
        assert 250 <= t[int(np.argmax(diff))] <= 400
    finally:
        engine.stop()


def test_lsl_loopback_with_markers():
    """Sender and receiver on the same machine: EEG + marker streams."""
    pylsl = pytest.importorskip("pylsl")
    from neurolock.monitor_core import LSLSource, MARKER_STREAM_TYPE

    tag = f"soude_test_{time.time_ns()}"
    eeg_out = pylsl.StreamOutlet(pylsl.StreamInfo(tag, "EEG", 15, SAMPLE_RATE, "float32", tag + "_eeg"))
    mk_out = pylsl.StreamOutlet(pylsl.StreamInfo(tag + "_mk", MARKER_STREAM_TYPE, 1, 0, "string", tag + "_mk"))
    eeg_info = pylsl.resolve_byprop("name", tag, timeout=5.0)
    mk_info = pylsl.resolve_byprop("name", tag + "_mk", timeout=5.0)
    if not eeg_info or not mk_info:
        pytest.skip("LSL streams not resolvable on this machine")

    src = LSLSource(eeg_info[0], mk_info[0])
    src.start()
    try:
        time.sleep(1.0)                                  # inlets connect
        t0 = pylsl.local_clock()
        for k in range(3 * SAMPLE_RATE // 4):            # 3 s, chunks of 4
            now = t0 + k * 4 / SAMPLE_RATE
            while pylsl.local_clock() < now:
                time.sleep(0.001)
            chunk = [[float(k)] * 15 for _ in range(4)]
            eeg_out.push_chunk(chunk, now)
            if k == SAMPLE_RATE // 4:                    # at 1 s
                mk_out.push_sample([encode_marker(3, True)], now)
        time.sleep(1.0)
        st = src.status()
        assert st["connected"] and st["error"] is None
        assert src.total_written >= 2 * SAMPLE_RATE
        markers = src.new_markers()
        assert len(markers) == 1 and markers[0].image_id == 3 and markers[0].is_target
        row = src.read(markers[0].sample_index, 1)
        assert row is not None and abs(row[0, 0] - SAMPLE_RATE // 4) <= 1   # marker ↔ sample
    finally:
        src.stop()
