"""
tests/test_monitor_core.py — núcleo del Signal Monitor (sin Qt).
"""
import time

import numpy as np
import pytest

from neurolock.hardware import N_CHANNELS, SAMPLE_RATE
from neurolock.devices import MockUnicorn
from neurolock.brain_engine import BrainEngine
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


# ── Grabación continua (botón REC del monitor) ────────────────────────────────
class _FakeSource:
    """Fuente determinista: un _SampleRing alimentado a mano."""
    name = "fake"

    def __init__(self, seconds=10, stamps=True):
        from neurolock.monitor_core import _SampleRing
        self._ring = _SampleRing(seconds=seconds)
        self._stamps = stamps
        self.buffer_samples = self._ring.size
        self.t = 0

    def push(self, n):
        rows = np.arange(self.t, self.t + n, dtype=float)[:, None] * np.ones(8)
        self._ring.write(rows, 1000.0 + np.arange(self.t, self.t + n) / 250)
        self.t += n

    @property
    def total_written(self):
        return self._ring.total

    def read(self, s, n):
        return self._ring.read(s, n)

    def read_stamps(self, s, n):
        return self._ring.read_stamps(s, n) if self._stamps else None


def test_recorder_continuous_markers_and_stamps(tmp_path):
    import csv
    import json
    from neurolock.monitor_core import MonitorMarker, SignalRecorder
    src = _FakeSource()
    src.push(500)                                    # before REC: not recorded
    rec = SignalRecorder(src, "P01 rest/eyes", root=tmp_path)
    for _ in range(10):
        src.push(25)
        rec.poll()
    rec.add_markers([MonitorMarker(600, 7, True), MonitorMarker(100, 1, False)])  # 2nd predates REC
    out = rec.stop()
    assert out.name.endswith("_P01_rest_eyes")       # label sanitised
    z = np.load(out / "recording.npz")
    assert z["eeg"].shape == (250, 8) and int(z["first_sample_index"]) == 500
    assert np.array_equal(z["eeg"][:, 0], np.arange(500, 750))      # contiguous, no repeats
    assert np.allclose(z["lsl_timestamps"], 1000 + np.arange(500, 750) / 250)
    assert list(z["marker_sample_index"]) == [600] and bool(z["marker_is_target"][0])
    rows = list(csv.DictReader(open(out / "eeg.csv")))
    assert len(rows) == 250 and rows[100]["stimulus"] == "7" and rows[100]["is_target"] == "1"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["kind"] == "monitor_recording" and meta["lost_samples"] == 0
    assert meta["duration_s"] == 1.0 and meta["n_markers"] == 1


def test_recorder_counts_lost_samples_instead_of_inventing(tmp_path):
    from neurolock.monitor_core import SignalRecorder
    src = _FakeSource(seconds=4, stamps=False)      # 1000-sample ring
    rec = SignalRecorder(src, root=tmp_path)
    src.push(200)
    rec.poll()
    src.push(3000)                                   # monitor stalled > buffer
    rec.poll()
    out = rec.stop()
    z = np.load(out / "recording.npz")
    assert rec.lost_samples > 0
    assert len(z["eeg"]) + rec.lost_samples == 3200
    assert np.array_equal(z["eeg"][:, 0], z["sample_index"])        # every row knows its index
    assert "lsl_timestamps" not in z.files


def test_recorder_with_local_engine(tmp_path):
    import time
    from neurolock.devices import MockUnicorn
    from neurolock.brain_engine import BrainEngine
    from neurolock.monitor_core import LocalSource, SignalRecorder
    engine = BrainEngine(device=MockUnicorn())
    engine.start()
    try:
        engine.wait_for_signal(0.5)
        src = LocalSource(engine)
        rec = SignalRecorder(src, root=tmp_path)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0:
            time.sleep(0.07)
            rec.poll()
        out = rec.stop()
    finally:
        engine.stop()
    z = np.load(out / "recording.npz")
    assert 200 <= len(z["eeg"]) <= 320 and np.all(np.diff(z["sample_index"]) == 1)
