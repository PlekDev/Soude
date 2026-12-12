"""
tests/test_quality.py — compuerta de calidad (plan EMBC §5.2).

Criterio: ruido, canal desconectado y marcadores desalineados activan la
regla correcta; una sesión limpia (con el jitter normal del marcado) pasa.
"""
import numpy as np
import pytest

from neurolock.brain_engine import SAMPLE_RATE
from neurolock.data_logger import SessionLogger
from neurolock.quality import ABORT, OK, RETRY, assess
from neurolock.session_schema import enrollment_block, load_session, reanalyze, reassess
from neurolock.signal_processing import AuthenticationPipeline
from neurolock.stimulus_runner import ParadigmConfig
from synth_session import TARGETS, synth_records

N = 100          # stimuli per block with the default paradigm
PZ, C3 = 4, 1


def _gate(recs, expected=N):
    pipe = AuthenticationPipeline(None, target_ids=TARGETS)
    pipe.ingest_raw(recs)
    return assess(pipe.get_records(), expected)


def _jitter(recs, sd_s, seed=0):
    rng = np.random.default_rng(seed)
    for r in recs:
        r["timestamp"] = r["marker"].timestamp + rng.normal(0, sd_s)
    return recs


def test_clean_session_passes_with_normal_jitter():
    q = _gate(_jitter(synth_records(1), 0.004))          # ~ what the simulator measures
    assert q.verdict == OK, q.reasons
    assert q.sync["evaluated"] and abs(q.sync["rate_hz"] - SAMPLE_RATE) < 1
    assert all(c["state"] == "OK" for c in q.channels)


def test_transient_noise_bursts_retry():
    """Artifacts in most epochs (movement, blinks): repeat the attempt."""
    recs = synth_records(2)
    t = np.arange(recs[0]["raw"].shape[0])
    burst = 150 * np.exp(-0.5 * ((t - 120) / 6) ** 2)      # brief, 150 µV
    for r in recs[: int(0.6 * N)]:
        r["raw"] = r["raw"] + burst[:, None]
    q = _gate(recs)
    assert q.verdict == RETRY, q.reasons
    assert any("epochs rejected" in s for s in q.reasons)
    assert all(c["state"] == "OK" for c in q.channels)    # not mistaken for a bad electrode


def test_disconnected_channel_aborts():
    recs = synth_records(3)
    for r in recs:
        r["raw"][:, PZ] = 2e5                                # electrode off: flat line
    q = _gate(recs)
    assert q.verdict == ABORT
    assert any("Pz flat" in s for s in q.reasons)


def test_persistently_noisy_channel_aborts():
    recs = synth_records(4)
    rng = np.random.default_rng(0)
    for r in recs:
        r["raw"][:, C3] += rng.normal(0, 300, len(r["raw"]))  # bad contact
    q = _gate(recs)
    assert q.verdict == ABORT                                 # ABORT wins over the RETRY it also causes
    assert any("C3 persistently noisy" in s for s in q.reasons)


def test_single_misaligned_marker_aborts():
    recs = _jitter(synth_records(5), 0.004)
    recs[40]["timestamp"] += 0.100                           # marked 100 ms late
    q = _gate(recs)
    assert q.verdict == ABORT
    assert q.sync["worst_marker"] == 40
    assert any("misalignment" in s for s in q.reasons)


def test_marker_stream_jump_aborts():
    """Half of the markers shifted 100 ms against the samples (e.g. a stall)."""
    recs = synth_records(6)
    for r in recs[50:]:
        r["timestamp"] = r["marker"].timestamp + 0.100
    assert _gate(recs).verdict == ABORT


def test_dropped_samples_abort():
    recs = synth_records(7)
    for r in recs:                                           # 3 % of samples lost
        r["buffer_index"] = r["marker"].buffer_index * 0.97
    q = _gate(recs)
    assert q.verdict == ABORT and any("sample rate" in s for s in q.reasons)


def test_missing_stimuli_abort():
    q = _gate(synth_records(8)[:-3])
    assert q.verdict == ABORT and any("97/100 stimuli" in s for s in q.reasons)


def test_too_few_target_epochs_retry():
    recs = synth_records(9)
    kept = 0
    for r in recs:
        if r["is_target"]:
            kept += 1
            if kept > 4:
                r["raw"] = None                              # e.g. buffer overrun
    q = _gate(recs)
    assert q.verdict == RETRY and any("target epochs < 5" in s for s in q.reasons)


def test_pipeline_logs_and_reanalyses_the_gate(tmp_path):
    recs = synth_records(10)
    for r in recs:
        r["raw"][:, PZ] = 2e5
    pipe = AuthenticationPipeline(None, target_ids=TARGETS)
    pipe.ingest_raw(recs)
    result = pipe.evaluate(expected_markers=N)
    assert result.decision == ABORT and not result.granted and "Pz flat" in result.message

    log = SessionLogger("P01", 2, "genuine", log_dir=tmp_path)
    log.save(pipe, ParadigmConfig(), result=result)
    meta, _, _ = load_session(log.session_dir)
    assert meta["quality"]["verdict"] == ABORT and meta["result"]["decision"] == ABORT
    assert meta["processing"]["quality_rules"]["sync_tol_s"] == pytest.approx(0.02)
    assert reassess(log.session_dir).verdict == ABORT
    assert reanalyze(log.session_dir).decision == ABORT


def test_enrollment_block_failing_gate_is_not_usable(tmp_path):
    recs = synth_records(11)
    for r in recs:
        r["raw"][:, PZ] = 2e5
    pipe = AuthenticationPipeline(None, target_ids=TARGETS)
    pipe.ingest_raw(recs)
    log = SessionLogger("P01", 1, "enrollment", log_dir=tmp_path)
    log.save(pipe, ParadigmConfig())
    block = enrollment_block(log.session_dir)
    assert block.quality_problem() and "Pz flat" in block.quality_problem()
