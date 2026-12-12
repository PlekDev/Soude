"""
tests/test_session_schema.py — esquema de sesión (plan EMBC §5.1).

Criterio: una sesión se reanaliza completa desde session.json, markers.csv
y epochs.npz, sin información externa — también K y B, reconstruyendo la
plantilla desde las sesiones de enrolamiento guardadas.
"""
import json

import pytest

from neurolock.biometrics import enroll
from neurolock.data_logger import SessionLogger
from neurolock.session_schema import (
    enrollment_block, load_session, reanalyze, validate,
)
from neurolock.signal_processing import BASELINE_SAMPLES, EPOCH_SAMPLES, AuthenticationPipeline
from neurolock.stimulus_runner import ParadigmConfig
from synth_session import TARGETS, synth_records as _records

def _save(tmp_path, block_type, recs, template=None, session_number=1):
    pipe = AuthenticationPipeline(None, target_ids=TARGETS, template=template, b_veto=False)
    pipe.ingest_raw(recs)
    result = None if block_type == "enrollment" else pipe.evaluate()
    log = SessionLogger("P01", session_number, block_type, log_dir=tmp_path)
    log.save(pipe, ParadigmConfig(), result=result)
    return log.session_dir, result


def test_logger_validates_identity_up_front():
    with pytest.raises(ValueError):
        SessionLogger("Juan Pérez", 1, "genuine")          # not a pseudonym
    with pytest.raises(ValueError):
        SessionLogger("P01", 4, "genuine")
    with pytest.raises(ValueError):
        SessionLogger("P01", 1, "impostor")                # old label, not in schema


def test_session_files_and_schema(tmp_path):
    d, result = _save(tmp_path, "genuine", _records(1))
    assert {p.name for p in d.iterdir()} == {"session.json", "markers.csv", "epochs.npz", "summary.txt"}
    meta, rows, raws = load_session(d)
    assert meta["subject_id"] == "P01" and meta["block_type"] == "genuine"
    assert meta["software"]["git_commit"] and meta["paradigm"]["target_repeats"] == 5
    assert meta["result"]["decision"] == result.decision
    assert len(rows) == 100 and len(raws) == 100
    assert next(iter(raws.values())).shape == (BASELINE_SAMPLES + EPOCH_SAMPLES, 8)   # pre-stimulus kept


def test_validate_rejects_inconsistent_meta(tmp_path):
    d, _ = _save(tmp_path, "genuine", _records(2))
    meta = json.loads((d / "session.json").read_text())
    for key, value in [("block_type", "impostor"), ("session_number", 0), ("subject_id", "a b")]:
        bad = dict(meta, **{key: value})
        with pytest.raises(ValueError):
            validate(bad)
    bad = dict(meta, block_type="enrollment")               # enrollment with a decision
    with pytest.raises(ValueError):
        validate(bad)
    bad = {k: v for k, v in meta.items() if k != "software"}
    with pytest.raises(ValueError):
        validate(bad)


def test_reanalysis_baseline_is_identical(tmp_path):
    d, live = _save(tmp_path, "genuine", _records(3))
    again = reanalyze(d)
    assert again.decision == live.decision and again.method == "baseline"
    assert again.delta_uv == live.delta_uv and again.pre_sigma_uv == live.pre_sigma_uv
    assert (again.n_target, again.n_nontarget, again.n_rejected) == \
           (live.n_target, live.n_nontarget, live.n_rejected)


def test_reanalysis_k_and_b_from_saved_enrollment(tmp_path):
    """Template rebuilt only from logged S1 blocks reproduces K and B exactly."""
    s1 = [_save(tmp_path, "enrollment", _records(10 + i))[0] for i in range(3)]
    live_tpl = enroll([enrollment_block(d) for d in s1], "P01", TARGETS).template
    d, live = _save(tmp_path, "genuine", _records(20), template=live_tpl, session_number=2)

    meta, _, _ = load_session(d)
    assert meta["template"]["subject_id"] == "P01" and meta["decision_params"]["uses_template"]

    rebuilt = enroll([enrollment_block(x) for x in s1], "P01", TARGETS).template
    again = reanalyze(d, template=rebuilt)
    assert again.decision == live.decision and again.sprt_state == live.sprt_state
    assert again.log_lr == live.log_lr and again.b_score == live.b_score


def test_enrollment_block_has_no_decision(tmp_path):
    d, _ = _save(tmp_path, "enrollment", _records(4))
    meta, _, _ = load_session(d)
    assert meta["result"]["decision"] == "NONE"
    with pytest.raises(ValueError):
        reanalyze(d)


def test_processing_change_is_detected(tmp_path):
    d, _ = _save(tmp_path, "genuine", _records(5))
    meta = json.loads((d / "session.json").read_text())
    meta["processing"]["pre_samples"] = 50
    (d / "session.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="processing"):
        reanalyze(d)


def test_impostor_id(tmp_path):
    with pytest.raises(ValueError):
        SessionLogger("P01", 2, "genuine", impostor_id="P02")          # only impostor blocks
    with pytest.raises(ValueError):
        SessionLogger("P01", 2, "impostor_naive", impostor_id="P01")   # not the claimed subject
    with pytest.raises(ValueError):
        SessionLogger("P01", 2, "impostor_naive", impostor_id="Ana López")
    pipe = AuthenticationPipeline(None, target_ids=TARGETS, b_veto=False)
    pipe.ingest_raw(_records(30))
    log = SessionLogger("P01", 2, "impostor_naive", log_dir=tmp_path, impostor_id="P07")
    log.save(pipe, ParadigmConfig(), result=pipe.evaluate())
    meta, _, _ = load_session(log.session_dir)
    assert meta["subject_id"] == "P01" and meta["impostor_id"] == "P07"
    for bad in ({"impostor_id": "P01"}, {"block_type": "genuine"}):
        with pytest.raises(ValueError):
            validate(dict(meta, **bad))
    legacy = {k: v for k, v in meta.items() if k != "impostor_id"}   # older sessions
    validate(legacy)
