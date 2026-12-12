"""tests/test_study.py — protocolo del estudio: plan, estado y validación."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from neurolock import study

T0 = datetime(2027, 1, 10, 10, 0, tzinfo=timezone.utc)
PW = [3, 11, 17]


def add(root, subj, s, kind, when, verdict="OK"):
    d = root / subj / f"S{s}" / f"{when:%Y%m%d_%H%M%S}_{kind}"
    d.mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({
        "subject_id": subj, "session_number": s, "block_type": kind,
        "started_at": when.isoformat(), "quality": {"verdict": verdict},
        "result": {"decision": "NONE" if kind == "enrollment" else "ACCEPT"}}))


def enroll(root, subj="P001", t=T0, n=study.ENROLL_BLOCKS):
    for i in range(n):
        add(root, subj, 1, "enrollment", t + timedelta(minutes=2 * i))


def test_plan_is_drawn_once_and_follows_protocol(tmp_path):
    p = study.get_plan(tmp_path, "P001", 2, PW)
    assert sorted(p.order) == ["genuine", "genuine", "impostor_naive"]
    assert p.naive_condition in ("other3", "none")
    if p.naive_condition == "other3":
        assert len(p.naive_symbols) == 3 and not set(p.naive_symbols) & set(PW)
    again = study.get_plan(tmp_path, "P001", 2)               # loaded, no password needed
    assert again.order == p.order and again.naive_symbols == p.naive_symbols
    assert study.get_plan(tmp_path, "P001", 1).order == ["enrollment"] * study.ENROLL_BLOCKS


def test_next_block_follows_plan_and_repeats_failures(tmp_path):
    enroll(tmp_path)
    plan = study.get_plan(tmp_path, "P001", 2, PW)
    plan.order = ["impostor_naive", "genuine", "genuine"]          # fixed order for the test
    (tmp_path / "P001" / "S2" / "plan.json").write_text(json.dumps(plan.__dict__))
    t2 = T0 + timedelta(days=3)
    assert study.session_status(tmp_path, "P001", 2).next_block(plan) == "impostor_naive"
    add(tmp_path, "P001", 2, "impostor_naive", t2, verdict="ABORT")
    assert study.session_status(tmp_path, "P001", 2).next_block(plan) == "impostor_naive"
    add(tmp_path, "P001", 2, "impostor_naive", t2 + timedelta(minutes=2))
    st = study.session_status(tmp_path, "P001", 2)
    assert st.next_block(plan) == "genuine" and st.remaining() == {"genuine": 2,
                                                                   "impostor_naive": 0}


def test_overview_incidents_and_sheet(tmp_path):
    enroll(tmp_path)
    enroll(tmp_path, "P002", T0 - timedelta(days=20))
    rows = {r["subject"]: r for r in study.overview(tmp_path, now=T0 + timedelta(days=2))}
    assert rows["P001"]["next_session"] == 2 and rows["P001"]["status"] == "due now"
    assert rows["P002"]["status"] == "overdue"
    study.add_incident(tmp_path, "P001", 1, "reajuste   de Pz")
    assert study.incidents(tmp_path, "P001", 1)[0]["note"] == "reajuste de Pz"
    with pytest.raises(ValueError):
        study.add_incident(tmp_path, "P001", 1, "  ")
    sheet = study.session_sheet(tmp_path, "P001", 1)
    assert "P001 S1" in sheet and "complete" in sheet and "reajuste de Pz" in sheet


def test_no_validation_any_block_can_be_recorded(tmp_path):
    """The study module never blocks: S2 without S1, same-day sessions and
    extra blocks are simply recorded and reported."""
    add(tmp_path, "P001", 2, "genuine", T0)                          # no S1 at all
    add(tmp_path, "P001", 2, "genuine", T0 + timedelta(minutes=2))
    add(tmp_path, "P001", 2, "genuine", T0 + timedelta(minutes=4))   # one more than needed
    st = study.session_status(tmp_path, "P001", 2)
    assert len(st.blocks) == 3 and st.remaining()["genuine"] == 0
    assert not hasattr(study, "check_new_block")
