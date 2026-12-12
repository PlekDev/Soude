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


def enroll(root, subj="P001", t=T0, n=4):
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
    assert study.get_plan(tmp_path, "P001", 1).order == ["enrollment"] * 4


def test_wrong_block_type_and_session_order(tmp_path):
    assert study.check_new_block(tmp_path, "P001", 1, "genuine", T0).errors
    assert study.check_new_block(tmp_path, "P001", 2, "enrollment", T0).errors
    c = study.check_new_block(tmp_path, "P001", 2, "genuine", T0)
    assert c.ok and any("no S1" in w for w in c.warnings)          # warned, not blocked
    assert study.check_new_block(tmp_path, "P001", 1, "enrollment", T0).ok


def test_incomplete_enrollment_blocks_authentication(tmp_path):
    enroll(tmp_path, n=3)
    add(tmp_path, "P001", 1, "enrollment", T0 + timedelta(minutes=8), verdict="RETRY")
    c = study.check_new_block(tmp_path, "P001", 2, "genuine", T0 + timedelta(days=2))
    assert c.ok and any("incomplete" in w for w in c.warnings)


def test_session_gap(tmp_path):
    enroll(tmp_path)
    soon = study.check_new_block(tmp_path, "P001", 2, "genuine", T0 + timedelta(hours=5))
    assert soon.ok and any("24 h" in w for w in soon.warnings)
    c = study.check_new_block(tmp_path, "P001", 2, "genuine", T0 + timedelta(days=3))
    assert c.ok and not c.warnings
    late = study.check_new_block(tmp_path, "P001", 2, "genuine", T0 + timedelta(days=20))
    assert late.ok and any("14" in w for w in late.warnings)       # deviation, not blocked


def test_session_full_later_session_and_failed_blocks(tmp_path):
    enroll(tmp_path)
    full = study.check_new_block(tmp_path, "P001", 1, "enrollment", T0)
    assert full.ok and any("already has" in w for w in full.warnings)
    t2 = T0 + timedelta(days=3)
    add(tmp_path, "P001", 2, "genuine", t2)
    add(tmp_path, "P001", 2, "genuine", t2 + timedelta(minutes=2), verdict="ABORT")
    add(tmp_path, "P001", 2, "genuine", t2 + timedelta(minutes=4), verdict="RETRY")
    c = study.check_new_block(tmp_path, "P001", 2, "genuine", t2 + timedelta(minutes=6))
    assert c.ok and any("quality gate" in w for w in c.warnings)
    add(tmp_path, "P001", 3, "genuine", T0 + timedelta(days=7))
    late = study.check_new_block(tmp_path, "P001", 2, "genuine", T0 + timedelta(days=7))
    assert late.ok and any("S3 recorded" in w for w in late.warnings)


def test_next_block_follows_plan_and_repeats_failures(tmp_path):
    enroll(tmp_path)
    plan = study.get_plan(tmp_path, "P001", 2, PW)
    plan.order = ["impostor_naive", "genuine", "genuine"]          # fixed order for the test
    (tmp_path / "P001" / "S2" / "plan.json").write_text(json.dumps(plan.__dict__))
    t2 = T0 + timedelta(days=3)
    assert study.session_status(tmp_path, "P001", 2).next_block(plan) == "impostor_naive"
    w = study.check_new_block(tmp_path, "P001", 2, "genuine", t2).warnings
    assert any("randomized plan" in x for x in w)                   # out of order: warned
    add(tmp_path, "P001", 2, "impostor_naive", t2, verdict="ABORT")
    assert study.session_status(tmp_path, "P001", 2).next_block(plan) == "impostor_naive"
    add(tmp_path, "P001", 2, "impostor_naive", t2 + timedelta(minutes=2))
    st = study.session_status(tmp_path, "P001", 2)
    assert st.next_block(plan) == "genuine" and st.remaining() == {"genuine": 2,
                                                                   "impostor_naive": 0}
    assert study.check_new_block(tmp_path, "P001", 2, "genuine",
                                 t2 + timedelta(minutes=4)).warnings == []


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
