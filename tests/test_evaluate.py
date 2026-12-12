"""
tests/test_evaluate.py — marco de evaluación (plan EMBC §4, §5.5).

Bootstrap con resultado conocido, ROC, pesos de los pares T2, y un ensayo de
punta a punta con una cohorte simulada pequeña (S1 → S2/S3, sin fuga).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from evaluate import bootstrap, compute_metrics, evaluate, h1_test, roc  # noqa: E402
from simulate_cohort import run_cohort  # noqa: E402


def _att(kind, claimed, accept, attacker=None):
    return {"kind": kind, "claimed": claimed, "attacker": attacker or (claimed if kind != "T1" else ""),
            "fta": False, "baseline_accept": accept, "k_accept": accept, "kb_accept": accept,
            "decision_time_s": 10.0}


def test_bootstrap_known_constant_rate():
    # every participant: 4 of 5 genuine accepted → FRR is 20 % in every resample
    rows = [_att("genuine", f"P{i}", j < 4) for i in range(20) for j in range(5)]
    m = compute_metrics(rows)
    assert m["K/FRR"] == pytest.approx(0.2) and m["n/genuine"] == 100
    lo, hi = bootstrap(rows, n_boot=200)["K/FRR"]
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.2)


def test_bootstrap_heterogeneous_participants():
    # half the participants never rejected, half rejected 40 % → true FRR 20 %
    rows = [_att("genuine", f"P{i}", (i < 10) or j < 3) for i in range(20) for j in range(5)]
    lo, hi = bootstrap(rows, n_boot=500, seed=1)["K/FRR"]
    assert lo < 0.2 < hi and hi - lo > 0.05            # participant variability → width


def test_t2_pairs_are_weighted_by_both_participants():
    rows = [_att("T2", "A", True, "B"), _att("T2", "A", False, "C")]
    assert compute_metrics(rows)["K/FAR_T2"] == 0.5
    # resample with B twice and C absent: only the A–B pair counts
    assert compute_metrics(rows, {"A": 1, "B": 2, "C": 0})["K/FAR_T2"] == 1.0
    # claimed identity absent: no T2 attempts at all
    assert np.isnan(compute_metrics(rows, {"A": 0, "B": 1, "C": 1})["K/FAR_T2"])


def test_t1_weighted_by_recorded_impostor():
    rows = [_att("T1", "A", True, "X"), _att("T1", "A", False)]      # 2nd: impostor unknown
    assert compute_metrics(rows)["K/FAR_T1"] == 0.5
    assert compute_metrics(rows, {"A": 1, "X": 0})["K/FAR_T1"] == 0.0   # X not drawn
    assert compute_metrics(rows, {"A": 1, "X": 3})["K/FAR_T1"] == 0.75


def test_h1_and_h2_known():
    rows = []
    for i in range(10):
        rows += [dict(_att("genuine", f"P{i}", True), delta_uv=3.0 + 0.1 * i),
                 dict(_att("T1", f"P{i}", False, f"X{i}"), delta_uv=0.1 * i)]
    h1 = h1_test(rows)
    assert h1["n"] == 10 and h1["median_difference_uv"] == pytest.approx(3.0) and h1["p"] < 0.01
    t2 = [dict(_att("T2", "A", True, "B"), k_accept=False), _att("T2", "A", True, "C")]
    m = compute_metrics(t2)
    assert m["baseline/FAR_T2"] == 1.0 and m["K/dFAR_T2_vs_baseline"] == pytest.approx(0.5)


def test_roc_known_cases():
    r = roc(np.array([2.0, 3.0, 4.0]), np.array([-1.0, 0.0, 1.0]))
    assert r["auc"] == 1.0 and r["eer"] == 0.0
    same = np.linspace(0, 1, 50)
    assert roc(same, same)["auc"] == pytest.approx(0.5)


def test_end_to_end_simulated_cohort(tmp_path):
    root, out = tmp_path / "cohort", tmp_path / "eval"
    truth = run_cohort(3, root, seed=3, defect_rate=0.0, n_genuine=1, verbose=False)
    assert len(truth["participants"]) == 3
    res = evaluate(root, out, n_boot=50, sensitivity=False)
    m = res["metrics"]
    # 3 participants × S2,S3 × 1 genuine block; T1 one per session; T2 = genuine × 2 others
    assert (m["n/genuine"], m["n/T1"], m["n/T2"]) == (6, 6, 12)
    assert m["FTA"] == 0.0 and res["simulated"]
    import csv
    t1 = [r for r in csv.DictReader(open(out / "attempts.csv")) if r["kind"] == "T1"]
    # protocol §4.3: the participant sits their own naive-impostor block
    assert t1 and all(r["attacker"] == "" for r in t1)
    # the amplitude rule cannot tell an informed impostor from the owner: same blocks
    assert res["roc"]["baseline/T2"]["auc"] == pytest.approx(0.5)
    # templates only from S1: each used the protocol's enrollment blocks
    from neurolock.study import ENROLL_BLOCKS
    assert all(t["used"] == ENROLL_BLOCKS for t in res["templates"].values())
    for f in ("report.md", "attempts.csv", "metrics.json", "roc_T2.png"):
        assert (out / f).exists()
    assert "SIMULATED DATA" in (out / "report.md").read_text()


def test_no_template_no_attempts(tmp_path):
    root = tmp_path / "cohort"
    run_cohort(2, root, seed=4, defect_rate=1.0, n_genuine=1, verbose=False)   # every block defective
    with pytest.raises(SystemExit, match="No scorable attempts"):
        evaluate(root, tmp_path / "eval", n_boot=0, sensitivity=False)


def test_transactions_two_attempts():
    """Genuine rejected only if every attempt is; impostor accepted if any is;
    FTA only if all attempts are FTA; at most MAX_ATTEMPTS per session."""
    from evaluate import transactions

    def r(kind, claimed, attacker, session, block, acc, fta=False):
        return {"kind": kind, "claimed": claimed, "attacker": attacker, "session": session,
                "block": block, "fta": fta, "baseline_accept": acc, "k_accept": acc,
                "kb_accept": acc, "kid_accept": None if fta else acc}
    rows = [r("genuine", "A", "A", 2, "a1", False), r("genuine", "A", "A", 2, "a2", True),
            r("genuine", "A", "A", 3, "a3", False), r("genuine", "A", "A", 3, "a4", False),
            r("genuine", "A", "A", 3, "a5", True),                       # 3rd attempt ignored
            r("genuine", "B", "B", 2, "b1", None, fta=True), r("genuine", "B", "B", 2, "b2", None, fta=True),
            r("T2", "A", "B", 2, "c1", False), r("T2", "A", "B", 2, "c2", True)]
    tx = {(t["kind"], t["claimed"], t["session"]): t for t in transactions(rows)}
    assert tx[("genuine", "A", 2)]["kid_accept"] is True
    assert tx[("genuine", "A", 3)]["kid_accept"] is False and tx[("genuine", "A", 3)]["n_attempts"] == 2
    assert tx[("genuine", "B", 2)]["fta"] and tx[("genuine", "B", 2)]["kid_accept"] is None
    assert tx[("T2", "A", 2)]["k_accept"] is True
