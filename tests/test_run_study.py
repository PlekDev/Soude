"""
tests/test_run_study.py — análisis completo con un solo comando
(analysis/run_study.py): ensayo con una cohorte simulada pequeña, inventario
frente al protocolo y separación casco / simulador.
"""
import csv
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_study import inventory, run_study, scan_sessions  # noqa: E402
from simulate_cohort import run_cohort  # noqa: E402

from neurolock.identity import BackgroundSet  # noqa: E402
from neurolock.session_schema import find_sessions  # noqa: E402


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root = tmp_path_factory.mktemp("cohort")
    run_cohort(6, root, seed=11, defect_rate=0.0, n_genuine=1, verbose=False)
    return root


def _set_device(root: Path, subject: str, device: str) -> None:
    for d in find_sessions(root, subject_id=subject):
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        meta["device"]["type"] = device
        (d / "session.json").write_text(json.dumps(meta), encoding="utf-8")


def test_dry_run_end_to_end(cohort, tmp_path):
    out = tmp_path / "run"
    ctx = run_study(cohort, out, n_boot=50, sensitivity=False, headset_only=False,
                    command="test")
    for f in ("summary.md", "inventory.md", "inventory.csv", "manifest.csv", "run.json",
              "eval/report.md", "eval/metrics.json", "eval/attempts.csv",
              "figures/captions.md", *(f"figures/{n}.{e}" for n in
                                       ("fig1_erp", "fig2_h1", "fig3_operating",
                                        "fig4_decision_time") for e in ("pdf", "png", "csv"))):
        assert (out / f).exists(), f
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("> **SIMULATED DATA.**")
    assert "**H1**" in summary and "**H2**" in summary and "deviation**" not in summary
    # manifest: every file of every block, nothing else
    n_files = sum(1 for d in find_sessions(cohort) for p in d.rglob("*") if p.is_file())
    with open(out / "manifest.csv", encoding="utf-8") as f:
        assert sum(1 for _ in csv.DictReader(f)) == n_files
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["simulated"] and len(run["dataset_hash"]) == 64
    # one genuine block per session where the protocol asks for two
    assert ctx["deviations"] and all("genuine 1/2" in d for d in ctx["deviations"])
    assert ctx["background"]["participants"] == 6
    # Fig. 2 plots exactly the participants of the H1 test
    with open(out / "figures" / "fig2_h1.csv", encoding="utf-8") as f:
        assert sum(1 for _ in csv.DictReader(f)) == ctx["result"]["h1"]["n"]
    assert "SIMULATED" in (out / "figures" / "captions.md").read_text(encoding="utf-8").upper()


def test_real_mode_leaves_out_the_simulator(cohort, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="--simulate"):
        run_study(cohort, out, n_boot=0, sensitivity=False, headset_only=True)
    assert not out.exists()                     # nothing written for a refused run


def test_headset_sessions_are_told_apart(cohort, tmp_path):
    root = tmp_path / "logs"
    shutil.copytree(cohort, root)
    _set_device(root, "SIM01", "RealUnicorn")
    _set_device(root, "SIM02", "MockUnicorn")
    blocks = scan_sessions(root, headset_only=True)
    used = {b["subject"] for b in blocks if not b["excluded"]}
    assert used == {"SIM01"}
    assert {b["excluded"] for b in blocks if b["subject"] == "SIM02"} == {"not headset (MockUnicorn)"}
    # the product background set never takes simulator sessions unless asked
    assert set(BackgroundSet.from_sessions(root).blocks) == {"SIM01"}
    assert len(BackgroundSet.from_sessions(root, include_simulated=True).blocks) == 6


def _block(subject, session, kind, day, verdict="OK"):
    t = datetime(2027, 1, 1, 9, tzinfo=timezone.utc) + timedelta(days=day)
    return {"path": Path("x"), "subject": subject, "session": session, "block_type": kind,
            "started_at": t, "verdict": verdict, "decision": "", "device": "RealUnicorn",
            "excluded": ""}


def test_inventory_flags_protocol_deviations(tmp_path):
    blocks = ([_block("P01", 1, "enrollment", 0) for _ in range(5)]
              + [_block("P01", 1, "genuine", 0)]                       # wrong session
              + [_block("P01", 2, "genuine", 20), _block("P01", 2, "genuine", 20),
                 _block("P01", 2, "impostor_naive", 20)]               # 20 days after S1
              + [_block("P01", 3, "genuine", 27, verdict="ABORT")])    # S3 incomplete
    inv, dev = inventory(tmp_path, blocks)
    assert inv[0]["S1_complete"] and inv[0]["S2_complete"] and not inv[0]["complete"]
    assert inv[0]["S3_failed_gate"] == 1
    text = "\n".join(dev)
    assert "S1: genuine blocks are not part of this session" in text
    assert "S2: 20.0 days after S1" in text
    assert "S3: incomplete" in text
