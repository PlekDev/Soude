"""
tests/test_identity_experiment.py — variantes de identidad frente a T2.

Lo que se comprueba es el MONTAJE (sin fuga, mismos intentos que la
evaluación), no qué variante gana: eso depende de los datos.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import identity_experiment as ie  # noqa: E402
from evaluate import evaluate  # noqa: E402
from simulate_cohort import run_cohort  # noqa: E402


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root = tmp_path_factory.mktemp("cohort")
    run_cohort(4, root, seed=5, defect_rate=0.0, n_genuine=1, verbose=False)
    return root


def test_k_matches_the_evaluation(cohort, tmp_path):
    """The experiment's K is the evaluation's K: same attempts, same decisions."""
    ev = evaluate(cohort, tmp_path / "ev", n_boot=0, sensitivity=False)["metrics"]
    ex = ie.run(cohort, tmp_path / "ex", n_boot=0)["metrics"]
    for key in ("n/genuine", "n/T1", "n/T2", "K/FRR", "K/FAR_T1", "K/FAR_T2"):
        assert ex[key] == pytest.approx(ev[key]), key


def test_attacker_excluded_from_background_and_threshold(monkeypatch):
    rng = np.random.default_rng(0)

    def blk(shift):
        b = ie.Block.__new__(ie.Block)
        b.X = rng.normal(shift, 1, (40, 16))
        b.t = np.r_[np.ones(8, bool), np.zeros(32, bool)]
        return b

    from neurolock.identity import BackgroundSet
    s1 = {s: [blk(k), blk(k), blk(k)] for k, s in enumerate("ABCD")}
    m = ie.Models(s1)
    seen = []
    orig = BackgroundSet.targets
    monkeypatch.setattr(BackgroundSet, "targets",
                        lambda self, exclude=(): (seen.append(set(exclude)),
                                                  orig(self, exclude))[1])
    m.get("ID", "A", exclude={"C"})
    # every background used for A's model and threshold left out A and the attacker C
    assert seen and all({"A", "C"} <= ex for ex in seen)
    bg = BackgroundSet({s: [b.X[b.t] for b in bl] for s, bl in s1.items()})
    assert orig(bg, {"A", "C"}).shape[0] == 2 * 3 * 8                # B and D targets only


def test_thresholds_use_s1_only(cohort):
    """Models (and their thresholds) are built from S1 enrollment blocks
    alone: no S2/S3 data can reach a threshold."""
    from evaluate import load_study
    from neurolock.session_schema import enrollment_block
    enroll_dirs, _, _ = load_study(cohort)
    assert all("/S1/" in d.as_posix() for ds in enroll_dirs.values() for d in ds)
    s1 = {s: [ie.Block(enrollment_block(d).epochs) for d in sorted(ds)]
          for s, ds in enroll_dirs.items()}
    models = ie.Models(s1)
    assert all(np.isfinite(models.get(kind, s)[1]) for kind in ("K", "ID", "bg") for s in s1)
