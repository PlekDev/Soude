"""
tests/test_identity.py — factor de identidad del sistema principal K + ID.

Unidad (rápido): fondo cifrado, exclusiones, umbral, plantilla v3 y v2.
Integración (cohorte simulada): el producto (enrolar con fondo → pipeline)
toma la misma decisión que analysis/evaluate.py para el mismo intento.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

from neurolock.biometrics import (
    BiometricTemplate, enroll, generate_key, load_template, save_template,
)
from neurolock.identity import (
    MIN_BACKGROUND_SUBJECTS, BackgroundSet, IdentityModel, eer_threshold, fit_identity,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))


def _person_blocks(rng, shift, n_blocks=4, n=40, n_t=8):
    out = []
    for _ in range(n_blocks):
        X = rng.normal(0, 1, (n, 128))
        X[:n_t] += shift                     # target epochs carry the person's signature
        out.append((X, np.r_[np.ones(n_t, bool), np.zeros(n - n_t, bool)]))
    return out


def _background(rng, n_subjects):
    return BackgroundSet({f"B{k}": [X[t] for X, t in _person_blocks(rng, rng.normal(0, 1, 128))]
                          for k in range(n_subjects)})


def test_background_roundtrip_encrypted(tmp_path):
    rng = np.random.default_rng(0)
    bg = _background(rng, 3)
    key = __import__("base64").urlsafe_b64decode(generate_key())
    bg.save(tmp_path / "bg.bkg", key)
    back = BackgroundSet.load(tmp_path / "bg.bkg", key)
    assert back.subjects() == bg.subjects()
    assert np.allclose(back.blocks["B1"][2], bg.blocks["B1"][2])
    raw = (tmp_path / "bg.bkg").read_bytes()
    assert b'"blocks"' not in raw and b'"B1"' not in raw             # content and pseudonyms encrypted
    other = __import__("base64").urlsafe_b64decode(generate_key())
    with pytest.raises(ValueError, match="could not be decrypted"):
        BackgroundSet.load(tmp_path / "bg.bkg", other)


def test_identity_separates_and_respects_exclusions():
    rng = np.random.default_rng(1)
    me = rng.normal(0, 1, 128)
    bg = _background(rng, MIN_BACKGROUND_SUBJECTS + 2)
    m = fit_identity(_person_blocks(rng, me), bg, "ME", exclude={"B0"})
    assert m.meta["n_background_subjects"] == MIN_BACKGROUND_SUBJECTS + 1    # B0 left out
    X, t = _person_blocks(rng, me, n_blocks=1)[0]
    Xo, to = _person_blocks(rng, rng.normal(0, 1, 128), n_blocks=1)[0]
    assert m.score(X, t) >= m.threshold > m.score(Xo, to)
    with pytest.raises(ValueError, match="need"):
        fit_identity(_person_blocks(rng, me), bg, "ME",
                     exclude={"B0", "B1", "B2"})                      # too few left


def test_normalized_threshold_tracks_far_target():
    """Global z cut at FAR target f: about f of S1 impostor scores pass."""
    from neurolock.identity import global_z_cut
    rng = np.random.default_rng(3)
    people = {f"P{k}": _person_blocks(rng, rng.normal(0, 0.05, 128)) for k in range(8)}
    bg = BackgroundSet({s: [X[t] for X, t in b] for s, b in people.items()})
    cut = global_z_cut(people, bg, far=0.2)
    m = fit_identity(people["P0"], bg, "P0", z_cut=cut)
    assert m.threshold == pytest.approx(m.meta["imp_mu"] + cut * m.meta["imp_sd"])
    assert m.z(m.threshold) == pytest.approx(cut)
    z = np.concatenate([fit_identity(b, bg, s).meta["imp_z"] for s, b in people.items()])
    assert (z >= cut).mean() == pytest.approx(0.2, abs=0.03)


def test_eer_threshold():
    assert eer_threshold([3, 4, 5], [0, 1, 2]) == 3.0
    assert eer_threshold([], [1.0]) == float("inf")


def test_template_v3_roundtrip_and_v2_still_loads(tmp_path):
    rng = np.random.default_rng(2)
    from neurolock.decision import EpochClassifier
    clf = EpochClassifier(rng.normal(size=128), 0.1, 128)
    ident = IdentityModel(EpochClassifier(rng.normal(size=128), -0.2, 128), 1.5,
                          {"n_background_subjects": 7})
    tpl = BiometricTemplate("P01", [3, 11, 17], clf, rng.normal(size=128), 0.2, identity=ident)
    key = __import__("base64").urlsafe_b64decode(generate_key())
    save_template(tpl, tmp_path / "t.tpl", key)
    back = load_template(tmp_path / "t.tpl", key)
    assert back.identity.threshold == 1.5 and np.allclose(back.identity.classifier.weights,
                                                          ident.classifier.weights)
    v2 = tpl.to_dict()
    v2["format_version"], v2["identity"] = 2, None
    v2.pop("identity")
    assert BiometricTemplate.from_dict(v2).identity is None          # older templates: K only


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    from simulate_cohort import run_cohort
    root = tmp_path_factory.mktemp("cohort")
    run_cohort(MIN_BACKGROUND_SUBJECTS + 2, root, seed=7, defect_rate=0.0, n_genuine=1,
               verbose=False)
    return root


def test_product_decision_matches_evaluation(cohort, tmp_path):
    """Enroll with a background that excludes the attacker, run the real
    pipeline: same K + ID decision and score as the evaluation."""
    from evaluate import evaluate, load_study
    from neurolock.identity import block_features
    from neurolock.session_schema import enrollment_block
    res = evaluate(cohort, tmp_path / "ev", n_boot=0, sensitivity=False)
    assert np.isfinite(res["metrics"]["K+ID/FAR_T2"])
    rows = [r for r in csv.DictReader(open(tmp_path / "ev" / "attempts.csv"))
            if r["kind"] in ("T2", "genuine") and r["fta"] == "False"]
    enroll_dirs, blocks, _ = load_study(cohort)
    good = {s: [b for b in (enrollment_block(d) for d in sorted(ds)) if not b.quality_problem()]
            for s, ds in enroll_dirs.items()}
    bg = BackgroundSet({s: [(lambda X, t: X[t])(*block_features(b.epochs)) for b in bl]
                        for s, bl in good.items()})
    from neurolock.identity import background_z_cut
    bg.meta["z_cut"] = background_z_cut(bg)          # what tools/build_background.py stores
    by_path = {b.path.as_posix(): b for b in blocks}
    for row in rows[:6]:
        owner, attacker = row["claimed"], row["attacker"]
        excl = [attacker] if attacker != owner else []
        tpl = enroll(good[owner], owner, by_path[row["block"]].targets,
                     background=bg, exclude=excl).template
        r = by_path[row["block"]].pipe.with_template(tpl, b_veto=False).evaluate()
        assert r.method.startswith("sprt+id")
        assert tpl.identity.meta["criterion"].startswith("normalized")
        assert r.id_score == pytest.approx(float(row["id_score"]))
        assert (r.decision == "ACCEPT") == (row["kid_accept"] == "True")
