"""
tests/test_biometrics.py — enrolamiento, comparador (B) y plantilla cifrada,
con usuarios sintéticos que difieren en latencia y topografía del P300.
"""
import numpy as np
import pytest

from neurolock.biometrics import (
    EnrollmentBlock, compare, difference_wave, enroll, generate_key,
    load_template, save_template, MIN_ENROLL_BLOCKS,
)
from neurolock.decision import REJECT, CONTINUE, run_sprt

N_SAMPLES, N_CH = 200, 8
TARGETS = [3, 11, 17]

# Cada "usuario" tiene su latencia (muestras) y su topografía (peso por canal).
USER_A = dict(latency=80, topo=np.array([0.2, 0.3, 1.0, 0.3, 0.9, 0.4, 0.6, 0.4]))
USER_B = dict(latency=115, topo=np.array([0.9, 0.8, 0.5, 0.8, 0.3, 0.2, 0.1, 0.2]))


def _epoch(rng, user=None, amp=6.0, noise=5.0):
    e = rng.normal(0.0, noise, size=(N_SAMPLES, N_CH))
    if user is not None:
        t = np.arange(N_SAMPLES)
        bump = amp * np.exp(-0.5 * ((t - user["latency"]) / 12.0) ** 2)
        e += bump[:, None] * user["topo"][None, :]
    return e


def _block(rng, user, n_target=15, n_nontarget=85, n_rejected=0):
    order = [True] * n_target + [False] * n_nontarget
    rng.shuffle(order)
    return EnrollmentBlock(
        epochs=[(_epoch(rng, user if t else None), t) for t in order],
        n_rejected=n_rejected,
    )


@pytest.fixture(scope="module")
def report_a():
    rng = np.random.default_rng(10)
    return enroll([_block(rng, USER_A) for _ in range(3)], "P01", TARGETS)


def test_enroll_builds_template(report_a):
    tpl = report_a.template
    assert report_a.used_blocks == 3 and not report_a.discarded_blocks
    assert tpl.classifier.is_fitted and tpl.diff_template.shape == (128,)
    assert len(report_a.cv_b_scores) == 3 and 0.0 <= tpl.b_threshold < 1.0
    assert report_a.cv_k_accepts == 3      # synthetic genuine blocks are accepted


def test_low_quality_blocks_are_discarded():
    rng = np.random.default_rng(11)
    good = [_block(rng, USER_A) for _ in range(2)]
    few_targets = _block(rng, USER_A, n_target=3)
    noisy = _block(rng, USER_A, n_rejected=150)
    rep = enroll(good + [few_targets, noisy], "P02", TARGETS)
    assert rep.used_blocks == 2 and len(rep.discarded_blocks) == 2


def test_enroll_needs_enough_blocks():
    rng = np.random.default_rng(12)
    with pytest.raises(ValueError):
        enroll([_block(rng, USER_A)] * (MIN_ENROLL_BLOCKS - 1), "P03", TARGETS)
    with pytest.raises(ValueError):
        enroll([_block(rng, USER_A)] * 2, "", TARGETS)


def test_identity_score_genuine_above_informed_impostor(report_a):
    """T2: user B knows the password and produces a P300 — with a different shape."""
    rng = np.random.default_rng(13)
    tpl = report_a.template
    b_gen = compare(difference_wave(_block(rng, USER_A).epochs), tpl.diff_template)
    b_imp = compare(difference_wave(_block(rng, USER_B).epochs), tpl.diff_template)
    assert b_gen >= tpl.b_threshold
    assert b_imp < tpl.b_threshold < b_gen


def test_knowledge_factor_rejects_naive_impostor(report_a):
    """T1: no P300 on the password images → K never reaches ACCEPT."""
    rng = np.random.default_rng(14)
    clf = report_a.template.classifier
    naive = _block(rng, None)
    assert run_sprt((clf.llr(e), t) for e, t in naive.epochs).state in (REJECT, CONTINUE)


def test_compare_flat_wave_is_zero():
    assert compare(np.zeros(128), np.ones(128)) == 0.0


def test_compare_only_uses_p300_window():
    """Differences outside the P300 window must not change B."""
    from neurolock.biometrics import _b_mask
    rng = np.random.default_rng(15)
    a, b = rng.normal(size=128), rng.normal(size=128)
    outside = ~_b_mask(128)
    a2 = a.copy()
    a2[outside] += rng.normal(scale=10.0, size=outside.sum())
    assert compare(a2, b) == pytest.approx(compare(a, b))
    assert (~outside).sum() == 6 * 8     # 6 windows (~240–530 ms) × 8 channels


def test_encrypted_roundtrip(report_a, tmp_path):
    key = __import__("base64").urlsafe_b64decode(generate_key())
    path = tmp_path / "P01.tpl"
    save_template(report_a.template, path, key)

    raw = path.read_bytes()
    assert b"diff_template" not in raw and b"target_ids" not in raw   # nothing in clear

    loaded = load_template(path, key, expected_subject="P01")
    assert loaded.target_ids == TARGETS
    assert np.allclose(loaded.diff_template, report_a.template.diff_template)
    assert loaded.b_threshold == report_a.template.b_threshold


def test_wrong_key_tamper_and_subject_are_refused(report_a, tmp_path):
    import base64
    key = base64.urlsafe_b64decode(generate_key())
    path = tmp_path / "P01.tpl"
    save_template(report_a.template, path, key)

    with pytest.raises(ValueError):
        load_template(path, base64.urlsafe_b64decode(generate_key()))
    with pytest.raises(ValueError):
        load_template(path, key, expected_subject="P99")

    # Rewrite the clear header to claim another subject → GCM tag fails.
    tampered = path.read_bytes().replace(b'"P01"', b'"P02"', 1)
    bad = tmp_path / "bad.tpl"
    bad.write_bytes(tampered)
    with pytest.raises(ValueError):
        load_template(bad, key)
