"""
tests/test_decision.py — clasificador de época (LDA) + SPRT, con datos
sintéticos (sin casco ni hilos: rápido y determinista).
"""
import math

import numpy as np
import pytest

from neurolock.decision import (
    ACCEPT, REJECT, CONTINUE,
    EpochClassifier, SPRTConfig, extract_features, run_sprt,
    FEATURE_WINDOW_SAMPLES,
)

N_SAMPLES, N_CH = 200, 8
P300_CH = [2, 4, 6]


def _epoch(rng, p300_uv=0.0, noise_uv=5.0):
    e = rng.normal(0.0, noise_uv, size=(N_SAMPLES, N_CH))
    t = np.arange(N_SAMPLES)
    bump = p300_uv * np.exp(-0.5 * ((t - 87) / 12.0) ** 2)   # pico ~350 ms
    e[:, P300_CH] += bump[:, None]
    return e


def _training_set(rng, n_target=60, n_nontarget=340, p300_uv=6.0):
    epochs = [_epoch(rng, p300_uv) for _ in range(n_target)] + \
             [_epoch(rng) for _ in range(n_nontarget)]
    labels = [True] * n_target + [False] * n_nontarget
    return epochs, labels


@pytest.fixture(scope="module")
def clf():
    rng = np.random.default_rng(0)
    return EpochClassifier().fit(*_training_set(rng))


def test_features_shape():
    f = extract_features(np.zeros((N_SAMPLES, N_CH)))
    assert f.shape == ((N_SAMPLES // FEATURE_WINDOW_SAMPLES) * N_CH,)


def test_fit_requires_both_classes():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        EpochClassifier().fit([_epoch(rng) for _ in range(5)], [False] * 5)


def test_llr_separates_classes(clf):
    rng = np.random.default_rng(2)
    t = np.mean([clf.llr(_epoch(rng, 6.0)) for _ in range(100)])
    nt = np.mean([clf.llr(_epoch(rng)) for _ in range(100)])
    assert t > 0 > nt


def test_save_load_roundtrip(clf, tmp_path):
    path = tmp_path / "clf.json"
    clf.save(path)
    loaded = EpochClassifier.load(path)
    e = _epoch(np.random.default_rng(3), 6.0)
    assert loaded.llr(e) == pytest.approx(clf.llr(e))


def test_sprt_bounds_follow_wald():
    cfg = SPRTConfig(alpha=0.01, beta=0.05)
    assert cfg.upper == pytest.approx(math.log(0.95 / 0.01))
    assert cfg.lower == pytest.approx(math.log(0.05 / 0.99))


def test_sprt_states():
    cfg = SPRTConfig()
    assert run_sprt([(2.0, True)] * 10, cfg).state == ACCEPT
    assert run_sprt([(-2.0, True)] * 10, cfg).state == REJECT
    assert run_sprt([(0.1, True)] * 3, cfg).state == CONTINUE


def test_sprt_ignores_nontarget_and_clips():
    cfg = SPRTConfig(llr_clip=1.0)
    # non-target epochs carry no evidence, however large their LLR
    assert run_sprt([(50.0, False)] * 20, cfg).log_lr == 0.0
    # one huge epoch is clipped: cannot decide alone
    r = run_sprt([(50.0, True)], cfg)
    assert r.state == CONTINUE and r.log_lr == 1.0


def test_genuine_vs_impostor_session(clf):
    """15 password epochs (5 reps × 3 images) among 100 stimuli."""
    rng = np.random.default_rng(4)
    order = [True] * 15 + [False] * 85
    rng.shuffle(order)

    genuine = [(clf.llr(_epoch(rng, 6.0 if t else 0.0)), t) for t in order]
    impostor = [(clf.llr(_epoch(rng)), t) for t in order]   # no P300 on password images

    g, i = run_sprt(genuine), run_sprt(impostor)
    assert g.state == ACCEPT and g.n_evidence_epochs <= 15
    assert i.state in (REJECT, CONTINUE)
