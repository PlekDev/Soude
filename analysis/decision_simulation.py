"""
analysis/decision_simulation.py — tasas de aceptación de K, B y K+B con el
simulador (ruido de MockUnicorn + filtrado/línea base/rechazo reales).

Por repetición: enrolamiento con 3 bloques del usuario A (``enroll`` real),
luego se puntúan tres sesiones nuevas:
  • legítima: A otra vez                       → tasa de aceptación = 1 − FRR
  • impostor informado (T2): B, que conoce la contraseña y produce P300
    con otra latencia/topografía               → FAR T2
  • impostor ingenuo (T1): sin P300 en las imágenes-contraseña → FAR T1

    python analysis/decision_simulation.py [repeticiones] [amplitud_uV] [escala_ruido ...]

Sin escala de ruido se usa MockUnicorn._NOISE_SCALE (provisional, sin
calibrar: ver analysis/calibrate_mock_noise.py).  Con varias escalas se
repite todo con cada una: los resultados dependen mucho del ruido, así que
conviene leerlos en un rango y no en un solo valor.

Los usuarios están construidos a mano: sirve para comparar reglas de
decisión, no para estimar las tasas reales (eso requiere participantes).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging
logging.disable(logging.CRITICAL)

import numpy as np

from neurolock.biometrics import EnrollmentBlock, compare, difference_wave, enroll
from neurolock.brain_engine import MockUnicorn, SAMPLE_RATE
from neurolock.decision import ACCEPT, run_sprt
from neurolock.brain_engine import P300_CHANNELS
from neurolock.signal_processing import (
    AUTH_THRESHOLD_UV, P300_OFFSET, P300_ONSET,
    BASELINE_SAMPLES, EPOCH_SAMPLES, baseline_correct, filter_epoch, is_artifact,
)

SOA = int(0.575 * SAMPLE_RATE)
TARGETS = [3, 11, 17]
SIGMA_S = MockUnicorn._P300_SIGMA_SAMPLES / SAMPLE_RATE   # same P300 width as the simulator
USERS = {
    "A": dict(lat=0.33, topo=np.array([.2, .3, 1, .3, .9, .4, .6, .4])),
    "B": dict(lat=0.42, topo=np.array([.5, .4, .6, .4, 1, .6, .9, .6])),
}


def block(user, amp, seed, noise_scale=None):
    """100 stimuli (15 targets) on continuous mock noise, processed like the pipeline."""
    rng = np.random.default_rng(seed)
    m = MockUnicorn(p300_amplitude_uv=0.0,
                    noise_scale=MockUnicorn._NOISE_SCALE if noise_scale is None else noise_scale)
    m._rng, m._t0 = np.random.default_rng(seed + 10_000), -1e9
    order = [True] * 15 + [False] * 85
    rng.shuffle(order)
    n = BASELINE_SAMPLES + SOA * len(order) + EPOCH_SAMPLES + 50
    eeg = np.concatenate([m.get_data(4).eeg for _ in range(n // 4 + 1)])[:n]
    t = np.arange(EPOCH_SAMPLES)
    if user is not None:
        bump = amp * np.exp(-0.5 * ((t - user["lat"] * SAMPLE_RATE) / (SIGMA_S * SAMPLE_RATE)) ** 2)
        for i, is_t in enumerate(order):
            if is_t:
                s = BASELINE_SAMPLES + i * SOA
                eeg[s:s + EPOCH_SAMPLES] += bump[:, None] * user["topo"]
    epochs, rejected = [], 0
    for i, is_t in enumerate(order):
        s = BASELINE_SAMPLES + i * SOA
        ep = baseline_correct(filter_epoch(eeg[s - BASELINE_SAMPLES:s + EPOCH_SAMPLES]),
                              BASELINE_SAMPLES)[BASELINE_SAMPLES:]
        if is_artifact(ep):
            rejected += 1
        else:
            epochs.append((ep, is_t))
    return EnrollmentBlock(epochs, rejected)


def baseline_accepts(blk) -> bool:
    """The original dual-threshold rule (AuthenticationPipeline without classifier)."""
    t = np.mean([e for e, f in blk.epochs if f], axis=0)[:, P300_CHANNELS].mean(axis=1)
    nt = np.mean([e for e, f in blk.epochs if not f], axis=0)[:, P300_CHANNELS].mean(axis=1)
    d = t - nt
    delta, pre_sigma = d[P300_ONSET:P300_OFFSET].mean(), d[:P300_ONSET].std()
    return delta >= AUTH_THRESHOLD_UV and delta >= 1.5 * pre_sigma


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    amp = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    scales = [float(x) for x in sys.argv[3:]] or [MockUnicorn._NOISE_SCALE]
    for noise in scales:
        simulate(reps, amp, noise)
        print()


def simulate(reps, amp, noise):
    counts = {k: {"base": 0, "K": 0, "B": 0, "K+B": 0} for k in ("genuine", "T2 informed", "T1 naive")}
    b_scores = {k: [] for k in counts}
    thresholds, seed, failed = [], 1, 0
    for _ in range(reps):
        enrol = [block(USERS["A"], amp, seed + i, noise) for i in range(3)]
        seed += 3
        try:
            tpl = enroll(enrol, "SIM", TARGETS).template
        except ValueError:
            failed += 1
            continue
        thresholds.append(tpl.b_threshold)
        sessions = {"genuine": block(USERS["A"], amp, seed, noise),
                    "T2 informed": block(USERS["B"], amp, seed + 1, noise),
                    "T1 naive": block(None, amp, seed + 2, noise)}
        seed += 3
        for kind, blk in sessions.items():
            k_ok = run_sprt((tpl.classifier.llr(e), t) for e, t in blk.epochs).state == ACCEPT
            b = compare(difference_wave(blk.epochs), tpl.diff_template)
            b_ok = b >= tpl.b_threshold
            b_scores[kind].append(b)
            counts[kind]["base"] += baseline_accepts(blk)
            counts[kind]["K"] += k_ok
            counts[kind]["B"] += b_ok
            counts[kind]["K+B"] += k_ok and b_ok
    n = reps - failed
    print(f"noise_scale {noise}, P300 {amp} µV, {n} enrollments (3 blocks each){f', {failed} failed' if failed else ''}")
    print(f"B threshold: median {np.median(thresholds):.2f}  range {min(thresholds):.2f}–{max(thresholds):.2f}")
    print(f"{'session':<14}{'baseline':>10}{'K':>7}{'B':>7}{'K+B':>7}{'B mean':>9}   (acceptance rates)")
    for kind, c in counts.items():
        print(f"{kind:<14}{c['base'] / n:>9.0%} {c['K'] / n:>6.0%} {c['B'] / n:>6.0%} {c['K+B'] / n:>6.0%} "
              f"{np.mean(b_scores[kind]):>8.2f}")


if __name__ == "__main__":
    main()
