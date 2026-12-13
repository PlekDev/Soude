#!/usr/bin/env python3
"""
analysis/simulate_cohort.py — ensayo completo del estudio con participantes
simulados (plan EMBC §4), sin casco.

Cada participante simulado tiene su propia respuesta (latencia, ancho y
amplitud del P300, topografía, un componente N2 propio y nivel de ruido) que
varía un poco entre sesiones.  Se sigue el protocolo del estudio:

    S1  (día 0)   enrolamiento: 5 bloques válidos (se repite un bloque defectuoso)
    S2  (día 7)   2 bloques genuinos + 1 de impostor ingenuo, en orden aleatorio
    S3  (día 14)  ídem

(valores del protocolo de ética, docs/ProtocoloSoude.md §4)

Contraseña COMÚN para todos (como en el estudio): la sesión genuina de un
participante puntuada contra la plantilla de otro es un intento T2.  El
bloque de impostor ingenuo lo hace el MISMO participante (protocolo §4.3):
atiende 3 símbolos distintos a la contraseña o ninguno en particular (mitad y
mitad).  Una fracción de bloques sale defectuosa
(canal suelto, ráfagas de ruido, marcadores desplazados) para ejercitar la
compuerta de calidad.

Todo se guarda con el esquema real (session.json, markers.csv, epochs.npz,
continuous.npz, eeg.csv) y la decisión en línea se toma como en la app (la
plantilla se enrola con los bloques de S1).  El dispositivo queda registrado
como ``SimulatedParticipant``; los parámetros verdaderos van a truth.json.

Uso:
    python analysis/simulate_cohort.py --participants 20 --out data/sim_cohort
    python analysis/evaluate.py --logs data/sim_cohort --out results/sim_eval

ADVERTENCIA: los números que salgan dependen de supuestos del simulador
(ruido provisional, forma del P300, variabilidad); sirven para probar el
análisis de punta a punta, NO como resultado del sistema.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock.study import ENROLL_BLOCKS  # noqa: E402
from neurolock.biometrics import EnrollmentBlock, enroll  # noqa: E402
from neurolock.brain_engine import RingBuffer, StimulusMarker  # noqa: E402
from neurolock.devices import MockUnicorn  # noqa: E402
from neurolock.hardware import SAMPLE_RATE, UnicornDataPacket  # noqa: E402
from neurolock.data_logger import SessionLogger  # noqa: E402
from neurolock.quality import expected_markers  # noqa: E402
from neurolock.signal_processing import AuthenticationPipeline  # noqa: E402
from neurolock.stimulus_runner import (  # noqa: E402
    STIMULUS_PERIOD_S, TOTAL_IMAGES as N_IMAGES, ParadigmConfig,
)

PASSWORD = [3, 11, 17]                 # contraseña común (plan §4)
PRE_S = 12                             # señal antes del primer estímulo
POST_S = 2
DEFECTS = ("flat_channel", "noise_bursts", "marker_jump")
P300_TOPO = np.array([0.3, 0.6, 0.9, 0.6, 1.0, 0.7, 0.6, 0.7])   # Fz C3 Cz C4 Pz PO7 Oz PO8
N2_TOPO = np.array([1.0, 0.7, 0.9, 0.7, 0.5, 0.3, 0.2, 0.3])


class SimulatedParticipant:
    """Marca de dispositivo en session.json: estos datos son simulados."""


@dataclass
class Person:
    subject_id: str
    p300_amp_uv: float
    p300_latency_s: float
    p300_sigma_s: float
    p300_topo: list
    n2_amp_uv: float
    n2_latency_s: float
    n2_topo: list
    noise_scale: float


def make_person(rng, i: int, base_noise: float, individuality: float = 1.0) -> Person:
    """individuality: 1 = default between-person differences; < 1 shrinks
    every individual trait (amplitude, latency, width, topography, N2) toward
    the population middle (0.5 = people twice as alike)."""
    k = individuality

    def u(a, b, size=None):
        m = (a + b) / 2
        return m + k * (rng.uniform(a, b, size) - m)
    return Person(
        subject_id=f"SIM{i:02d}",
        p300_amp_uv=float(u(3.0, 10.0)),
        p300_latency_s=float(u(0.30, 0.45)),
        p300_sigma_s=float(u(0.045, 0.075)),
        p300_topo=list(P300_TOPO * u(0.6, 1.4, 8)),
        n2_amp_uv=float(u(0.0, 4.0)),
        n2_latency_s=float(u(0.18, 0.26)),
        n2_topo=list(N2_TOPO * u(0.6, 1.4, 8)),
        noise_scale=float(base_noise * rng.uniform(0.7, 1.3)),
    )


def session_state(rng, p: Person, drift: float = 1.0) -> dict:
    """Variación entre días (colocación, estado del participante).  drift
    multiplies it; above 1 the topography also changes between days
    (re-placing the headset), by a per-channel factor of SD 0.1·(drift − 1)."""
    st = {"amp": 0.95 + drift * (rng.uniform(0.8, 1.1) - 0.95),
          "lat": drift * rng.normal(0, 0.010), "noise": rng.uniform(0.9, 1.2)}
    st["amp"] = max(st["amp"], 0.2)
    if drift > 1:
        st["topo"] = np.clip(1 + rng.normal(0, 0.1 * (drift - 1), 8), 0.3, None)
    return st


def response(p: Person, st: dict, n: int) -> np.ndarray:
    t = np.arange(n) / SAMPLE_RATE
    p3 = np.exp(-0.5 * ((t - p.p300_latency_s - st["lat"]) / p.p300_sigma_s) ** 2)
    n2 = np.exp(-0.5 * ((t - p.n2_latency_s - st["lat"]) / 0.03) ** 2)
    topo = st.get("topo", 1.0)
    return (p.p300_amp_uv * st["amp"] * p3[:, None] * np.array(p.p300_topo) * topo
            - p.n2_amp_uv * n2[:, None] * np.array(p.n2_topo) * topo)


class _SimEngine:
    """Lo mínimo de BrainEngine que usan el pipeline y el logger."""

    def __init__(self):
        self.buffer = RingBuffer()
        self._device = SimulatedParticipant()
        self._markers: list[StimulusMarker] = []

    def get_markers(self):
        return list(self._markers)

    def set_targets(self, ids):
        pass


def stimulus_sequence(rng) -> list[int]:
    cfg = ParadigmConfig(total_images=N_IMAGES, n_targets=len(PASSWORD))
    ids = PASSWORD * cfg.target_repeats + \
        [i for i in range(N_IMAGES) if i not in PASSWORD] * cfg.nontarget_repeats
    rng.shuffle(ids)
    return ids


def simulate_block(rng, person: Person, st: dict, attended: list[int],
                   defect: str | None = None) -> _SimEngine:
    """Un bloque del paradigma: señal continua + marcadores en un motor falso."""
    ids = stimulus_sequence(rng)
    pre = PRE_S * SAMPLE_RATE
    n = pre + math.ceil(len(ids) * STIMULUS_PERIOD_S * SAMPLE_RATE) + POST_S * SAMPLE_RATE
    mock = MockUnicorn(p300_amplitude_uv=0.0, noise_scale=person.noise_scale * st["noise"])
    mock._rng, mock._t0 = np.random.default_rng(rng.integers(2**63)), -1e9
    chunks = [mock.get_data(250) for _ in range(math.ceil(n / 250))]
    eeg = np.concatenate([c.eeg for c in chunks])[:n] + 2e5          # Unicorn DC offset
    imu_a = np.concatenate([c.accelerometer for c in chunks])[:n]
    imu_g = np.concatenate([c.gyroscope for c in chunks])[:n]
    batt = np.concatenate([c.battery for c in chunks])[:n]

    idx = [pre + round(i * STIMULUS_PERIOD_S * SAMPLE_RATE) for i in range(len(ids))]
    L = int(0.8 * SAMPLE_RATE)
    wave = response(person, st, L)
    for s, img in zip(idx, ids):
        if img in attended:
            eeg[s:s + L] += wave

    t0 = 5000.0 + rng.uniform(0, 1000)
    stamps = [t0 + s / SAMPLE_RATE + rng.normal(0, 0.003) for s in idx]   # marking jitter
    if defect == "flat_channel":
        eeg[:, int(rng.integers(8))] = 2e5
    elif defect == "noise_bursts":
        burst = 150 * np.exp(-0.5 * ((np.arange(L) - 120) / 6) ** 2)
        for s in rng.choice(idx, int(0.6 * len(idx)), replace=False):
            eeg[s:s + L] += burst[:, None]
    elif defect == "marker_jump":
        stamps[len(stamps) // 2:] = [x + 0.1 for x in stamps[len(stamps) // 2:]]

    eng = _SimEngine()
    for a in range(0, n, 1000):                     # same path as the acquisition thread
        b = min(n, a + 1000)
        eng.buffer.write_packet(UnicornDataPacket(eeg[a:b], imu_a[a:b], imu_g[a:b], batt[a:b]))
    eng._markers = [StimulusMarker(img, s, ts, img in PASSWORD)
                    for img, s, ts in zip(ids, idx, stamps)]
    return eng


def run_cohort(n: int, out: Path, seed: int = 0, base_noise: float = 1.4,
               defect_rate: float = 0.05, n_enroll: int = ENROLL_BLOCKS, n_genuine: int = 2,
               start: datetime | None = None, verbose: bool = True,
               continuous: bool = False, individuality: float = 1.0,
               drift: float = 1.0) -> dict:
    rng = np.random.default_rng(seed)
    people = [make_person(rng, i + 1, base_noise, individuality) for i in range(n)]
    start = start or datetime(2027, 1, 11, 9, 0)
    cfg = ParadigmConfig(total_images=N_IMAGES, n_targets=len(PASSWORD))
    expected = expected_markers(asdict(cfg))
    log = []

    def defect():
        return DEFECTS[int(rng.integers(len(DEFECTS)))] if rng.random() < defect_rate else None

    def save(eng, p, s_num, kind, clock, template=None, impostor_id=None):
        pipe = AuthenticationPipeline(eng, target_ids=PASSWORD, template=template, b_veto=False)
        result = None
        if kind == "enrollment":
            pipe.process_all_markers()
            pipe.assess_quality(expected)
        else:
            result = pipe.evaluate(expected)
        SessionLogger(p.subject_id, s_num, kind, log_dir=out, started_at=clock,
                      write_continuous=continuous, impostor_id=impostor_id).save(
            pipe, cfg, engine=eng, result=result)
        return pipe, result

    for k, p in enumerate(people):
        day0 = start + timedelta(days=k // 4, hours=(k % 4) * 2)   # 4 participants a day
        # ── S1: enrolamiento ─────────────────────────────────────────────────
        st = session_state(rng, p, drift)
        blocks, clock = [], day0
        for _ in range(2 * n_enroll):
            if sum(1 for b in blocks if not b.quality_problem()) >= n_enroll:
                break
            pipe, _ = save(simulate_block(rng, p, st, PASSWORD, defect()), p, 1, "enrollment", clock)
            q = pipe.quality
            blocks.append(EnrollmentBlock(pipe.get_epochs_in_order(), pipe._n_rejected,
                                          gate_problem="" if q.verdict == "OK" else q.message))
            clock += timedelta(minutes=2)
        try:
            template = enroll([b for b in blocks if not b.quality_problem()],
                              p.subject_id, PASSWORD).template
        except ValueError as exc:                 # failure to enroll
            template = None
            log.append(f"{p.subject_id}: enrollment failed ({exc})")
        # ── S2, S3: autenticación ────────────────────────────────────────────
        for s_num, day in ((2, 7), (3, 14)):
            st = session_state(rng, p, drift)
            clock = day0 + timedelta(days=day)
            order = ["genuine"] * n_genuine + ["impostor_naive"]
            rng.shuffle(order)                    # protocol §4.4: randomised block order
            for kind in order:
                if kind == "genuine":
                    _, r = save(simulate_block(rng, p, st, PASSWORD, defect()), p, s_num,
                                "genuine", clock, template)
                    log.append(f"{p.subject_id} S{s_num} genuine: {r.decision}")
                else:
                    # impostor ingenuo (protocolo §4.3): el mismo participante,
                    # misma sesión, atiende 3 símbolos que no son la contraseña
                    # o ninguno
                    guess = (list(rng.choice([i for i in range(N_IMAGES) if i not in PASSWORD],
                                             3, replace=False)) if rng.random() < 0.5 else [])
                    _, r = save(simulate_block(rng, p, st, guess, defect()),
                                p, s_num, "impostor_naive", clock, template)
                    log.append(f"{p.subject_id} S{s_num} impostor_naive "
                               f"({'guess' if guess else 'none'}): {r.decision}")
                clock += timedelta(minutes=2)
        if verbose:
            print(f"{p.subject_id}: template {'OK' if template else 'FAILED'}", flush=True)

    truth = {"seed": seed, "password": PASSWORD, "base_noise_scale": base_noise,
             "individuality": individuality, "drift": drift,
             "defect_rate": defect_rate, "n_enroll": n_enroll, "n_genuine_per_session": n_genuine,
             "participants": [asdict(p) for p in people], "log": log,
             "note": "Simulated cohort — not real data."}
    out.mkdir(parents=True, exist_ok=True)
    (out / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return truth


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--participants", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("data/sim_cohort"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1.4, help="base noise_scale (provisional)")
    ap.add_argument("--defect-rate", type=float, default=0.05)
    ap.add_argument("--individuality", type=float, default=1.0,
                    help="between-person differences (1 default; 0.5 = twice as alike)")
    ap.add_argument("--drift", type=float, default=1.0,
                    help="day-to-day variation (1 default; 2 = twice, plus topography change)")
    ap.add_argument("--genuine", type=int, default=2, help="genuine blocks per session (protocol: 2)")
    ap.add_argument("--enroll", type=int, default=ENROLL_BLOCKS,
                    help=f"valid S1 blocks (protocol: {ENROLL_BLOCKS})")
    ap.add_argument("--continuous", action="store_true",
                    help="also write continuous.npz / eeg.csv (~3 MB per block)")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        print(f"ERROR: {args.out} is not empty (pick another --out)", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.WARNING)
    run_cohort(args.participants, args.out, args.seed, args.noise, args.defect_rate,
               n_enroll=args.enroll, n_genuine=args.genuine, continuous=args.continuous,
               individuality=args.individuality, drift=args.drift)
    print(f"Done → {args.out}  (then: python analysis/evaluate.py --logs {args.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
