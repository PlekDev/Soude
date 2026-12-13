"""
analysis/calibrate_mock_noise.py — calibra la escala de ruido del simulador
(MockUnicorn) con EEG real.  NO usa etiquetas genuine/impostor.

Métrica: σ en la banda de la P300 (mismo filtro que el pipeline, 1–10 Hz +
notch) sobre ventanas de 0.8 s en Cz/Pz/Oz, mediana entre ventanas.  Como el
ruido del simulador escala linealmente con ``noise_scale``, la escala
equivalente es  escala_actual × σ_real / σ_simulada.

Fuentes de EEG real (elige una):
    --record 120                 graba 120 s en reposo con el casco (.env)
    --sessions logs/2027...      ventanas de epochs.npz de sesiones grabadas

    python analysis/calibrate_mock_noise.py --record 120
    python analysis/calibrate_mock_noise.py --sessions logs/20270115_*

Para la calibración usa grabaciones del protocolo nuevo, con buen contacto.
Las sesiones de septiembre de 2026 (CNIB) no deben usarse.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging  # noqa: E402
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402

from neurolock.hardware import P300_CHANNELS, SAMPLE_RATE  # noqa: E402
from neurolock.devices import MockUnicorn  # noqa: E402
from neurolock.signal_processing import EPOCH_SAMPLES, filter_epoch  # noqa: E402

EDGE = 25   # muestras descartadas en cada extremo (transitorio del filtro)


def band_sigma(windows: list[np.ndarray]) -> float:
    """Mediana entre ventanas de la σ 1–10 Hz, media de Cz/Pz/Oz."""
    sig = []
    for w in windows:
        if w is None or len(w) < EPOCH_SAMPLES:
            continue
        f = filter_epoch(np.asarray(w, dtype=np.float64) - np.mean(w, axis=0))
        sig.append(f[EDGE:-EDGE, P300_CHANNELS].std(axis=0).mean())
    if not sig:
        raise ValueError("No usable 0.8 s windows")
    return float(np.median(sig))


def split_windows(eeg: np.ndarray) -> list[np.ndarray]:
    n = len(eeg) // EPOCH_SAMPLES
    return [eeg[i * EPOCH_SAMPLES:(i + 1) * EPOCH_SAMPLES] for i in range(n)]


def simulated_sigma(noise_scale: float, seconds: int = 120, seed: int = 0) -> float:
    m = MockUnicorn(p300_amplitude_uv=0.0, noise_scale=noise_scale)
    m._rng, m._t0 = np.random.default_rng(seed), -1e9
    eeg = np.concatenate([m.get_data(4).eeg for _ in range(seconds * SAMPLE_RATE // 4)])
    return band_sigma(split_windows(eeg))


def windows_from_sessions(dirs: list[Path]) -> list[np.ndarray]:
    """Ventanas de sesiones grabadas.  Acepta carpetas de sesión o raíces
    (p. ej. logs/P01): usa continuous.npz si existe, si no epochs.npz."""
    from neurolock.session_schema import find_sessions
    out = []
    for root in dirs:
        for d in (find_sessions(root) or [root]):
            if (d / "continuous.npz").exists():
                with np.load(d / "continuous.npz") as z:
                    out += split_windows(z["eeg"])
            elif (d / "epochs.npz").exists():
                with np.load(d / "epochs.npz") as z:
                    out += [z[k] for k in z.files if k.startswith(("raw_", "epoch_"))]
    return out


def windows_from_recording(seconds: int) -> list[np.ndarray]:
    import os
    from dotenv import load_dotenv
    from neurolock.brain_engine import BrainEngine
    load_dotenv()
    serial = os.environ.get("UNICORN_SERIAL", "")
    if not serial:
        raise SystemExit("UNICORN_SERIAL is empty: --record needs the headset (or LSL).")
    engine = BrainEngine(serial=serial)
    engine.start()
    try:
        print(f"Recording {seconds} s at rest — eyes open, relaxed, no movement…")
        time.sleep(2.0)
        start = engine.buffer.total_written
        time.sleep(seconds)
        eeg = engine.buffer.read_eeg_from(start, engine.buffer.total_written - start)
    finally:
        engine.stop()
    return split_windows(eeg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--record", type=int, metavar="SECONDS")
    src.add_argument("--sessions", type=Path, nargs="+", metavar="DIR")
    args = ap.parse_args()

    windows = windows_from_recording(args.record) if args.record else windows_from_sessions(args.sessions)
    real = band_sigma(windows)
    current = MockUnicorn._NOISE_SCALE
    sim = simulated_sigma(current)
    print(f"Real EEG:   1–10 Hz σ (Cz/Pz/Oz) = {real:.2f} µV   ({len(windows)} windows)")
    print(f"Simulator:  {sim:.2f} µV with noise_scale={current}")
    print(f"→ equivalent noise_scale ≈ {current * real / sim:.2f}  "
          f"(set MockUnicorn._NOISE_SCALE in neurolock/devices.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
