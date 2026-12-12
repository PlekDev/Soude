#!/usr/bin/env python3
"""
tools/build_background.py — construye el conjunto de fondo del factor de
identidad (K + ID) a partir de las sesiones S1 de enrolamiento registradas.

Guarda, cifradas con SOUDE_TEMPLATE_KEY, las características (medias de
50 ms × 8 canales) de las épocas objetivo de cada bloque S1 que pasó la
compuerta de calidad, por participante (pseudónimo).  Es EEG derivado de
terceros: el archivo es sensible, va en data/ (fuera de git) y no se comparte.

    python tools/build_background.py                     # logs/ → data/background.bkg
    python tools/build_background.py --logs logs --out data/background.bkg

Se excluyen las sesiones CNIB de septiembre de 2026 y los datos simulados
(``--include-simulated`` solo para pruebas).  Hacen falta al menos
MIN_BACKGROUND_SUBJECTS participantes distintos del que se enrola para que la
plantilla lleve el factor de identidad.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock.biometrics import KEY_ENV_VAR, key_from_env  # noqa: E402
from neurolock.identity import (  # noqa: E402
    DEFAULT_BACKGROUND, MIN_BACKGROUND_SUBJECTS, Z_FAR_TARGET, BackgroundSet, background_z_cut,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--out", type=Path, default=DEFAULT_BACKGROUND)
    ap.add_argument("--include-simulated", action="store_true",
                    help="incluir sesiones simuladas (solo pruebas, nunca en el estudio)")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    try:
        key = key_from_env()
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc} ({KEY_ENV_VAR})", file=sys.stderr)
        return 2
    bg = BackgroundSet.from_sessions(args.logs, include_simulated=args.include_simulated)
    if not bg.blocks:
        print(f"ERROR: no valid S1 enrollment blocks under {args.logs}", file=sys.stderr)
        return 1
    n = len(bg.blocks)
    try:
        bg.meta["z_cut"] = background_z_cut(bg)
        bg.meta["z_far_target"] = Z_FAR_TARGET
        print(f"Global identity cut (FAR target {Z_FAR_TARGET:.0%} on S1): z ≥ {bg.meta['z_cut']:+.3f}")
    except ValueError as exc:
        print(f"AVISO: sin corte global ({exc}); los umbrales usarán el igual error de S1.")
    bg.save(args.out, key)
    print(f"Background set → {args.out}: {n} participants, "
          f"{sum(len(b) for b in bg.blocks.values())} blocks")
    if n <= MIN_BACKGROUND_SUBJECTS:
        print(f"AVISO: un participante nuevo necesita ≥{MIN_BACKGROUND_SUBJECTS} participantes "
              f"en el fondo distintos de él; hasta entonces su plantilla decide solo con K.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
