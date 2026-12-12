"""
tools/enroll.py — Enrolamiento multibloque y creación de la plantilla cifrada.

Corre N bloques del paradigma oddball con las imágenes-contraseña del
usuario, descarta los bloques de mala calidad, entrena el clasificador de
época (K) y la plantilla de identidad (B), y guarda todo cifrado con
AES-256-GCM (clave en SOUDE_TEMPLATE_KEY).

    python tools/enroll.py --subject P01 --targets 3 11 17 --blocks 3
    python tools/enroll.py --subject P01 --targets 3 11 17 --mock   # sin casco

Sin pantalla: muestra el ID de cada estímulo en la consola.  Sirve para el
simulador y para probar el flujo; un enrolamiento real con participantes
debe mostrar las imágenes (consola del experimentador, [P] en el plan EMBC).

Usa un pseudónimo en --subject, nunca el nombre de la persona.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock.biometrics import (  # noqa: E402
    EnrollmentBlock, KEY_ENV_VAR, enroll, key_from_env, save_template,
)
from neurolock.brain_engine import BrainEngine, MockUnicorn  # noqa: E402
from neurolock.data_logger import SessionLogger  # noqa: E402
from neurolock.enrollment import IMAGE_COUNT, run_enrollment_block  # noqa: E402
from neurolock.identity import background_from_env  # noqa: E402
from neurolock.session_schema import is_valid_pseudonym  # noqa: E402


def run_block(engine: BrainEngine, targets: list[int], verbose: bool,
              session_logger=None) -> EnrollmentBlock:
    def on_show(image_id: int, _is_target: bool) -> None:
        if verbose:
            print(f"  img {image_id:02d}", end="\r", flush=True)
    return run_enrollment_block(engine, targets, on_show=on_show, session_logger=session_logger)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True, help="pseudónimo del participante (p. ej. P01)")
    ap.add_argument("--targets", type=int, nargs=3, required=True, metavar="ID",
                    help="las 3 imágenes-contraseña (0–19)")
    ap.add_argument("--blocks", type=int, default=4,
                    help="bloques de enrolamiento (≥2; el protocolo usa 4)")
    ap.add_argument("--session", type=int, default=1, choices=(1, 2, 3),
                    help="número de sesión del protocolo (el enrolamiento es S1)")
    ap.add_argument("--no-log", action="store_true",
                    help="no guardar los bloques en logs/ (solo pruebas)")
    ap.add_argument("--out", type=Path, default=None,
                    help="archivo de salida (por defecto data/templates/<subject>.tpl)")
    ap.add_argument("--mock", action="store_true", help="usar el simulador en vez del casco")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    try:
        key = key_from_env()
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}\nGenera una clave con:\n"
              f"  python -c \"from neurolock.biometrics import generate_key; print(generate_key())\"\n"
              f"y guárdala en {KEY_ENV_VAR} (.env).", file=sys.stderr)
        return 2

    if not is_valid_pseudonym(args.subject):
        print("ERROR: --subject debe ser un pseudónimo (letras, dígitos, '-', '_')", file=sys.stderr)
        return 2
    if any(t < 0 or t >= IMAGE_COUNT for t in args.targets) or len(set(args.targets)) != 3:
        print("ERROR: --targets deben ser 3 IDs distintos entre 0 y 19", file=sys.stderr)
        return 2

    if not args.no_log:
        from neurolock import study
        from neurolock.data_logger import LOG_DIR
        c = study.check_new_block(LOG_DIR, args.subject, args.session, "enrollment")
        for e in c.errors:
            print(f"ERROR (protocolo): {e}", file=sys.stderr)
        for w in c.warnings:
            print(f"AVISO (desviación del protocolo): {w}")
        if not c.ok:
            return 2

    serial = "" if args.mock else os.environ.get("UNICORN_SERIAL", "")
    engine = BrainEngine(serial=serial) if serial else BrainEngine(device=MockUnicorn())
    mock = isinstance(engine._device, MockUnicorn)
    if mock and not args.mock:
        print("Aviso: UNICORN_SERIAL vacío — usando el simulador.")

    engine.start()
    blocks: list[EnrollmentBlock] = []
    try:
        time.sleep(1.0)   # calentar el búfer antes del primer estímulo
        for i in range(args.blocks):
            if not mock:
                input(f"Bloque {i + 1}/{args.blocks}: pulsa Enter cuando el participante esté listo…")
            print(f"Bloque {i + 1}/{args.blocks} en curso…")
            log = None if args.no_log else SessionLogger(args.subject, args.session, "enrollment")
            block = run_block(engine, args.targets, verbose=not mock, session_logger=log)
            if log:
                print(f"  guardado en {log.session_dir}")
            problem = block.quality_problem()
            print(f"  épocas limpias: {block.n_target} target / {block.n_nontarget} non-target, "
                  f"{block.n_rejected} rechazadas" + (f"  → DESCARTADO: {problem}" if problem else ""))
            blocks.append(block)
    finally:
        engine.stop()

    background, bg_note = background_from_env(key)
    print(f"Identidad (K + ID): {bg_note}")
    try:
        report = enroll(blocks, args.subject, args.targets, background=background)
    except ValueError as exc:
        print(f"ERROR: enrolamiento fallido: {exc}", file=sys.stderr)
        return 1

    out = args.out or Path("data/templates") / f"{args.subject}.tpl"
    save_template(report.template, out, key)
    print(f"\nPlantilla cifrada guardada en {out}")
    print(f"  bloques usados: {report.used_blocks}  descartados: {len(report.discarded_blocks)}")
    print(f"  validación cruzada por bloque — B: {[round(b, 3) for b in report.cv_b_scores]}  "
          f"umbral B: {report.template.b_threshold:.3f}")
    print(f"  validación cruzada por bloque — K (SPRT) aceptó {report.cv_k_accepts}/{report.cv_k_blocks}")
    ident = report.template.identity
    if ident is not None:
        print(f"  identidad (K + ID): fondo de {ident.meta['n_background_subjects']} participantes, "
              f"umbral {ident.threshold:+.2f}; validación por bloque "
              f"{[round(g, 2) for g in ident.meta['cv_genuine']]}")
    else:
        print(f"  AVISO: plantilla SIN factor de identidad ({report.identity_note}); "
              f"decidirá solo con K.  El análisis del estudio no se ve afectado.")
    if report.template.b_threshold <= 0.0:
        print("  AVISO: la similitud B entre bloques del propio usuario es muy baja; el umbral B "
              "quedó en 0 y el factor de identidad casi no filtra.  Haz más bloques o revisa "
              "la calidad de la señal.")
    if report.cv_k_accepts < report.cv_k_blocks:
        print("  AVISO: el SPRT no aceptó todos los bloques retenidos; espera rechazos del usuario.")
    print(f"\nPara usarla en la app: SOUDE_TEMPLATE={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
