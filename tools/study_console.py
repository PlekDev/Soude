#!/usr/bin/env python3
"""
tools/study_console.py — consola del experimentador (docs/ProtocoloSoude.md).

    python tools/study_console.py overview                 # avance de todos y ventanas de sesión
    python tools/study_console.py status P001              # sesiones y bloques de P001
    python tools/study_console.py next P001 2              # qué bloque toca (sortea el plan la 1.ª vez)
    python tools/study_console.py check P001 2 genuine     # ¿se puede grabar este bloque ahora?
    python tools/study_console.py note P001 2 "reajuste de Pz, 2 min de pausa"
    python tools/study_console.py sheet P001 2             # hoja de registro (Anexo C) en Markdown

Lee y escribe en logs/ (o --logs).  Para sortear la condición del impostor
ingenuo de S2/S3 descifra la plantilla del participante
(data/templates/<sujeto>.tpl, clave SOUDE_TEMPLATE_KEY): la contraseña nunca
se escribe en la línea de comandos.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock import study  # noqa: E402
from neurolock.data_logger import LOG_DIR  # noqa: E402
from neurolock.session_schema import is_valid_pseudonym  # noqa: E402

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "data" / "templates"


def _password_for(subject: str) -> list[int]:
    from neurolock.biometrics import key_from_env, load_template
    path = TEMPLATES_DIR / f"{subject}.tpl"
    if not path.exists():
        raise SystemExit(f"ERROR: no template for {subject} at {path} (complete S1 first).")
    return list(load_template(path, key_from_env(), expected_subject=subject).target_ids)


def _print_check(c: study.Check) -> None:
    for e in c.errors:
        print(f"  ✗ {e}")
    for w in c.warnings:
        print(f"  ⚠ {w}")
    if c.ok and not c.warnings:
        print("  ✓ consistent with the protocol")


def cmd_overview(a) -> int:
    rows = study.overview(a.logs)
    if not rows:
        print(f"No participants under {a.logs}")
        return 0
    print(f"{'participant':<12} {'sessions':<10} {'next':<6} {'status':<12} window")
    for r in rows:
        win = (f"{r['window'][0].astimezone():%Y-%m-%d %H:%M} → "
               f"{r['window'][1].astimezone():%Y-%m-%d}" if r["window"] else "")
        done = ",".join(f"S{s}" for s in r["complete_sessions"]) or "-"
        nxt = f"S{r['next_session']}" if r["next_session"] else "-"
        print(f"{r['subject']:<12} {done:<10} {nxt:<6} {r['status']:<12} {win}")
    return 0


def cmd_status(a) -> int:
    for s in study.PROTOCOL:
        st = study.session_status(a.logs, a.subject, s)
        need = ", ".join(f"{n} {t}" for t, n in study.PROTOCOL[s].items())
        state = "complete" if st.complete else ("in progress" if st.blocks else "not started")
        print(f"S{s} ({need}): {state}")
        for b in st.blocks:
            print(f"   {b.started_at.astimezone():%Y-%m-%d %H:%M}  {b.block_type:<15} "
                  f"{b.verdict:<6} {b.decision}")
        for i in study.incidents(a.logs, a.subject, s):
            print(f"   note: {i['note']}")
    return 0


def cmd_next(a) -> int:
    st = study.session_status(a.logs, a.subject, a.session)
    pw = _password_for(a.subject) if a.session > 1 else None
    plan = study.get_plan(a.logs, a.subject, a.session, pw)
    print(f"{a.subject} S{a.session} — plan: {' → '.join(plan.order)}")
    nxt = st.next_block(plan)
    if nxt is None:
        print("Session complete.")
        return 0
    left = ", ".join(f"{n} {t}" for t, n in st.remaining().items() if n)
    print(f"Next block: {nxt}   (missing valid: {left})")
    if nxt == "impostor_naive":
        print(plan.naive_instruction())
    print("Check:")
    _print_check(study.check_new_block(a.logs, a.subject, a.session, nxt))
    return 0


def cmd_check(a) -> int:
    c = study.check_new_block(a.logs, a.subject, a.session, a.block_type,
                              now=datetime.now(timezone.utc))
    _print_check(c)
    return 0 if c.ok else 1


def cmd_note(a) -> int:
    path = study.add_incident(a.logs, a.subject, a.session, " ".join(a.text))
    print(f"Noted in {path}")
    return 0


def cmd_sheet(a) -> int:
    print(study.session_sheet(a.logs, a.subject, a.session), end="")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--logs", type=Path, default=LOG_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("overview")
    for name in ("status", "next", "check", "note", "sheet"):
        p = sub.add_parser(name)
        p.add_argument("subject")
        if name != "status":
            p.add_argument("session", type=int, choices=(1, 2, 3))
        if name == "check":
            p.add_argument("block_type", choices=("enrollment", "genuine", "impostor_naive"))
        if name == "note":
            p.add_argument("text", nargs="+")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if getattr(a, "subject", None) is not None and not is_valid_pseudonym(a.subject):
        print("ERROR: subject must be a pseudonym (letters, digits, '-', '_')", file=sys.stderr)
        return 2
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
