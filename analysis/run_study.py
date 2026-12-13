#!/usr/bin/env python3
"""
analysis/run_study.py — análisis completo del estudio con un solo comando.

    python analysis/run_study.py --logs logs --out results/study        # datos del estudio
    python analysis/run_study.py --simulate 20 --out results/dry_run    # ensayo sin casco

Pasos (los mismos en el ensayo y con los datos reales):
  1. Inventario: sesiones de cada participante frente al protocolo
     (neurolock.study.PROTOCOL), sesiones excluidas, desviaciones e
     incidencias.  Manifiesto con la huella SHA-256 de cada archivo usado.
  2. Conjunto de fondo del producto (en memoria): participantes y corte z
     global, como lo construiría tools/build_background.py.
  3. Evaluación (analysis/evaluate.py): plantillas con S1, intentos en S2/S3,
     FRR / FAR-T1 / FAR-T2 con IC bootstrap, H1, H2, política de 2 intentos,
     sensibilidad y curvas ROC.
  4. Resumen (summary.md): procedencia (commit, datos, semillas), parámetros
     prefijados por el plan, inventario y resultados del sistema principal
     con el veredicto de H1 y H2.
  5. Figuras del artículo (analysis/figures.py → figures/).

Con datos reales solo se analizan las sesiones grabadas con el casco; las del
simulador quedan fuera y se listan (``--any-device`` las incluye, solo para
pruebas).  Se excluyen las sesiones CNIB de septiembre de 2026.  La carpeta de
salida debe estar vacía o no existir: cada corrida queda completa y aparte.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from evaluate import EXCLUDED_DATES, MAX_ATTEMPTS, PRIMARY, evaluate  # noqa: E402
from figures import make_figures  # noqa: E402
from neurolock.decision import SPRTConfig  # noqa: E402
from neurolock.identity import (  # noqa: E402
    MIN_BACKGROUND_SUBJECTS, Z_FAR_TARGET, BackgroundSet, background_z_cut,
)
from neurolock.session_schema import find_sessions, recorded_with_headset  # noqa: E402
from neurolock.study import (  # noqa: E402
    ENROLL_BLOCKS, MAX_GAP, MIN_GAP, PROTOCOL, _parse, incidents,
)

ALPHA_H1 = 0.05          # docs/PlanAnalisis.md §5


# ── 1. Inventario ─────────────────────────────────────────────────────────────
def _exclusion(meta: dict, headset_only: bool) -> str:
    if EXCLUDED_DATES[0] <= meta["started_at"][:10] <= EXCLUDED_DATES[1]:
        return "CNIB Sept 2026"
    if headset_only and not recorded_with_headset(meta):
        return f"not headset ({meta.get('device', {}).get('type', '?')})"
    return ""


def scan_sessions(root: Path, headset_only: bool) -> list[dict]:
    """One row per block folder (the monitor recordings are not blocks)."""
    rows = []
    for d in find_sessions(root):
        rel = d.relative_to(root)
        if rel.parts and rel.parts[0] == "monitor":
            continue
        try:
            meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
            rows.append({
                "path": d, "subject": meta["subject_id"],
                "session": int(meta["session_number"]), "block_type": meta["block_type"],
                "started_at": _parse(meta["started_at"]),
                "verdict": (meta.get("quality") or {}).get("verdict", "?"),
                "decision": (meta.get("result") or {}).get("decision") or "",
                "device": (meta.get("device") or {}).get("type", "?"),
                "excluded": _exclusion(meta, headset_only)})
        except Exception as exc:                      # unreadable block: listed, not used
            rows.append({"path": d, "subject": rel.parts[0] if rel.parts else "?",
                         "session": 0, "block_type": "?", "started_at": None,
                         "verdict": "?", "decision": "", "device": "?",
                         "excluded": f"unreadable ({exc})"})
    return rows


def inventory(root: Path, blocks: list[dict]) -> tuple[list[dict], list[str]]:
    """(one row per participant, protocol deviations)."""
    used = [b for b in blocks if not b["excluded"]]
    subjects = sorted({b["subject"] for b in used})
    rows, deviations = [], []
    for subj in subjects:
        mine = [b for b in used if b["subject"] == subj]
        row = {"subject": subj}
        prev_start = None
        for s, need in PROTOCOL.items():
            sb = [b for b in mine if b["session"] == s]
            ok = Counter(b["block_type"] for b in sb if b["verdict"] == "OK")
            row[f"S{s}"] = " ".join(f"{t} {ok.get(t, 0)}/{n}" for t, n in need.items())
            row[f"S{s}_complete"] = all(ok.get(t, 0) >= n for t, n in need.items())
            row[f"S{s}_failed_gate"] = sum(1 for b in sb if b["verdict"] != "OK")
            row[f"S{s}_incidents"] = len(incidents(root, subj, s))
            start = min((b["started_at"] for b in sb), default=None)
            row[f"S{s}_date"] = start.date().isoformat() if start else ""
            if sb and not row[f"S{s}_complete"]:
                deviations.append(f"{subj} S{s}: incomplete ({row[f'S{s}']})")
            for t in sorted({b["block_type"] for b in sb} - set(need)):
                deviations.append(f"{subj} S{s}: {t} blocks are not part of this session "
                                  f"(the evaluation ignores them)")
            for t, n in need.items():
                if ok.get(t, 0) > n:
                    deviations.append(f"{subj} S{s}: {ok[t]} valid {t} blocks (protocol {n})")
            if start and prev_start:
                gap = start - prev_start
                if not (MIN_GAP <= gap <= MAX_GAP):
                    deviations.append(f"{subj} S{s}: {gap.total_seconds() / 86400:.1f} days "
                                      f"after S{s - 1} (protocol 1–14)")
            prev_start = start or prev_start
        row["complete"] = all(row[f"S{s}_complete"] for s in PROTOCOL)
        rows.append(row)
    return rows, deviations


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(root: Path, blocks: list[dict], path: Path) -> str:
    """SHA-256 of every file of the blocks analysed; returns the hash of the
    whole list (one value that identifies the dataset)."""
    lines = []
    for b in blocks:
        if b["excluded"]:
            continue
        for f in sorted(p for p in b["path"].rglob("*") if p.is_file()):
            lines.append((f.relative_to(root).as_posix(), f.stat().st_size, _sha256(f)))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "bytes", "sha256"])
        w.writerows(lines)
    return hashlib.sha256("\n".join(f"{a},{b},{c}" for a, b, c in lines).encode()).hexdigest()


# ── 2. Conjunto de fondo ──────────────────────────────────────────────────────
def background_summary(root: Path, include_simulated: bool) -> dict:
    bg = BackgroundSet.from_sessions(root, include_simulated=include_simulated)
    out = {"participants": len(bg.blocks), "blocks": sum(len(b) for b in bg.blocks.values()),
           "z_cut": None, "note": ""}
    try:
        out["z_cut"] = background_z_cut(bg)
    except ValueError as exc:
        out["note"] = str(exc)
    return out


# ── Procedencia ───────────────────────────────────────────────────────────────
def provenance() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    import scipy
    return {"commit": git("rev-parse", "HEAD") or "unknown",
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform()}


# ── 4. Resumen ────────────────────────────────────────────────────────────────
def _pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f} %"


def _ci(ci) -> str:
    return "" if not ci else f" [{100 * ci[0]:.1f}–{100 * ci[1]:.1f}]"


def write_summary(out: Path, ctx: dict) -> str:
    res, inv, dev = ctx["result"], ctx["inventory"], ctx["deviations"]
    m, ci = res["metrics"], res.get("ci95", {})
    tx = res.get("attempts_policy", {}).get("metrics", {})
    prov, sim = ctx["provenance"], res["simulated"]
    L = []
    if sim:
        L += ["> **SIMULATED DATA.** This run tests the analysis; the numbers depend on the "
              "simulator's assumptions and are not results of the system.", ""]
    L += ["# Soude — study analysis", "",
          f"- Run: {ctx['finished']} ({ctx['seconds']:.0f} s)",
          f"- Command: `{ctx['command']}`",
          f"- Data: `{ctx['root']}` — {ctx['n_used']} blocks analysed, dataset SHA-256 "
          f"`{ctx['dataset_hash'][:16]}…` (manifest.csv)",
          f"- Code: commit `{prov['commit'][:12]}`"
          + (" **with uncommitted changes**: commit them before the confirmatory run"
             if prov["dirty"] else ""),
          f"- Python {prov['python']}, numpy {prov['numpy']}, scipy {prov['scipy']}; "
          f"bootstrap {res['n_bootstrap']} resamples, seed {res['seed']}", ""]

    sprt = SPRTConfig()
    params = [("Primary system", "K+ID", PRIMARY),
              ("Identity threshold, FAR target on S1", f"{Z_FAR_TARGET:.0%}",
               f"{res['id_far_target']:.0%}"),
              ("SPRT α / β / clip", "0.01 / 0.05 / 1.0",
               f"{sprt.alpha} / {sprt.beta} / {sprt.llr_clip}"),
              ("Enrollment blocks (S1)", "5", str(ENROLL_BLOCKS)),
              ("Attempts, secondary policy", "2", str(MAX_ATTEMPTS)),
              ("Background participants, minimum", "5", str(MIN_BACKGROUND_SUBJECTS))]
    L += ["## Parameters fixed by the plan", "", "| Parameter | Plan | This run |", "|---|---|---|"]
    for name, plan, used in params:
        flag = "" if plan == used else " **deviation**"
        L.append(f"| {name} | {plan} | {used}{flag} |")

    n_complete = sum(1 for r in inv if r["complete"])
    excl = Counter(b["excluded"] for b in ctx["blocks"] if b["excluded"])
    fte = [s for s, i in res["templates"].items() if "error" in i]
    L += ["", "## Inventory", "",
          f"- Participants: {len(inv)}; with S1–S3 complete: {n_complete}",
          f"- Failed to enroll (FTE): {len(fte)}" + (f" ({', '.join(fte)})" if fte else ""),
          "- Excluded blocks: " + (", ".join(f"{n} {why}" for why, n in excl.most_common())
                                   or "none"),
          f"- Protocol deviations: {len(dev)} (inventory.md)", ""]

    bg = ctx["background"]
    L += ["## Product background set", "",
          f"{bg['participants']} participants, {bg['blocks']} S1 blocks; global cut "
          + (f"z ≥ {bg['z_cut']:+.3f}" if bg["z_cut"] is not None else f"not available ({bg['note']})")
          + ". This is what `tools/build_background.py` would save for later enrollments; "
          "the evaluation builds its own background per attempt, without the attacker.", ""]

    def row(name, mm, cc):
        return (f"| {name} | {_pct(mm.get(f'{PRIMARY}/FRR'))}{_ci(cc.get(f'{PRIMARY}/FRR'))} | "
                f"{_pct(mm.get(f'{PRIMARY}/FAR_T1'))}{_ci(cc.get(f'{PRIMARY}/FAR_T1'))} | "
                f"{_pct(mm.get(f'{PRIMARY}/FAR_T2'))}{_ci(cc.get(f'{PRIMARY}/FAR_T2'))} |")
    L += [f"## Primary system ({PRIMARY})", "",
          "| Policy | FRR | FAR T1 (naive) | FAR T2 (informed) |", "|---|---|---|---|",
          row("Per attempt (main)", m, ci),
          row(f"Up to {MAX_ATTEMPTS} attempts", tx, res.get("attempts_policy", {}).get("ci95", {})),
          "", f"Attempts: {m.get('n/genuine', 0)} genuine, {m.get('n/T1', 0)} T1, "
              f"{m.get('n/T2', 0)} T2; FTA {_pct(m.get('FTA'))}. 95 % CI by participant bootstrap.",
          ""]

    h1 = res.get("h1") or {}
    p = h1.get("p", float("nan"))
    h1_ok = p == p and p < ALPHA_H1
    d = m.get(f"{PRIMARY}/dFAR_T2_vs_baseline")
    dci = ci.get(f"{PRIMARY}/dFAR_T2_vs_baseline")
    h2_ok = bool(dci) and dci[0] > 0
    L += ["## Hypotheses", "",
          f"- **H1** (genuine ΔP300 > naive impostor, one-sided Wilcoxon, α = {ALPHA_H1}): "
          + (f"n = {h1['n']}, median difference {h1['median_difference_uv']:+.2f} µV, "
             f"p = {p:.2g} → **{'supported' if h1_ok else 'not supported'}**"
             if p == p else f"not computable (n = {h1.get('n', 0)} participants, need 5)"),
          f"- **H2** (FAR-T2 baseline − {PRIMARY}, CI must exclude 0): "
          + (f"{100 * d:+.1f} pts [{100 * dci[0]:+.1f}, {100 * dci[1]:+.1f}] → "
             f"**{'supported' if h2_ok else 'not supported'}**" if d is not None and dci else
             "not computable (no bootstrap)"),
          f"- Cost in FRR (reported with H2): baseline {_pct(m.get('baseline/FRR'))} → "
          f"{PRIMARY} {_pct(m.get(f'{PRIMARY}/FRR'))}", ""]
    if sim:
        L += ["The verdicts above are about simulated data.", ""]
    L += ["## Files", "",
          "- `eval/report.md`: full evaluation (all systems, ROC, sensitivity); "
          "`eval/metrics.json`, `eval/attempts.csv`, `eval/roc_*.png`",
          "- `inventory.md`, `inventory.csv`: sessions per participant and deviations",
          "- `manifest.csv`: SHA-256 of every file analysed", "- `run.json`: provenance",
          "- `figures/`: paper figures (PDF, PNG, CSV of the plotted values) and draft captions"]
    text = "\n".join(L) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


def write_inventory(out: Path, inv: list[dict], dev: list[str], blocks: list[dict]) -> None:
    if inv:
        with open(out / "inventory.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(inv[0]))
            w.writeheader()
            w.writerows(inv)
    L = ["# Inventory", "", "| Participant | " + " | ".join(f"S{s}" for s in PROTOCOL)
         + " | Complete |", "|---|" + "---|" * (len(PROTOCOL) + 1)]
    for r in inv:
        cells = []
        for s in PROTOCOL:
            c = (f"{r[f'S{s}_date']} {r[f'S{s}']}" if r[f"S{s}_date"] else "—")
            if r[f"S{s}_failed_gate"]:
                c += f", {r[f'S{s}_failed_gate']} failed gate"
            if r[f"S{s}_incidents"]:
                c += f", {r[f'S{s}_incidents']} incident(s)"
            cells.append(c)
        L.append(f"| {r['subject']} | " + " | ".join(cells) + f" | {'yes' if r['complete'] else 'no'} |")
    L += ["", "## Protocol deviations", ""] + ([f"- {d}" for d in dev] or ["None."])
    excl = [b for b in blocks if b["excluded"]]
    L += ["", "## Excluded blocks", ""] + (
        [f"- `{b['path']}`: {b['excluded']}" for b in excl] or ["None."])
    (out / "inventory.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ── Ejecución ─────────────────────────────────────────────────────────────────
def run_study(root: Path, out: Path, n_boot: int = 2000, seed: int = 0,
              sensitivity: bool = True, id_far: Optional[float] = None,
              headset_only: bool = True, command: str = "", figures: bool = True) -> dict:
    t0 = time.time()
    blocks = scan_sessions(root, headset_only)
    used = [b for b in blocks if not b["excluded"]]
    if not used:
        devs = Counter(b["device"] for b in blocks)
        raise SystemExit(
            f"No blocks to analyse under {root} ({len(blocks)} found"
            + (f": {', '.join(f'{n} {d}' for d, n in devs.items())}" if devs else "")
            + "). For a dry run use --simulate N; to analyse simulator sessions anyway, "
              "--any-device.")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] Inventory: {len(used)} blocks, {len({b['subject'] for b in used})} participants",
          flush=True)
    inv, dev = inventory(root, blocks)
    write_inventory(out, inv, dev, blocks)
    dataset_hash = write_manifest(root, blocks, out / "manifest.csv")

    print("[2/5] Background set", flush=True)
    bg = background_summary(root, include_simulated=not headset_only)

    print("[3/5] Evaluation (templates, attempts, bootstrap, sensitivity)", flush=True)
    result = evaluate(root, out / "eval", n_boot, seed, sensitivity, id_far, headset_only)

    print("[4/5] Summary", flush=True)
    prov = provenance()
    ctx = {"result": result, "inventory": inv, "deviations": dev, "blocks": blocks,
           "background": bg, "provenance": prov, "root": str(root), "n_used": len(used),
           "dataset_hash": dataset_hash, "command": command or "run_study()",
           "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "seconds": time.time() - t0}
    write_summary(out, ctx)
    run = {k: ctx[k] for k in ("root", "n_used", "dataset_hash", "command", "finished",
                               "seconds", "provenance", "background")}
    run.update({"headset_only": headset_only, "n_bootstrap": n_boot, "seed": seed,
                "sensitivity": sensitivity, "id_far_target": result["id_far_target"],
                "simulated": result["simulated"], "deviations": dev})
    (out / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    if figures:
        print("[5/5] Figures", flush=True)
        make_figures(out)
    return ctx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--logs", type=Path, default=Path("logs"), help="session logs (default logs)")
    src.add_argument("--simulate", type=int, metavar="N",
                     help="dry run: simulate N participants into OUT/cohort first")
    ap.add_argument("--out", type=Path, default=Path("results/study"))
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--id-far", type=float, default=None,
                    help=f"identity threshold FAR target (plan: {Z_FAR_TARGET}); "
                         "any other value is reported as a deviation")
    ap.add_argument("--any-device", action="store_true",
                    help="also analyse sessions recorded with the simulator (tests only)")
    sim = ap.add_argument_group("dry run (--simulate)")
    sim.add_argument("--individuality", type=float, default=1.0)
    sim.add_argument("--drift", type=float, default=1.0)
    sim.add_argument("--noise", type=float, default=1.4)
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        print(f"ERROR: {args.out} is not empty; pick a new --out so each run stays whole",
              file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.WARNING)
    command = "python analysis/run_study.py " + " ".join(sys.argv[1:])
    if args.simulate:
        from simulate_cohort import run_cohort
        root = args.out / "cohort"
        print(f"[0/5] Simulating {args.simulate} participants → {root}", flush=True)
        # simulator warnings (no background set, rejected epochs) are noise here
        for name in ("neurolock.biometrics", "neurolock.signal_processing"):
            logging.getLogger(name).setLevel(logging.ERROR)
        run_cohort(args.simulate, root, seed=args.seed, base_noise=args.noise,
                   individuality=args.individuality, drift=args.drift, verbose=False)
        headset_only = False
    else:
        root = args.logs
        if not root.is_dir():
            print(f"ERROR: {root} does not exist", file=sys.stderr)
            return 2
        headset_only = not args.any_device
    run_study(root, args.out, args.boot, args.seed, not args.no_sensitivity, args.id_far,
              headset_only, command)
    print()
    print((args.out / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
