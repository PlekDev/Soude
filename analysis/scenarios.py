#!/usr/bin/env python3
"""
analysis/scenarios.py — escenarios pesimistas en simulación (docs/PlanAnalisis.md §9.4).

¿Qué tan mal podría salir el estudio si las personas se parecen más entre sí,
o cambian más de un día a otro, de lo que supone el simulador?  Genera
cohortes con el protocolo completo, las evalúa con analysis/evaluate.py y
resume K + ID (sistema principal) y H1/H2.

    python analysis/scenarios.py --out results/scenarios            # cuadrícula completa
    python analysis/scenarios.py --out results/scenarios --quick    # 1 semilla, sin tamaño de muestra

Escenarios (individualidad = diferencias entre personas; deriva = variación
entre días, ver simulate_cohort.py):

    base          individualidad 1    deriva 1    ruido 1,4
    alike         0,5                 1           1,4
    drift         1                   2           1,4
    alike+drift   0,5                 2           1,4
    worst         0,5                 2           2,0

Tamaño de muestra: una cohorte de 40 personas del escenario alike+drift,
evaluada con subconjuntos aleatorios de 20, 30 y 40 participantes.

DATOS SIMULADOS: dicen cómo responde el análisis a supuestos peores, no cuál
será el resultado del estudio.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock.study import ENROLL_BLOCKS  # noqa: E402

SCENARIOS = {
    "base": dict(individuality=1.0, drift=1.0, noise=1.4),
    "alike": dict(individuality=0.5, drift=1.0, noise=1.4),
    "drift": dict(individuality=1.0, drift=2.0, noise=1.4),
    "alike+drift": dict(individuality=0.5, drift=2.0, noise=1.4),
    "worst": dict(individuality=0.5, drift=2.0, noise=2.0),
}
SIZE_SCENARIO = "alike+drift"
SIZES = (20, 30, 40)
SUBSETS = 3                     # random subsets per size (< 40)


def _cohort(args):
    name, seed, n, cfg, out, n_enroll = args
    import logging
    logging.basicConfig(level=logging.ERROR)
    from simulate_cohort import run_cohort
    out = Path(out)
    if not (out / "truth.json").exists():
        if out.exists():
            shutil.rmtree(out)
        run_cohort(n, out, seed=seed, base_noise=cfg["noise"], verbose=False,
                   individuality=cfg["individuality"], drift=cfg["drift"], n_enroll=n_enroll)
    return str(out)


def _evaluate(args):
    root, out, n_boot, id_far = args
    import logging
    logging.basicConfig(level=logging.ERROR)
    from evaluate import evaluate
    out = Path(out)
    if not (out / "metrics.json").exists():
        evaluate(Path(root), out, n_boot=n_boot, sensitivity=False, id_far=id_far)
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def _subset(root: Path, dst: Path, n: int, seed: int) -> Path:
    """Copy (hard links) of ``n`` random participants of ``root``."""
    if (dst / "truth.json").exists():
        return dst
    people = sorted(p.name for p in root.iterdir() if p.is_dir())
    pick = random.Random(seed).sample(people, n)
    dst.mkdir(parents=True, exist_ok=True)
    for p in pick:
        shutil.copytree(root / p, dst / p, copy_function=os.link, dirs_exist_ok=True)
    shutil.copy(root / "truth.json", dst / "truth.json")
    return dst


def _row(res: dict) -> dict:
    m, ci = res["metrics"], res.get("ci95", {})
    tx = res.get("attempts_policy", {}).get("metrics", {})
    d = ci.get("K+ID/dFAR_T2_vs_baseline") or [float("nan")] * 2
    return {"frr": m.get("K+ID/FRR"), "far_t1": m.get("K+ID/FAR_T1"),
            "far_t2": m.get("K+ID/FAR_T2"), "k_far_t2": m.get("K/FAR_T2"),
            "base_far_t2": m.get("baseline/FAR_T2"),
            "h2": m.get("K+ID/dFAR_T2_vs_baseline"), "h2_lo": d[0], "h2_hi": d[1],
            "h1_p": (res.get("h1") or {}).get("p"),
            "frr2": tx.get("K+ID/FRR"), "far_t2_2": tx.get("K+ID/FAR_T2"),
            "id_auc_t2": res.get("roc", {}).get("ID/T2", {}).get("auc")}


def _pct(x):
    return "—" if x is None or x != x else f"{100 * x:.0f} %"


def report(rows: dict, sizes: dict, out: Path, id_far: float | None = None,
           n_enroll: int = 4) -> str:
    from neurolock.identity import Z_FAR_TARGET
    far = Z_FAR_TARGET if id_far is None else id_far
    suffix = ("" if id_far is None else f"_far{round(100 * id_far)}") + \
        ("" if n_enroll == 4 else f"_e{n_enroll}")
    L = ["> **SIMULATED DATA.** How the analysis responds to worse assumptions; not a "
         "result of the study.", "", "# Pessimistic scenarios — primary system K + ID", "",
         f"Identity threshold: normalized, FAR target {100 * far:.0f} % on S1. "
         f"Enrollment: {n_enroll} valid S1 blocks.", "",
         "| Scenario | seed | FRR | FAR T1 | FAR T2 | FAR T2 (K) | FAR T2 (amplitude rule) | "
         "H2 reduction [95 % CI] | H1 p | 2 attempts: FRR / FAR T2 | ID AUC vs T2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (name, seed), r in rows.items():
        cfg = SCENARIOS[name]
        L.append(f"| {name} (ind {cfg['individuality']}, drift {cfg['drift']}, noise "
                 f"{cfg['noise']}) | {seed} | {_pct(r['frr'])} | {_pct(r['far_t1'])} | "
                 f"{_pct(r['far_t2'])} | {_pct(r['k_far_t2'])} | {_pct(r['base_far_t2'])} | "
                 f"{100 * r['h2']:+.0f} pts [{100 * r['h2_lo']:+.0f}, {100 * r['h2_hi']:+.0f}]"
                 f"{' ✓' if r['h2_lo'] > 0 else ' ✗'} | "
                 f"{r['h1_p']:.1g} | {_pct(r['frr2'])} / {_pct(r['far_t2_2'])} | "
                 f"{r['id_auc_t2']:.2f} |")
    if sizes:
        L += ["", f"## Sample size ({SIZE_SCENARIO}, 40-participant cohort, random subsets)", "",
              "| Participants | subset | FRR | FAR T2 | H2 reduction [95 % CI] | CI width | H1 p |",
              "|---|---|---|---|---|---|---|"]
        for (n, k), r in sizes.items():
            L.append(f"| {n} | {k} | {_pct(r['frr'])} | {_pct(r['far_t2'])} | "
                     f"{100 * r['h2']:+.0f} pts [{100 * r['h2_lo']:+.0f}, {100 * r['h2_hi']:+.0f}]"
                     f"{' ✓' if r['h2_lo'] > 0 else ' ✗'} | {100 * (r['h2_hi'] - r['h2_lo']):.0f} pts | "
                     f"{r['h1_p']:.1g} |")
    L += ["", "✓ = H2 supported (the CI of the FAR-T2 reduction excludes 0)."]
    text = "\n".join(L) + "\n"
    (out / f"report{suffix}.md").write_text(text, encoding="utf-8")
    (out / f"summary{suffix}.json").write_text(json.dumps(
        {"scenarios": {f"{k[0]}/{k[1]}": v for k, v in rows.items()},
         "sizes": {f"{k[0]}/{k[1]}": v for k, v in sizes.items()}}, indent=2), encoding="utf-8")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--out", type=Path, default=Path("results/scenarios"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--quick", action="store_true", help="first seed only, no sample-size study")
    ap.add_argument("--enroll", type=int, default=ENROLL_BLOCKS,
                    help=f"valid S1 enrollment blocks (protocol: {ENROLL_BLOCKS}); each value has "
                         "its own cohorts; the sample-size study runs only for the protocol value")
    ap.add_argument("--id-far", type=float, default=None,
                    help="FAR target of the identity threshold (default: the operating point); "
                         "reuses the cohorts, separate eval folder and report")
    a = ap.parse_args()
    seeds = a.seeds[:1] if a.quick else a.seeds
    sizes_study = not a.quick and a.enroll == ENROLL_BLOCKS
    data = a.out / ("cohorts" if a.enroll == 4 else f"cohorts_e{a.enroll}")
    ev = a.out / (("eval" if a.id_far is None else f"eval_far{round(100 * a.id_far)}")
                  + ("" if a.enroll == 4 else f"_e{a.enroll}"))
    jobs = [(name, s, 20, cfg, str(data / f"{name}_s{s}"), a.enroll)
            for name, cfg in SCENARIOS.items() for s in seeds]
    if sizes_study:
        jobs.append((SIZE_SCENARIO, 100, 40, SCENARIOS[SIZE_SCENARIO],
                     str(data / f"{SIZE_SCENARIO}_n40"), a.enroll))
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(_cohort, jobs))
        evals = [(str(data / f"{n}_s{s}"), str(ev / f"{n}_s{s}"), a.boot, a.id_far)
                 for n in SCENARIOS for s in seeds]
        size_keys = []
        if sizes_study:
            big = data / f"{SIZE_SCENARIO}_n40"
            for n in SIZES:
                for k in range(1 if n == 40 else SUBSETS):
                    root = big if n == 40 else _subset(big, data / f"n{n}_{k}", n, seed=k)
                    evals.append((str(root), str(ev / f"n{n}_{k}"), a.boot, a.id_far))
                    size_keys.append((n, k))
        results = list(pool.map(_evaluate, evals))
    keys = [(n, s) for n in SCENARIOS for s in seeds]
    rows = {k: _row(r) for k, r in zip(keys, results[:len(keys)])}
    sizes = {k: _row(r) for k, r in zip(size_keys, results[len(keys):])}
    print(report(rows, sizes, a.out, a.id_far, a.enroll))
    return 0


if __name__ == "__main__":
    sys.exit(main())
