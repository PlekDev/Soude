#!/usr/bin/env python3
"""
analysis/figures.py — figuras del artículo a partir de una corrida de
analysis/run_study.py.

    python analysis/figures.py --run results/study

Lee ``run.json`` (carpeta de datos), ``eval/attempts.csv`` y
``eval/metrics.json``, y escribe en ``<run>/figures/``, para cada figura, un
PDF vectorial (fuentes incrustadas, ancho de una columna IEEE), un PNG a
300 ppp y el CSV con los valores graficados:

  fig1_erp            ERP promedio (Cz/Pz/Oz): símbolos de la contraseña en
                      bloques genuinos y de impostor ingenuo, y el resto de
                      símbolos en los genuinos; banda = EEM entre participantes.
  fig2_h1             ΔP300 por participante, genuino frente a impostor
                      ingenuo (H1), con la mediana.
  fig3_operating      FRR frente a FAR-T2 de cada sistema con IC 95 % (H2).
  fig4_decision_time  Fracción acumulada de decisiones del SPRT por tiempo.

Si los datos son simulados, cada figura lo dice en la propia imagen.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from neurolock.hardware import P300_CHANNELS, SAMPLE_RATE  # noqa: E402
from neurolock.session_schema import _records, load_session  # noqa: E402
from neurolock.stimulus_runner import BLOCK_DURATION_S  # noqa: E402
from neurolock.signal_processing import (  # noqa: E402
    EPOCH_SAMPLES, P300_OFFSET_S, P300_ONSET_S, AuthenticationPipeline,
)

# ── Estilo (paleta validada: 3 primeros slots, todos los pares) ──────────────
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
GRID, AXIS, MUTED, WASH = "#e7e7e7", "#c2c2c2", "#9c9c9c", "#efefef"
COL_W = 3.5                       # in: one IEEE column
SYSTEM_LABELS = {"baseline": "Amplitude rule", "K": "K", "K+B": "K+B", "K+ID": "K+ID"}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}


def _stamp(ax, simulated: bool) -> None:
    if simulated:
        ax.text(1.0, 1.02, "SIMULATED DATA", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6, color=INK2, fontweight="bold")


def _legend_below(ax) -> None:
    """Legend under the x-axis label: it never covers data, wherever the
    curves fall."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=2.4,
              columnspacing=1.2, borderaxespad=0)


def _save(fig, out: Path, name: str, rows: list[dict]) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    if rows:
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def _read_attempts(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        r["fta"] = r["fta"] == "True"
        for k in ("delta_uv", "decision_time_s"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
        rows.append(r)
    return rows


# ── Fig. 1: ERP ───────────────────────────────────────────────────────────────
def erp_by_participant(attempts: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """{condition: {subject: mean P300-channel waveform}} from the blocks that
    passed the gate.  Conditions: genuine/password, genuine/other, naive/password."""
    acc: dict[str, dict[str, list[np.ndarray]]] = {}
    seen = set()
    for r in attempts:
        if r["fta"] or r["kind"] not in ("genuine", "T1") or r["block"] in seen:
            continue
        seen.add(r["block"])
        meta, rows, raws = load_session(r["block"])
        targets = sorted({int(x["image_id"]) for x in rows if x["is_target"] == "1"})
        pipe = AuthenticationPipeline(None, target_ids=targets)
        pipe.ingest_raw(_records(rows, raws))
        ep = pipe.get_epochs_in_order()
        subj = r["claimed"]
        for is_t, cond in ((True, "password"), (False, "other")):
            if r["kind"] == "T1" and not is_t:
                continue
            x = [e[:, P300_CHANNELS].mean(axis=1) for e, t in ep if t == is_t]
            if x:
                key = f"{'genuine' if r['kind'] == 'genuine' else 'naive'}/{cond}"
                acc.setdefault(key, {}).setdefault(subj, []).append(np.mean(x, axis=0))
    return {c: {s: np.mean(v, axis=0) for s, v in d.items()} for c, d in acc.items()}


def fig_erp(attempts, out: Path, simulated: bool) -> dict:
    per = erp_by_participant(attempts)
    t = np.arange(EPOCH_SAMPLES) / SAMPLE_RATE * 1000
    series = [("genuine/password", "Genuine, password", BLUE, "-"),
              ("naive/password", "Naive impostor, password", ORANGE, "--"),
              ("genuine/other", "Genuine, other symbols", MUTED, ":")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    ax.axvspan(P300_ONSET_S * 1000, P300_OFFSET_S * 1000, color=WASH, lw=0, zorder=0)
    ax.text((P300_ONSET_S + P300_OFFSET_S) / 2 * 1000, 0.98, "P300 window",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=INK2)
    ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
    rows, n = [], {}
    for key, label, color, ls in series:
        if key not in per:
            continue
        w = np.array(list(per[key].values()))
        n[key] = len(w)
        m = w.mean(axis=0)
        sem = w.std(axis=0, ddof=1) / np.sqrt(len(w)) if len(w) > 1 else np.zeros_like(m)
        ax.fill_between(t, m - sem, m + sem, color=color, alpha=0.12, lw=0, zorder=2)
        ax.plot(t, m, color=color, ls=ls, label=label, zorder=3)
        for ti, mi, si in zip(t, m, sem):
            rows.append({"condition": key, "t_ms": round(float(ti), 1),
                         "mean_uv": float(mi), "sem_uv": float(si), "n": len(w)})
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time after stimulus (ms)")
    ax.set_ylabel("Amplitude, Cz/Pz/Oz (µV)")
    _legend_below(ax)
    _stamp(ax, simulated)
    _save(fig, out, "fig1_erp", rows)
    return n


# ── Fig. 2: H1 por participante ──────────────────────────────────────────────
def h1_pairs(attempts: list[dict]) -> list[tuple[str, float, float]]:
    """(subject, mean genuine ΔP300, mean naive ΔP300): the same values
    evaluate.h1_test compares."""
    per: dict[str, dict[str, list]] = {}
    for r in attempts:
        if r["fta"] or r["kind"] not in ("genuine", "T1") or r["delta_uv"] is None:
            continue
        per.setdefault(r["claimed"], {}).setdefault(r["kind"], []).append(r["delta_uv"])
    return [(s, float(np.mean(v["genuine"])), float(np.mean(v["T1"])))
            for s, v in sorted(per.items()) if v.get("genuine") and v.get("T1")]


def fig_h1(attempts, h1: dict, out: Path, simulated: bool) -> int:
    pairs = h1_pairs(attempts)
    fig, ax = plt.subplots(figsize=(COL_W * 0.62, 2.1))
    ax.axhline(0, color=INK2, lw=0.8, ls=(0, (6, 4)), zorder=1)
    for _, g, i in pairs:
        ax.plot([0, 1], [i, g], color=AXIS, lw=0.6, zorder=2)
    if pairs:
        ax.scatter([0] * len(pairs), [p[2] for p in pairs], s=10, color=MUTED, lw=0, zorder=3)
        ax.scatter([1] * len(pairs), [p[1] for p in pairs], s=10, color=MUTED, lw=0, zorder=3)
        mi, mg = np.median([p[2] for p in pairs]), np.median([p[1] for p in pairs])
        ax.plot([0, 1], [mi, mg], color=BLUE, lw=1.8, zorder=4)
        ax.scatter([0, 1], [mi, mg], s=28, color=BLUE, edgecolor="white", lw=1.0, zorder=5)
        ax.annotate("median", (1, mg), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks([0, 1], ["Naive\nimpostor", "Genuine"])
    ax.set_xlim(-0.35, 1.45)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("ΔP300 (µV)")
    p = h1.get("p", float("nan"))
    if p == p:
        ax.text(0.02, 0.98, f"n = {h1['n']}\nWilcoxon p = {p:.1g}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color=INK2)
    _stamp(ax, simulated)
    _save(fig, out, "fig2_h1", [{"subject": s, "genuine_uv": g, "naive_uv": i}
                                for s, g, i in pairs])
    return len(pairs)


# ── Fig. 3: puntos de operación ───────────────────────────────────────────────
_OFFSETS = [(5, 4, "left", "bottom"), (5, -4, "left", "top"), (-5, 4, "right", "bottom"),
            (-5, -4, "right", "top"), (0, 7, "center", "bottom"), (0, -7, "center", "top")]


def _place_labels(fig, ax, labels: list[tuple[str, float, float]]) -> None:
    """Direct labels beside their points: the first offset whose box stays in
    the axes and clears the other labels and points; a white backing keeps
    the CI whiskers from crossing the text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    frame = ax.get_window_extent(r)
    pts = [ax.transData.transform((x, y)) for _, x, y in labels]
    taken = []
    for label, x, y in labels:
        best = None
        for dx, dy, ha, va in _OFFSETS:
            t = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=7, color=INK, zorder=4,
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
            bb = t.get_window_extent(r).expanded(1.04, 1.1)
            inside = (bb.x0 >= frame.x0 and bb.x1 <= frame.x1 and bb.y0 >= frame.y0
                      and bb.y1 <= frame.y1)
            clear = not any(bb.overlaps(o) for o in taken) and not any(
                bb.x0 - 4 <= qx <= bb.x1 + 4 and bb.y0 - 4 <= qy <= bb.y1 + 4
                for qx, qy in pts)
            if inside and clear:
                best = t
                break
            t.remove()
        if best is None:                      # nothing clear: the default, still readable
            dx, dy, ha, va = _OFFSETS[0]
            best = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                               ha=ha, va=va, fontsize=7, color=INK, zorder=4,
                               bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none",
                                         alpha=0.85))
        taken.append(best.get_window_extent(r))


def fig_operating(metrics: dict, out: Path, simulated: bool) -> list[dict]:
    m, ci = metrics["metrics"], metrics.get("ci95", {})
    tx = metrics.get("attempts_policy", {})
    pts = [(SYSTEM_LABELS[s], m, ci, s) for s in ("baseline", "K", "K+B", "K+ID")]
    pts.append((f"K+ID, ≤ {tx.get('max_attempts', 2)} attempts",
                tx.get("metrics", {}), tx.get("ci95", {}), "K+ID"))
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    rows, labels = [], []
    for label, mm, cc, s in pts:
        x, y = mm.get(f"{s}/FAR_T2"), mm.get(f"{s}/FRR")
        if x is None or y is None or x != x or y != y:
            continue
        xc = cc.get(f"{s}/FAR_T2") or [x, x]
        yc = cc.get(f"{s}/FRR") or [y, y]
        primary = s == "K+ID"
        color = BLUE if primary else MUTED
        ax.errorbar(100 * x, 100 * y, xerr=[[100 * (x - xc[0])], [100 * (xc[1] - x)]],
                    yerr=[[100 * (y - yc[0])], [100 * (yc[1] - y)]], fmt="none",
                    ecolor=color, elinewidth=0.8, capsize=0, zorder=2, alpha=0.9)
        hollow = "attempts" in label
        ax.scatter(100 * x, 100 * y, s=30, marker="o" if primary else "s",
                   facecolor="white" if hollow else color, edgecolor=color if hollow else "white",
                   lw=1.2 if hollow else 1.0, zorder=3)
        labels.append((label, 100 * x, 100 * y))
        rows.append({"system": label, "far_t2": x, "far_t2_lo": xc[0], "far_t2_hi": xc[1],
                     "frr": y, "frr_lo": yc[0], "frr_hi": yc[1],
                     "far_t1": mm.get(f"{s}/FAR_T1")})
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    _place_labels(fig, ax, labels)
    ax.set_xlabel("FAR, informed impostor (T2, %)")
    ax.set_ylabel("FRR (%)")
    _stamp(ax, simulated)
    _save(fig, out, "fig3_operating", rows)
    return rows


# ── Fig. 4: tiempo de decisión ────────────────────────────────────────────────
def fig_decision_time(attempts, out: Path, simulated: bool) -> dict:
    series = [("genuine", "Genuine", BLUE, "-"), ("T2", "Informed impostor (T2)", ORANGE, "--"),
              ("T1", "Naive impostor (T1)", AQUA, ":")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.axvline(BLOCK_DURATION_S, color=INK2, lw=0.8, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"block end, {BLOCK_DURATION_S:.1f} s", (BLOCK_DURATION_S, 0.5), xytext=(-3, 0),
                textcoords="offset points", ha="right", va="center", rotation=90,
                fontsize=6, color=INK2)
    rows, n = [], {}
    for kind, label, color, ls in series:
        t = np.sort([r["decision_time_s"] for r in attempts
                     if r["kind"] == kind and not r["fta"] and r["decision_time_s"] is not None])
        if not len(t):
            continue
        n[kind] = len(t)
        y = np.arange(1, len(t) + 1) / len(t)
        ax.step(np.r_[0, t], np.r_[0, y], where="post", color=color, ls=ls,
                label=label, zorder=3)
        rows += [{"kind": kind, "decision_time_s": float(a), "cumulative_fraction": float(b)}
                 for a, b in zip(t, y)]
    ax.set_xlim(0, BLOCK_DURATION_S * 1.04)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time to SPRT decision (s)")
    ax.set_ylabel("Cumulative fraction")
    _legend_below(ax)
    _stamp(ax, simulated)
    _save(fig, out, "fig4_decision_time", rows)
    return n


def make_figures(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    attempts = _read_attempts(run_dir / "eval" / "attempts.csv")
    simulated = bool(metrics.get("simulated"))
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    # re-reading the blocks repeats the evaluation's epoch-rejection warnings
    logging.getLogger("neurolock.signal_processing").setLevel(logging.ERROR)
    with plt.rc_context(STYLE):
        n_erp = fig_erp(attempts, out, simulated)
        n_h1 = fig_h1(attempts, metrics.get("h1") or {}, out, simulated)
        fig_operating(metrics, out, simulated)
        n_dt = fig_decision_time(attempts, out, simulated)
    expected = (metrics.get("h1") or {}).get("n")
    if expected is not None and expected != n_h1:
        raise RuntimeError(f"Fig. 2 has {n_h1} participants, the H1 test {expected}")
    captions = [
        "# Figure captions (draft)", "",
        f"**Fig. 1.** Grand-average ERP over Cz, Pz and Oz in sessions 2–3 "
        f"(n = {n_erp.get('genuine/password', 0)} participants). Password symbols in genuine "
        "blocks, the same symbols in naive-impostor blocks (the participant attends other "
        "symbols or none) and the other symbols in genuine blocks. Bands: standard error "
        "across participants; shaded: P300 window.", "",
        f"**Fig. 2.** ΔP300 per participant (n = {n_h1}), mean of their naive-impostor and "
        "genuine blocks; blue: median. H1: one-sided Wilcoxon signed-rank test.", "",
        "**Fig. 3.** Operating points: FRR against FAR for informed impostors (T2) per "
        "system, 95 % CI by participant bootstrap. Templates enrolled only from session 1. "
        "FAR for naive impostors (T1) is in Table X.", "",
        "**Fig. 4.** Cumulative fraction of SPRT decisions by time ("
        + ", ".join(f"{k}: n = {v}" for k, v in n_dt.items())
        + " attempts). Attempts whose evidence runs out are rejected at the end of the block.",
    ]
    if simulated:
        captions += ["", "_Simulated data: these figures test the pipeline; they are not "
                         "results of the system._"]
    (out / "captions.md").write_text("\n".join(captions) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="output folder of run_study.py")
    args = ap.parse_args()
    out = make_figures(args.run)
    print(f"Figures → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
