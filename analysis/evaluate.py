#!/usr/bin/env python3
"""
analysis/evaluate.py — evaluación del estudio (plan EMBC §3.3, §3.4, §4).

Diseño (sin fuga de información):
  * La plantilla de cada participante se enrola SOLO con sus bloques de S1
    que pasaron la compuerta de calidad.  Los umbrales son los de la política
    fijada antes de ver datos: SPRT (α, β) y el umbral B de la validación
    cruzada por bloque de S1.  S2 y S3 solo se evalúan.
  * Intentos (contraseña común):
      genuine  bloque genuino de S2/S3 contra la plantilla de su dueño
      T1       bloque impostor_naive (registrado con la identidad reclamada)
               contra la plantilla reclamada
      T2       bloque genuino de j contra la plantilla de i ≠ j: alguien que
               conoce y atiende la contraseña pero no es el dueño
  * Sistemas (ablación §3.4): baseline (regla de amplitud), K (clasificador +
    SPRT), K+B (K con veto de la plantilla biométrica).
  * T1 usa ``impostor_id`` (quién hizo el bloque) cuando está registrado:
    ese intento pesa c_i·c_impostor en el bootstrap; sin él, solo c_i.
  * Métricas: FRR, FAR-T1, FAR-T2 (sobre bloques que pasaron la compuerta),
    FTA (fallo de adquisición: RETRY/ABORT), FTE (fallo de enrolamiento),
    tiempo de decisión del SPRT y, como cota OPTIMISTA, AUC/EER por barrido
    de umbral.  IC 95 % por bootstrap remuestreando PARTICIPANTES (los
    intentos T2 comparten participantes; un par i–j pesa c_i·c_j).
  * Sensibilidad (§4): repeticiones por decisión y bloques de enrolamiento.

Uso:
    python analysis/evaluate.py --logs logs --out results/eval
    python analysis/evaluate.py --logs data/sim_cohort --out results/sim_eval

Se excluyen las sesiones CNIB de septiembre de 2026 (etiquetas incorrectas).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock.biometrics import enroll  # noqa: E402
from neurolock.identity import (  # noqa: E402
    Z_FAR_TARGET, BackgroundSet, block_features, fit_identity, global_z_cut,
)
from neurolock.decision import ACCEPT  # noqa: E402
from neurolock.quality import OK, expected_markers  # noqa: E402
from neurolock.session_schema import (  # noqa: E402
    _check_processing, _records, enrollment_block, find_sessions, load_session,
    recorded_with_headset,
)
from neurolock.signal_processing import AuthenticationPipeline  # noqa: E402
from neurolock.stimulus_runner import STIMULUS_PERIOD_S  # noqa: E402

logger = logging.getLogger("evaluate")

PRIMARY = "K+ID"                 # sistema principal (docs/PlanAnalisis.md §9.1)
SYSTEMS = {"baseline": "baseline_accept", "K": "k_accept", "K+B": "kb_accept",
           "K+ID": "kid_accept"}
SCORES = {"baseline": "delta_uv", "K": "log_lr", "B": "b_score", "ID": "id_score"}
EXCLUDED_DATES = ("2026-09-07", "2026-09-10")   # CNIB: genuine/impostor labels wrong


# ── Carga ─────────────────────────────────────────────────────────────────────
@dataclass
class AuthBlock:
    path: Path
    subject: str
    session: int
    kind: str                       # genuine | impostor_naive
    targets: list[int]
    records: list[dict]
    pipe: Optional[AuthenticationPipeline]   # processed, gate assessed
    verdict: str
    simulated: bool
    impostor_id: str = ""           # who sat an impostor_naive block, if recorded


def _excluded(meta: dict) -> bool:
    day = meta["started_at"][:10]
    return EXCLUDED_DATES[0] <= day <= EXCLUDED_DATES[1]


def load_study(root: Path, headset_only: bool = False
               ) -> tuple[dict[str, list[Path]], list[AuthBlock], list[str]]:
    """(S1 enrollment dirs by subject, authentication blocks, notes).
    headset_only: leave out sessions not recorded with the headset."""
    enroll_dirs: dict[str, list[Path]] = {}
    blocks, notes = [], []
    for d in find_sessions(root):
        try:
            meta, rows, raws = load_session(d)
            _check_processing(meta)
        except Exception as exc:
            notes.append(f"skipped {d}: {exc}")
            continue
        if _excluded(meta):
            notes.append(f"excluded (CNIB Sept 2026): {d}")
            continue
        if headset_only and not recorded_with_headset(meta):
            notes.append(f"excluded (not recorded with the headset: "
                         f"{meta['device'].get('type')}): {d}")
            continue
        subj, kind = meta["subject_id"], meta["block_type"]
        if kind == "enrollment":
            if meta["session_number"] == 1:
                enroll_dirs.setdefault(subj, []).append(d)
            else:
                notes.append(f"enrollment outside S1 ignored: {d}")
            continue
        if meta["session_number"] == 1:
            notes.append(f"authentication block in S1 ignored (S1 is enrollment only): {d}")
            continue
        targets = sorted({int(r["image_id"]) for r in rows if r["is_target"] == "1"})
        recs = _records(rows, raws)
        pipe = AuthenticationPipeline(None, target_ids=targets, b_veto=True)
        pipe.ingest_raw(recs)
        q = pipe.assess_quality(expected_markers(meta["paradigm"]))
        blocks.append(AuthBlock(d, subj, meta["session_number"], kind, targets, recs, pipe,
                                q.verdict, not recorded_with_headset(meta),
                                meta.get("impostor_id") or ""))
    return enroll_dirs, blocks, notes


def build_templates(enroll_dirs: dict[str, list[Path]], n_blocks: Optional[int] = None,
                    id_far: float = Z_FAR_TARGET):
    """Plantilla por participante con sus bloques S1 válidos (los primeros
    n_blocks si se indica).  None = fallo de enrolamiento (FTE)."""
    templates, info, own = {}, {}, {}
    for subj, dirs in sorted(enroll_dirs.items()):
        all_blocks = [enrollment_block(d) for d in sorted(dirs)]
        good = [b for b in all_blocks if not b.quality_problem()]
        if n_blocks is not None:
            good = good[:n_blocks]
        own[subj] = [block_features(b.epochs) for b in good]
        targets = sorted({int(r["image_id"]) for r in
                          csv.DictReader(open(sorted(dirs)[0] / "markers.csv"))
                          if r["is_target"] == "1"})
        try:
            rep = enroll(good, subj, targets)
            templates[subj] = rep.template
            info[subj] = {"blocks": len(all_blocks), "used": rep.used_blocks,
                          "b_threshold": rep.template.b_threshold}
        except ValueError as exc:
            templates[subj] = None
            info[subj] = {"blocks": len(all_blocks), "used": 0, "error": str(exc)}
    return templates, info, IdentityProvider(
        {s: f for s, f in own.items() if templates.get(s) is not None}, id_far)


class IdentityProvider:
    """Modelos de identidad (K + ID) para la evaluación: fondo = S1 de los
    demás participantes del estudio; el atacante de cada intento se excluye
    del fondo y del umbral (no estaba en la base de datos)."""

    def __init__(self, own: dict[str, list], far: float = Z_FAR_TARGET):
        self.own = own
        self.background = BackgroundSet({s: [X[t] for X, t in f] for s, f in own.items()})
        self._cache: dict = {}
        try:        # global cut from everyone's S1 (operating point, §9.2)
            self.z_cut = global_z_cut(own, self.background, far)
        except ValueError as exc:
            logger.warning("No global identity cut: %s", exc)
            self.z_cut = None

    def get(self, owner: str, attacker: str = ""):
        exclude = frozenset({attacker}) if attacker and attacker != owner else frozenset()
        key = (owner, exclude)
        if key not in self._cache:
            try:
                self._cache[key] = fit_identity(self.own[owner], self.background, owner, exclude,
                                                z_cut=self.z_cut)
            except (ValueError, KeyError) as exc:
                logger.warning("No identity model for %s (excluding %s): %s",
                               owner, set(exclude), exc)
                self._cache[key] = None
        return self._cache[key]


# ── Intentos ──────────────────────────────────────────────────────────────────
def _truncated(b: AuthBlock, reps: int) -> AuthenticationPipeline:
    """Same block keeping only the first ``reps`` repetitions of the sequence."""
    n = len(b.records) * reps // 5
    pipe = AuthenticationPipeline(None, target_ids=b.targets, b_veto=True)
    pipe.ingest_raw(b.records[:n])
    pipe.assess_quality(None)
    return pipe


def score_attempts(blocks: list[AuthBlock], templates: dict, reps: Optional[int] = None,
                   soa_s: float = STIMULUS_PERIOD_S, identity: Optional[IdentityProvider] = None) -> list[dict]:
    rows = []
    for b in blocks:
        base = b.pipe if reps is None else _truncated(b, reps)
        verdict = b.verdict if reps is None else base.quality.verdict
        kind = "genuine" if b.kind == "genuine" else "T1"
        common = {"block": b.path.as_posix(), "session": b.session}
        if verdict != OK:                                   # failure to acquire
            if templates.get(b.subject) is not None:
                rows.append({**common, "kind": kind, "claimed": b.subject,
                             "attacker": b.subject if kind == "genuine" else b.impostor_id,
                             "fta": True, "verdict": verdict})
            continue
        br = base.evaluate()                                # baseline: no template
        X, t = block_features(base.get_epochs_in_order())
        claims = [(kind, b.subject)]
        if kind == "genuine":
            claims += [("T2", other) for other in templates if other != b.subject]
        for k, owner in claims:
            tpl = templates.get(owner)
            if tpl is None:
                continue                                    # owner failed to enroll
            if set(tpl.target_ids) != set(b.targets):
                logger.warning("password mismatch %s vs template %s: skipped", b.path, owner)
                continue
            r = base.with_template(tpl, b_veto=True).evaluate()
            attacker = b.subject if k != "T1" else b.impostor_id
            idm = identity.get(owner, attacker) if identity else None
            id_score = idm.score(X, t) if idm else None
            rows.append({**common, "kind": k, "claimed": owner,
                         "attacker": attacker,
                         "id_score": id_score,
                         "id_threshold": idm.threshold if idm else None,
                         "kid_accept": (r.sprt_state == ACCEPT and id_score >= idm.threshold)
                         if idm else None,
                         "fta": False, "verdict": OK,
                         "baseline_accept": br.decision == ACCEPT,
                         "k_accept": r.sprt_state == ACCEPT,
                         "kb_accept": r.decision == ACCEPT,
                         "delta_uv": br.delta_uv, "log_lr": r.log_lr, "b_score": r.b_score,
                         "b_threshold": r.b_threshold, "sprt_state": r.sprt_state,
                         "decision_time_s": r.n_epochs_seen * soa_s})
    return rows


# ── Métricas y bootstrap ──────────────────────────────────────────────────────
def _weights(rows: list[dict], counts: Optional[dict]) -> np.ndarray:
    if counts is None:
        return np.ones(len(rows))
    w = []
    for r in rows:
        c = counts.get(r["claimed"], 0)
        if r["kind"] in ("T2", "T1") and r["attacker"]:   # T1: impostor_id when recorded
            c *= counts.get(r["attacker"], 0)
        w.append(c)
    return np.asarray(w, float)


def _wmean(x, w) -> float:
    return float(np.sum(w * x) / np.sum(w)) if np.sum(w) > 0 else float("nan")


MAX_ATTEMPTS = 2        # secondary policy (docs/PlanAnalisis.md §5)


def transactions(rows: list[dict], max_attempts: int = MAX_ATTEMPTS,
                 systems: Optional[dict] = None) -> list[dict]:
    """Attempts → transactions of up to ``max_attempts`` attempts, measured
    (no independence assumption): the blocks of the same kind, claimed
    template, attacker and session, in recording order.

    A transaction is accepted by a system if any of its scorable attempts is
    (the user stops at the first accept); FTA only if every attempt is FTA.
    Genuine: S2/S3 have 2 genuine blocks per session; T2: the attacker's 2
    genuine blocks of a session against the same template; T1: one
    impostor_naive block per session, so its transactions have 1 attempt."""
    groups: dict = {}
    for r in sorted(rows, key=lambda r: r["block"]):
        key = (r["kind"], r["claimed"], r["attacker"], r["session"])
        groups.setdefault(key, []).append(r)
    out = []
    for (kind, claimed, attacker, session), rs in groups.items():
        rs = rs[:max_attempts]
        ok = [r for r in rs if not r["fta"]]
        tx = {"kind": kind, "claimed": claimed, "attacker": attacker, "session": session,
              "fta": not ok, "n_attempts": len(rs), "block": rs[0]["block"]}
        for col in (systems or SYSTEMS).values():
            vals = [r.get(col) for r in ok if r.get(col) is not None]
            tx[col] = any(vals) if vals else None
        out.append(tx)
    return out


def compute_metrics(rows: list[dict], counts: Optional[dict] = None,
                    systems: Optional[dict] = None) -> dict:
    if not rows:
        return {}
    w = _weights(rows, counts)
    kind = np.array([r["kind"] for r in rows])
    fta = np.array([r["fta"] for r in rows])
    out = {}
    first = (kind == "genuine") | (kind == "T1")
    out["FTA"] = _wmean(fta[first].astype(float), w[first])
    for k in ("genuine", "T1", "T2"):                     # unweighted attempt counts
        out[f"n/{k}"] = int(((kind == k) & ~fta).sum())
    for name, col in (systems or SYSTEMS).items():
        # None = system not available for that attempt (e.g. no identity
        # model): left out of that system's rates, never counted as a reject.
        acc = np.array([np.nan if r.get(col) is None else float(r[col]) for r in rows])
        for k, label, f in (("genuine", "FRR", lambda a: 1 - a), ("T1", "FAR_T1", None),
                            ("T2", "FAR_T2", None)):
            m = (kind == k) & ~fta & np.isfinite(acc)
            v = _wmean(acc[m], w[m])
            out[f"{name}/{label}"] = f(v) if f else v
    sysmap = systems or SYSTEMS
    if "baseline" in sysmap:          # H2: reduction of FAR-T2 against the amplitude rule
        for name in sysmap:
            if name != "baseline":
                out[f"{name}/dFAR_T2_vs_baseline"] = out["baseline/FAR_T2"] - out[f"{name}/FAR_T2"]
    t = np.array([r.get("decision_time_s", np.nan) for r in rows], float)
    for k in ("genuine", "T2", "T1"):
        m = (kind == k) & ~fta
        out[f"K/decision_time_s/{k}"] = _wmean(t[m], w[m])
    return out


def bootstrap(rows: list[dict], n_boot: int = 2000, seed: int = 0,
              systems: Optional[dict] = None) -> dict:
    """IC 95 % percentil remuestreando participantes con reemplazo."""
    people = sorted({r["claimed"] for r in rows} | {r["attacker"] for r in rows if r["attacker"]})
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        draw = rng.choice(len(people), len(people), replace=True)
        counts = dict(zip(people, np.bincount(draw, minlength=len(people))))
        for k, v in compute_metrics(rows, counts, systems).items():
            if not k.startswith("n/"):
                samples.setdefault(k, []).append(v)
    out = {}
    for k, v in samples.items():
        v = np.asarray(v, float)
        out[k] = ([float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                  if np.isfinite(v).any() else [float("nan"), float("nan")])
    return out


def h1_test(rows: list[dict]) -> dict:
    """H1 (protocol): genuine blocks show a larger target−non-target P300
    difference than naive-impostor blocks.  Participant level (one value per
    claimed identity and condition), paired one-sided Wilcoxon signed-rank."""
    from scipy.stats import wilcoxon
    per: dict[str, dict[str, list]] = {}
    for r in rows:
        if r["fta"] or r["kind"] not in ("genuine", "T1") or r.get("delta_uv") is None:
            continue
        per.setdefault(r["claimed"], {}).setdefault(r["kind"], []).append(r["delta_uv"])
    pairs = [(np.mean(v["genuine"]), np.mean(v["T1"])) for v in per.values()
             if v.get("genuine") and v.get("T1")]
    if len(pairs) < 5:
        return {"n": len(pairs), "p": float("nan")}
    g, i = np.array(pairs).T
    res = wilcoxon(g, i, alternative="greater")
    return {"n": len(pairs), "median_genuine_uv": float(np.median(g)),
            "median_t1_uv": float(np.median(i)),
            "median_difference_uv": float(np.median(g - i)),
            "statistic": float(res.statistic), "p": float(res.pvalue)}


def roc(genuine: np.ndarray, impostor: np.ndarray) -> dict:
    """ROC por barrido de umbral (mayor puntuación = más genuino).  AUC por
    Mann-Whitney, EER donde FAR ≈ FRR.  Cota OPTIMISTA: el umbral se ve con
    los datos de prueba."""
    g, i = genuine[np.isfinite(genuine)], impostor[np.isfinite(impostor)]
    if len(g) == 0 or len(i) == 0:
        return {"auc": float("nan"), "eer": float("nan"), "far": [], "frr": []}
    thr = np.unique(np.concatenate([g, i, [np.inf]]))
    far = np.array([(i >= t).mean() for t in thr])
    frr = np.array([(g < t).mean() for t in thr])
    k = int(np.argmin(np.abs(far - frr)))
    auc = float(((g[:, None] > i[None, :]).mean() + 0.5 * (g[:, None] == i[None, :]).mean()))
    return {"auc": auc, "eer": float((far[k] + frr[k]) / 2), "eer_threshold": float(thr[k]),
            "far": far.tolist(), "frr": frr.tolist()}


def score_rocs(rows: list[dict]) -> dict:
    out = {}
    ok = [r for r in rows if not r["fta"]]
    for name, col in SCORES.items():
        g = np.array([r[col] for r in ok if r["kind"] == "genuine" and r[col] is not None], float)
        for imp in ("T1", "T2"):
            i = np.array([r[col] for r in ok if r["kind"] == imp and r[col] is not None], float)
            out[f"{name}/{imp}"] = roc(g, i)
    return out


# ── Informe ───────────────────────────────────────────────────────────────────
def _pct(v: float) -> str:
    return "—" if v != v else f"{100 * v:.1f} %"


def _ci(ci: Optional[list]) -> str:
    return "" if not ci or ci[0] != ci[0] else f" [{100 * ci[0]:.1f}–{100 * ci[1]:.1f}]"


def write_report(out: Path, rows, metrics, ci, rocs, sens, tpl_info, notes, simulated, n_boot,
                 h1: Optional[dict] = None, tx: Optional[tuple] = None):
    kinds = {k: sum(1 for r in rows if r["kind"] == k and not r["fta"]) for k in ("genuine", "T1", "T2")}
    n_fta = sum(1 for r in rows if r["fta"])
    fte = [s for s, i in tpl_info.items() if "error" in i]
    L = []
    if simulated:
        L += ["> **SIMULATED DATA.** These numbers test the analysis pipeline; they depend on "
              "the simulator's assumptions and are not results of the system.", ""]
    L += ["# Soude — evaluation S1 → S2/S3", "",
          f"Participants with S1: {len(tpl_info)} · failed to enroll (FTE): {len(fte)} "
          f"{'(' + ', '.join(fte) + ')' if fte else ''}",
          f"Scored attempts: genuine {kinds['genuine']} · T1 {kinds['T1']} · T2 {kinds['T2']} · "
          f"quality-gate failures (FTA) {n_fta}", "",
          "Thresholds fixed before evaluation: SPRT α/β (policy), B threshold from S1 "
          "leave-one-block-out. 95 % CI: participant bootstrap "
          f"({n_boot} resamples; T2 pairs and T1 with a recorded impostor weighted c_i·c_j).", "",
          "## Operating point", "",
          f"| System | FRR (n={metrics['n/genuine']}) | FAR T1 naive (n={metrics['n/T1']}) | "
          f"FAR T2 informed (n={metrics['n/T2']}) |", "|---|---|---|---|"]
    for s in SYSTEMS:
        L.append(f"| {s}{' (primary)' if s == PRIMARY else ''} | " + " | ".join(
            _pct(metrics[f"{s}/{m}"]) + _ci(ci.get(f"{s}/{m}")) for m in ("FRR", "FAR_T1", "FAR_T2"))
            + " |")
    L += ["", f"FTA (RETRY/ABORT, genuine + T1 blocks): {_pct(metrics['FTA'])}{_ci(ci.get('FTA'))}", "",
          "K decision time (SPRT, offline early stopping): " + " · ".join(
              f"{k} {metrics[f'K/decision_time_s/{k}']:.1f} s" for k in ("genuine", "T2", "T1")
              if metrics[f"K/decision_time_s/{k}"] == metrics[f"K/decision_time_s/{k}"]), "",
          "## Hypotheses (protocol)", "",
          ("H1 — genuine ΔP300 > naive impostor ΔP300 (participant level, one-sided Wilcoxon): "
           + (f"n = {h1['n']}, median difference {h1['median_difference_uv']:+.2f} µV, "
              f"p = {h1['p']:.2g}" if h1 and h1.get("p") == h1.get("p") else
              f"not computable (n = {h1['n'] if h1 else 0} participants with both conditions)")),
          "",
          f"H2 — reduction of FAR-T2 against the amplitude rule, primary system {PRIMARY} "
          "(participant-bootstrap 95 % CI; supported if the interval excludes 0): "
          f"{100 * metrics[f'{PRIMARY}/dFAR_T2_vs_baseline']:+.1f} pts"
          + _ci(ci.get(f"{PRIMARY}/dFAR_T2_vs_baseline")) + ".  Secondary: " + " · ".join(
              f"{s} {100 * metrics[f'{s}/dFAR_T2_vs_baseline']:+.1f} pts"
              + _ci(ci.get(f"{s}/dFAR_T2_vs_baseline"))
              for s in SYSTEMS if s not in ("baseline", PRIMARY)), "",
          "## Score separation (optimistic: threshold chosen on test data)", "",
          "| Score | AUC vs T1 | EER vs T1 | AUC vs T2 | EER vs T2 |", "|---|---|---|---|---|"]
    if tx is not None:
        txr, tm, tci = tx
        two = sum(1 for r in txr if r["kind"] == "genuine" and r["n_attempts"] >= 2)
        sec = ["## Up to 2 attempts per session (secondary)", "",
               "Measured, not assumed independent: a genuine transaction is the participant's "
               "genuine blocks of one session in recording order (rejected only if every "
               "attempt is rejected); a T2 transaction is the attacker's blocks of one session "
               "against the same template (accepted if any attempt is). T1 has one "
               f"impostor_naive block per session, so it stays at 1 attempt. Genuine "
               f"transactions with 2 attempts: {two} of {tm['n/genuine']}.", "",
               f"| System | FRR (n={tm['n/genuine']}) | FAR T1 naive (n={tm['n/T1']}) | "
               f"FAR T2 informed (n={tm['n/T2']}) |", "|---|---|---|---|"]
        for s_ in SYSTEMS:
            sec.append(f"| {s_}{' (primary)' if s_ == PRIMARY else ''} | " + " | ".join(
                _pct(tm[f"{s_}/{m}"]) + _ci(tci.get(f"{s_}/{m}"))
                for m in ("FRR", "FAR_T1", "FAR_T2")) + " |")
        i = L.index("## Hypotheses (protocol)")
        L[i:i] = sec + [""]
    for name in SCORES:
        a, b = rocs[f"{name}/T1"], rocs[f"{name}/T2"]
        L.append(f"| {name} ({SCORES[name]}) | {a['auc']:.3f} | {_pct(a['eer'])} | "
                 f"{b['auc']:.3f} | {_pct(b['eer'])} |")
    L += ["", "## Sensitivity", "",
          "Rates over the blocks that passed the quality gate; n = genuine / T2 attempts. "
          "With fewer repetitions many blocks fail the minimum of valid epochs per class "
          "(see FTA), so small-n rates are unreliable.", "",
          "| Condition | K FRR | K FAR T2 | K+ID FRR | K+ID FAR T2 | FTA | n |",
          "|---|---|---|---|---|---|---|"]
    for cond, m in sens.items():
        L.append(f"| {cond} | {_pct(m.get('K/FRR', np.nan))} | {_pct(m.get('K/FAR_T2', np.nan))} | "
                 f"{_pct(m.get('K+ID/FRR', np.nan))} | {_pct(m.get('K+ID/FAR_T2', np.nan))} | "
                 f"{_pct(m.get('FTA', np.nan))} | {m.get('n/genuine', 0)} / {m.get('n/T2', 0)} |")
    L += ["", "Figures: `roc_T2.png`, `roc_T1.png`. Every attempt: `attempts.csv`."]
    if notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in notes[:50]]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_rocs(out: Path, rocs: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed: no figures")
        return
    colors = {"baseline": "#7f7f7f", "K": "#1f77b4", "B": "#d62728", "ID": "#2ca02c"}
    for imp in ("T1", "T2"):
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for name in SCORES:
            r = rocs[f"{name}/{imp}"]
            if r["far"]:
                ax.plot(r["far"], 1 - np.asarray(r["frr"]), color=colors[name],
                        label=f"{name} (AUC {r['auc']:.2f})")
        ax.plot([0, 1], [0, 1], ":", color="#bbbbbb")
        ax.set_xlabel("False accept rate")
        ax.set_ylabel("True accept rate")
        ax.set_title(f"Genuine vs {imp} ({'naive' if imp == 'T1' else 'informed'} impostor)")
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"roc_{imp}.png", dpi=150)
        plt.close(fig)


def evaluate(root: Path, out: Path, n_boot: int = 2000, seed: int = 0,
             sensitivity: bool = True, id_far: float = None,
             headset_only: bool = False) -> dict:
    """id_far: FAR target of the identity threshold on S1 (default: the
    operating point, neurolock.identity.Z_FAR_TARGET).  headset_only: leave
    out sessions recorded with the simulator."""
    return _evaluate(root, out, n_boot, seed, sensitivity,
                     Z_FAR_TARGET if id_far is None else id_far, headset_only)


def _evaluate(root: Path, out: Path, n_boot: int, seed: int,
              sensitivity: bool, id_far: float, headset_only: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    enroll_dirs, blocks, notes = load_study(root, headset_only)
    if not enroll_dirs:
        raise SystemExit(f"No S1 enrollment sessions under {root}")
    templates, tpl_info, ident = build_templates(enroll_dirs, id_far=id_far)
    rows = score_attempts(blocks, templates, identity=ident)
    if not any(not r["fta"] for r in rows):
        fte = {k: v.get("error", "") for k, v in tpl_info.items() if "error" in v}
        raise SystemExit(f"No scorable attempts under {root} "
                         f"({len(blocks)} authentication blocks; failed to enroll: {fte})")
    metrics = compute_metrics(rows)
    ci = bootstrap(rows, n_boot, seed) if n_boot else {}
    tx = transactions(rows)
    tx_metrics = compute_metrics(tx)
    tx_ci = bootstrap(tx, n_boot, seed) if n_boot else {}
    rocs = score_rocs(rows)
    h1 = h1_test(rows)

    sens = {}
    if sensitivity:
        for reps in (1, 2, 3, 4):
            sens[f"{reps} repetitions / decision"] = compute_metrics(
                score_attempts(blocks, templates, reps=reps, identity=ident))
        sens["5 repetitions / decision (main)"] = metrics
        n_min = min((i["used"] for i in tpl_info.values() if i["used"]), default=0)
        for nb in range(2, n_min):
            tpl_nb, _, ident_nb = build_templates(enroll_dirs, n_blocks=nb, id_far=id_far)
            sens[f"{nb} enrollment blocks"] = compute_metrics(
                score_attempts(blocks, tpl_nb, identity=ident_nb))

    fields = ["kind", "claimed", "attacker", "session", "fta", "verdict", "baseline_accept",
              "k_accept", "kb_accept", "kid_accept", "delta_uv", "log_lr", "b_score",
              "b_threshold", "id_score", "id_threshold",
              "sprt_state", "decision_time_s", "block"]
    with open(out / "attempts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    simulated = any(b.simulated for b in blocks)
    result = {"simulated": simulated, "metrics": metrics, "ci95": ci, "h1": h1,
              "roc": {k: {kk: v[kk] for kk in ("auc", "eer")} for k, v in rocs.items()},
              "attempts_policy": {"max_attempts": MAX_ATTEMPTS, "metrics": tx_metrics,
                                  "ci95": tx_ci},
              "sensitivity": sens, "templates": tpl_info, "notes": notes,
              "n_bootstrap": n_boot, "seed": seed, "id_far_target": id_far}
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(out, rows, metrics, ci, rocs, sens, tpl_info, notes, simulated, n_boot, h1,
                 (tx, tx_metrics, tx_ci))
    plot_rocs(out, rocs)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--out", type=Path, default=Path("results/eval"))
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--id-far", type=float, default=None,
                    help=f"FAR target of the identity threshold on S1 (default {Z_FAR_TARGET})")
    ap.add_argument("--headset-only", action="store_true",
                    help="leave out sessions recorded with the simulator")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    evaluate(args.logs, args.out, args.boot, args.seed, not args.no_sensitivity, args.id_far,
             args.headset_only)
    print((args.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
