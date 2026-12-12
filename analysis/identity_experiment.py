#!/usr/bin/env python3
"""
analysis/identity_experiment.py — ¿se puede rechazar al impostor INFORMADO (T2)?

El ensayo con la cohorte simulada mostró que K (clasificador objetivo vs
no-objetivo del propio participante + SPRT) aprende "hay P300 ante la
contraseña", que cualquiera que la conozca produce: FAR-T2 ≈ 30 %.  Aquí se
comparan variantes que usan los enrolamientos de OTROS participantes (S1),
como sugiere el plan (§3.3), sobre exactamente los mismos intentos que
analysis/evaluate.py:

  K       el actual: LDA objetivo vs no-objetivo propias, SPRT α/β fijos
  K-thr   mismo LDA; puntuación = suma de LLR (recortado) sobre las épocas
          contraseña; umbral PROPIO del participante fijado con S1
  K+ID    K (SPRT) Y un clasificador de identidad: épocas objetivo propias vs
          épocas objetivo de otros participantes (modelo de fondo); umbral S1.
          ELEGIDO como sistema principal: implementado en neurolock/identity.py,
          que este script usa directamente
  K-bg    un solo LDA: positivos = objetivo propias; negativos = no-objetivo
          propias + objetivo de otros; umbral S1

Umbrales sin fuga (§3.3): solo con S1.  Genuinos = bloques propios retenidos
(leave-one-block-out); impostores = bloques S1 de otros participantes (con la
contraseña común son intentos T2), cada uno puntuado con un modelo que NO lo
vio al entrenar.  Umbral = punto de igual error en S1.

Exclusión del atacante: en un intento T2 (j ataca a i), j no está en el fondo
ni en el conjunto de impostores del umbral; igual para T1 con impostor_id.
Es el escenario realista: el atacante no estaba en la base de datos.

Uso:
    python analysis/identity_experiment.py --logs data/sim_cohort2 --out results/identity_sim

Con datos simulados el resultado dice si el método funciona SI las personas
difieren como en el simulador (latencia, topografía, N2); que difieran así
solo lo puede decir el estudio.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import bootstrap, compute_metrics, load_study, roc, _ci, _pct  # noqa: E402
from neurolock.decision import SPRTConfig, extract_features, run_sprt  # noqa: E402
from neurolock.identity import BackgroundSet, fit_identity  # noqa: E402
from neurolock.quality import OK  # noqa: E402
from neurolock.session_schema import enrollment_block  # noqa: E402

logger = logging.getLogger("identity")
CLIP = SPRTConfig().llr_clip
Z_FARS = (0.05, 0.10, 0.20)        # FAR objetivo en S1 del umbral global normalizado
VARIANTS = {"K": "k_accept", "K-thr": "kthr_accept", "K+ID": "kid_accept",
            **{f"K+IDz@{int(f * 100)}": f"kidz{int(f * 100)}_accept" for f in Z_FARS},
            "K-bg": "kbg_accept"}


# ── Datos: características por época, una vez ────────────────────────────────
class Block:
    """Épocas limpias de un bloque como matriz de características."""

    def __init__(self, epochs):
        self.X = np.stack([extract_features(e) for e, _ in epochs])
        self.t = np.array([t for _, t in epochs], bool)


def _fit(Xpos: np.ndarray, Xneg: np.ndarray) -> tuple[np.ndarray, float]:
    """LDA con shrinkage → (w, b) con el LLR puro (sin el término de priors),
    igual que EpochClassifier."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    X = np.vstack([Xpos, Xneg])
    y = np.r_[np.ones(len(Xpos)), np.zeros(len(Xneg))]
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X, y)
    return lda.coef_.ravel(), float(lda.intercept_[0] - np.log(lda.priors_[1] / lda.priors_[0]))


def _score(model, blk: Block) -> float:
    """Suma del LLR recortado sobre las épocas contraseña del bloque."""
    w, b = model
    return float(np.clip(blk.X[blk.t] @ w + b, -CLIP, CLIP).sum())


def _eer_threshold(gen: list[float], imp: list[float]) -> float:
    if not gen or not imp:
        return float("inf")
    return roc(np.asarray(gen), np.asarray(imp))["eer_threshold"]


class Models:
    """Modelos por participante con caché por conjunto de excluidos."""

    def __init__(self, s1: dict[str, list[Block]]):
        self.s1 = s1
        self._cache: dict = {}
        self.identity: dict = {}

    def _bg(self, exclude: frozenset) -> np.ndarray:
        return np.vstack([b.X[b.t] for s, bl in self.s1.items() if s not in exclude for b in bl])

    def _train(self, kind: str, own: list[Block], exclude: frozenset):
        pos = np.vstack([b.X[b.t] for b in own])
        own_nt = np.vstack([b.X[~b.t] for b in own])
        if kind == "K":
            return _fit(pos, own_nt)
        bg = self._bg(exclude)
        if kind == "ID":
            return _fit(pos, bg)
        return _fit(pos, np.vstack([own_nt, bg]))                       # "bg"

    def z_cut(self, far: float) -> float:
        """Umbral global en la escala normalizada: cuantil (1 - far) de los
        puntajes z de impostores de S1, juntando a todos los participantes
        (modelos sin exclusión; solo datos de S1)."""
        z = np.concatenate([self.identity_for(s).meta["imp_z"] for s in self.s1])
        return float(np.quantile(z, 1 - far))

    def identity_for(self, subj: str, exclude=frozenset()):
        self.get("ID", subj, exclude)
        return self.identity[("ID", subj, frozenset(exclude))]

    def get(self, kind: str, subj: str, exclude=frozenset()) -> tuple:
        """(modelo con todos los bloques S1 de subj, umbral S1).  ``exclude``:
        participantes fuera del fondo y del conjunto de impostores."""
        key = (kind, subj, frozenset(exclude))
        if key in self._cache:
            return self._cache[key]
        if kind == "ID":
            # the product's implementation (neurolock/identity.py), not a copy
            bg = BackgroundSet({s: [b.X[b.t] for b in bl] for s, bl in self.s1.items()})
            # exploratory: any background size (the product requires
            # MIN_BACKGROUND_SUBJECTS, and analysis/evaluate.py keeps that rule)
            m = fit_identity([(b.X, b.t) for b in self.s1[subj]], bg, subj, exclude,
                             min_subjects=1)
            self.identity[key] = m
            self._cache[key] = ((m.classifier.weights, m.classifier.bias), m.threshold)
            return self._cache[key]
        ex = frozenset(exclude) | {subj}
        own = self.s1[subj]
        model = self._train(kind, own, ex)
        # genuinos: leave-one-block-out
        gen = [_score(self._train(kind, own[:k] + own[k + 1:], ex), own[k])
               for k in range(len(own))] if len(own) > 1 else []
        # impostores: bloques S1 de otros, cada uno con un modelo que no lo vio
        imp = []
        for other, blocks in self.s1.items():
            if other in ex:
                continue
            m = model if kind == "K" else self._train(kind, own, ex | {other})
            imp += [_score(m, b) for b in blocks]
        self._cache[key] = (model, _eer_threshold(gen, imp))
        return self._cache[key]


# ── Experimento ───────────────────────────────────────────────────────────────
def run(root: Path, out: Path, n_boot: int = 2000, seed: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    enroll_dirs, blocks, notes = load_study(root)
    s1 = {}
    for subj, dirs in sorted(enroll_dirs.items()):
        good = [b for b in (enrollment_block(d) for d in sorted(dirs)) if not b.quality_problem()]
        if len(good) >= 2:
            s1[subj] = [Block(b.epochs) for b in good]
    models = Models(s1)
    z_cuts = {f: models.z_cut(f) for f in Z_FARS}
    sprt = SPRTConfig()
    rows = []
    for b in blocks:
        kind = "genuine" if b.kind == "genuine" else "T1"
        if b.subject not in s1:
            continue
        if b.verdict != OK:
            rows.append({"kind": kind, "claimed": b.subject,
                         "attacker": b.subject if kind == "genuine" else b.impostor_id,
                         "fta": True})
            continue
        blk = Block(b.pipe.get_epochs_in_order())
        claims = [(kind, b.subject, b.subject if kind == "genuine" else b.impostor_id)]
        if kind == "genuine":
            claims += [("T2", o, b.subject) for o in s1 if o != b.subject]
        for k, owner, attacker in claims:
            exclude = frozenset({attacker}) if attacker and attacker != owner else frozenset()
            row = {"kind": k, "claimed": owner, "attacker": attacker or "", "fta": False}
            mk, thr_k = models.get("K", owner, exclude)
            llr = blk.X @ mk[0] + mk[1]
            row["k_accept"] = run_sprt(zip(llr, blk.t), sprt).state == "ACCEPT"
            row["k_score"] = _score(mk, blk)
            row["kthr_accept"] = row["k_score"] >= thr_k
            mid, thr_id = models.get("ID", owner, exclude)
            row["id_score"] = _score(mid, blk)
            row["kid_accept"] = row["k_accept"] and row["id_score"] >= thr_id
            row["id_z"] = models.identity_for(owner, exclude).z(row["id_score"])
            for f, cut in z_cuts.items():
                row[f"kidz{int(f * 100)}_accept"] = row["k_accept"] and row["id_z"] >= cut
            mbg, thr_bg = models.get("bg", owner, exclude)
            row["kbg_score"] = _score(mbg, blk)
            row["kbg_accept"] = row["kbg_score"] >= thr_bg
            rows.append(row)

    metrics = compute_metrics(rows, systems=VARIANTS)
    ci = bootstrap(rows, n_boot, seed, systems=VARIANTS) if n_boot else {}
    ok = [r for r in rows if not r["fta"]]
    rocs = {}
    for name, col in (("K score", "k_score"), ("ID score", "id_score"), ("K-bg score", "kbg_score")):
        g = np.array([r[col] for r in ok if r["kind"] == "genuine"])
        for imp in ("T1", "T2"):
            i = np.array([r[col] for r in ok if r["kind"] == imp])
            rocs[f"{name}/{imp}"] = roc(g, i)
    simulated = any(b.simulated for b in blocks)
    result = {"simulated": simulated, "metrics": metrics, "ci95": ci,
              "roc": {k: {kk: v[kk] for kk in ("auc", "eer")} for k, v in rocs.items()},
              "participants": len(s1), "notes": notes, "n_bootstrap": n_boot}
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _report(out, result, metrics, ci, rocs, simulated)
    return result


def _report(out, result, m, ci, rocs, simulated):
    L = []
    if simulated:
        L += ["> **SIMULATED DATA.** Shows whether a method works *if* people differ as the "
              "simulator assumes; not a result of the system.", ""]
    L += ["# Informed impostor (T2): identity variants", "",
          f"Participants: {result['participants']} · attempts: genuine {m['n/genuine']} · "
          f"T1 {m['n/T1']} · T2 {m['n/T2']}. Thresholds from S1 only (EER of own held-out "
          "blocks vs other participants' S1 blocks); the attacker is excluded from the "
          "background and from threshold setting. 95 % CI: participant bootstrap.", "",
          "| Variant | FRR | FAR T1 | FAR T2 |", "|---|---|---|---|"]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(_pct(m[f"{v}/{x}"]) + _ci(ci.get(f"{v}/{x}"))
                                          for x in ("FRR", "FAR_T1", "FAR_T2")) + " |")
    L += ["", "| Score | AUC vs T1 | AUC vs T2 | EER vs T2 |", "|---|---|---|---|"]
    for name in ("K score", "ID score", "K-bg score"):
        a, b = rocs[f"{name}/T1"], rocs[f"{name}/T2"]
        L.append(f"| {name} | {a['auc']:.3f} | {b['auc']:.3f} | {_pct(b['eer'])} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/identity"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    run(args.logs, args.out, args.boot, args.seed)
    print((args.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
