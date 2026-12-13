"""
identity.py — factor de identidad del sistema principal K + ID
(docs/PlanAnalisis.md §9.1).

K reconoce "hay P300 ante la contraseña", que también produce un impostor que
la conoce (T2).  El factor de identidad compara las épocas objetivo del
participante con las de OTROS participantes (modelo de fondo):

    modelo   LDA con shrinkage: épocas objetivo propias (S1) vs. épocas
             objetivo de los participantes del fondo
    puntaje  suma del LLR recortado sobre las épocas contraseña del intento
    umbral   fijado SOLO con S1.  Impostores = bloques S1 de cada participante
             del fondo, puntuados con un modelo que NO lo incluyó.  El puntaje
             se normaliza con ellos (z = (s − μ) / σ) y se aplica un corte
             global en z: el cuantil (1 − Z_FAR_TARGET) de los z de impostores
             de S1 de todos los participantes, calculado al construir el
             fondo.  Sin corte global se usa el igual error por participante
             (genuinos: bloques propios retenidos, leave-one-block-out).
    decisión ACCEPT  ⇔  K acepta (SPRT)  y  puntaje ≥ umbral

El conjunto de fondo (``BackgroundSet``) son características (medias de
50 ms × 8 canales) de épocas objetivo de S1 de otros participantes: EEG
derivado de terceros.  Se guarda cifrado (mismo esquema que las plantillas)
y nunca en el repositorio.  Con menos de MIN_BACKGROUND_SUBJECTS el factor no
se puede entrenar y la decisión en línea usa solo K (la evaluación offline
reconstruye el factor con toda la cohorte, excluyendo al atacante).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from neurolock.decision import EpochClassifier, SPRTConfig, extract_features

logger = logging.getLogger(__name__)

MIN_BACKGROUND_SUBJECTS = 5
Z_FAR_TARGET = 0.20     # operating point (docs/PlanAnalisis.md §9.2)
IDENTITY_FORMAT_VERSION = 1
_BKG_MAGIC = b"SOUDEBKG"
BACKGROUND_FORMAT_VERSION = 1


# ── Utilidades ────────────────────────────────────────────────────────────────
def block_features(epochs: Sequence[tuple[np.ndarray, bool]]) -> tuple[np.ndarray, np.ndarray]:
    """Épocas limpias de un bloque → (X características, máscara objetivo)."""
    X = np.stack([extract_features(e) for e, _ in epochs])
    t = np.array([bool(f) for _, f in epochs])
    return X, t


def clipped_sum(llr: np.ndarray, clip: float = SPRTConfig().llr_clip) -> float:
    return float(np.clip(llr, -clip, clip).sum())


def eer_threshold(genuine: Sequence[float], impostor: Sequence[float]) -> float:
    """Umbral del punto de igual error (acepta si puntaje ≥ umbral)."""
    g, i = np.asarray(genuine, float), np.asarray(impostor, float)
    if len(g) == 0 or len(i) == 0:
        return float("inf")
    thr = np.unique(np.concatenate([g, i, [np.inf]]))
    far = np.array([(i >= t).mean() for t in thr])
    frr = np.array([(g < t).mean() for t in thr])
    return float(thr[int(np.argmin(np.abs(far - frr)))])


# ── Conjunto de fondo ─────────────────────────────────────────────────────────
@dataclass
class BackgroundSet:
    """{sujeto: [características de las épocas objetivo de cada bloque S1]}."""
    blocks: dict[str, list[np.ndarray]]
    meta: dict = field(default_factory=dict)

    def subjects(self, exclude: Iterable[str] = ()) -> list[str]:
        ex = set(exclude)
        return sorted(s for s in self.blocks if s not in ex)

    def targets(self, exclude: Iterable[str] = ()) -> np.ndarray:
        return np.vstack([b for s in self.subjects(exclude) for b in self.blocks[s]])

    @classmethod
    def from_sessions(cls, root: str | Path, include_simulated: bool = False) -> "BackgroundSet":
        """Bloques S1 de enrolamiento que pasaron la compuerta, bajo ``root``.
        Excluye las sesiones CNIB de septiembre de 2026 y, salvo que se pida,
        las que no se grabaron con el casco (simulador, MockUnicorn)."""
        from neurolock.session_schema import (
            enrollment_block, find_sessions, load_session, recorded_with_headset,
        )
        blocks: dict[str, list[np.ndarray]] = {}
        for d in find_sessions(root, block_type="enrollment", session_number=1):
            meta, _, _ = load_session(d)
            if "2026-09-07" <= meta["started_at"][:10] <= "2026-09-10":
                continue
            if not include_simulated and not recorded_with_headset(meta):
                continue
            blk = enrollment_block(d)
            if blk.quality_problem() or not blk.epochs:
                continue
            X, t = block_features(blk.epochs)
            blocks.setdefault(meta["subject_id"], []).append(X[t])
        return cls(blocks, {"created_at": time.time(), "source": str(root),
                            "n_subjects": len(blocks)})

    def save(self, path: str | Path, key: bytes) -> None:
        from neurolock.biometrics import seal
        payload = {"format_version": BACKGROUND_FORMAT_VERSION, "meta": self.meta,
                   "blocks": {s: [b.tolist() for b in bl] for s, bl in self.blocks.items()}}
        seal(_BKG_MAGIC, {"kind": "background", "format_version": BACKGROUND_FORMAT_VERSION},
             payload, path, key)

    @classmethod
    def load(cls, path: str | Path, key: bytes) -> "BackgroundSet":
        from neurolock.biometrics import unseal
        _, d = unseal(_BKG_MAGIC, path, key, "background set")
        if d.get("format_version") != BACKGROUND_FORMAT_VERSION:
            raise ValueError(f"Unsupported background format: {d.get('format_version')}")
        return cls({s: [np.asarray(b, float) for b in bl] for s, bl in d["blocks"].items()},
                   d.get("meta", {}))


# ── Modelo de identidad ───────────────────────────────────────────────────────
@dataclass
class IdentityModel:
    classifier: EpochClassifier
    threshold: float
    meta: dict = field(default_factory=dict)

    def score(self, X: np.ndarray, is_target: np.ndarray) -> float:
        """Puntaje de un intento: épocas contraseña (``is_target``)."""
        return clipped_sum(self.classifier.llr_features(X[is_target]))

    def z(self, score: float) -> float:
        """Score normalized by the S1 impostor distribution of this model."""
        return (score - self.meta["imp_mu"]) / self.meta["imp_sd"]

    def score_epochs(self, epochs: Sequence[tuple[np.ndarray, bool]]) -> float:
        X, t = block_features(epochs)
        return self.score(X, t)

    def to_dict(self) -> dict:
        c = self.classifier
        return {"format_version": IDENTITY_FORMAT_VERSION,
                "classifier": {"weights": c.weights.tolist(), "bias": c.bias,
                               "n_features": c.n_features, "meta": c.meta},
                "threshold": self.threshold, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "IdentityModel":
        if d.get("format_version") != IDENTITY_FORMAT_VERSION:
            raise ValueError(f"Unsupported identity model format: {d.get('format_version')}")
        c = d["classifier"]
        return cls(EpochClassifier(np.array(c["weights"]), c["bias"], c["n_features"],
                                   c.get("meta", {})), float(d["threshold"]), d.get("meta", {}))


def _train(own: Sequence[np.ndarray], bg: np.ndarray) -> EpochClassifier:
    pos = np.vstack(own)
    return EpochClassifier().fit_features(np.vstack([pos, bg]),
                                          np.r_[np.ones(len(pos)), np.zeros(len(bg))])


def fit_identity(own_blocks: Sequence[tuple[np.ndarray, np.ndarray]], background: BackgroundSet,
                 subject: str, exclude: Iterable[str] = (),
                 min_subjects: int = MIN_BACKGROUND_SUBJECTS,
                 z_cut: float | None = None) -> IdentityModel:
    """Modelo de identidad de ``subject`` con sus bloques S1 (X, máscara
    objetivo).  ``exclude``: participantes que no deben estar en el fondo ni
    en el umbral (p. ej. el atacante en una evaluación)."""
    ex = set(exclude) | {subject}
    others = background.subjects(ex)
    if len(others) < max(1, min_subjects):
        raise ValueError(f"Background has {len(others)} other participants "
                         f"(need {max(1, min_subjects)})")
    if len(own_blocks) < 2:
        raise ValueError("Identity needs at least 2 enrollment blocks")
    own_t = [X[t] for X, t in own_blocks]
    model = _train(own_t, background.targets(ex))
    genuine = [clipped_sum(_train(own_t[:k] + own_t[k + 1:], background.targets(ex))
                           .llr_features(own_t[k])) for k in range(len(own_t))]
    impostor = []
    for other in others:
        m = _train(own_t, background.targets(ex | {other}))
        impostor += [clipped_sum(m.llr_features(b)) for b in background.blocks[other]]
    mu, sd = float(np.mean(impostor)), float(np.std(impostor)) or 1.0
    if z_cut is None:
        thr, criterion = eer_threshold(genuine, impostor), "S1 equal error rate"
    else:
        thr, criterion = mu + z_cut * sd, f"normalized, global z cut {z_cut:+.3f}"
    logger.info("Identity model %s: %d background participants, threshold %.2f",
                subject, len(others), thr)
    return IdentityModel(model, thr, {"n_background_subjects": len(others),
                                      "cv_genuine": genuine,
                                      "n_impostor_blocks": len(impostor),
                                      # score normalization: impostor-score
                                      # statistics of S1 (z = (s - mu) / sd)
                                      "imp_mu": mu, "imp_sd": sd,
                                      "imp_z": [(x - mu) / sd for x in impostor],
                                      "z_cut": z_cut, "criterion": criterion})


def global_z_cut(own: dict[str, Sequence[tuple[np.ndarray, np.ndarray]]],
                 background: BackgroundSet, far: float = Z_FAR_TARGET,
                 min_subjects: int = MIN_BACKGROUND_SUBJECTS) -> float:
    """Corte global en la escala z: cuantil (1 − far) de los z de impostores
    de S1 de todos los participantes de ``own`` (sujeto → bloques (X, máscara
    objetivo)).  Solo datos de S1."""
    z = []
    for subj, blocks in own.items():
        z += fit_identity(blocks, background, subj, min_subjects=min_subjects).meta["imp_z"]
    if not z:
        raise ValueError("No participants to set the global z cut")
    return float(np.quantile(z, 1 - far))


def background_z_cut(background: BackgroundSet, far: float = Z_FAR_TARGET) -> float:
    """global_z_cut usando los propios bloques del fondo (solo épocas objetivo)."""
    own = {s: [(b, np.ones(len(b), bool)) for b in bl] for s, bl in background.blocks.items()}
    return global_z_cut(own, background, far)


# ── Configuración ─────────────────────────────────────────────────────────────
BACKGROUND_ENV_VAR = "SOUDE_BACKGROUND"
DEFAULT_BACKGROUND = Path("data/background.bkg")


def background_from_env(key: bytes) -> tuple[BackgroundSet | None, str]:
    """(conjunto de fondo, nota).  Ruta en SOUDE_BACKGROUND o
    data/background.bkg.  Sin archivo → (None, motivo): se enrola solo con K."""
    import os
    path = Path(os.environ.get(BACKGROUND_ENV_VAR, "") or DEFAULT_BACKGROUND)
    if not path.exists():
        return None, f"no background set at {path} (build it with tools/build_background.py)"
    try:
        bg = BackgroundSet.load(path, key)
    except ValueError as exc:
        return None, f"background set {path} unusable: {exc}"
    return bg, f"background set {path}: {len(bg.blocks)} participants"
