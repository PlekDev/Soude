"""
decision.py — Decisión probabilística de autenticación (score K + SPRT).

Implementa la parte "Conocimiento (K)" del modelo descrito en
docs/RefactorSoude_EMBC.md §3:

  1. ``extract_features``: medias por canal en ventanas de 50 ms (0–800 ms)
     → 16 ventanas × 8 canales = 128 features por época.
  2. ``EpochClassifier``: LDA con shrinkage (Ledoit-Wolf), específico del
     usuario, entrenado con épocas de enrolamiento etiquetadas
     target / non-target.  Para cada época devuelve un log-cociente de
     verosimilitud  LLR = log p(x | target) − log p(x | non-target).
  3. ``run_sprt``: test secuencial de Wald sobre las épocas en el orden en
     que se presentaron.

Hipótesis del SPRT
------------------
  H1: el usuario conoce la contraseña → las épocas de imágenes-contraseña
      se parecen a "target" para el clasificador.
  H0: no la conoce → esas épocas se distribuyen como "non-target".

Las épocas non-target tienen la misma distribución bajo H0 y H1, así que
no aportan evidencia: el log-cociente de la sesión es la suma de los LLR de
las épocas de imágenes-contraseña.  Los umbrales de Wald salen de las tasas
de error objetivo α (FAR) y β (FRR):

    A = log((1 − β) / α)   → cruzar por arriba  = ACCEPT
    B = log(β / (1 − α))   → cruzar por abajo   = REJECT

Si al terminar las épocas no se cruzó ningún umbral, el estado es CONTINUE;
como el paradigma actual tiene repeticiones fijas, la política lo convierte
en REJECT (ver ``AuthenticationPipeline.evaluate``).

Nota: el LDA asume features independientes entre épocas y gaussianas con
covarianza común; en EEG real sus LLR tienden a ser sobreconfiados.  Por eso
cada LLR se recorta a ±``llr_clip`` para que ninguna época decida sola.
α y β son, por tanto, nominales: las tasas reales deben medirse con datos
(plan de evaluación del documento EMBC, §4).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from neurolock.brain_engine import SAMPLE_RATE

# ── Features ──────────────────────────────────────────────────────────────────
FEATURE_WINDOW_S = 0.050
FEATURE_WINDOW_SAMPLES = int(round(FEATURE_WINDOW_S * SAMPLE_RATE))  # 12–13 → 12


def extract_features(epoch: np.ndarray) -> np.ndarray:
    """
    (n_samples, n_channels) → vector 1-D de medias por ventana y canal.
    Las muestras sobrantes al final (si n_samples no es múltiplo de la
    ventana) se descartan.
    """
    epoch = np.asarray(epoch, dtype=np.float64)
    n_samples, n_channels = epoch.shape
    n_win = n_samples // FEATURE_WINDOW_SAMPLES
    if n_win == 0:
        raise ValueError(f"Epoch too short: {n_samples} samples")
    trimmed = epoch[: n_win * FEATURE_WINDOW_SAMPLES]
    return trimmed.reshape(n_win, FEATURE_WINDOW_SAMPLES, n_channels).mean(axis=1).ravel()


# ── Clasificador de época ─────────────────────────────────────────────────────
class EpochClassifier:
    """
    LDA binario con shrinkage.  Se guarda como JSON (pesos + sesgo), sin
    pickle, para que cargar un perfil no pueda ejecutar código.
    """

    FORMAT_VERSION = 1

    def __init__(self, weights: np.ndarray | None = None, bias: float = 0.0,
                 n_features: int | None = None, meta: dict | None = None):
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.n_features = n_features if n_features is not None else (
            None if weights is None else len(self.weights))
        self.meta = meta or {}

    @property
    def is_fitted(self) -> bool:
        return self.weights is not None

    def fit(self, epochs: Sequence[np.ndarray], is_target: Sequence[bool]) -> "EpochClassifier":
        X = np.stack([extract_features(e) for e in epochs])
        return self.fit_features(X, is_target)

    def fit_features(self, X: np.ndarray, is_target: Sequence[bool]) -> "EpochClassifier":
        """Same as fit() on precomputed feature vectors (n, n_features)."""
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        y = np.asarray(is_target, dtype=int)
        if len(np.unique(y)) != 2:
            raise ValueError("Training needs both target and non-target epochs")
        X = np.asarray(X, dtype=np.float64)

        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(X, y)

        # decision_function = log p(1|x) − log p(0|x)
        #                   = LLR(x) + log(π1/π0).
        # Se resta el término de priors: el SPRT necesita el LLR puro, y los
        # priors del enrolamiento (15 % targets) no son los de la decisión.
        log_prior_ratio = float(np.log(lda.priors_[1] / lda.priors_[0]))
        self.weights = lda.coef_.ravel().astype(np.float64)
        self.bias = float(lda.intercept_[0]) - log_prior_ratio
        self.n_features = X.shape[1]
        self.meta = {"n_train_target": int(y.sum()),
                     "n_train_nontarget": int((1 - y).sum())}
        return self

    def llr_features(self, X: np.ndarray) -> np.ndarray:
        """LLR of precomputed feature vectors (n, n_features)."""
        if not self.is_fitted:
            raise RuntimeError("EpochClassifier is not fitted")
        return np.asarray(X, dtype=np.float64) @ self.weights + self.bias

    def llr(self, epoch: np.ndarray) -> float:
        if not self.is_fitted:
            raise RuntimeError("EpochClassifier is not fitted")
        x = extract_features(epoch)
        if len(x) != self.n_features:
            raise ValueError(f"Feature size {len(x)} != trained size {self.n_features}")
        return float(x @ self.weights + self.bias)

    # ── Persistencia ──────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Nothing to save: classifier not fitted")
        payload = {
            "format_version": self.FORMAT_VERSION,
            "feature_window_samples": FEATURE_WINDOW_SAMPLES,
            "sample_rate": SAMPLE_RATE,
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "n_features": self.n_features,
            "meta": self.meta,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EpochClassifier":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError(f"Unsupported classifier format: {payload.get('format_version')}")
        if (payload.get("feature_window_samples") != FEATURE_WINDOW_SAMPLES
                or payload.get("sample_rate") != SAMPLE_RATE):
            raise ValueError("Classifier was trained with a different feature setup")
        return cls(weights=np.array(payload["weights"]), bias=payload["bias"],
                   n_features=payload["n_features"], meta=payload.get("meta", {}))


# ── SPRT ──────────────────────────────────────────────────────────────────────
ACCEPT = "ACCEPT"
REJECT = "REJECT"
CONTINUE = "CONTINUE"
RETRY = "RETRY"
ABORT = "ABORT"      # quality gate: setup problem, the experimenter must fix it


@dataclass
class SPRTConfig:
    alpha: float = 0.01      # FAR nominal
    beta: float = 0.05       # FRR nominal
    # Máximo aporte (nats) de una sola época.  Con 1.0 y α=0.01, β=0.05 hacen
    # falta ≥5 épocas-contraseña a favor para ACCEPT (umbral 4.55) y ≥3 en
    # contra para REJECT (−2.99).  Debe calibrarse con datos de enrolamiento.
    llr_clip: float = 1.0

    @property
    def upper(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1.0 - self.alpha))


@dataclass
class SPRTResult:
    state: str                        # ACCEPT | REJECT | CONTINUE
    log_lr: float                     # evidencia acumulada al decidir / al final
    n_evidence_epochs: int            # épocas-contraseña usadas hasta decidir
    n_epochs_seen: int                # épocas totales recorridas hasta decidir
    trajectory: list[float] = field(default_factory=list)  # log_lr tras cada época-contraseña


def run_sprt(epoch_llrs: Iterable[tuple[float, bool]], config: SPRTConfig | None = None) -> SPRTResult:
    """
    epoch_llrs: (llr, is_password_image) en orden de presentación.
    Se detiene en cuanto la evidencia cruza un umbral.
    """
    cfg = config or SPRTConfig()
    total = 0.0
    n_ev = n_seen = 0
    traj: list[float] = []
    for llr, is_target in epoch_llrs:
        n_seen += 1
        if not is_target:
            continue
        total += max(-cfg.llr_clip, min(cfg.llr_clip, llr))
        n_ev += 1
        traj.append(total)
        if total >= cfg.upper:
            return SPRTResult(ACCEPT, total, n_ev, n_seen, traj)
        if total <= cfg.lower:
            return SPRTResult(REJECT, total, n_ev, n_seen, traj)
    return SPRTResult(CONTINUE, total, n_ev, n_seen, traj)
