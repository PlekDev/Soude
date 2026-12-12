"""
quality.py — Compuerta de calidad de un bloque (docs/RefactorSoude_EMBC.md §5.2).

Se aplica igual en vivo, en el enrolamiento y al reanalizar una sesión
guardada (solo usa lo que queda en markers.csv / epochs.npz).

Veredictos (de mayor a menor prioridad):

    ABORT  problema de montaje o de adquisición: el experimentador debe
           corregirlo antes de seguir (canal plano o con ruido persistente,
           marcadores desincronizados con las muestras, tasa de muestreo
           incorrecta, marcadores faltantes).  Repetir sin tocar nada daría
           lo mismo.
    RETRY  problema pasajero: demasiadas épocas con artefacto o pocas épocas
           válidas por clase.  El participante puede repetir el intento.
    OK     el bloque se puede decidir / usar para enrolar.

Cada RETRY y ABORT cuenta para la tasa de fallo de adquisición (FTA).

Las reglas se fijan ANTES de recolectar.  SYNC_TOL_S y RATE_TOL son
provisionales: el simulador da ≤ 8 ms de residuo; se confirman con la
medición de sincronía con el casco (§5.4).  La sincronía que se mide aquí es
la CONSISTENCIA marcador–muestra (jitter, saltos, muestras perdidas); la
latencia constante pantalla→EEG solo se puede medir con fotodiodo (§5.4).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

OK, RETRY, ABORT = "OK", "RETRY", "ABORT"

# ── Reglas (fijadas antes de recolectar) ──────────────────────────────────────
MIN_EPOCHS_PER_CLASS  = 5       # épocas válidas por clase (confirmar con pruebas técnicas)
MAX_REJECTED_FRACTION = 0.5     # fracción máxima de épocas rechazadas
FLAT_UV               = 0.5     # σ cruda (sin tendencia) por debajo → canal plano
NOISY_UV              = 50.0    # σ en la banda de análisis (1–10 Hz) por encima → ruido persistente
SYNC_TOL_S            = 0.020   # residuo máximo marcador–muestra (PROVISIONAL, §5.4)
RATE_TOL              = 0.01    # desviación máxima de la tasa de muestreo estimada (1 %)
MIN_SYNC_MARKERS      = 10      # marcadores mínimos para evaluar la sincronía


@dataclass
class QualityReport:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    channels: list[dict] = field(default_factory=list)
    sync: dict = field(default_factory=dict)
    n_markers: int = 0
    n_valid_target: int = 0
    n_valid_nontarget: int = 0
    rejected_ratio: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def message(self) -> str:
        return f"{self.verdict} — " + "; ".join(self.reasons) if self.reasons else self.verdict


def rules() -> dict:
    """Reglas vigentes (se guardan en session.json)."""
    return {"min_epochs_per_class": MIN_EPOCHS_PER_CLASS,
            "max_rejected_fraction": MAX_REJECTED_FRACTION,
            "flat_uv": FLAT_UV, "noisy_uv": NOISY_UV,
            "sync_tol_s": SYNC_TOL_S, "rate_tol": RATE_TOL}


def expected_markers(paradigm: dict) -> int:
    """Estímulos que debe tener un bloque según los parámetros del paradigma."""
    n_t = paradigm["n_targets"]
    return n_t * paradigm["target_repeats"] + \
        (paradigm["total_images"] - n_t) * paradigm["nontarget_repeats"]


# ── Reglas individuales ───────────────────────────────────────────────────────
def channel_stats(raws: list[np.ndarray]) -> list[dict]:
    """Estado por canal a partir de las ventanas crudas del bloque (mediana
    sobre ventanas: un artefacto aislado no marca el canal, uno persistente sí)."""
    from scipy.signal import detrend
    from neurolock.brain_engine import CHANNEL_NAMES
    from neurolock.signal_processing import filter_epoch
    if not raws:
        return [{"channel": c, "state": "UNKNOWN", "sigma_raw_uv": None,
                 "sigma_band_uv": None} for c in CHANNEL_NAMES]
    raw_sd = np.median([detrend(w, axis=0).std(axis=0) for w in raws], axis=0)
    band_sd = np.median([filter_epoch(w).std(axis=0) for w in raws], axis=0)
    out = []
    for ch, name in enumerate(CHANNEL_NAMES):
        state = "FLAT" if raw_sd[ch] < FLAT_UV else "NOISY" if band_sd[ch] > NOISY_UV else "OK"
        out.append({"channel": name, "state": state,
                    "sigma_raw_uv": round(float(raw_sd[ch]), 3),
                    "sigma_band_uv": round(float(band_sd[ch]), 3)})
    return out


def sync_check(buffer_index: np.ndarray, timestamp: np.ndarray) -> dict:
    """Ajuste lineal timestamp ~ índice de muestra.  Con reloj y tasa correctos
    la relación es lineal con pendiente 1/fs; el residuo es el jitter del
    marcado.  Muestras perdidas → tasa estimada baja; un marcador desplazado
    → residuo grande."""
    b = np.asarray(buffer_index, float)
    t = np.asarray(timestamp, float)
    ok = np.isfinite(b) & np.isfinite(t)
    b, t = b[ok], t[ok]
    if len(b) < MIN_SYNC_MARKERS or np.ptp(b) == 0:
        return {"evaluated": False, "n": int(len(b))}
    slope, icpt = np.polyfit(b, t, 1)
    resid = t - (slope * b + icpt)
    worst = int(np.argmax(np.abs(resid)))
    return {"evaluated": True, "n": int(len(b)),
            "rate_hz": float(1.0 / slope) if slope > 0 else 0.0,
            "residual_max_ms": float(1e3 * np.abs(resid).max()),
            "residual_sd_ms": float(1e3 * resid.std()),
            "worst_marker": worst}


# ── Compuerta ─────────────────────────────────────────────────────────────────
def assess(records: list[dict], expected: Optional[int] = None) -> QualityReport:
    """records: uno por estímulo, en orden, con ``is_target``, ``valid``,
    ``raw`` (o None) y, si se conocen, ``buffer_index`` / ``timestamp``."""
    from neurolock.brain_engine import SAMPLE_RATE
    abort, retry = [], []
    n = len(records)

    # 1) marcadores completos
    if expected is not None and n != expected:
        abort.append(f"{n}/{expected} stimuli recorded")

    # 2) sincronía marcador–muestra
    sync = sync_check([r.get("buffer_index", np.nan) for r in records],
                      [r.get("timestamp", np.nan) for r in records])
    if sync["evaluated"]:
        if abs(sync["rate_hz"] / SAMPLE_RATE - 1) > RATE_TOL:
            abort.append(f"sample rate {sync['rate_hz']:.1f} Hz ≠ {SAMPLE_RATE} "
                         f"(dropped samples or clock drift)")
        if sync["residual_max_ms"] > SYNC_TOL_S * 1e3:
            abort.append(f"marker–sample misalignment {sync['residual_max_ms']:.0f} ms "
                         f"(stimulus #{sync['worst_marker']}; max {SYNC_TOL_S*1e3:.0f} ms)")

    # 3) canales
    channels = channel_stats([r["raw"] for r in records if r.get("raw") is not None])
    for c in channels:
        if c["state"] == "FLAT":
            abort.append(f"channel {c['channel']} flat (electrode disconnected?)")
        elif c["state"] == "NOISY":
            abort.append(f"channel {c['channel']} persistently noisy "
                         f"(σ {c['sigma_band_uv']:.0f} µV; check contact)")

    # 4) épocas
    n_t = sum(1 for r in records if r.get("valid") and r["is_target"])
    n_nt = sum(1 for r in records if r.get("valid") and not r["is_target"])
    rejected = (n - n_t - n_nt) / n if n else 1.0
    if not n:
        abort.append("no stimuli recorded")
    else:
        if rejected > MAX_REJECTED_FRACTION:
            retry.append(f"{n - n_t - n_nt}/{n} epochs rejected (max {MAX_REJECTED_FRACTION:.0%})")
        if n_t < MIN_EPOCHS_PER_CLASS:
            retry.append(f"{n_t} valid target epochs < {MIN_EPOCHS_PER_CLASS}")
        if n_nt < MIN_EPOCHS_PER_CLASS:
            retry.append(f"{n_nt} valid non-target epochs < {MIN_EPOCHS_PER_CLASS}")

    verdict = ABORT if abort else RETRY if retry else OK
    return QualityReport(verdict=verdict, reasons=abort + retry, channels=channels,
                         sync=sync, n_markers=n, n_valid_target=n_t,
                         n_valid_nontarget=n_nt, rejected_ratio=round(rejected, 4))
