"""
session_schema.py — Esquema de sesión (docs/RefactorSoude_EMBC.md §5.1).

Cada sesión (un bloque del paradigma) se guarda en ``logs/<session_id>/``:

    session.json   metadatos + decisión (este esquema, validado al escribir)
    markers.csv    un estímulo por fila: orden, imagen, objetivo, índice de
                   muestra, timestamp, época válida y motivo de rechazo
    epochs.npz     ventana CRUDA de cada estímulo, incluidos los 100 ms
                   previos (``pre_samples``), sin filtrar: el filtrado, la
                   línea base y el rechazo se rehacen al reanalizar
    summary.txt    resumen legible

**Criterio del plan:** una sesión se puede reanalizar completa desde esos
tres archivos, sin información externa (``reanalyze``).  Las puntuaciones K y
B dependen del modelo del participante; ese modelo se reconstruye desde sus
sesiones de enrolamiento (``enrollment_block``), que también se guardan.

Privacidad: ``subject_id`` es un pseudónimo (nunca un nombre).  markers.csv
indica qué imágenes son objetivo, es decir, la contraseña: los logs son datos
sensibles (SECURITY.md) y no se suben al repositorio (.gitignore).
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

SCHEMA_VERSION = 2          # 2: quality gate (verdict ABORT, sync, rules)
BLOCK_TYPES = ("enrollment", "genuine", "impostor_naive")
DECISIONS = ("ACCEPT", "REJECT", "RETRY", "ABORT", "NONE")   # NONE = enrollment block
PSEUDONYM_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
# Fuentes de EEG del casco (session.json → device.type).  MockUnicorn y
# SimulatedParticipant son el simulador.  LSLUnicorn recibe lo que emita otra
# máquina, que puede ser el casco o tools/lsl_sender.py --mock: la hoja de
# sesión debe decir cuál fue.
HEADSET_DEVICES = ("RealUnicorn", "FreeUnicorn", "LSLUnicorn")


def recorded_with_headset(meta: dict) -> bool:
    return (meta.get("device") or {}).get("type") in HEADSET_DEVICES
REPO_ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def is_valid_pseudonym(s: str) -> bool:
    return bool(PSEUDONYM_RE.match(s or ""))


@lru_cache(maxsize=1)
def software_info() -> dict:
    """Versión del código que produjo la sesión (commit + cambios sin commit)."""
    info = {"package": "neurolock", "git_commit": "unknown", "git_dirty": None}
    try:
        info["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
            text=True, timeout=5, check=True).stdout.strip()
        info["git_dirty"] = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=5, check=True).stdout.strip())
    except Exception:
        pass
    return info


def processing_params() -> dict:
    """Parámetros de procesamiento vigentes (se guardan y se comparan al reanalizar)."""
    from neurolock.brain_engine import CHANNEL_NAMES, P300_CHANNELS, SAMPLE_RATE
    from neurolock import signal_processing as sp
    return {
        "sample_rate": SAMPLE_RATE,
        "channels": list(CHANNEL_NAMES),
        "p300_channels": list(P300_CHANNELS),
        "epoch_samples": sp.EPOCH_SAMPLES,
        "pre_samples": sp.BASELINE_SAMPLES,
        "p300_window_s": [sp.P300_ONSET_S, sp.P300_OFFSET_S],
        "filter": "notch 60 Hz + band-pass 1–10 Hz (zero-phase)",
        "artifact_threshold_uv_pp": 100.0,
        "min_epochs_per_class": sp.MIN_EPOCHS,
        "max_rejected_fraction": sp.MAX_REJECTED_FRACTION,
        "baseline_threshold_uv": sp.AUTH_THRESHOLD_UV,
        "quality_rules": quality_rules(),
    }


def quality_rules() -> dict:
    from neurolock.quality import rules
    return rules()


def paradigm_params(cfg) -> dict:
    return asdict(cfg)


def decision_params(pipeline) -> dict:
    cfg = pipeline.sprt_config
    tpl = pipeline.template
    return {
        "sprt_alpha": cfg.alpha, "sprt_beta": cfg.beta, "llr_clip": cfg.llr_clip,
        "b_veto": pipeline.b_veto,
        "uses_template": tpl is not None,
        "identity": getattr(tpl, "identity", None) is not None,
    }


def template_info(template, path: Optional[str | Path] = None) -> Optional[dict]:
    """Identifica la plantilla usada (sin incluir su contenido)."""
    if template is None:
        return None
    import hashlib
    info = {"subject_id": template.subject_id,
            "created_at": template.created_at,
            "format_version": None,
            "b_threshold": template.b_threshold,
            "identity": ({"threshold": template.identity.threshold,
                          "n_background_subjects":
                              template.identity.meta.get("n_background_subjects")}
                         if getattr(template, "identity", None) else None),
            "sha256": None}
    from neurolock.biometrics import TEMPLATE_FORMAT_VERSION
    info["format_version"] = TEMPLATE_FORMAT_VERSION
    if path and Path(path).exists():
        info["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return info


# ── Validación ────────────────────────────────────────────────────────────────
_REQUIRED = {
    "schema_version": int, "session_id": str, "subject_id": str,
    "session_number": int, "block_type": str, "started_at": str, "ended_at": str,
    "software": dict, "device": dict, "paradigm": dict, "processing": dict,
    "decision_params": dict, "quality": dict, "result": dict,
}


def validate(meta: dict) -> None:
    """Lanza ValueError con todos los problemas encontrados."""
    errors = []
    for key, typ in _REQUIRED.items():
        if key not in meta:
            errors.append(f"missing '{key}'")
        elif not isinstance(meta[key], typ):
            errors.append(f"'{key}' must be {typ.__name__}")
    if errors:
        raise ValueError("; ".join(errors))
    if meta["schema_version"] != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version {meta['schema_version']}")
    if not is_valid_pseudonym(meta["subject_id"]):
        errors.append("subject_id must be a pseudonym (letters, digits, '-', '_')")
    if not 1 <= meta["session_number"] <= 3:
        errors.append("session_number must be 1–3")
    if meta["block_type"] not in BLOCK_TYPES:
        errors.append(f"block_type must be one of {BLOCK_TYPES}")
    res = meta["result"]
    if res.get("decision") not in DECISIONS:
        errors.append(f"result.decision must be one of {DECISIONS}")
    imp = meta.get("impostor_id")              # optional (absent in older sessions)
    if imp is not None:
        if meta["block_type"] != "impostor_naive":
            errors.append("impostor_id is only for impostor_naive blocks")
        elif not is_valid_pseudonym(imp):
            errors.append("impostor_id must be a pseudonym")
        elif imp == meta["subject_id"]:
            errors.append("impostor_id must differ from subject_id (the claimed identity)")
    if meta["block_type"] == "enrollment" and res.get("decision") != "NONE":
        errors.append("enrollment blocks carry no decision (result.decision = 'NONE')")
    if meta["block_type"] != "enrollment" and res.get("decision") == "NONE":
        errors.append("authentication blocks need a decision")
    if meta["quality"].get("verdict") not in ("OK", "RETRY", "ABORT"):
        errors.append("quality.verdict must be OK, RETRY or ABORT")
    if meta["block_type"] != "enrollment" and meta["quality"].get("verdict") in ("RETRY", "ABORT") \
            and res.get("decision") != meta["quality"]["verdict"]:
        errors.append("a block that failed the quality gate cannot carry a decision")
    for key in ("rejected_ratio", "verdict", "reasons", "channels", "sync", "pre_scan_channels"):
        if key not in meta["quality"]:
            errors.append(f"quality.{key} missing")
    if errors:
        raise ValueError("; ".join(errors))


# ── Lectura y reanálisis ──────────────────────────────────────────────────────
def find_sessions(root: str | Path, **filters) -> list[Path]:
    """Carpetas de sesión bajo ``root`` (cualquier profundidad), en orden.
    filters: subject_id=..., session_number=..., block_type=... (de session.json)."""
    out = []
    for f in sorted(Path(root).rglob("session.json")):
        if filters:
            meta = json.loads(f.read_text(encoding="utf-8"))
            if any(meta.get(k) != v for k, v in filters.items()):
                continue
        out.append(f.parent)
    return out


def load_continuous(session_dir: str | Path) -> dict:
    """Señal continua: eeg (n, 8) µV, accelerometer, gyroscope, battery,
    first_sample_index (mismo índice que markers.csv), sample_rate, channels."""
    with np.load(Path(session_dir) / "continuous.npz") as z:
        out = {k: z[k] for k in z.files}
    for k in ("first_sample_index", "sample_rate"):
        out[k] = int(out[k])
    out["channels"] = [str(c) for c in out["channels"]]
    return out


def load_session(session_dir: str | Path) -> tuple[dict, list[dict], dict[int, np.ndarray]]:
    """(meta validado, filas de markers.csv, {índice: ventana cruda})."""
    d = Path(session_dir)
    meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
    validate(meta)
    with open(d / "markers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    raws: dict[int, np.ndarray] = {}
    npz = d / "epochs.npz"
    if npz.exists():
        with np.load(npz) as z:
            for k in z.files:
                if k.startswith("raw_"):
                    raws[int(k[4:])] = z[k]
    return meta, rows, raws


def _records(rows: list[dict], raws: dict[int, np.ndarray]) -> list[dict]:
    out = []
    for r in rows:
        i = int(r["index"])
        out.append({"image_id": int(r["image_id"]), "is_target": r["is_target"] == "1",
                    "raw": raws.get(i), "reason": r.get("reject_reason", ""),
                    "buffer_index": float(r["buffer_index"]) if r.get("buffer_index") else np.nan,
                    "timestamp": float(r["timestamp"]) if r.get("timestamp") else np.nan})
    return out


def _check_processing(meta: dict) -> None:
    saved, now = meta["processing"], processing_params()
    diff = [k for k in now if saved.get(k) != now[k]]
    if diff:
        raise ValueError(f"Session recorded with different processing parameters: {diff}")


def reassess(session_dir: str | Path):
    """Recalcula la compuerta de calidad de una sesión desde sus archivos."""
    from neurolock.quality import assess, expected_markers
    from neurolock.signal_processing import AuthenticationPipeline
    meta, rows, raws = load_session(session_dir)
    _check_processing(meta)
    pipe = AuthenticationPipeline(None)
    pipe.ingest_raw(_records(rows, raws))
    return assess(pipe.get_records(), expected_markers(meta["paradigm"]))


def enrollment_block(session_dir: str | Path):
    """EnrollmentBlock reconstruido desde una sesión de enrolamiento guardada
    (un bloque que no pasó la compuerta de calidad no sirve para enrolar)."""
    from neurolock.biometrics import EnrollmentBlock
    from neurolock.signal_processing import AuthenticationPipeline
    meta, rows, raws = load_session(session_dir)
    if meta["block_type"] != "enrollment":
        raise ValueError(f"{session_dir} is not an enrollment block")
    _check_processing(meta)
    pipe = AuthenticationPipeline(None)
    pipe.ingest_raw(_records(rows, raws))
    from neurolock.quality import expected_markers
    q = pipe.assess_quality(expected_markers(meta["paradigm"]))
    return EnrollmentBlock(epochs=pipe.get_epochs_in_order(), n_rejected=pipe._n_rejected,
                           gate_problem="" if q.verdict == "OK" else q.message)


def reanalyze(session_dir: str | Path, template=None):
    """Recalcula el AuthResult de una sesión de autenticación desde sus
    archivos.  Sin ``template`` se aplica la regla baseline; con la plantilla
    (por ejemplo reconstruida con ``enroll`` sobre los ``enrollment_block``
    del participante) se recalculan K y B con la política guardada."""
    from neurolock.decision import SPRTConfig
    from neurolock.signal_processing import AuthenticationPipeline
    meta, rows, raws = load_session(session_dir)
    if meta["block_type"] == "enrollment":
        raise ValueError("Enrollment blocks have no decision to reanalyze")
    _check_processing(meta)
    dp = meta["decision_params"]
    targets = sorted({int(r["image_id"]) for r in rows if r["is_target"] == "1"})
    pipe = AuthenticationPipeline(
        None, target_ids=targets, template=template, b_veto=dp["b_veto"],
        sprt_config=SPRTConfig(alpha=dp["sprt_alpha"], beta=dp["sprt_beta"],
                               llr_clip=dp["llr_clip"]))
    pipe.ingest_raw(_records(rows, raws))
    from neurolock.quality import expected_markers
    return pipe.evaluate(expected_markers(meta["paradigm"]))
