"""
data_logger.py — Registro de sesiones con el esquema de neurolock/session_schema.py.

Una sesión = un bloque del paradigma (enrolamiento o autenticación):

    logs/<session_id>/session.json, markers.csv, epochs.npz, summary.txt

Uso:
    log = SessionLogger("P01", session_number=2, block_type="genuine")   # antes del escaneo
    ...                                                                   # paradigma + evaluate()
    log.save(pipeline, paradigm_cfg, engine=engine, result=result)
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from neurolock import session_schema as schema
from neurolock.signal_processing import BASELINE_SAMPLES, AuthResult

logger = logging.getLogger(__name__)

# logs/ vive en la raíz del repo, no dentro del paquete
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

PRE_SCAN_QUALITY_S = 4      # segundos de señal antes del primer estímulo para la calidad


def _session_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


class SessionLogger:
    def __init__(self, subject_id: str, session_number: int, block_type: str,
                 session_id: Optional[str] = None, log_dir: Optional[Path] = None):
        # Validar ANTES del escaneo: un error aquí no debe costar un bloque.
        if not schema.is_valid_pseudonym(subject_id):
            raise ValueError("subject_id must be a pseudonym (letters, digits, '-', '_')")
        if block_type not in schema.BLOCK_TYPES:
            raise ValueError(f"block_type must be one of {schema.BLOCK_TYPES}")
        if not 1 <= int(session_number) <= 3:
            raise ValueError("session_number must be 1–3")
        self.subject_id = subject_id
        self.session_number = int(session_number)
        self.block_type = block_type
        self.session_id = session_id or _session_id()
        self._dir = (log_dir or LOG_DIR) / self.session_id
        self._started_at = schema.utc_now()

    @property
    def session_dir(self) -> Path:
        return self._dir

    # ── Escritura ─────────────────────────────────────────────────────────────
    def save(self, pipeline, paradigm_cfg, engine=None, result: Optional[AuthResult] = None,
             template_path: Optional[str | Path] = None) -> Path:
        """Escribe la sesión completa.  ``pipeline`` debe haber procesado los
        marcadores (evaluate() o process_all_markers())."""
        records = pipeline.get_records()
        if self.block_type == "enrollment" and result is not None:
            raise ValueError("Enrollment blocks carry no decision")
        if self.block_type != "enrollment" and result is None:
            raise ValueError("Authentication blocks need the AuthResult")

        meta = self._build_meta(records, pipeline, paradigm_cfg, engine, result, template_path)
        schema.validate(meta)                       # nunca escribir algo inválido
        self._dir.mkdir(parents=True, exist_ok=True)
        self._write_markers(records)
        self._write_epochs(records)
        (self._dir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._write_summary(meta)
        logger.info("Session saved: %s (%s, %s, S%d)", self._dir, self.subject_id,
                    self.block_type, self.session_number)
        return self._dir

    def _build_meta(self, records, pipeline, paradigm_cfg, engine, result, template_path) -> dict:
        n_total = len(records)
        n_valid = sum(1 for r in records if r.get("valid"))
        n_target = sum(1 for r in records if r.get("valid") and r["is_target"])
        rejected_ratio = (n_total - n_valid) / n_total if n_total else 1.0
        reasons: dict[str, int] = {}
        for r in records:
            if not r.get("valid"):
                reasons[r.get("reason") or "unknown"] = reasons.get(r.get("reason") or "unknown", 0) + 1

        verdict, why = "OK", []
        if result is not None and result.decision == "RETRY":
            verdict, why = "RETRY", [result.message]
        elif self.block_type == "enrollment":
            from neurolock.biometrics import EnrollmentBlock
            problem = EnrollmentBlock(pipeline.get_epochs_in_order(),
                                      n_total - n_valid).quality_problem()
            if problem:
                verdict, why = "RETRY", [problem]

        quality = {
            "channels": self._pre_scan_quality(engine, records),
            "rejected_ratio": round(rejected_ratio, 4),
            "rejected_by_reason": reasons,
            "verdict": verdict,
            "reasons": why,
        }
        if result is None:
            res = {"decision": "NONE", "n_target": n_target,
                   "n_nontarget": n_valid - n_target, "n_rejected": n_total - n_valid}
        else:
            res = {
                "decision": result.decision, "granted": result.granted,
                "method": result.method, "message": result.message,
                "rejection_reason": result.message if result.decision != "ACCEPT" else "",
                "k": {"sprt_state": result.sprt_state, "log_lr": result.log_lr,
                      "n_evidence_epochs": result.n_evidence_epochs},
                "b": {"score": result.b_score, "threshold": result.b_threshold},
                "baseline": {"delta_uv": result.delta_uv, "pre_sigma_uv": result.pre_sigma_uv,
                             "snr_db": result.snr_db, "target_peak_uv": result.target_peak_uv,
                             "nontarget_peak_uv": result.nontarget_peak_uv},
                "n_target": result.n_target, "n_nontarget": result.n_nontarget,
                "n_rejected": result.n_rejected,
            }
        device = {"type": type(engine._device).__name__ if engine is not None else "unknown"}
        return {
            "schema_version": schema.SCHEMA_VERSION,
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "session_number": self.session_number,
            "block_type": self.block_type,
            "started_at": self._started_at,
            "ended_at": schema.utc_now(),
            "software": schema.software_info(),
            "device": device,
            "paradigm": schema.paradigm_params(paradigm_cfg),
            "processing": schema.processing_params(),
            "decision_params": schema.decision_params(pipeline),
            "template": schema.template_info(pipeline.template, template_path),
            "quality": quality,
            "result": res,
        }

    @staticmethod
    def _pre_scan_quality(engine, records) -> list[dict]:
        """Calidad por canal en los segundos previos al primer estímulo."""
        from neurolock.monitor_core import channel_quality
        from neurolock.brain_engine import CHANNEL_NAMES, SAMPLE_RATE
        empty = [{"channel": c, "state": "UNKNOWN", "sigma_uv": None} for c in CHANNEL_NAMES]
        if engine is None or not records or "marker" not in records[0]:
            return empty
        first = records[0]["marker"].buffer_index
        n = min(PRE_SCAN_QUALITY_S * SAMPLE_RATE, first)    # what is available
        raw = engine.buffer.read_eeg_from(first - n, n) if n >= SAMPLE_RATE else None
        if raw is None:
            return empty
        return [{"channel": q["channel"], "state": q["state"],
                 "sigma_uv": round(q["sigma_uv"], 3),
                 "line_ratio": round(q.get("line_ratio", 0.0), 3)}
                for q in channel_quality(raw)]

    def _write_markers(self, records) -> None:
        fields = ["index", "image_id", "is_target", "buffer_index", "timestamp",
                  "valid", "reject_reason"]
        with open(self._dir / "markers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i, r in enumerate(records):
                m = r.get("marker")
                w.writerow({"index": i, "image_id": r["image_id"],
                            "is_target": int(bool(r["is_target"])),
                            "buffer_index": m.buffer_index if m else "",
                            "timestamp": f"{m.timestamp:.6f}" if m else "",
                            "valid": int(bool(r.get("valid"))),
                            "reject_reason": r.get("reason", "")})

    def _write_epochs(self, records) -> None:
        arrays = {f"raw_{i:04d}": np.asarray(r["raw"], dtype=np.float64)   # exact reanalysis
                  for i, r in enumerate(records) if r.get("raw") is not None}
        arrays["pre_samples"] = np.array(BASELINE_SAMPLES)
        np.savez_compressed(self._dir / "epochs.npz", **arrays)

    def _write_summary(self, meta: dict) -> None:
        res, q = meta["result"], meta["quality"]
        lines = ["=" * 60, f"SOUDE SESSION — {meta['session_id']}", "=" * 60,
                 f"Subject:         {meta['subject_id']}   session {meta['session_number']}",
                 f"Block type:      {meta['block_type']}",
                 f"Software:        {meta['software']['git_commit'][:12]}"
                 f"{' (uncommitted changes)' if meta['software']['git_dirty'] else ''}",
                 f"Quality:         {q['verdict']}  rejected {q['rejected_ratio']:.0%}  {q['reasons']}",
                 f"Decision:        {res['decision']}"]
        if res["decision"] != "NONE":
            lines.append(f"Message:         {res['message']}")
        lines.append("=" * 60)
        (self._dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
