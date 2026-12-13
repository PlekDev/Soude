"""
data_logger.py — Registro de sesiones con el esquema de neurolock/session_schema.py.

Una sesión = un bloque del paradigma (enrolamiento o autenticación):

    logs/
      index.csv                               una fila por bloque (para filtrar rápido)
      <sujeto>/S<n>/<YYYYmmdd_HHMMSS>_<block_type>/
          session.json   metadatos, calidad, decisión
          markers.csv    un estímulo por fila
          epochs.npz     ventana cruda por estímulo (reanálisis)
          continuous.npz señal continua del bloque: 8 EEG + acelerómetro,
                         giroscopio y batería, desde PRE_CONTINUOUS_S antes del
                         primer estímulo hasta el final de la última época
          eeg.csv        lo mismo, solo 8 canales EEG + estímulo, legible
                         en una hoja de cálculo
          summary.txt

Uso:
    log = SessionLogger("P01", session_number=2, block_type="genuine")   # antes del escaneo
    ...                                                                   # paradigma + evaluate()
    log.save(pipeline, paradigm_cfg, engine=engine, result=result)
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np

from neurolock import session_schema as schema
from neurolock.signal_processing import BASELINE_SAMPLES, AuthResult

logger = logging.getLogger(__name__)

# logs/ vive en la raíz del repo, no dentro del paquete
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

PRE_SCAN_QUALITY_S = 4      # segundos de señal antes del primer estímulo para la calidad
PRE_CONTINUOUS_S = 10       # segundos previos al primer estímulo en el registro continuo
INDEX_FIELDS = ["session_id", "subject_id", "session_number", "block_type", "started_at",
                "quality", "decision", "method", "path"]


class SessionLogger:
    def __init__(self, subject_id: str, session_number: int, block_type: str,
                 session_id: Optional[str] = None, log_dir: Optional[Path] = None,
                 started_at: Optional[datetime] = None, write_continuous: bool = True,
                 impostor_id: Optional[str] = None):
        """started_at: only for simulated / imported data (default: now).
        write_continuous=False skips continuous.npz / eeg.csv (simulations)."""
        self._write_cont = write_continuous
        # Validar ANTES del escaneo: un error aquí no debe costar un bloque.
        if not schema.is_valid_pseudonym(subject_id):
            raise ValueError("subject_id must be a pseudonym (letters, digits, '-', '_')")
        if block_type not in schema.BLOCK_TYPES:
            raise ValueError(f"block_type must be one of {schema.BLOCK_TYPES}")
        if not 1 <= int(session_number) <= 3:
            raise ValueError("session_number must be 1–3")
        # impostor_naive: subject_id is the CLAIMED identity (template attacked);
        # impostor_id is who actually sat the block (pseudonym).
        if impostor_id is not None:
            if block_type != "impostor_naive":
                raise ValueError("impostor_id is only for impostor_naive blocks")
            if not schema.is_valid_pseudonym(impostor_id):
                raise ValueError("impostor_id must be a pseudonym (letters, digits, '-', '_')")
            if impostor_id == subject_id:
                raise ValueError("impostor_id must differ from the claimed subject")
        self.impostor_id = impostor_id
        self.subject_id = subject_id
        self.session_number = int(session_number)
        self.block_type = block_type
        self._root = log_dir or LOG_DIR
        self._clock = started_at
        folder = f"{(started_at or datetime.now()).strftime('%Y%m%d_%H%M%S')}_{block_type}"
        rel = Path(subject_id) / f"S{self.session_number}" / folder
        n = 2
        while (self._root / rel).exists():            # two blocks in the same second
            rel = rel.with_name(f"{folder}_{n}")
            n += 1
        self._rel = rel
        self.session_id = session_id or f"{subject_id}_S{self.session_number}_{rel.name}"
        self._dir = self._root / rel
        self._started_at = (started_at.astimezone().isoformat(timespec="milliseconds")
                            if started_at else schema.utc_now())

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
        cont = self._write_continuous(engine, records) if self._write_cont else None
        if cont:
            meta["continuous"] = cont
        (self._dir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._write_summary(meta)
        self._append_index(meta)
        logger.info("Session saved: %s (%s, %s, S%d)", self._dir, self.subject_id,
                    self.block_type, self.session_number)
        return self._dir

    def _build_meta(self, records, pipeline, paradigm_cfg, engine, result, template_path) -> dict:
        n_total = len(records)
        n_valid = sum(1 for r in records if r.get("valid"))
        n_target = sum(1 for r in records if r.get("valid") and r["is_target"])
        reasons: dict[str, int] = {}
        for r in records:
            if not r.get("valid"):
                reasons[r.get("reason") or "unknown"] = reasons.get(r.get("reason") or "unknown", 0) + 1

        # Quality gate (neurolock/quality.py): the same report that decided
        # RETRY/ABORT live; computed here if the caller did not run it.
        q = pipeline.quality
        if q is None:
            from dataclasses import asdict
            from neurolock.quality import expected_markers
            q = pipeline.assess_quality(expected_markers(asdict(paradigm_cfg)))
        quality = {
            "verdict": q.verdict,
            "reasons": q.reasons,
            "channels": q.channels,
            "sync": q.sync,
            "rejected_ratio": q.rejected_ratio,
            "rejected_by_reason": reasons,
            "pre_scan_channels": self._pre_scan_quality(engine, records),
            "lost_samples": self._lost_samples(engine, records),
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
                      "n_evidence_epochs": result.n_evidence_epochs,
                      "n_epochs_seen": result.n_epochs_seen},
                "b": {"score": result.b_score, "threshold": result.b_threshold},
                "id": {"score": result.id_score, "threshold": result.id_threshold},
                "baseline": {"delta_uv": result.delta_uv, "pre_sigma_uv": result.pre_sigma_uv,
                             "snr_db": result.snr_db, "target_peak_uv": result.target_peak_uv,
                             "nontarget_peak_uv": result.nontarget_peak_uv},
                "n_target": result.n_target, "n_nontarget": result.n_nontarget,
                "n_rejected": result.n_rejected,
            }
        from neurolock.brain_engine import MARKER_ASSIGNMENT
        device = {"type": type(engine._device).__name__ if engine is not None else "unknown",
                  "marker_assignment": MARKER_ASSIGNMENT if engine is not None else None}
        return {
            "schema_version": schema.SCHEMA_VERSION,
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "session_number": self.session_number,
            "block_type": self.block_type,
            "impostor_id": self.impostor_id,
            "started_at": self._started_at,
            "ended_at": ((self._clock + timedelta(seconds=60)).astimezone()
                         .isoformat(timespec="milliseconds") if self._clock else schema.utc_now()),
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
    def _lost_samples(engine, records) -> Optional[int]:
        """Samples lost in transmission during the block (device counter);
        None if the source has no counter."""
        if engine is None or not records or "marker" not in records[0]:
            return None
        from neurolock.signal_processing import BASELINE_SAMPLES, EPOCH_SAMPLES
        lost = getattr(engine, "lost_samples_in", None)
        if lost is None:
            return None
        return int(lost(records[0]["marker"].buffer_index - BASELINE_SAMPLES,
                        records[-1]["marker"].buffer_index + EPOCH_SAMPLES))

    @staticmethod
    def _pre_scan_quality(engine, records) -> list[dict]:
        """Calidad por canal en los segundos previos al primer estímulo
        (informativa: la compuerta usa las ventanas del propio bloque)."""
        from neurolock.monitor_core import channel_quality
        from neurolock.hardware import CHANNEL_NAMES, SAMPLE_RATE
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
        fields = ["index", "image_id", "is_target", "buffer_index", "received_index",
                  "timestamp", "valid", "reject_reason"]
        with open(self._dir / "markers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i, r in enumerate(records):
                m = r.get("marker")
                w.writerow({"index": i, "image_id": r["image_id"],
                            "is_target": int(bool(r["is_target"])),
                            "buffer_index": m.buffer_index if m else "",
                            "received_index": (m.received_index if m and
                                               m.received_index is not None else ""),
                            "timestamp": f"{m.timestamp:.6f}" if m else "",
                            "valid": int(bool(r.get("valid"))),
                            "reject_reason": r.get("reason", "")})

    def _write_epochs(self, records) -> None:
        arrays = {f"raw_{i:04d}": np.asarray(r["raw"], dtype=np.float64)   # exact reanalysis
                  for i, r in enumerate(records) if r.get("raw") is not None}
        arrays["pre_samples"] = np.array(BASELINE_SAMPLES)
        np.savez_compressed(self._dir / "epochs.npz", **arrays)

    def _write_continuous(self, engine, records) -> Optional[dict]:
        """Señal continua del bloque (revisión de calidad, otros análisis).
        Mismo índice de muestra que markers.csv (buffer_index)."""
        from neurolock.hardware import CHANNEL_NAMES, SAMPLE_RATE
        from neurolock.brain_engine import BUFFER_SAMPLES
        from neurolock.signal_processing import EPOCH_SAMPLES
        idx = [r["marker"].buffer_index for r in records if r.get("marker") is not None]
        if engine is None or not idx:
            return None
        buf = engine.buffer
        oldest = max(0, buf.total_written - BUFFER_SAMPLES)
        start = max(oldest, idx[0] - PRE_CONTINUOUS_S * SAMPLE_RATE)
        end = min(buf.total_written, idx[-1] + EPOCH_SAMPLES)
        pkt = buf.read_from(start, end - start) if end > start else None
        if pkt is None:
            logger.warning("Continuous signal not available in the buffer")
            return None
        np.savez_compressed(self._dir / "continuous.npz", eeg=pkt.eeg,
                            accelerometer=pkt.accelerometer, gyroscope=pkt.gyroscope,
                            battery=pkt.battery, first_sample_index=np.array(start),
                            sample_rate=np.array(SAMPLE_RATE), channels=np.array(CHANNEL_NAMES))
        stim = {r["marker"].buffer_index: r for r in records if r.get("marker") is not None}
        with open(self._dir / "eeg.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample_index", "time_s", *CHANNEL_NAMES, "stimulus", "is_target"])
            for i, row in enumerate(pkt.eeg):
                s = start + i
                r = stim.get(s)
                w.writerow([s, f"{(s - idx[0]) / SAMPLE_RATE:.4f}", *(f"{v:.3f}" for v in row),
                            r["image_id"] if r else "", int(bool(r["is_target"])) if r else ""])
        return {"first_sample_index": int(start), "n_samples": int(end - start),
                "pre_first_stimulus_s": (idx[0] - start) / SAMPLE_RATE,
                "files": ["continuous.npz", "eeg.csv"],
                "time_note": "eeg.csv time_s = (sample_index - first stimulus) / sample_rate"}

    def _append_index(self, meta: dict) -> None:
        path = self._root / "index.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"session_id": meta["session_id"], "subject_id": meta["subject_id"],
                        "session_number": meta["session_number"],
                        "block_type": meta["block_type"], "started_at": meta["started_at"],
                        "quality": meta["quality"]["verdict"],
                        "decision": meta["result"]["decision"],
                        "method": meta["result"].get("method", ""),
                        "path": self._rel.as_posix()})

    def _write_summary(self, meta: dict) -> None:
        res, q = meta["result"], meta["quality"]
        lines = ["=" * 60, f"SOUDE SESSION — {meta['session_id']}", "=" * 60,
                 f"Subject:         {meta['subject_id']}   session {meta['session_number']}",
                 f"Block type:      {meta['block_type']}"
                 + (f"   (impostor: {meta['impostor_id']})" if meta.get("impostor_id") else ""),
                 f"Software:        {meta['software']['git_commit'][:12]}"
                 f"{' (uncommitted changes)' if meta['software']['git_dirty'] else ''}",
                 f"Quality:         {q['verdict']}  rejected {q['rejected_ratio']:.0%}  {q['reasons']}",
                 f"Decision:        {res['decision']}"]
        if res["decision"] != "NONE":
            lines.append(f"Message:         {res['message']}")
        lines.append("=" * 60)
        (self._dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
