"""
data_logger.py — Soude Session Logger
Records raw epochs, markers, and auth results for debugging and demo replay.
Sub-team 4 (Integration/Demo) owns this file.
"""

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from neurolock.brain_engine import StimulusMarker
from neurolock.signal_processing import AuthResult

logger = logging.getLogger(__name__)

# logs/ vive en la raíz del repo, no dentro del paquete
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
LOG_DIR.mkdir(exist_ok=True)


def _session_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class SessionLogger:
    """
    Writes session data to a timestamped folder:
        logs/<session_id>/
            markers.csv       — stimulus event log
            epochs.npz        — raw epoch array per marker
            auth_result.json  — final auth decision
            summary.txt       — human-readable summary
    """

    def __init__(self, session_id: Optional[str] = None, session_type: str = "genuine"):
        """
        session_type: "genuine" (usuario legítimo) o "impostor" (sesión de
        ataque controlado para medir FAR).  Se guarda en auth_result.json para
        que el análisis offline nunca mezcle ambos tipos de datos.
        """
        sid = session_id or _session_id()
        self._dir = LOG_DIR / sid
        self._dir.mkdir(parents=True, exist_ok=True)

        self._session_type = session_type
        self._marker_rows: list[dict] = []
        self._epochs: dict[str, np.ndarray] = {}   # key: "epoch_<idx>"
        self._auth_result: Optional[AuthResult] = None
        self._erp_data: Optional[dict] = None

        logger.info("Session log directory: %s (%s)", self._dir, session_type)

    # ── Markers ────────────────────────────────────────────────────────────────

    def log_marker(self, marker: StimulusMarker, epoch: Optional[np.ndarray]) -> None:
        idx = len(self._marker_rows)
        row = {
            "index":        idx,
            "image_id":     marker.image_id,
            "is_target":    int(marker.is_target),
            "buffer_index": marker.buffer_index,
            "timestamp":    f"{marker.timestamp:.6f}",
        }
        self._marker_rows.append(row)
        if epoch is not None:
            self._epochs[f"epoch_{idx:04d}"] = epoch

    # ── Auth Result ────────────────────────────────────────────────────────────

    def log_auth_result(self, result: AuthResult, erp_data: Optional[dict] = None) -> None:
        self._auth_result = result
        self._erp_data    = erp_data

    # ── Flush to Disk ──────────────────────────────────────────────────────────

    def flush(self) -> None:
        """Write all buffered data to disk."""
        self._write_markers_csv()
        self._write_epochs_npz()
        self._write_auth_json()
        self._write_summary()
        logger.info("Session flushed to %s", self._dir)

    def _write_markers_csv(self) -> None:
        path = self._dir / "markers.csv"
        if not self._marker_rows:
            return
        fields = list(self._marker_rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self._marker_rows)

    def _write_epochs_npz(self) -> None:
        if not self._epochs:
            return
        path = self._dir / "epochs.npz"
        np.savez_compressed(str(path), **self._epochs)

    def _write_auth_json(self) -> None:
        if self._auth_result is None:
            return
        payload = {
            "granted":          self._auth_result.granted,
            "session_type":     self._session_type,
            "target_peak_uv":   self._auth_result.target_peak_uv,
            "nontarget_peak_uv": self._auth_result.nontarget_peak_uv,
            # Métricas estructuradas: permiten recalcular FAR/FRR/ROC offline
            # con otros umbrales sin parsear el mensaje humano.
            "delta_uv":         self._auth_result.delta_uv,
            "pre_sigma_uv":     self._auth_result.pre_sigma_uv,
            "n_target":         self._auth_result.n_target,
            "n_nontarget":      self._auth_result.n_nontarget,
            "snr_db":           self._auth_result.snr_db,
            "message":          self._auth_result.message,
            # Decisión probabilística (ver neurolock/decision.py)
            "decision":          self._auth_result.decision,
            "method":            self._auth_result.method,
            "sprt_state":        self._auth_result.sprt_state,
            "log_lr":            self._auth_result.log_lr,
            "n_evidence_epochs": self._auth_result.n_evidence_epochs,
            "n_rejected":        self._auth_result.n_rejected,
            "b_score":           self._auth_result.b_score,
            "b_threshold":       self._auth_result.b_threshold,
            "erp_data":         self._erp_data,
        }
        path = self._dir / "auth_result.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _write_summary(self) -> None:
        path = self._dir / "summary.txt"
        lines = [
            "=" * 60,
            f"SOUDE SESSION — {self._dir.name}",
            "=" * 60,
            f"Session type:    {self._session_type}",
            f"Total stimuli:   {len(self._marker_rows)}",
            f"Epochs saved:    {len(self._epochs)}",
        ]
        if self._auth_result:
            lines += [
                "",
                f"AUTH RESULT:     {'GRANTED ✓' if self._auth_result.granted else 'DENIED ✗'}",
                f"Decision:        {self._auth_result.decision} ({self._auth_result.method})",
                f"Target P300:     {self._auth_result.target_peak_uv:.3f} µV",
                f"Non-target P300: {self._auth_result.nontarget_peak_uv:.3f} µV",
                f"SNR:             {self._auth_result.snr_db:.2f} dB",
                f"Message:         {self._auth_result.message}",
            ]
        lines.append("=" * 60)
        path.write_text("\n".join(lines), encoding="utf-8")

    @property
    def session_dir(self) -> Path:
        return self._dir
