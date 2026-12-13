"""
tools/debug_viewer/model.py — una sesión grabada: marcadores, épocas y resultado.
"""
import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from neurolock.signal_processing import P300_OFFSET_S, P300_ONSET_S

logger = logging.getLogger(__name__)

P300_ONSET_MS = P300_ONSET_S * 1000
P300_OFFSET_MS = P300_OFFSET_S * 1000

# (symbol, label) per image id: the app's stimulus catalog
from neurolock.ui.stimuli import STIMULUS_CATALOG  # noqa: E402

CATALOG = [(symbol, label) for _, symbol, label in STIMULUS_CATALOG]

# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class MarkerRow:
    index:        int
    image_id:     int
    is_target:    bool
    buffer_index: int
    timestamp:    float
    isi_s:        float = 0.0      # inter-stimulus interval from previous event
    epoch:        Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def symbol(self) -> str:
        return CATALOG[self.image_id][0] if self.image_id < len(CATALOG) else "?"

    @property
    def label(self) -> str:
        return CATALOG[self.image_id][1] if self.image_id < len(CATALOG) else str(self.image_id)


@dataclass
class SessionData:
    session_id:   str
    markers:      list[MarkerRow]
    auth_result:  dict
    erp_data:     Optional[dict]
    n_epochs_saved: int

    @property
    def duration_s(self) -> float:
        if len(self.markers) < 2:
            return 0.0
        return self.markers[-1].timestamp - self.markers[0].timestamp

    @property
    def granted(self) -> bool:
        return bool(self.auth_result.get("granted", False))

    @property
    def targets(self) -> list[MarkerRow]:
        return [m for m in self.markers if m.is_target]

    @property
    def nontargets(self) -> list[MarkerRow]:
        return [m for m in self.markers if not m.is_target]


def _schema_result(path: Path) -> tuple[dict, Optional[dict]]:
    """Result fields + ERP recomputed from the logged raw windows."""
    from neurolock.session_schema import _records
    from neurolock.session_schema import load_session as load_schema
    from neurolock.signal_processing import AuthenticationPipeline
    meta, rows, raws = load_schema(path)
    res = meta["result"]
    ar = dict(res, **res.get("baseline", {}))
    ar.setdefault("granted", False)
    ar.setdefault("message", f"{meta['block_type']} block — no decision")
    pipe = AuthenticationPipeline(None)
    pipe.ingest_raw(_records(rows, raws))
    try:
        erp = pipe.get_erp_data()
    except Exception:
        erp = None
    return ar, erp


def load_session(path: Path) -> SessionData:
    """Load a session from a logs/<id>/ directory."""
    markers: list[MarkerRow] = []

    # markers.csv
    csv_path = path / "markers.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                markers.append(MarkerRow(
                    index=int(row["index"]),
                    image_id=int(row["image_id"]),
                    is_target=bool(int(row["is_target"])),
                    buffer_index=int(row["buffer_index"]),
                    timestamp=float(row["timestamp"]),
                ))

    # ISI computation
    for i in range(1, len(markers)):
        markers[i].isi_s = markers[i].timestamp - markers[i - 1].timestamp

    # epochs.npz — schema sessions store raw_<i> windows with the pre-stimulus
    # baseline (pre_samples); older sessions store epoch_<i> without it.
    npz_path = path / "epochs.npz"
    n_saved = 0
    if npz_path.exists():
        data = np.load(str(npz_path))
        pre = int(data["pre_samples"]) if "pre_samples" in data.files else 0
        n_saved = sum(1 for k in data.files if k != "pre_samples")
        for m in markers:
            for key in (f"raw_{m.index:04d}", f"epoch_{m.index:04d}"):
                if key in data:
                    w = data[key]
                    m.epoch = w[pre:] if key.startswith("raw_") else w   # (200, 8) raw µV
                    break

    # session.json (schema) or auth_result.json (older sessions)
    auth_result = {}
    erp_data = None
    json_path = path / "auth_result.json"
    if (path / "session.json").exists():
        auth_result, erp_data = _schema_result(path)
    elif json_path.exists():
        with open(json_path) as f:
            auth_result = json.load(f)
        erp_data = auth_result.get("erp_data")

    return SessionData(
        session_id=path.name,
        markers=markers,
        auth_result=auth_result,
        erp_data=erp_data,
        n_epochs_saved=n_saved,
    )
