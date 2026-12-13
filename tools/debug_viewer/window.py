"""
tools/debug_viewer/window.py — ventana principal del visor.
"""
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from neurolock.data_logger import LOG_DIR as LOGS_DIR
from tools.debug_viewer.model import SessionData, load_session
from tools.debug_viewer.plots import EpochWidget, ERPPanel
from tools.debug_viewer.style import C, mono_label, section_header
from tools.debug_viewer.tables import MarkerTable, SummaryPanel
from tools.debug_viewer.timeline import ISIWidget, TimelineWidget

logger = logging.getLogger(__name__)

# ── Main Window ───────────────────────────────────────────────────────────────

class DebugViewer(QMainWindow):

    def __init__(self, initial_session: Optional[Path] = None):
        super().__init__()
        self.setWindowTitle("🧠  Soude — Session Debug Viewer")
        self.setMinimumSize(1280, 820)
        self.setStyleSheet(f"background:{C.BG_DEEP};")

        self._session: Optional[SessionData] = None
        self._selected_idx: int = -1

        # ── Build UI ──────────────────────────────────────────────────────────
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ── Header bar ───────────────────────────────────────────────────────
        header = QWidget()
        header.setFixedHeight(48)
        header.setStyleSheet(
            f"background:{C.BG_PANEL}; border-bottom:1px solid {C.BORDER};"
        )
        hdr_layout = QHBoxLayout(header)
        hdr_layout.setContentsMargins(14, 4, 14, 4)
        hdr_layout.setSpacing(12)
        hdr_layout.addWidget(mono_label("🧠  SOUDE  DEBUG  VIEWER", 13, C.ACCENT))
        hdr_layout.addSpacing(16)
        hdr_layout.addWidget(mono_label("Session:", 10, C.TEXT_LO))

        self._session_combo = QComboBox()
        self._session_combo.setFixedWidth(240)
        self._session_combo.setStyleSheet(f"""
            QComboBox {{
                background:{C.BG_CARD}; border:1px solid {C.BORDER};
                border-radius:4px; color:{C.TEXT_HI};
                font-family:'Share Tech Mono'; font-size:11px; padding:2px 8px;
            }}
            QComboBox::drop-down {{ border:none; }}
            QComboBox QAbstractItemView {{
                background:{C.BG_CARD}; color:{C.TEXT_HI};
                selection-background-color:{C.ACCENT}33;
            }}
        """)
        hdr_layout.addWidget(self._session_combo)

        load_btn = QPushButton("LOAD")
        load_btn.setFixedSize(70, 30)
        load_btn.setStyleSheet(f"""
            QPushButton {{
                background:transparent; border:1px solid {C.ACCENT};
                border-radius:4px; color:{C.ACCENT};
                font-family:'Share Tech Mono'; font-size:11px; letter-spacing:2px;
            }}
            QPushButton:hover {{ background:{C.ACCENT}22; }}
            QPushButton:pressed {{ background:{C.ACCENT}44; }}
        """)
        load_btn.clicked.connect(self._load_selected)
        hdr_layout.addWidget(load_btn)

        hdr_layout.addStretch()
        hdr_layout.addWidget(mono_label("* = P300 channels  |  Green = target  |  Red = non-target  |  Cyan zone = 250–500 ms",
                                         9, C.TEXT_LO))
        root_layout.addWidget(header)

        # ── Summary panel ────────────────────────────────────────────────────
        self._summary = SummaryPanel()
        wrap = QWidget()
        wrap.setStyleSheet(f"background:{C.BG_DEEP};")
        wrap_l = QHBoxLayout(wrap)
        wrap_l.setContentsMargins(10, 6, 10, 4)
        wrap_l.addWidget(self._summary)
        root_layout.addWidget(wrap)

        # ── Timeline (scrollable) ────────────────────────────────────────────
        tl_section = QWidget()
        tl_section.setStyleSheet(f"background:{C.BG_DEEP};")
        tl_layout = QVBoxLayout(tl_section)
        tl_layout.setContentsMargins(10, 2, 10, 2)
        tl_layout.setSpacing(2)
        tl_layout.addWidget(section_header("STIMULUS  TIMELINE  (click event to inspect)"))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(TimelineWidget.TOTAL_H + 4)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(f"background:{C.BG_PANEL}; border:none;")

        self._timeline = TimelineWidget()
        self._timeline.on_select(self._on_event_selected)
        scroll.setWidget(self._timeline)
        tl_layout.addWidget(scroll)
        root_layout.addWidget(tl_section)

        # ── Main body: splitter ───────────────────────────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setStyleSheet("QSplitter::handle { background:#1a2e42; width:2px; }")

        # ── Left: marker table ────────────────────────────────────────────────
        left = QWidget()
        left.setStyleSheet(f"background:{C.BG_DEEP};")
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(10, 4, 4, 10)
        left_l.setSpacing(2)
        left_l.addWidget(section_header("MARKER  LOG"))
        self._table = MarkerTable()
        self._table.on_select(self._on_event_selected)
        left_l.addWidget(self._table, stretch=1)
        splitter.addWidget(left)

        # ── Centre: epoch inspector ───────────────────────────────────────────
        centre = QWidget()
        centre.setStyleSheet(f"background:{C.BG_DEEP};")
        centre_l = QVBoxLayout(centre)
        centre_l.setContentsMargins(4, 4, 4, 10)
        centre_l.setSpacing(2)
        centre_l.addWidget(section_header(
            "EPOCH  INSPECTOR   (solid=selected epoch  |  dashed=grand average overlay)"))
        self._epoch_widget = EpochWidget()
        centre_l.addWidget(self._epoch_widget, stretch=1)
        splitter.addWidget(centre)

        # ── Right: ERP + ISI ─────────────────────────────────────────────────
        right = QWidget()
        right.setStyleSheet(f"background:{C.BG_DEEP};")
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(4, 4, 10, 10)
        right_l.setSpacing(2)
        right_l.addWidget(section_header("ERP  GRAND  AVERAGES  (Cz·Pz·Oz  mean)"))
        self._erp_panel = ERPPanel()
        right_l.addWidget(self._erp_panel, stretch=3)
        right_l.addSpacing(4)
        right_l.addWidget(section_header("ISI  DISTRIBUTION   (expected 575 ms)"))
        self._isi_widget = ISIWidget()
        right_l.addWidget(self._isi_widget, stretch=1)
        splitter.addWidget(right)

        splitter.setSizes([260, 540, 360])
        body = QWidget()
        body.setStyleSheet(f"background:{C.BG_DEEP};")
        body_l = QVBoxLayout(body)
        body_l.setContentsMargins(0, 0, 0, 0)
        body_l.addWidget(splitter, stretch=1)
        root_layout.addWidget(body, stretch=1)

        # ── Populate session list ─────────────────────────────────────────────
        self._populate_sessions()

        # Load initial session if specified
        if initial_session and initial_session.exists():
            self._load_path(initial_session)
        elif self._session_combo.count() > 0:
            self._load_selected()

    # ── Session management ────────────────────────────────────────────────────

    def _populate_sessions(self) -> None:
        self._session_combo.clear()
        if not LOGS_DIR.exists():
            return
        # Any depth: logs/<subject>/S<n>/<date>_<type>/ and older flat logs/<id>/
        sessions = sorted({p.parent for p in LOGS_DIR.rglob("markers.csv")},
                          key=lambda d: d.name, reverse=True)
        for s in sessions:
            # Quick peek at result
            ar_path = s / "auth_result.json"
            if (s / "session.json").exists():
                ar_path = s / "session.json"
            badge = ""
            if ar_path.exists():
                try:
                    with open(ar_path) as f:
                        ar = json.load(f)
                    ar = ar.get("result", ar)
                    badge = " ✓" if ar.get("granted") else (" ·" if ar.get("decision") == "NONE" else " ✗")
                except Exception:
                    pass
            self._session_combo.addItem(s.relative_to(LOGS_DIR).as_posix() + badge, userData=s)

    def _load_selected(self) -> None:
        path = self._session_combo.currentData()
        if path:
            self._load_path(path)

    def _load_path(self, path: Path) -> None:
        try:
            session = load_session(path)
            self._session = session
            self._summary.update_session(session)
            self._timeline.set_session(session)
            self._table.load_session(session)
            self._erp_panel.set_erp(session.erp_data)
            isis_ms = [m.isi_s * 1000 for m in session.markers if m.isi_s > 0]
            self._isi_widget.set_isis(isis_ms)
            # Auto-select first target event (fall back to first event for
            # older sessions where is_target was not logged correctly)
            targets = session.targets
            first = targets[0] if targets else (session.markers[0] if session.markers else None)
            if first:
                self._on_event_selected(first.index)
            logger.info("Loaded session: %s (%d markers)", path.name, len(session.markers))
        except Exception as exc:
            logger.exception("Failed to load session %s: %s", path, exc)

    # ── Event selection ───────────────────────────────────────────────────────

    def _on_event_selected(self, idx: int) -> None:
        if self._session is None or idx == self._selected_idx:
            return
        self._selected_idx = idx
        marker = next((m for m in self._session.markers if m.index == idx), None)
        if marker is None:
            return

        # Build grand-average ERP array for the same class (for overlay)
        erp_avg = self._build_class_average(marker.is_target)
        self._epoch_widget.set_marker(marker, erp_avg)

        # Sync table and timeline without triggering recursive callbacks
        self._table.blockSignals(True)
        self._table.select_index(idx)
        self._table.blockSignals(False)
        self._timeline._selected = idx
        self._timeline.update()

    def _build_class_average(self, is_target: bool) -> Optional[np.ndarray]:
        """Build a grand-average epoch (200, 8) from all same-class epochs."""
        if not self._session:
            return None
        epochs = [
            m.epoch for m in self._session.markers
            if m.is_target == is_target and m.epoch is not None
        ]
        if not epochs:
            return None
        stacked = np.stack(epochs, axis=0)   # (N, 200, 8)
        return stacked.mean(axis=0)
