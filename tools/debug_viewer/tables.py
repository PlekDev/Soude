"""
tools/debug_viewer/tables.py — tabla de marcadores y resumen de la sesión.
"""
import logging

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from tools.debug_viewer.model import SessionData
from tools.debug_viewer.style import C, mono_label

logger = logging.getLogger(__name__)

# ── Marker Table ──────────────────────────────────────────────────────────────

class MarkerTable(QTableWidget):
    COLS = ["#", "Symbol", "Label", "Target", "Time (s)", "ISI (ms)", "Buffer", "Epoch"]

    def __init__(self, parent=None):
        super().__init__(0, len(self.COLS), parent)
        self.setHorizontalHeaderLabels(self.COLS)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.setStyleSheet(f"""
            QTableWidget {{
                background:{C.BG_PANEL}; color:{C.TEXT_HI};
                font-family:'Share Tech Mono','Courier New',monospace;
                font-size:10px; gridline-color:{C.BORDER};
                border:none;
            }}
            QHeaderView::section {{
                background:{C.BG_CARD}; color:{C.ACCENT};
                font-family:'Share Tech Mono'; font-size:9px;
                border:none; padding:3px;
                border-bottom:1px solid {C.BORDER};
            }}
            QTableWidget::item:selected {{
                background:{C.ACCENT}33;
            }}
        """)
        self._callbacks: list = []

    def on_select(self, cb) -> None:
        self._callbacks.append(cb)
        self.itemSelectionChanged.connect(self._on_row_changed)

    def _on_row_changed(self) -> None:
        rows = self.selectedItems()
        if rows:
            idx = int(self.item(rows[0].row(), 0).text())
            for cb in self._callbacks:
                cb(idx)

    def load_session(self, session: SessionData) -> None:
        self.setRowCount(0)
        for m in session.markers:
            row = self.rowCount()
            self.insertRow(row)
            items = [
                str(m.index),
                m.symbol,
                m.label,
                "TARGET" if m.is_target else "—",
                f"{m.timestamp:.3f}",
                f"{m.isi_s * 1000:.1f}" if m.isi_s > 0 else "—",
                str(m.buffer_index),
                "✓" if m.epoch is not None else "✗",
            ]
            for col, val in enumerate(items):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if m.is_target:
                    item.setForeground(QColor(C.TARGET))
                # ISI warning colour
                if col == 5 and m.isi_s > 0:
                    isi_ms = m.isi_s * 1000
                    if abs(isi_ms - 575) > 75:
                        item.setForeground(QColor(C.DANGER))
                self.setItem(row, col, item)

    def select_index(self, idx: int) -> None:
        for row in range(self.rowCount()):
            if self.item(row, 0) and int(self.item(row, 0).text()) == idx:
                self.setCurrentCell(row, 0)
                self.scrollToItem(self.item(row, 0))
                return


# ── Summary panel ─────────────────────────────────────────────────────────────

class SummaryPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background:{C.BG_CARD}; border:1px solid {C.BORDER};"
                           f"border-radius:6px;")
        self.setFixedHeight(56)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(24)

        def stat(label, default="—"):
            col = QVBoxLayout()
            col.setSpacing(1)
            lbl = mono_label(label, 8, C.TEXT_LO)
            val = mono_label(default, 13, C.TEXT_HI)
            col.addWidget(lbl)
            col.addWidget(val)
            layout.addLayout(col)
            return val

        self._result_badge = stat("RESULT")
        self._n_total      = stat("TOTAL EVENTS")
        self._n_target     = stat("TARGET")
        self._n_nontarget  = stat("NON-TARGET")
        self._duration     = stat("DURATION")
        self._p300         = stat("ΔP300 MEAN")
        self._pre_sigma    = stat("PRE σ")
        self._snr          = stat("SNR")
        layout.addStretch()

    def update_session(self, session: SessionData) -> None:
        ar = session.auth_result
        granted = ar.get("granted", False)
        self._result_badge.setText("GRANTED ✓" if granted else "DENIED ✗")
        self._result_badge.setStyleSheet(
            f"color:{'#00e676' if granted else '#ff1744'};"
            f"font-family:'Share Tech Mono'; font-size:13px;"
        )
        self._n_total.setText(str(len(session.markers)))
        self._n_target.setText(str(len(session.targets)))
        self._n_nontarget.setText(str(len(session.nontargets)))
        self._duration.setText(f"{session.duration_s:.1f}s")
        snr = ar.get("snr_db", 0.0)
        # Preferir los campos estructurados; caer al parseo del mensaje solo
        # para sesiones grabadas antes de que existieran.
        delta = ar.get("delta_uv")
        if delta is None:
            delta = ar.get("target_peak_uv", 0.0) - ar.get("nontarget_peak_uv", 0.0)
        self._p300.setText(f"{delta:.2f} µV")
        pre = ar.get("pre_sigma_uv")
        if pre is None:
            import re
            m = re.search(r"pre_σ=([\d.]+)", ar.get("message", ""))
            pre = float(m.group(1)) if m else None
        self._pre_sigma.setText(f"{pre:.2f} µV" if pre is not None else "—")
        self._snr.setText(f"{snr:.1f} dB")
