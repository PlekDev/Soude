"""
neurolock/ui/screens/result.py — pantalla de resultado.
"""

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from neurolock.signal_processing import AuthResult
from neurolock.ui.erp_viewer import ERPViewer
from neurolock.ui.theme import Colors
from neurolock.ui.widgets import GlowButton, NeuralDivider

# ── Result Screen ──────────────────────────────────────────────────────────────

class ResultScreen(QWidget):
    sig_retry      = pyqtSignal()
    sig_back       = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")

        # ── Main layout: verdict panel left, ERP plot right ────────────────────
        outer = QHBoxLayout(self)
        outer.setContentsMargins(40, 30, 40, 30)
        outer.setSpacing(32)

        # ── Left: verdict ──────────────────────────────────────────────────────
        left = QVBoxLayout()
        left.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        left.setSpacing(18)

        self._icon = QLabel("", self)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon.setStyleSheet(
            "font-size: 64px; font-weight: 700; "
            "font-family: 'Segoe UI Symbol', 'Segoe UI', sans-serif;"
        )
        left.addWidget(self._icon)

        self._title = QLabel("", self)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setStyleSheet(
            f"font-size: 32px; font-weight: 700; color: {Colors.TEXT_HI}; "
            f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
        )
        left.addWidget(self._title)

        self._detail = QLabel("", self)
        self._detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._detail.setWordWrap(True)
        self._detail.setMaximumWidth(340)
        self._detail.setStyleSheet(
            f"font-size: 12px; color: {Colors.TEXT_LO}; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        left.addWidget(self._detail)

        left.addWidget(NeuralDivider())

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self._btn_retry      = GlowButton("SCAN AGAIN", Colors.ACCENT)
        self._btn_back       = GlowButton("BACK", Colors.TEXT_LO)
        self._btn_retry.clicked.connect(self._on_retry)
        self._btn_back.clicked.connect(self._on_back)
        btn_row.addWidget(self._btn_back)
        btn_row.addWidget(self._btn_retry)
        left.addLayout(btn_row)

        outer.addLayout(left, stretch=0)

        # ── Vertical divider ───────────────────────────────────────────────────
        vdiv = QFrame(self)
        vdiv.setFixedWidth(1)
        vdiv.setStyleSheet(f"background: {Colors.BORDER};")
        outer.addWidget(vdiv)

        # ── Right: live ERP viewer ─────────────────────────────────────────────
        self._erp_viewer = ERPViewer(parent=self)
        outer.addWidget(self._erp_viewer, stretch=1)

    # ── Internal slot wrappers — stop ERP refresh before emitting nav signals ──

    def _on_retry(self):
        self._erp_viewer.stop_live()
        self.sig_retry.emit()

    def _on_back(self):
        self._erp_viewer.stop_live()
        self.sig_back.emit()

    @staticmethod
    def _format_details(r: AuthResult) -> str:
        """Every number behind the decision, so a result can be judged."""
        if r.decision in ("RETRY", "ABORT"):
            # No decision was made (quality gate): show the cause.
            advice = ("The participant can try again." if r.decision == "RETRY" else
                      "Experimenter: fix the setup (electrode / connection / timing) "
                      "before the next attempt.")
            return (f"No decision — {r.message}\n\n"
                    f"Epochs: {r.n_target} target / {r.n_nontarget} non-target clean, "
                    f"{r.n_rejected} rejected\n\n{advice}")
        veto = r.method.endswith("+template")
        if r.method.startswith("sprt+id"):
            method = "knowledge (SPRT) + identity (K + ID)"
        elif r.method.startswith("sprt"):
            method = "knowledge score (SPRT) only — no identity factor"
        else:
            method = "amplitude rule (no template)"
        lines = [f"Decision: {r.decision}   ·   {method}", ""]
        if r.method.startswith("sprt") and r.log_lr is not None:
            lines.append(f"K   SPRT {r.sprt_state}: log LR {r.log_lr:+.2f} "
                         f"after {r.n_evidence_epochs} password epochs")
        if r.id_score is not None:
            ok = "≥" if r.id_score >= r.id_threshold else "<"
            lines.append(f"ID  identity {r.id_score:+.2f} {ok} threshold {r.id_threshold:+.2f}")
        if r.b_score is not None:
            ok = "≥" if r.b_score >= (r.b_threshold or 0.0) else "<"
            note = "  (veto)" if veto else "  (advisory)"
            lines.append(f"B   template similarity {r.b_score:+.2f} {ok} {r.b_threshold:.2f}{note}")
        lines.append(f"ΔP300 {r.delta_uv:+.2f} µV   noise σ {r.pre_sigma_uv:.2f} µV   "
                     f"SNR {r.snr_db:.1f} dB")
        lines.append(f"Epochs: {r.n_target} target / {r.n_nontarget} non-target clean, "
                     f"{r.n_rejected} rejected")
        return "\n".join(lines)

    # ── Public API ─────────────────────────────────────────────────────────────

    def show_result(self, result: AuthResult, pipeline=None):
        """Populate the verdict panel and kick the ERP display."""
        if result.granted:
            self._icon.setText("✓")
            self._icon.setStyleSheet(
                f"font-size: 64px; font-weight: 700; color: {Colors.SUCCESS}; "
                f"font-family: 'Segoe UI Symbol', 'Segoe UI', sans-serif;"
            )
            self._title.setText("ACCESS GRANTED")
            self._title.setStyleSheet(
                f"font-size: 32px; font-weight: 700; color: {Colors.SUCCESS}; "
                f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
            )
        else:
            self._icon.setText("✗")
            self._icon.setStyleSheet(
                f"font-size: 64px; font-weight: 700; color: {Colors.DANGER}; "
                f"font-family: 'Segoe UI Symbol', 'Segoe UI', sans-serif;"
            )
            # RETRY/ABORT = compuerta de calidad: no es un rechazo, no se decidió.
            self._title.setText({"RETRY": "RETRY — SIGNAL QUALITY",
                                 "ABORT": "ABORTED — CHECK SETUP"}
                                .get(result.decision, "ACCESS DENIED"))
            self._title.setStyleSheet(
                f"font-size: 32px; font-weight: 700; color: {Colors.DANGER}; "
                f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
            )

        self._detail.setText(self._format_details(result))

        # Wire up and start the live ERP plot (refreshes every 400 ms so the
        # waveform appears to "settle" cinematically after the scan ends)
        if pipeline is not None:
            self._erp_viewer.set_pipeline(pipeline)
            self._erp_viewer.start_live(interval_ms=400)
