"""
neurolock/ui/screens/home.py — pantalla de inicio: sesión, contraseña y calidad de señal.
"""
from typing import Optional

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from neurolock.brain_engine import CHANNEL_NAMES
from neurolock.ui.config import ASSETS_DIR
from neurolock.ui.stimuli import STIMULUS_CATALOG
from neurolock.ui.theme import Colors
from neurolock.ui.widgets import GlowButton, NeuralDivider, ScanlineWidget

# ── Home Screen ────────────────────────────────────────────────────────────────

class HomeScreen(QWidget):
    sig_start_auth = pyqtSignal()
    sig_enroll     = pyqtSignal()
    sig_monitor    = pyqtSignal()   # open live signal monitor

    _CH_NAMES = CHANNEL_NAMES

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bg = ScanlineWidget(self)
        self._bg.setGeometry(0, 0, self.width(), self.height())

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(16)
        layout.setContentsMargins(80, 60, 80, 60)

        logo = QLabel(self)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _logo_path = ASSETS_DIR / "logo.png"
        if _logo_path.exists():
            _px = QPixmap(str(_logo_path)).scaled(
                120, 120,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo.setPixmap(_px)
        else:
            logo.setText("NL")
            logo.setStyleSheet(
                f"color: {Colors.ACCENT}; font-size: 52px; font-weight: 800; "
                f"font-family: 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 4px;"
            )
        layout.addWidget(logo)

        self._logo_opacity = QGraphicsOpacityEffect(logo)
        logo.setGraphicsEffect(self._logo_opacity)
        self._pulse_anim = QPropertyAnimation(self._logo_opacity, b"opacity", self)
        self._pulse_anim.setDuration(3200)
        self._pulse_anim.setStartValue(0.55)
        self._pulse_anim.setKeyValueAt(0.5, 1.0)
        self._pulse_anim.setEndValue(0.55)
        self._pulse_anim.setLoopCount(-1)
        self._pulse_anim.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._pulse_anim.start()

        title = QLabel("SOUDE", self)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {Colors.ACCENT}; font-size: 48px; font-weight: 800; "
            f"font-family: 'Orbitron', 'Exo 2', 'Segoe UI', sans-serif; letter-spacing: 8px;"
        )
        shadow = QGraphicsDropShadowEffect(title)
        shadow.setBlurRadius(32)
        shadow.setColor(QColor(Colors.ACCENT))
        shadow.setOffset(0, 0)
        title.setGraphicsEffect(shadow)
        layout.addWidget(title)

        sub = QLabel("BRAINWAVE PASSWORD MANAGER", self)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 13px; letter-spacing: 4px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(sub)

        layout.addSpacing(16)
        layout.addWidget(NeuralDivider())
        layout.addSpacing(10)

        # ── Device status ─────────────────────────────────────────────────────
        self._status_lbl = QLabel("DEVICE: CONNECTING…", self)
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setStyleSheet(
            f"color: {Colors.ACCENT2}; font-size: 12px; letter-spacing: 3px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(self._status_lbl)

        # ── Signal quality bar (8 channels) ──────────────────────────────────
        self._sq_frame = QFrame(self)
        self._sq_frame.setStyleSheet(
            f"QFrame {{ background: {Colors.BG_PANEL}; border: 1px solid {Colors.BORDER}; "
            f"border-radius: 6px; }}"
        )
        sq_layout = QHBoxLayout(self._sq_frame)
        sq_layout.setContentsMargins(12, 8, 12, 8)
        sq_layout.setSpacing(10)
        sq_lbl = QLabel("SIGNAL:", self._sq_frame)
        sq_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 10px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace; border: none; background: transparent;"
        )
        sq_layout.addWidget(sq_lbl)
        self._ch_dots: list[QLabel] = []
        for ch in self._CH_NAMES:
            dot = QLabel(ch, self._sq_frame)
            dot.setFixedSize(38, 22)
            dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dot.setStyleSheet(
                f"background: {Colors.TEXT_LO}; border-radius: 4px; "
                f"color: #000; font-size: 9px; font-weight: bold; border: none;"
            )
            sq_layout.addWidget(dot)
            self._ch_dots.append(dot)
        sq_layout.addStretch()
        layout.addWidget(self._sq_frame)

        # ── Password preview ──────────────────────────────────────────────────
        self._pw_lbl = QLabel("PASSWORD: ★ STAR  ♦ DIAMOND  ● CIRCLE", self)
        self._pw_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pw_lbl.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )
        layout.addWidget(self._pw_lbl)

        # ── Session (set by the experimenter; written to session.json) ────────
        sess = QHBoxLayout()
        sess.addStretch()
        lbl_style = (f"color: {Colors.TEXT_LO}; font-size: 11px; letter-spacing: 2px; "
                     f"font-family: 'Share Tech Mono', monospace;")
        field_style = (f"background: {Colors.BG_PANEL}; color: {Colors.TEXT_HI}; "
                       f"border: 1px solid {Colors.BORDER}; padding: 3px 6px; "
                       f"font-family: 'Share Tech Mono', monospace; font-size: 11px;")
        for text, widget in (
            ("SUBJECT", QLineEdit(self)), ("SESSION", QSpinBox(self)), ("BLOCK", QComboBox(self)),
        ):
            lbl = QLabel(text, self)
            lbl.setStyleSheet(lbl_style)
            widget.setStyleSheet(field_style)
            sess.addWidget(lbl)
            sess.addWidget(widget)
            sess.addSpacing(12)
            if text == "SUBJECT":
                widget.setPlaceholderText("pseudonym, e.g. P01")
                widget.setMaxLength(32)
                widget.setFixedWidth(150)
                self.subject_edit = widget
            elif text == "SESSION":
                widget.setRange(1, 3)
                self.session_spin = widget
            else:
                widget.addItems(["genuine", "impostor_naive"])
                widget.setToolTip("genuine = attend the password · impostor_naive = attend 3 "
                                  "other symbols or none (protocol §4.3)")
                self.block_combo = widget
        lbl = QLabel("IMPOSTOR", self)
        lbl.setStyleSheet(lbl_style)
        self.impostor_edit = QLineEdit(self)
        self.impostor_edit.setPlaceholderText("empty = participant")
        self.impostor_edit.setMaxLength(32)
        self.impostor_edit.setFixedWidth(150)
        self.impostor_edit.setStyleSheet(field_style)
        self.impostor_edit.setToolTip("Leave empty: the participant sits their own naive-"
                                      "impostor block (protocol §4.3). Only if another person "
                                      "sits it, enter their pseudonym.")
        sess.addWidget(lbl)
        sess.addWidget(self.impostor_edit)

        def _block_changed(kind: str):
            on = kind == "impostor_naive"
            self.impostor_edit.setEnabled(on)
            lbl.setEnabled(on)
            if not on:
                self.impostor_edit.clear()
        self.block_combo.currentTextChanged.connect(_block_changed)
        _block_changed(self.block_combo.currentText())
        sess.addStretch()
        layout.addLayout(sess)

        # ── Decision mode (biometric template or baseline rule) ──────────────
        self._tpl_lbl = QLabel("", self)
        self._tpl_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tpl_lbl.setWordWrap(True)
        layout.addWidget(self._tpl_lbl)

        layout.addSpacing(8)

        self._btn_auth = GlowButton("BEGIN NEURAL SCAN", Colors.ACCENT)
        self._btn_auth.setFixedWidth(360)
        self._btn_auth.clicked.connect(self.sig_start_auth)
        self._btn_auth.setEnabled(False)
        layout.addWidget(self._btn_auth, alignment=Qt.AlignmentFlag.AlignCenter)

        self._btn_enroll = GlowButton("SET PASSWORD IMAGES", Colors.ACCENT2)
        self._btn_enroll.setFixedWidth(360)
        self._btn_enroll.clicked.connect(self.sig_enroll)
        layout.addWidget(self._btn_enroll, alignment=Qt.AlignmentFlag.AlignCenter)

        self._btn_monitor = GlowButton("SIGNAL MONITOR", Colors.TEXT_LO)
        self._btn_monitor.setFixedWidth(360)
        self._btn_monitor.clicked.connect(self.sig_monitor)
        layout.addWidget(self._btn_monitor, alignment=Qt.AlignmentFlag.AlignCenter)

        hint = QLabel(
            "Focus on the images you chose as your password.\n"
            "Keep still. Blink minimally during the scan.", self
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        hint.setStyleSheet(
            f"color: {Colors.TEXT_LO}; font-size: 11px; font-style: italic;"
        )
        layout.addWidget(hint)

    def set_device_ready(self, ready: bool, label: str = ""):
        if ready:
            self._status_lbl.setText(f"DEVICE: READY  —  {label}")
            self._status_lbl.setStyleSheet(
                f"color: {Colors.SUCCESS}; font-size: 12px; letter-spacing: 3px; "
                f"font-family: 'Share Tech Mono', monospace;"
            )
            self._btn_auth.setEnabled(True)
        else:
            self._status_lbl.setText(f"DEVICE: {label.upper() or 'CONNECTING…'}")
            self._btn_auth.setEnabled(False)

    def set_template_status(self, subject: Optional[str], error: Optional[str] = None):
        if error:
            text, color = f"TEMPLATE ERROR — AUTHENTICATION BLOCKED: {error[:80]}", Colors.DANGER
        elif subject:
            text, color = f"BIOMETRIC TEMPLATE: {subject}  (knowledge + identity)", Colors.SUCCESS
        else:
            text, color = "NO BIOMETRIC TEMPLATE — amplitude rule only (enroll to enable)", Colors.ACCENT2
        self._tpl_lbl.setText(text)
        self._tpl_lbl.setStyleSheet(
            f"color: {color}; font-size: 11px; letter-spacing: 2px; "
            f"font-family: 'Share Tech Mono', monospace;"
        )

    def set_password_preview(self, password_ids: list[int]):
        parts = []
        for pid in password_ids:
            _, sym, lbl = STIMULUS_CATALOG[pid]
            parts.append(f"{sym} {lbl}" if sym else str(pid))
        self._pw_lbl.setText("PASSWORD:  " + "   ".join(parts))

    def update_signal_quality(self, channel_statuses: list[dict]):
        color_map = {"OK": Colors.SUCCESS, "POOR": Colors.DANGER, "SATURATED": "#ffaa00"}
        for i, ch in enumerate(channel_statuses[:len(self._ch_dots)]):
            c = color_map.get(ch["status"], Colors.TEXT_LO)
            self._ch_dots[i].setStyleSheet(
                f"background: {c}; border-radius: 4px; "
                f"color: #000; font-size: 9px; font-weight: bold; border: none;"
            )

    def resizeEvent(self, event):
        self._bg.setGeometry(0, 0, self.width(), self.height())
        super().resizeEvent(event)
