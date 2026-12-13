"""
neurolock/ui/main_window.py — ventana principal: pantallas, dispositivo y flujo de autenticación.
"""
import logging
from typing import Optional

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSlot
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QMainWindow, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from neurolock.devices import MockUnicorn
from neurolock.brain_engine import BrainEngine
from neurolock.signal_processing import AuthResult
from neurolock.signal_quality import ImpedanceChecker
from neurolock.ui import config
from neurolock.ui.config import ASSETS_DIR, load_template_from_env
from neurolock.ui.enrollment_flow import BiometricEnrollmentMixin
from neurolock.ui.monitor import SignalMonitorScreen
from neurolock.ui.screens.enrollment import EnrollmentScreen
from neurolock.ui.screens.home import HomeScreen
from neurolock.ui.screens.result import ResultScreen
from neurolock.ui.screens.stimulus import StimulusScreen
from neurolock.ui.stimuli import DEFAULT_PASSWORD_IDS
from neurolock.ui.theme import Colors
from neurolock.ui.widgets import TitleBar
from neurolock.ui.workers import EnrollmentBlockWorker, ParadigmWorker

logger = logging.getLogger(__name__)


# ── Main Window ──────────────────────────────────────────────────────────────────────────────

class MainWindow(BiometricEnrollmentMixin, QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("Soude")
        self.setMinimumSize(1024, 768)
        self.setStyleSheet(f"background: {Colors.BG_DEEP};")
        _icon_path = ASSETS_DIR / "logo.png"
        if _icon_path.exists():
            self.setWindowIcon(QIcon(str(_icon_path)))

        if config.UNICORN_SERIAL:
            self._engine = BrainEngine(serial=config.UNICORN_SERIAL)
        else:
            logger.info("No UNICORN_SERIAL set — using MockUnicorn.")
            self._engine = BrainEngine(device=MockUnicorn())

        self._template, self._template_error = load_template_from_env()
        self._template_path = config.SOUDE_TEMPLATE if self._template else None
        self._password_ids = (list(self._template.target_ids) if self._template
                              else list(DEFAULT_PASSWORD_IDS))

        self._stack = QStackedWidget(self)

        # Wrap stack with custom title bar
        _container = QWidget(self)
        _container.setStyleSheet(f"background: {Colors.BG_DEEP};")
        _vlay = QVBoxLayout(_container)
        _vlay.setContentsMargins(0, 0, 0, 0)
        _vlay.setSpacing(0)
        self._title_bar = TitleBar(self)
        _vlay.addWidget(self._title_bar)
        _vlay.addWidget(self._stack, stretch=1)
        self.setCentralWidget(_container)

        self._home_screen          = HomeScreen(self)
        self._stimulus_screen      = StimulusScreen(self)
        self._result_screen        = ResultScreen(self)
        self._enrollment_screen    = EnrollmentScreen(self)
        self._signal_monitor_screen = SignalMonitorScreen(self._engine, self)

        for screen in (self._home_screen, self._stimulus_screen, self._result_screen,
                       self._enrollment_screen, self._signal_monitor_screen):
            self._stack.addWidget(screen)

        self._home_screen.sig_start_auth.connect(self._start_authentication)
        self._home_screen.sig_enroll.connect(self._go_enrollment)
        self._home_screen.sig_monitor.connect(self._go_signal_monitor)
        self._result_screen.sig_retry.connect(self._start_authentication)
        self._result_screen.sig_back.connect(self._go_home)
        self._enrollment_screen.sig_confirmed.connect(self._on_enrollment_done)
        self._enrollment_screen.sig_biometric.connect(self._start_biometric_enrollment)
        self._home_screen.set_password_preview(self._password_ids)
        self._refresh_template_status()
        if self._template:
            self._home_screen.subject_edit.setText(self._template.subject_id)
        self._signal_monitor_screen.sig_back.connect(self._go_home)

        self._impedance_checker = ImpedanceChecker()
        self._sq_timer = QTimer(self)
        self._sq_timer.timeout.connect(self._update_signal_quality)
        self._sq_timer.start(1500)

        self._paradigm_thread: Optional[QThread] = None
        self._worker: Optional[ParadigmWorker]   = None
        self._enroll_thread: Optional[QThread] = None
        self._enroll_worker: Optional[EnrollmentBlockWorker] = None
        self._enroll_state: Optional[dict] = None

        QTimer.singleShot(200, self._init_engine)

    def _init_engine(self):
        try:
            self._engine.start()
            label = (config.UNICORN_SERIAL if config.UNICORN_SERIAL else "SIMULATOR")
            self._home_screen.set_device_ready(True, label)
        except Exception as exc:
            logger.exception("Failed to start BrainEngine: %s", exc)
            self._home_screen.set_device_ready(False, str(exc)[:40])
            QMessageBox.critical(
                self, "Device Error",
                f"Could not connect to Unicorn device:\n{exc}\n\nFalling back to simulator.",
            )
            self._engine = BrainEngine(device=MockUnicorn())
            self._engine.start()
            self._home_screen.set_device_ready(True, "SIMULATOR (fallback)")

    def _go_home(self):
        # Pause the signal visualizer if it was running to save CPU
        self._signal_monitor_screen.stop()
        self._stack.setCurrentWidget(self._home_screen)

    def _go_signal_monitor(self):
        self._signal_monitor_screen.start()
        self._stack.setCurrentWidget(self._signal_monitor_screen)

    def _go_enrollment(self):
        self._enrollment_screen.reset()
        self._stack.setCurrentWidget(self._enrollment_screen)

    def _session_from_home(self) -> Optional[dict]:
        """Session identity for the log, validated before scanning."""
        from neurolock.session_schema import is_valid_pseudonym
        h = self._home_screen
        subject = h.subject_edit.text().strip()
        if not is_valid_pseudonym(subject):
            QMessageBox.warning(self, "Session", "Enter the participant pseudonym "
                                "(letters, digits, '-', '_'; never a real name).")
            return None
        if self._template is not None and subject != self._template.subject_id:
            # subject_id is the claimed identity: the template being attacked
            # or used.  Impostor blocks are marked with the block type.
            QMessageBox.warning(self, "Session",
                                f"The loaded template belongs to {self._template.subject_id}. "
                                f"The session subject is the claimed identity, so it must be "
                                f"{self._template.subject_id} (use BLOCK = impostor_naive for "
                                f"impostor attempts).")
            return None
        block = h.block_combo.currentText()
        impostor = h.impostor_edit.text().strip() or None
        if block == "impostor_naive" and impostor is not None:
            # Protocol §4.3: the participant sits their own naive-impostor
            # block (empty field).  Only if another person sits it, record who.
            if not is_valid_pseudonym(impostor) or impostor == subject:
                QMessageBox.warning(self, "Session",
                                    "IMPOSTOR: leave it empty when the participant sits the "
                                    "block (protocol), or enter another person's pseudonym.")
                return None
        session = h.session_spin.value()
        if block == "impostor_naive":
            self._show_naive_instruction(subject, session)
        return {"subject_id": subject, "session_number": session,
                "block_type": block, "impostor_id": impostor}

    def _show_naive_instruction(self, subject: str, session: int) -> None:
        """Naive-impostor block: show the planned instruction (attend 3 other
        symbols, or none; protocol §4.3).  Informative only."""
        from neurolock import study
        from neurolock.data_logger import LOG_DIR
        try:
            plan = study.get_plan(LOG_DIR, subject, session, self._password_ids)
            QMessageBox.information(self, "Naive-impostor block", plan.naive_instruction())
        except ValueError as exc:
            logger.warning("No session plan: %s", exc)

    def _refresh_template_status(self):
        self._home_screen.set_template_status(
            self._template.subject_id if self._template else None,
            self._template_error,
        )

    def _on_enrollment_done(self, selected_ids: list):
        if self._template is not None and set(selected_ids) != set(self._template.target_ids):
            # The template is bound to its images.  Changing them without
            # re-enrolling would silently drop to the weaker amplitude rule.
            reply = QMessageBox.question(
                self, "Biometric template active",
                f"The biometric template of {self._template.subject_id} was enrolled "
                f"with other images.\n\nChanging the password requires a new "
                f"biometric enrollment. Enroll now with the new images?\n\n"
                f"(No = keep the current password and template.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._start_biometric_enrollment(list(selected_ids))
            else:
                self._stack.setCurrentWidget(self._home_screen)
            return
        self._password_ids = selected_ids
        self._home_screen.set_password_preview(selected_ids)
        logger.info("Password enrolled: image IDs %s", selected_ids)
        self._stack.setCurrentWidget(self._home_screen)

    def _update_signal_quality(self):
        try:
            snap = self._engine.buffer.snapshot()
            snap = snap.eeg
            report = self._impedance_checker.check(snap)
            self._home_screen.update_signal_quality(report)
        except Exception as exc:
            logger.debug("Signal-quality update failed: %s", exc)

    @pyqtSlot()
    def _start_authentication(self):
        session = self._session_from_home()
        if session is None:
            return
        if self._template_error:
            QMessageBox.critical(
                self, "Authentication blocked",
                f"SOUDE_TEMPLATE is set but the template could not be loaded:\n"
                f"{self._template_error}\n\nFix the key/file or remove SOUDE_TEMPLATE.",
            )
            return
        if self._template is not None and set(self._password_ids) != set(self._template.target_ids):
            QMessageBox.critical(self, "Authentication blocked",
                                 "Password images do not match the biometric template.")
            return
        try:
            self._engine.check_health()
        except RuntimeError as exc:
            QMessageBox.critical(self, "Device Error", f"EEG device error:\n{exc}")
            return

        # Stop signal-quality timer — its 1.9 MB snapshot every 1.5 s on the main
        # thread competes with stimulus rendering and causes timing jitter.
        self._sq_timer.stop()

        self._engine.clear_markers()
        self._stimulus_screen.set_status("PREPARING NEURAL SCAN…", Colors.TEXT_LO)
        self._stack.setCurrentWidget(self._stimulus_screen)

        self._worker = ParadigmWorker(self._engine, self._password_ids, self._template,
                                      session=session, template_path=self._template_path)
        self._paradigm_thread = QThread()
        self._worker.moveToThread(self._paradigm_thread)

        self._worker.sig_show_image.connect(self._stimulus_screen.show_image)
        self._worker.sig_show_blank.connect(self._stimulus_screen.show_blank)
        self._worker.sig_completed.connect(self._on_paradigm_done)

        self._paradigm_thread.started.connect(self._worker.run)
        self._paradigm_thread.start()
        # setPriority must be called AFTER start() — thread must be running
        self._paradigm_thread.setPriority(QThread.Priority.TimeCriticalPriority)

        self._stimulus_screen.set_status("SCANNING…  FOCUS ON YOUR KEY IMAGES", Colors.ACCENT)

    @pyqtSlot(object)
    def _on_paradigm_done(self, result: AuthResult):
        if self._paradigm_thread:
            self._paradigm_thread.quit()
            self._paradigm_thread.wait()
        # Restart signal-quality polling now that the paradigm is done
        self._sq_timer.start(1500)
        # Pass the pipeline so ResultScreen can drive the live ERP plot
        pipeline = self._worker.pipeline if self._worker else None
        self._result_screen.show_result(result, pipeline=pipeline)
        self._stack.setCurrentWidget(self._result_screen)

    def closeEvent(self, event):
        self._sq_timer.stop()
        for thread in (self._paradigm_thread, self._enroll_thread):
            if thread and thread.isRunning():
                thread.quit()
                thread.wait(2000)
        self._signal_monitor_screen.shutdown()
        self._engine.stop()
        super().closeEvent(event)
