"""
neurolock/ui/enrollment_flow.py — enrolamiento biométrico desde la app (varios bloques).

Mixin de MainWindow: usa su motor, pantallas, temporizador de calidad y plantilla.
"""
import logging

from PyQt6.QtCore import QThread, pyqtSlot
from PyQt6.QtWidgets import QInputDialog, QLineEdit, QMessageBox

from neurolock.ui.config import ENROLL_BLOCKS, TEMPLATES_DIR
from neurolock.ui.theme import Colors
from neurolock.ui.workers import EnrollmentBlockWorker

logger = logging.getLogger(__name__)


class BiometricEnrollmentMixin:
    """Biometric enrollment flow of MainWindow (several blocks, then the template)."""

    # ── Biometric enrollment (multi-block) ────────────────────────────────────
    @pyqtSlot(list)
    def _start_biometric_enrollment(self, selected_ids: list):
        from neurolock.biometrics import KEY_ENV_VAR, key_from_env
        try:
            key = key_from_env()
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(
                self, "Biometric enrollment",
                f"{exc}\n\nGenerate a key with:\n"
                f"python -c \"from neurolock.biometrics import generate_key; print(generate_key())\"\n"
                f"and put it in {KEY_ENV_VAR} in your .env, then restart the app.",
            )
            return
        try:
            self._engine.check_health()
        except RuntimeError as exc:
            QMessageBox.critical(self, "Device Error", f"EEG device error:\n{exc}")
            return

        subject, ok = QInputDialog.getText(
            self, "Biometric enrollment",
            "Participant pseudonym (e.g. P01 — never a real name):",
            QLineEdit.EchoMode.Normal, self._home_screen.subject_edit.text().strip(),
        )
        subject = subject.strip()
        if not ok or not subject:
            return
        from neurolock.session_schema import is_valid_pseudonym
        if not is_valid_pseudonym(subject):
            QMessageBox.warning(self, "Biometric enrollment",
                                "Use only letters, digits, '-' or '_' in the pseudonym.")
            return

        self._enroll_state = {"ids": list(selected_ids), "subject": subject,
                              "session_number": self._home_screen.session_spin.value(),
                              "key": key, "blocks": []}
        self._sq_timer.stop()
        QMessageBox.information(
            self, "Biometric enrollment",
            f"{ENROLL_BLOCKS} scan blocks (~1 min each) will run with your 3 images.\n\n"
            "Focus on your password images every time they appear.\n"
            "Keep still and blink as little as possible.",
        )
        self._run_enrollment_block()

    def _run_enrollment_block(self):
        st = self._enroll_state
        n = len(st["blocks"]) + 1
        self._stimulus_screen.set_status(f"ENROLLMENT BLOCK {n}/{ENROLL_BLOCKS} — PREPARING…",
                                         Colors.TEXT_LO)
        self._stack.setCurrentWidget(self._stimulus_screen)

        self._enroll_worker = EnrollmentBlockWorker(self._engine, st["ids"], st["subject"],
                                                    st["session_number"])
        self._enroll_thread = QThread()
        self._enroll_worker.moveToThread(self._enroll_thread)
        self._enroll_worker.sig_show_image.connect(self._stimulus_screen.show_image)
        self._enroll_worker.sig_show_blank.connect(self._stimulus_screen.show_blank)
        self._enroll_worker.sig_done.connect(self._on_enrollment_block_done)
        self._enroll_thread.started.connect(self._enroll_worker.run)
        self._enroll_thread.start()
        self._enroll_thread.setPriority(QThread.Priority.TimeCriticalPriority)
        self._stimulus_screen.set_status(
            f"ENROLLMENT BLOCK {n}/{ENROLL_BLOCKS} — FOCUS ON YOUR KEY IMAGES", Colors.ACCENT)

    @pyqtSlot(object)
    def _on_enrollment_block_done(self, outcome):
        if self._enroll_thread:
            self._enroll_thread.quit()
            self._enroll_thread.wait()
        st = self._enroll_state
        if isinstance(outcome, Exception):
            QMessageBox.critical(self, "Biometric enrollment", f"Block failed:\n{outcome}")
            self._finish_enrollment()
            return

        st["blocks"].append(outcome)
        n = len(st["blocks"])
        problem = outcome.quality_problem()
        quality = (f"{outcome.n_target} target / {outcome.n_nontarget} non-target clean epochs, "
                   f"{outcome.n_rejected} rejected")
        if problem:
            quality += f"\n\n⚠ This block will be DISCARDED: {problem}"

        if n < ENROLL_BLOCKS:
            reply = QMessageBox.question(
                self, "Biometric enrollment",
                f"Block {n}/{ENROLL_BLOCKS} finished.\n{quality}\n\n"
                "Rest for a moment. Continue with the next block?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._run_enrollment_block()
            else:
                self._finish_enrollment()
            return

        self._complete_enrollment(quality)

    def _complete_enrollment(self, last_quality: str):
        from neurolock.biometrics import enroll, save_template
        from neurolock.identity import background_from_env
        st = self._enroll_state
        try:
            background, bg_note = background_from_env(st["key"])
            logger.info("Identity factor: %s", bg_note)
            report = enroll(st["blocks"], st["subject"], st["ids"], background=background)
            path = TEMPLATES_DIR / f"{st['subject']}.tpl"
            if path.exists():
                reply = QMessageBox.question(
                    self, "Biometric enrollment",
                    f"{path} already exists. Overwrite it?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    self._finish_enrollment()
                    return
            save_template(report.template, path, st["key"])
        except Exception as exc:
            logger.exception("Biometric enrollment failed: %s", exc)
            QMessageBox.critical(self, "Biometric enrollment",
                                 f"Last block: {last_quality}\n\nEnrollment failed:\n{exc}")
            self._finish_enrollment()
            return

        # Active for this run; SOUDE_TEMPLATE makes it persist across restarts.
        self._template = report.template
        self._template_path = str(path)
        self._home_screen.subject_edit.setText(st["subject"])
        self._template_error = None
        self._password_ids = list(st["ids"])
        self._home_screen.set_password_preview(self._password_ids)
        self._refresh_template_status()

        warnings = []
        if report.template.b_threshold <= 0.0:
            warnings.append("Identity similarity between your own blocks is very low; "
                            "the identity factor will barely filter. Consider re-enrolling.")
        if report.cv_k_accepts < report.cv_k_blocks:
            warnings.append("Not every held-out block was accepted; expect some false rejections.")
        ident = report.template.identity
        if ident is None:
            warnings.append(f"No identity factor ({report.identity_note}). Decisions use the "
                            f"knowledge score K only; the study analysis is not affected.")
        ident_line = (f"Identity factor (K + ID): {ident.meta['n_background_subjects']} background "
                      f"participants, threshold {ident.threshold:+.2f}\n" if ident else "")
        text = (
            f"Template saved (encrypted) to:\n{path}\n\n"
            f"Blocks used: {report.used_blocks}   discarded: {len(report.discarded_blocks)}\n"
            f"Cross-validated knowledge score (SPRT) accepted {report.cv_k_accepts}/{report.cv_k_blocks}\n"
            f"{ident_line}"
            f"Template similarity B per block: {', '.join(f'{b:.2f}' for b in report.cv_b_scores)}"
            f"   (threshold {report.template.b_threshold:.2f})\n\n"
            f"The template is active now. To load it on every start, set\n"
            f"SOUDE_TEMPLATE={path}  in your .env"
        )
        if warnings:
            text += "\n\n⚠ " + "\n⚠ ".join(warnings)
        QMessageBox.information(self, "Biometric enrollment complete", text)
        self._finish_enrollment()

    def _finish_enrollment(self):
        if self._enroll_state is not None:
            self._enroll_state["key"] = None      # don't keep the key around
        self._enroll_state = None
        self._sq_timer.start(1500)
        self._stack.setCurrentWidget(self._home_screen)

