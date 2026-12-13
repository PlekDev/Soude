"""
neurolock/ui/workers.py — hilos de un bloque de estímulos (enrolamiento y autenticación).
"""
import logging
import time
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

from neurolock.brain_engine import BrainEngine
from neurolock.data_logger import SessionLogger
from neurolock.signal_processing import EPOCH_DURATION_S, AuthenticationPipeline, AuthResult
from neurolock.stimulus_runner import ParadigmConfig, StimulusRunner
from neurolock.ui.stimuli import IMAGE_COUNT

logger = logging.getLogger(__name__)


# ── Worker Thread for one Enrollment Block ────────────────────────────────────
class EnrollmentBlockWorker(QObject):
    """Runs one enrollment block off the main thread (same stimulus display
    signals as ParadigmWorker) and emits the resulting EnrollmentBlock."""
    sig_show_image = pyqtSignal(int, bool)
    sig_show_blank = pyqtSignal()
    sig_done       = pyqtSignal(object)    # EnrollmentBlock, or Exception on failure

    def __init__(self, engine: BrainEngine, password_ids: list[int],
                 subject_id: str, session_number: int):
        super().__init__()
        self._engine = engine
        self._password_ids = list(password_ids)
        self._subject_id = subject_id
        self._session_number = session_number

    def run(self) -> None:
        from neurolock.enrollment import run_enrollment_block
        try:
            log = SessionLogger(self._subject_id, self._session_number, "enrollment")
            block = run_enrollment_block(
                self._engine, self._password_ids,
                on_show=lambda i, t: self.sig_show_image.emit(i, t),
                on_blank=lambda: self.sig_show_blank.emit(),
                total_images=IMAGE_COUNT,
                session_logger=log,
            )
            self.sig_done.emit(block)
        except Exception as exc:          # never let it escape the Qt slot
            logger.exception("Enrollment block failed: %s", exc)
            self.sig_done.emit(exc)


# ── Worker Thread for Paradigm ─────────────────────────────────────────────────
class ParadigmWorker(QObject):
    """
    Runs the stimulus sequence off the main thread, emitting Qt signals for
    UI updates (image show, blank, completion).
    """
    sig_show_image  = pyqtSignal(int, bool)    # image_id, is_target
    sig_show_blank  = pyqtSignal()
    sig_completed   = pyqtSignal(object)       # AuthResult

    def __init__(self, engine: BrainEngine, password_ids: list[int], template=None,
                 session: Optional[dict] = None, template_path: Optional[str] = None):
        super().__init__()
        self._engine       = engine
        self._password_ids = password_ids
        # session: {"subject_id", "session_number", "block_type"} set by the
        # experimenter on the home screen.  The logger validates it up front.
        self._session_logger = SessionLogger(**session) if session else None
        self._template_path = template_path
        if template is not None and set(template.target_ids) != set(password_ids):
            # MainWindow prevents this; never fall back to a weaker rule here.
            raise ValueError("Password images differ from the enrolled template")
        self._pipeline     = AuthenticationPipeline(engine, template=template)
        self._pipeline.set_targets(password_ids)

        cfg = ParadigmConfig(
            total_images=IMAGE_COUNT,
            n_targets=len(password_ids),
        )
        self._cfg = cfg
        self._runner = StimulusRunner(engine, cfg)
        self._runner.set_password_ids(password_ids)
        self._runner.set_callbacks(
            on_show     = lambda img_id, is_tgt: self.sig_show_image.emit(img_id, is_tgt),
            on_blank    = lambda: self.sig_show_blank.emit(),
            on_complete = self._on_complete,
        )

    def run(self) -> None:
        try:
            self._engine.wait_for_signal()
            self._runner.run_sync()
        except Exception as exc:
            # Sin esto, una excepción escaparía del slot de Qt (abort/cuelgue
            # con la UI congelada en SCANNING). Se reporta como resultado
            # fallido para que la pantalla de resultado y el retry funcionen.
            logger.exception("Paradigm run failed: %s", exc)
            self.sig_completed.emit(AuthResult(
                granted=False,
                target_peak_uv=0.0,
                nontarget_peak_uv=0.0,
                snr_db=-999.0,
                message=f"Paradigm error: {exc}",
                decision="RETRY",
            ))

    def _on_complete(self, events) -> None:
        # Wait for the last epoch's post-stimulus data to arrive in the buffer
        time.sleep(EPOCH_DURATION_S + 0.1)
        from dataclasses import asdict

        from neurolock.quality import expected_markers
        result = self._pipeline.evaluate(expected_markers(asdict(self._cfg)))
        # Re-stamp is_target on all markers now that the full sequence is done.
        # (set_targets was called at __init__ before any markers existed.)
        self._engine.set_targets(self._password_ids)
        # Session log (schema in neurolock/session_schema.py).  A failed save
        # is shown on the result screen: a study block must not vanish quietly.
        if self._session_logger is not None:
            try:
                self._session_logger.save(self._pipeline, self._cfg, engine=self._engine,
                                          result=result, template_path=self._template_path)
            except Exception as exc:
                logger.exception("Session logging failed: %s", exc)
                result.message += f"  ⚠ SESSION NOT SAVED: {exc}"
        self.sig_completed.emit(result)

    def erp_data(self) -> dict:
        return self._pipeline.get_erp_data()

    @property
    def pipeline(self) -> AuthenticationPipeline:
        return self._pipeline
