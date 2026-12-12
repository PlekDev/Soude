"""
enrollment.py — Ejecución de un bloque de enrolamiento (paradigma + épocas).

Compartido por la app (enrolamiento con imágenes en pantalla) y por
tools/enroll.py (consola), para que ambos produzcan bloques idénticos.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from typing import Callable, Optional

from neurolock.biometrics import EnrollmentBlock
from neurolock.brain_engine import BrainEngine
from neurolock.quality import expected_markers
from neurolock.signal_processing import AuthenticationPipeline, EPOCH_DURATION_S
from neurolock.stimulus_runner import ParadigmConfig, StimulusRunner

IMAGE_COUNT = 20


def run_enrollment_block(
    engine: BrainEngine,
    targets: list[int],
    on_show: Optional[Callable[[int, bool], None]] = None,
    on_blank: Optional[Callable[[], None]] = None,
    total_images: int = IMAGE_COUNT,
    session_logger=None,
) -> EnrollmentBlock:
    """Corre un bloque completo del paradigma (bloqueante) y devuelve sus
    épocas limpias en orden de presentación.  Con el simulador, el P300 lo
    inyecta BrainEngine.mark_stimulus alineado a cada estímulo.

    session_logger: SessionLogger con block_type="enrollment"; si se da, el
    bloque se guarda (los datos de S1 son los del análisis del artículo)."""
    engine.wait_for_signal()
    engine.clear_markers()
    pipeline = AuthenticationPipeline(engine, target_ids=targets)

    cfg = ParadigmConfig(total_images=total_images, n_targets=len(targets))
    runner = StimulusRunner(engine, cfg)
    runner.set_password_ids(targets)
    runner.set_callbacks(
        on_show=on_show or (lambda _i, _t: None),
        on_blank=on_blank or (lambda: None),
        on_complete=lambda _events: None,
    )
    runner.run_sync()
    time.sleep(EPOCH_DURATION_S + 0.1)   # que lleguen las muestras de la última época

    stats = pipeline.process_all_markers()
    q = pipeline.assess_quality(expected_markers(asdict(cfg)))
    if session_logger is not None:
        session_logger.save(pipeline, cfg, engine=engine)
    return EnrollmentBlock(epochs=pipeline.get_epochs_in_order(), n_rejected=stats["rejected"],
                           gate_problem="" if q.verdict == "OK" else q.message)
