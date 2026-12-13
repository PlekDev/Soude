"""
stimulus_runner.py — Soude Oddball Paradigm Runner
Drives the image flash sequence and couples it tightly with BrainEngine.
Sub-team 3 (UX/UI) integrates against this module.
"""

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from neurolock.brain_engine import BrainEngine, StimulusMarker

logger = logging.getLogger(__name__)

# ── Timing ─────────────────────────────────────────────────────────────────────
SOA_S           = 0.500    # Stimulus Onset Asynchrony: image visible for 500 ms
BLANK_S         = 0.075    # Brief blank between images (reduces visual smear)
TOTAL_IMAGES    = 20       # Images per sequence
N_TARGETS       = 3        # Password images (appear once each guaranteed)
TARGET_REPEATS    = 5      # Repetitions per target image
NONTARGET_REPEATS = 5      # Repetitions per non-target image
# ↑ Both equal → target rate = 3/20 = 15%  (oddball paradigm requires < 20%)
# Total events: 3×5 + 17×5 = 100  |  Duration: 100×(0.500+0.075) ≈ 57.5 s  |  Target epochs: 15
STIMULUS_PERIOD_S = SOA_S + BLANK_S          # onset to onset: 0.575 s
N_STIMULI = N_TARGETS * TARGET_REPEATS + (TOTAL_IMAGES - N_TARGETS) * NONTARGET_REPEATS
BLOCK_DURATION_S = N_STIMULI * STIMULUS_PERIOD_S


@dataclass
class SequenceEvent:
    """One flash event in the sequence."""
    image_id:  int
    is_target: bool
    scheduled_time: float      # perf_counter absolute time for this flash
    marker: Optional[StimulusMarker] = None   # filled after flash fires


@dataclass
class ParadigmConfig:
    total_images:       int = TOTAL_IMAGES
    n_targets:          int = N_TARGETS
    target_repeats:     int = TARGET_REPEATS
    nontarget_repeats:  int = NONTARGET_REPEATS
    soa_s:              float = SOA_S
    blank_s:            float = BLANK_S
    randomize:          bool = True


class StimulusRunner:
    """
    Runs a P300 oddball sequence.

    The caller provides:
        on_show(image_id, is_target)  — called synchronously at flash time
                                        so the UI can render the image.
        on_blank()                    — called after each SOA to show blank.
        on_complete(events)           — called when the full sequence ends.

    Frame-perfect coupling:
        `on_show` is called, THEN mark_stimulus() fires, in the same
        scheduler tick.  Wall-clock drift across the 100-event sequence
        (500 ms SOA + 75 ms blank) is <1 ms with this busy-wait approach.

    Usage:
        runner = StimulusRunner(engine, config)
        runner.set_callbacks(on_show=my_show, on_blank=my_blank, on_complete=my_done)
        runner.set_password_ids([3, 11, 17])
        runner.run_async()          # non-blocking
    """

    def __init__(self, engine: BrainEngine, config: Optional[ParadigmConfig] = None):
        self._engine   = engine
        self._config   = config or ParadigmConfig()
        self._sequence: list[SequenceEvent] = []

        self._on_show:     Optional[Callable[[int, bool], None]] = None
        self._on_blank:    Optional[Callable[[], None]]          = None
        self._on_complete: Optional[Callable[[list], None]]      = None

        self._target_ids:    list[int] = []
        self._nontarget_ids: list[int] = []

        self._thread:  Optional[threading.Thread] = None
        self._running  = False
        self._done_event = threading.Event()

    # ── Configuration ──────────────────────────────────────────────────────────

    def set_callbacks(
        self,
        on_show:     Callable[[int, bool], None],
        on_blank:    Callable[[], None],
        on_complete: Callable[[list], None],
    ) -> None:
        self._on_show     = on_show
        self._on_blank    = on_blank
        self._on_complete = on_complete

    def set_password_ids(self, target_ids: list[int]) -> None:
        """
        Declare which image IDs are the password targets.
        Non-target IDs are everything in [0, total_images) not in target_ids.
        """
        cfg = self._config
        
        # Validación de seguridad: evitar IDs fuera de rango
        invalid = [t for t in target_ids if t >= cfg.total_images or t < 0]
        if invalid:
            raise ValueError(f"Target IDs {invalid} are out of range [0, {cfg.total_images-1}]")
            
        self._target_ids = list(target_ids)
        all_ids = list(range(cfg.total_images))
        self._nontarget_ids = [i for i in all_ids if i not in target_ids]
        self._engine.set_targets(target_ids)

    # ── Sequence Builder ───────────────────────────────────────────────────────

    def _build_sequence(self) -> list[SequenceEvent]:
        """
        Construct the stimulus list guaranteeing:
          - Each target appears TARGET_REPEATS times
          - Each non-target appears NONTARGET_REPEATS times
          - No two consecutive events share the same image_id
        """
        cfg = self._config

        items: list[tuple[int, bool]] = []
        for tid in self._target_ids:
            items.extend([(tid, True)] * cfg.target_repeats)
        for ntid in self._nontarget_ids:
            items.extend([(ntid, False)] * cfg.nontarget_repeats)

        if cfg.randomize:
            max_attempts = 500
            for _ in range(max_attempts):
                random.shuffle(items)
                if self._sequence_is_valid(items):
                    break
            else:
                # Antes se aceptaba en silencio una secuencia inválida; mejor
                # tronar claro que evaluar un paradigma mal construido.
                raise RuntimeError(
                    f"Could not build a valid stimulus sequence after "
                    f"{max_attempts} shuffles — check the paradigm config."
                )
        else:
            items.sort(key=lambda x: (x[1], x[0]))  # targets distributed

        # Assign absolute scheduled times (relative to start, resolved later)
        events = []
        for i, (img_id, is_tgt) in enumerate(items):
            t_offset = i * (cfg.soa_s + cfg.blank_s)
            events.append(SequenceEvent(
                image_id=img_id,
                is_target=is_tgt,
                scheduled_time=t_offset,  # offset from run start
            ))
        return events

    @staticmethod
    def _sequence_is_valid(items: list[tuple[int, bool]]) -> bool:
        """No consecutive same image_id."""
        for i in range(1, len(items)):
            if items[i][0] == items[i - 1][0]:
                return False
        return True

    # ── Runner ─────────────────────────────────────────────────────────────────

    def run_sync(self) -> list[SequenceEvent]:
        """
        Execute the full sequence on the calling thread (blocks until done).
        Returns the completed event list with markers filled.
        """
        if not (self._on_show and self._on_blank and self._on_complete):
            raise RuntimeError("Callbacks must be set before calling run_sync().")

        self._done_event.clear()
        try:
            self._sequence = self._build_sequence()
            self._running  = True

            cfg        = self._config
            t_start    = time.perf_counter()

            for event in self._sequence:
                if not self._running:
                    break

                # Busy-wait until scheduled flash time for sub-millisecond accuracy
                target_t = t_start + event.scheduled_time
                _precise_wait_until(target_t)

                # 1. Notify UI to render image (UI must be fast — no heavy ops here)
                self._on_show(event.image_id, event.is_target)

                # 2. Record stimulus marker IMMEDIATELY after render call
                marker = self._engine.mark_stimulus(event.image_id)
                event.marker = marker

                # 3. Wait for blank onset
                blank_t = target_t + cfg.soa_s
                _precise_wait_until(blank_t)
                self._on_blank()

            self._on_complete(self._sequence)
        finally:
            # Pase lo que pase, quien espere en wait_for_completion despierta:
            # sin esto, una excepción aquí (hilo de run_async) dejaría al
            # llamador consumiendo el timeout completo sin saber qué pasó.
            self._running = False
            self._done_event.set()
        return self._sequence

    def run_async(self) -> None:
        """
        Non-blocking version — runs in a background thread.
        NOTE: the on_show/on_blank/on_complete callbacks fire on that thread;
        UI code must marshal them to the UI thread (the app does this with
        Qt signals in ParadigmWorker).
        """
        self._thread = threading.Thread(
            target=self.run_sync,
            name="Stimulus-Runner",
            daemon=True,
        )
        self._thread.start()

    def wait_for_completion(self, timeout: Optional[float] = None) -> bool:
        """
        Block until the run completes or timeout expires.  Returns True if done.
        Default timeout = sequence duration + 10 s margin (the old fixed 30 s
        was shorter than the ~57.5 s paradigm and flagged healthy runs as failed).
        """
        if timeout is None:
            timeout = self.total_duration_s + 10.0
        return self._done_event.wait(timeout=timeout)

    def abort(self) -> None:
        """Stop the running sequence early."""
        self._running = False

    @property
    def events(self) -> list[SequenceEvent]:
        return list(self._sequence)

    @property
    def total_duration_s(self) -> float:
        """Calculates theoretical duration independent of target assignment state."""
        cfg = self._config
        n_targets = cfg.n_targets
        n_nontargets = cfg.total_images - cfg.n_targets
        
        n_events = (n_targets * cfg.target_repeats) + (n_nontargets * cfg.nontarget_repeats)
        return n_events * (cfg.soa_s + cfg.blank_s)


# ── Precision Timing Helper ────────────────────────────────────────────────────

# ── Precision Timing Helper ────────────────────────────────────────────────────

def _precise_wait_until(target_t: float) -> None:
    """
    Busy-wait until perf_counter() >= target_t.
    Sleeps for the bulk of the wait, then spins for the final 20 ms.
    A 20 ms spin ensures we absorb the Windows scheduler quantum (~15.6 ms),
    guaranteeing we never accidentally sleep past the target time.
    """
    spin_window = 0.020  # 20 ms
    now = time.perf_counter()
    
    # Solo dormimos si falta más de un quantum de SO
    if target_t - now > spin_window:
        time.sleep((target_t - now) - spin_window)
        
    # Final high-precision spin
    while time.perf_counter() < target_t:
        pass