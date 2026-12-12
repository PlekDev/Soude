"""
signal_processing.py — Soude Signal Processing Pipeline
Real-time filtering, epoch extraction, P300 detection, and authentication.
Sub-team 2 (Signal/Math) owns this file.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import sosfiltfilt, sosfilt_zi, sosfilt
from neurolock.filters import build_p300_chain

from neurolock.brain_engine import (
    SAMPLE_RATE,
    N_CHANNELS,
    P300_CHANNELS,
    BrainEngine,
    StimulusMarker,
)
from neurolock.quality import (
    MAX_REJECTED_FRACTION, MIN_EPOCHS_PER_CLASS as MIN_EPOCHS,  # noqa: F401 (re-export)
    OK as QUALITY_OK, assess as assess_quality,
)
from neurolock.decision import (
    ACCEPT, REJECT, RETRY,  # noqa: F401 (RETRY re-exported)
    EpochClassifier, SPRTConfig, run_sprt,
)

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────
EPOCH_DURATION_S  = 0.800     # 800 ms post-stimulus window
BASELINE_DURATION_S = 0.100   # 100 ms pre-stimulus baseline correction
EPOCH_SAMPLES     = int(EPOCH_DURATION_S * SAMPLE_RATE)
BASELINE_SAMPLES  = int(BASELINE_DURATION_S * SAMPLE_RATE)

# P300 detection window (samples within epoch)
P300_ONSET_S   = 0.250
P300_OFFSET_S  = 0.500
P300_ONSET     = int(P300_ONSET_S  * SAMPLE_RATE)
P300_OFFSET    = int(P300_OFFSET_S * SAMPLE_RATE)

# Authentication threshold — mean(target − non-target) across 250–500 ms window.
# With visually equated stimuli, this mean is ≈ 0 µV for non-attending subjects
# and ≈ 3–8 µV for a genuine cognitive P300.
AUTH_THRESHOLD_UV = 1.5    # µV — a genuine P300 mean should comfortably exceed this.

# Minimum epochs per class (MIN_EPOCHS) and the maximum rejected fraction
# are quality-gate rules: defined in neurolock/quality.py, re-exported here.

@dataclass
class AuthResult:
    granted: bool
    target_peak_uv: float
    nontarget_peak_uv: float
    snr_db: float
    message: str
    # Structured metrics for offline analysis (FAR/FRR/ROC re-scoring with
    # different thresholds needs numbers, not a human-readable message).
    delta_uv: float = 0.0          # mean(target − non-target) in the P300 window
    pre_sigma_uv: float = 0.0      # σ of the pre-stimulus difference (noise floor)
    n_target: int = 0
    n_nontarget: int = 0
    # Policy outcome: ACCEPT | REJECT | RETRY  (granted == decision == ACCEPT)
    decision: str = ""
    method: str = "baseline"       # "baseline" (dual threshold) | "sprt" (LDA + SPRT)
    sprt_state: str = ""           # raw SPRT state, incl. CONTINUE (evidence exhausted)
    log_lr: Optional[float] = None # accumulated log-likelihood ratio (sprt only)
    n_evidence_epochs: int = 0     # password epochs used until the SPRT stopped
    n_epochs_seen: int = 0         # stimuli presented until the SPRT stopped (decision time)
    id_score: Optional[float] = None       # identity factor (K + ID), if the template has it
    id_threshold: Optional[float] = None
    n_rejected: int = 0            # epochs lost to artifacts / unavailable
    b_score: Optional[float] = None      # identity similarity vs. template (sprt+template)
    b_threshold: Optional[float] = None

    def __post_init__(self):
        if not self.decision:
            self.decision = ACCEPT if self.granted else REJECT


# ── Filter Construction ────────────────────────────────────────────────────────

# Pre-build filters once at module load (cheap, avoids repeated construction)
_P300_CHAIN = build_p300_chain()

# ── Stateful Online Filter ─────────────────────────────────────────────────────

class OnlineFilter:
    """
    Applies the P300 filter chain using stateful SOS filtering so it can process
    streaming chunks without phase discontinuities.
    Operates on shape (n_samples, N_CHANNELS).
    """

    def __init__(self):
        # Creamos una lista de estados (zi) para cada filtro en la cadena
        self._zis = []
        for sos in _P300_CHAIN:
            zi_1ch = sosfilt_zi(sos)  # (sections, 2)
            # Expand to (sections, N_CHANNELS, 2)
            zi_expanded = np.repeat(zi_1ch[:, np.newaxis, :], N_CHANNELS, axis=1)
            self._zis.append(zi_expanded)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """
        chunk: (n_samples, N_CHANNELS)
        Returns filtered chunk of the same shape.
        """
        x = chunk.T   # (N_CHANNELS, n_samples)
        
        # Aplicamos cada filtro de la cadena secuencialmente, guardando su estado
        for i, sos in enumerate(_P300_CHAIN):
            x, self._zis[i] = sosfilt(sos, x, zi=self._zis[i])
            
        return x.T   # back to (n_samples, N_CHANNELS)

# ── Offline / Epoch Filter ─────────────────────────────────────────────────────

def filter_epoch(epoch: np.ndarray) -> np.ndarray:
    """
    Zero-phase filter a single epoch (n_samples, N_CHANNELS).
    Uses sosfiltfilt (forward-backward) — suitable for offline per-epoch processing.
    Safe for short epochs (>= 3× filter order satisfied at 200 samples).
    """
    filtered = epoch.T
    
    # Aplicamos cada filtro de la cadena hacia adelante y hacia atrás (zero-phase)
    for sos in _P300_CHAIN:
        filtered = sosfiltfilt(sos, filtered)
        
    return filtered.T


# ── Baseline Correction ────────────────────────────────────────────────────────

def baseline_correct(epoch: np.ndarray, baseline_samples: int = BASELINE_SAMPLES) -> np.ndarray:
    """
    Subtract the mean of the first `baseline_samples` from the entire epoch.
    epoch shape: (n_samples, N_CHANNELS)
    """
    if baseline_samples <= 0 or baseline_samples >= len(epoch):
        return epoch
    baseline_mean = epoch[:baseline_samples].mean(axis=0, keepdims=True)
    return epoch - baseline_mean


# ── Artifact Rejection ─────────────────────────────────────────────────────────

def is_artifact(epoch: np.ndarray, threshold_uv: float = 100.0) -> bool:
    # Evitar crash si la señal trae NaNs por cortes de telemetría
    if np.isnan(epoch).any():
        logger.warning("Artifact rejected: NaN values detected in epoch")
        return True
        
    pp = np.nanmax(epoch, axis=0) - np.nanmin(epoch, axis=0)
    worst = float(pp.max())
    if worst > threshold_uv:
        logger.warning("Artifact rejected: peak-to-peak %.1f µV > %.0f µV threshold", worst, threshold_uv)
        return True
    return False


# ── Epoch Extractor ────────────────────────────────────────────────────────────

class EpochExtractor:
    """
    Extracts, filters, and baseline-corrects epochs from the BrainEngine buffer.
    """

    def __init__(self, engine: BrainEngine):
        self._engine = engine

    def read_raw(self, marker: StimulusMarker,
                 pre_samples: int = BASELINE_SAMPLES) -> tuple[Optional[np.ndarray], str]:
        """Raw window [marker − pre_samples, marker + EPOCH_SAMPLES) from the
        buffer, or (None, reason).  This is what the session log stores."""
        start_index = marker.buffer_index - pre_samples
        if start_index < 0:
            logger.warning("Epoch id=%d skipped: device not warmed up.", marker.image_id)
            return None, "not_warmed_up"
        if marker.buffer_index + EPOCH_SAMPLES > self._engine.buffer.total_written:
            logger.warning("Epoch id=%d not yet complete.", marker.image_id)
            return None, "incomplete"
        raw = self._engine.buffer.read_eeg_from(start_index, EPOCH_SAMPLES + pre_samples)
        if raw is None:
            logger.warning("Epoch id=%d unavailable (buffer overrun).", marker.image_id)
            return None, "buffer_overrun"
        lost = getattr(self._engine, "lost_samples_in", None)
        if lost is not None and lost(start_index, marker.buffer_index + EPOCH_SAMPLES):
            # samples missing inside the window: the waveform is compressed
            logger.warning("Epoch id=%d rejected: samples lost in transmission.", marker.image_id)
            return None, "lost_samples"
        return raw, ""

    @staticmethod
    def process_raw(raw: np.ndarray, pre_samples: int = BASELINE_SAMPLES,
                    reject_artifacts: bool = True) -> tuple[Optional[np.ndarray], str]:
        """Filter + baseline-correct a raw window → (EPOCH_SAMPLES, N_CHANNELS)
        epoch, or (None, "artifact").  Used live and for offline reanalysis."""
        filtered  = filter_epoch(raw)
        corrected = baseline_correct(filtered, baseline_samples=pre_samples)
        epoch     = corrected[pre_samples:]
        if reject_artifacts and is_artifact(epoch):
            return None, "artifact"
        return epoch, ""

    def extract(
        self,
        marker: StimulusMarker,
        pre_samples: int = BASELINE_SAMPLES,
        reject_artifacts: bool = True,
    ) -> Optional[np.ndarray]:
        """(EPOCH_SAMPLES, N_CHANNELS) or None if unavailable / artifact."""
        raw, _ = self.read_raw(marker, pre_samples)
        if raw is None:
            return None
        epoch, _ = self.process_raw(raw, pre_samples, reject_artifacts)
        return epoch


# ── Signal Averager ────────────────────────────────────────────────────────────

class SignalAverager:
    """
    Accumulates epochs for target and non-target classes and computes the
    grand-average ERP for P300 detection.
    """

    def __init__(self):
        self._target_epochs:     list[np.ndarray] = []
        self._nontarget_epochs:  list[np.ndarray] = []

    def reset(self) -> None:
        self._target_epochs.clear()
        self._nontarget_epochs.clear()

    def add_epoch(self, epoch: np.ndarray, is_target: bool) -> None:
        if is_target:
            self._target_epochs.append(epoch)
        else:
            self._nontarget_epochs.append(epoch)

    @property
    def n_target(self) -> int:
        return len(self._target_epochs)

    @property
    def n_nontarget(self) -> int:
        return len(self._nontarget_epochs)

    def target_average(self) -> Optional[np.ndarray]:
        """Returns (EPOCH_SAMPLES, N_CHANNELS) grand average or None."""
        if not self._target_epochs:
            return None
        return np.mean(self._target_epochs, axis=0)

    def nontarget_average(self) -> Optional[np.ndarray]:
        if not self._nontarget_epochs:
            return None
        return np.mean(self._nontarget_epochs, axis=0)

    def target_sem(self) -> Optional[np.ndarray]:
        """Standard error of the mean across target epochs."""
        n = len(self._target_epochs)
        if n < 2:
            return None
        return np.std(self._target_epochs, axis=0) / np.sqrt(n)


# ── P300 Detector ──────────────────────────────────────────────────────────────

def compute_snr_db(target_peak: float, nontarget_peak: float, noise_std: float) -> float:
    """Signal-to-noise ratio in dB. noise_std from non-target variability."""
    delta = target_peak - nontarget_peak
    # Si la diferencia es negativa o nula, el SNR del P300 (que debe ser positivo) es inexistente.
    if delta <= 0.0:
        return -99.0
        1
    signal_power = delta ** 2
    noise_power = max(noise_std ** 2, 1e-9)
    return float(10.0 * np.log10(signal_power / noise_power))


# ── Authentication Pipeline ────────────────────────────────────────────────────

class AuthenticationPipeline:
    """
    Ties together epoch extraction, averaging, and P300 decision.

    Usage:
        pipe = AuthenticationPipeline(engine)
        pipe.set_targets([3, 11, 17])          # password image IDs

        # ... oddball paradigm runs, marks are recorded in engine ...

        result = pipe.evaluate()
        if result.granted:
            grant_access()
    """

    def __init__(self, engine: Optional[BrainEngine], target_ids: Optional[list[int]] = None,
                 classifier: Optional[EpochClassifier] = None,
                 sprt_config: Optional[SPRTConfig] = None,
                 template=None, b_veto: Optional[bool] = None):
        # engine=None: offline pipeline, fed with ingest_raw() (reanalysis).
        self._engine     = engine
        self._extractor  = EpochExtractor(engine) if engine is not None else None
        self._averager   = SignalAverager()
        self._target_ids: set[int] = set(target_ids or [])
        # Without a trained (enrolled) classifier the pipeline falls back to
        # the baseline dual-threshold rule.
        # A biometric template (neurolock.biometrics.BiometricTemplate) brings
        # its own classifier (K), identity template (B) and password images.
        self._template = template
        if template is not None:
            classifier = template.classifier
            self._target_ids = set(template.target_ids)
        self._classifier = classifier if (classifier and classifier.is_fitted) else None
        self._sprt_config = sprt_config or SPRTConfig()
        self._ordered: list[tuple[np.ndarray, bool]] = []   # clean epochs, presentation order
        self._n_rejected = 0
        # One record per marker, in order: what the session log stores.
        self._records: list[dict] = []
        self.quality = None          # QualityReport of the last evaluation
        self._frozen_quality = None
        # B veto policy is fixed per pipeline (and logged) so a reanalysis
        # reproduces it; None = SOUDE_B_VETO environment variable.
        if b_veto is None:
            b_veto = os.environ.get("SOUDE_B_VETO", "").strip().lower() in ("1", "true", "yes")
        self.b_veto = bool(b_veto)

    @property
    def sprt_config(self) -> SPRTConfig:
        return self._sprt_config

    @property
    def template(self):
        return self._template

    def set_targets(self, target_ids: list[int]) -> None:
        if self._template is not None and set(target_ids) != set(self._template.target_ids):
            raise ValueError("Password images do not match the enrolled template")
        self._target_ids = set(target_ids)
        if self._engine is not None:
            self._engine.set_targets(target_ids)

    def reset(self) -> None:
        self._averager.reset()
        self._engine.clear_markers()

    def process_all_markers(self) -> dict:
        """
        Extract and average all recorded markers.
        Returns a stats dict for debugging / live display.
        """
        if self._engine is None:
            return self._stats()            # offline: already ingested
        records = []
        for marker in self._engine.get_markers():
            raw, reason = self._extractor.read_raw(marker)
            records.append({"marker": marker, "image_id": marker.image_id,
                            "buffer_index": marker.buffer_index,
                            "timestamp": marker.timestamp,
                            "is_target": marker.image_id in self._target_ids,
                            "raw": raw, "reason": reason})
        self.ingest_raw(records)
        return self._stats()

    def ingest_raw(self, records: list[dict]) -> None:
        """Process raw windows (dicts with image_id, is_target, raw, reason).
        Live this is fed from the buffer; offline from a session log."""
        self._averager.reset()
        self._ordered = []
        self._records = []
        rejected = 0
        for rec in records:
            rec = dict(rec)
            m = rec.get("marker")
            if m is not None:
                rec.setdefault("buffer_index", m.buffer_index)
                rec.setdefault("timestamp", m.timestamp)
            epoch = None
            if rec.get("raw") is not None:
                epoch, reason = EpochExtractor.process_raw(rec["raw"])
                rec["reason"] = reason
            rec["valid"] = epoch is not None
            if epoch is None:
                rejected += 1
            else:
                self._averager.add_epoch(epoch, rec["is_target"])
                self._ordered.append((epoch, rec["is_target"]))
            self._records.append(rec)
        self._n_rejected = rejected

    def _stats(self) -> dict:
        accepted, rejected = len(self._ordered), self._n_rejected

        logger.info(
            "Epochs: %d accepted, %d rejected | target=%d non-target=%d",
            accepted, rejected,
            self._averager.n_target, self._averager.n_nontarget,
        )
        return {"accepted": accepted, "rejected": rejected,
                "n_target": self._averager.n_target,
                "n_nontarget": self._averager.n_nontarget}

    def evaluate(self, expected_markers: Optional[int] = None) -> AuthResult:
        """
        Run full pipeline and return authentication decision.
        expected_markers: stimuli the paradigm should have produced (a
        missing stimulus is an ABORT); None skips that check.
        """
        self.process_all_markers()

        # Quality gate (neurolock/quality.py): ABORT (setup problem) or RETRY
        # (transient) → no decision is made on this block.
        # A copy made by with_template() keeps the source block's report.
        q = self._frozen_quality or self.assess_quality(expected_markers)
        if q.verdict != QUALITY_OK:
            logger.info("Quality gate: %s", q.message)
            return AuthResult(
                granted=False,
                target_peak_uv=0.0,
                nontarget_peak_uv=0.0,
                snr_db=-999.0,
                message=q.message,
                n_target=self._averager.n_target,
                n_nontarget=self._averager.n_nontarget,
                decision=q.verdict,
                n_rejected=self._n_rejected,
            )

        target_avg    = self._averager.target_average()
        nontarget_avg = self._averager.nontarget_average()

        # ── Mean-difference detection ─────────────────────────────────────────
        # With visually equated stimuli (all images same background/luminance),
        # no Visual Evoked Potential (VEP) component remains in the difference
        # waveform — only a cognitive P300 survives averaging.  The mean of the
        # difference across the 250–500 ms window is therefore the right measure:
        #
        #   • For a non-attending subject: target − non-target ≈ 0 at every
        #     sample → mean ≈ 0 µV → DENIED.
        #
        #   • For a genuine user: their cognitive P300 adds a consistent
        #     positive deflection at ~300–500 ms only in target epochs → mean > 0.
        #
        # WHY NOT PEAK:  peak-of-difference searches 63 samples for the largest
        # single value.  Pure Gaussian noise with σ ≈ 5 µV (grand-average
        # noise with 15 target epochs) produces an expected maximum of ≈ 15 µV
        # — guaranteed false positives regardless of stimulus design.
        t_series  = target_avg   [P300_ONSET:P300_OFFSET, :][:, P300_CHANNELS].mean(axis=1)
        nt_series = nontarget_avg[P300_ONSET:P300_OFFSET, :][:, P300_CHANNELS].mean(axis=1)
        diff_series = t_series - nt_series

        # Grand-average mean difference across the P300 window
        delta          = float(diff_series.mean())
        target_peak    = float(t_series.mean())
        nontarget_peak = float(nt_series.mean())

        # Noise estimate from the pre-P300 window (0–250 ms), where no
        # cognitive ERP is expected.  This gives an in-session noise floor.
        pre_t   = target_avg   [0:P300_ONSET, :][:, P300_CHANNELS].mean(axis=1)
        pre_nt  = nontarget_avg[0:P300_ONSET, :][:, P300_CHANNELS].mean(axis=1)
        pre_std = float(np.std(pre_t - pre_nt))          # σ of pre-P300 diff
        noise_std = max(pre_std, 1e-6)

        snr = compute_snr_db(target_peak, nontarget_peak, noise_std)

        # Dual-criteria grant: amplitude AND pre-window SNR must both pass.
        # The P300 is a POSITIVE deflection (target > non-target on Cz/Pz/Oz),
        # so delta must be positive: an inverted-polarity difference is not a
        # P300 and must be denied.  (The old abs(delta) also granted access on
        # strongly negative differences.)
        # - delta >= AUTH_THRESHOLD_UV guards against large-noise sessions.
        # - delta >= PRE_SNR_RATIO * noise_std normalises to in-session noise,
        #   ensuring the P300 window is meaningfully above the pre-stimulus baseline.
        PRE_SNR_RATIO = 1.5          # P300 window must be 1.5× the pre-window σ
        baseline_granted = (delta >= AUTH_THRESHOLD_UV and
                            delta >= PRE_SNR_RATIO * noise_std)

        # Baseline metrics above are always computed (logged for the ablation
        # baseline vs. K in docs/RefactorSoude_EMBC.md §3.4).  With an enrolled
        # classifier the decision comes from the SPRT instead.
        if self._classifier is not None:
            return self._evaluate_sprt(target_peak, nontarget_peak, snr, delta, noise_std)

        granted = baseline_granted
        msg = (
            f"GRANTED — mean ΔP300={delta:.2f} µV, "
            f"pre_σ={noise_std:.2f} µV, SNR={snr:.1f} dB"
            if granted else
            f"DENIED — mean ΔP300={delta:.2f} µV "
            f"(need ≥{AUTH_THRESHOLD_UV} µV AND ≥{PRE_SNR_RATIO}×pre_σ={PRE_SNR_RATIO*noise_std:.2f} µV)"
        )
        logger.info("Auth result: %s", msg)

        return AuthResult(
            granted=granted,
            target_peak_uv=target_peak,
            nontarget_peak_uv=nontarget_peak,
            snr_db=snr,
            message=msg,
            delta_uv=delta,
            pre_sigma_uv=noise_std,
            n_target=self._averager.n_target,
            n_nontarget=self._averager.n_nontarget,
            method="baseline",
            n_rejected=self._n_rejected,
        )

    def _evaluate_sprt(self, target_peak: float, nontarget_peak: float, snr: float,
                       delta: float, noise_std: float) -> AuthResult:
        cfg = self._sprt_config
        sprt = run_sprt(
            ((self._classifier.llr(ep), is_t) for ep, is_t in self._ordered),
            cfg,
        )
        # Fixed-length paradigm: evidence exhausted without crossing a bound
        # (CONTINUE) is a rejection — never grant on ambiguous evidence.
        decision = ACCEPT if sprt.state == ACCEPT else REJECT
        msg = (
            f"{decision} (SPRT {sprt.state}) — log LR={sprt.log_lr:.2f} "
            f"[bounds {cfg.lower:.2f} / {cfg.upper:.2f}] after "
            f"{sprt.n_evidence_epochs} password epochs; ΔP300={delta:.2f} µV"
        )
        method = "sprt"
        b_score = b_thr = id_score = id_thr = None
        identity = getattr(self._template, "identity", None)
        if identity is not None:
            # Primary system K + ID (docs/PlanAnalisis.md §9.1): K must accept
            # AND the identity score must reach the participant's S1 threshold.
            id_score = identity.score_epochs(self._ordered)
            id_thr = identity.threshold
            if decision == ACCEPT and id_score < id_thr:
                decision = REJECT
        if self._template is not None:
            # Identity factor (B), computed over the whole session.  By default
            # it is ADVISORY (logged, no veto).  In the simulation
            # (analysis/decision_simulation.py) the user-specific
            # K already rejected every informed impostor, so a B veto only
            # added false rejections (8 µV P300: genuine 90 % → 70 %).  Whether
            # B adds protection with real people is what the study must show.
            # SOUDE_B_VETO=1 makes it a veto (K must accept AND B ≥ threshold).
            from neurolock.biometrics import compare, difference_wave
            b_score = compare(difference_wave(self._ordered), self._template.diff_template)
            b_thr = self._template.b_threshold
            veto = self.b_veto
            base = "sprt+id" if identity is not None else "sprt"
            method = f"{base}+template" if veto else f"{base}+template(advisory)"
            if veto and decision == ACCEPT and b_score < b_thr:
                decision = REJECT
            ident = (f"; ID={id_score:+.2f} (threshold {id_thr:+.2f})"
                     if identity is not None else "; no identity factor (K only)")
            msg = (f"{decision} — K: SPRT {sprt.state} (log LR={sprt.log_lr:.2f}, "
                   f"{sprt.n_evidence_epochs} epochs){ident}; B={b_score:.3f} "
                   f"(threshold {b_thr:.3f}{'' if veto else ', advisory'}); ΔP300={delta:.2f} µV")
        logger.info("Auth result: %s", msg)
        return AuthResult(
            granted=decision == ACCEPT,
            target_peak_uv=target_peak,
            nontarget_peak_uv=nontarget_peak,
            snr_db=snr,
            message=msg,
            delta_uv=delta,
            pre_sigma_uv=noise_std,
            n_target=self._averager.n_target,
            n_nontarget=self._averager.n_nontarget,
            decision=decision,
            method=method,
            sprt_state=sprt.state,
            log_lr=sprt.log_lr,
            n_evidence_epochs=sprt.n_evidence_epochs,
            n_epochs_seen=sprt.n_epochs_seen,
            n_rejected=self._n_rejected,
            b_score=b_score,
            b_threshold=b_thr,
            id_score=id_score,
            id_threshold=id_thr,
        )

    def assess_quality(self, expected_markers: Optional[int] = None):
        """Run the quality gate on the processed markers; kept in
        ``self.quality`` for the session log."""
        self.quality = assess_quality(self._records, expected_markers)
        return self.quality

    def with_template(self, template, b_veto: Optional[bool] = None,
                      sprt_config: Optional[SPRTConfig] = None) -> "AuthenticationPipeline":
        """Offline copy that reuses the processed epochs with another template
        (evaluation: one block scored against every template, no re-filtering)."""
        import copy
        other = AuthenticationPipeline(None, target_ids=sorted(self._target_ids),
                                       template=template, b_veto=b_veto,
                                       sprt_config=sprt_config or self._sprt_config)
        if template is not None and set(template.target_ids) != self._target_ids:
            raise ValueError("Template password differs from the block's targets")
        other._averager = copy.deepcopy(self._averager)
        other._ordered = list(self._ordered)
        other._records = list(self._records)
        other._n_rejected = self._n_rejected
        other.quality = other._frozen_quality = self.quality
        return other

    def get_records(self) -> list[dict]:
        """Per-marker records of the last evaluation (raw window, validity,
        reject reason) — for the session log."""
        return list(self._records)

    def get_epochs_in_order(self) -> list[tuple[np.ndarray, bool]]:
        """Clean epochs (filtered, baseline-corrected) with their target flag,
        in presentation order — the input for enrollment / classifier training."""
        return list(self._ordered)

    def get_erp_data(self) -> dict:
        """
        Returns time axis and averaged ERPs for live plotting in the UI.
        """
        t = np.linspace(0, EPOCH_DURATION_S * 1000, EPOCH_SAMPLES)  # ms
        target_avg    = self._averager.target_average()
        nontarget_avg = self._averager.nontarget_average()
        target_sem    = self._averager.target_sem()

        def _p300_series(avg):
            if avg is None:
                return np.zeros(EPOCH_SAMPLES)
            return avg[:, P300_CHANNELS].mean(axis=1)

        return {
            "t_ms":          t.tolist(),
            "target":        _p300_series(target_avg).tolist(),
            "nontarget":     _p300_series(nontarget_avg).tolist(),
            "target_sem":    (_p300_series(target_sem).tolist() if target_sem is not None
                              else np.zeros(EPOCH_SAMPLES).tolist()),
            "p300_onset_ms": P300_ONSET_S  * 1000,
            "p300_offset_ms": P300_OFFSET_S * 1000,
            "n_target":      self._averager.n_target,
            "n_nontarget":   self._averager.n_nontarget,
        }
