"""
tests/test_pipeline.py — Soude Signal Pipeline Validator

Corre SIN casco (MockUnicorn) y valida el pipeline completo de punta a punta.

    pytest                          # forma recomendada
    python tests/test_pipeline.py   # tambien funciona como script
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)

from neurolock.hardware import N_CHANNELS, P300_CHANNELS, SAMPLE_RATE, UnicornDataPacket
from neurolock.devices import MockUnicorn
from neurolock.brain_engine import BrainEngine, BUFFER_SAMPLES, RingBuffer
from neurolock.filters import build_bandpass_sos, build_notch_sos
from neurolock.signal_processing import (
    AuthenticationPipeline,
    BASELINE_SAMPLES,
    OnlineFilter,
    filter_epoch,
    EPOCH_DURATION_S,
    EPOCH_SAMPLES,
)
from neurolock.stimulus_runner import StimulusRunner, ParadigmConfig
from neurolock.data_logger import SessionLogger
from neurolock.signal_quality import ImpedanceChecker


# ─────────────────────────────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'-' * 60}")
    print(f"  {title}")
    print(f"{'-' * 60}")


def ok(msg: str):
    print(f"  [OK] {msg}")


# ─────────────────────────────────────────────────────────────────────────────

def test_ring_buffer():
    section("1 - Ring Buffer")

    rb = RingBuffer()
    
    # Crear un paquete de prueba estructurado
    chunk_eeg = np.random.randn(100, N_CHANNELS)
    packet = UnicornDataPacket(
        eeg=chunk_eeg,
        accelerometer=np.zeros((100, 3)),
        gyroscope=np.zeros((100, 3)),
        battery=np.full(100, 100.0)
    )
    
    rb.write_packet(packet)
    assert rb.total_written == 100
    ok("write_packet 100 samples, total_written == 100")

    readback = rb.read_from(0, 100)
    assert readback is not None
    assert np.allclose(readback.eeg, chunk_eeg)
    ok("read_from(0,100) matches written data")

    # Write enough to wrap
    big_eeg = np.random.randn(BUFFER_SAMPLES, N_CHANNELS)
    big_packet = UnicornDataPacket(
        eeg=big_eeg,
        accelerometer=np.zeros((BUFFER_SAMPLES, 3)),
        gyroscope=np.zeros((BUFFER_SAMPLES, 3)),
        battery=np.full(BUFFER_SAMPLES, 100.0)
    )
    rb.write_packet(big_packet)
    assert rb.total_written == 100 + BUFFER_SAMPLES
    ok("wrap-around write succeeds")

    # Reading data older than buffer should return None
    assert rb.read_from(0, 10) is None
    ok("read_from on expired index returns None")


def test_filters():
    section("2 - Filters")

    bp_sos = build_bandpass_sos(1.0, 10.0, order=4)
    assert bp_sos.shape[1] == 6
    ok("bandpass SOS shape correct")

    notch_sos = build_notch_sos(60.0)
    assert notch_sos.ndim == 2
    ok("notch SOS constructed")

    t = np.linspace(0, 1.0, SAMPLE_RATE)
    sig_10hz = 10.0 * np.sin(2 * np.pi * 10 * t)
    sig_60hz = 10.0 * np.sin(2 * np.pi * 60 * t)

    # 60 Hz (ruido de linea) debe quedar practicamente eliminado
    sixty = sig_60hz[:, np.newaxis].repeat(N_CHANNELS, axis=1)
    atten_60 = float(np.var(filter_epoch(sixty)[:, 0]) / np.var(sig_60hz))
    assert atten_60 < 0.01, f"60 Hz apenas atenuado: x{atten_60:.4f}"
    ok(f"60 Hz attenuated to {atten_60 * 100:.2f}% of input power")

    # 10 Hz (borde de la banda P300) debe sobrevivir razonablemente
    ten = sig_10hz[:, np.newaxis].repeat(N_CHANNELS, axis=1)
    surv_10 = float(np.var(filter_epoch(ten)[:, 0]) / np.var(sig_10hz))
    assert surv_10 > 0.1, f"10 Hz sobre-atenuado: x{surv_10:.4f}"
    ok(f"10 Hz survives with {surv_10 * 100:.1f}% of input power")

    filt = OnlineFilter()
    chunk = np.random.randn(4, N_CHANNELS)
    assert filt.process(chunk).shape == chunk.shape
    ok("OnlineFilter.process preserves shape")


def test_mock_unicorn_p300():
    section("3 - MockUnicorn P300 injection")
    mock = MockUnicorn()
    mock.open()

    baseline_packet = mock.get_data(SAMPLE_RATE)
    baseline_mean = float(np.mean(baseline_packet.eeg[:, P300_CHANNELS[0]]))

    mock.notify_target()
    injected_packet = mock.get_data(SAMPLE_RATE)
    peak = float(np.max(injected_packet.eeg[:, P300_CHANNELS[0]]))

    assert peak > baseline_mean + 2.0, (
        f"Expected P300 peak > baseline+2uV, got peak={peak:.2f}, base={baseline_mean:.2f}"
    )
    ok(f"P300 peak detected: {peak:.2f} uV (baseline mean {baseline_mean:.2f} uV)")
    mock.close()


def test_mock_p300_aligned_to_marker():
    """The simulated P300 must peak at its latency after its own marker, and labelling
    markers afterwards (what the app does at the end) must not inject more."""
    section("3b - MockUnicorn P300 aligned to markers")
    engine = BrainEngine(device=MockUnicorn(p300_amplitude_uv=10.0, noise_scale=0.0))
    engine.start()
    try:
        engine.set_targets([5])
        time.sleep(0.3)
        nontarget = engine.mark_stimulus(9)
        time.sleep(0.6)
        target = engine.mark_stimulus(5)
        time.sleep(1.0)

        ep_t = engine.buffer.read_eeg_from(target.buffer_index, EPOCH_SAMPLES)
        ep_nt = engine.buffer.read_eeg_from(nontarget.buffer_index, int(0.5 * SAMPLE_RATE))
        cz = P300_CHANNELS[0]
        assert int(np.argmax(ep_t[:, cz])) == MockUnicorn._P300_LATENCY_SAMPLES
        assert ep_t[:, cz].max() == pytest.approx(10.0, rel=1e-6)
        assert np.abs(ep_nt).max() < 1e-9          # no P300 for the non-target
        ok("P300 peaks exactly at its latency after the target marker")

        end_before = engine.buffer.total_written
        engine.set_targets([5])                    # app relabels after the run
        time.sleep(0.6)
        tail = engine.buffer.read_eeg_from(end_before, engine.buffer.total_written - end_before)
        assert np.abs(tail).max() < 1e-9
        ok("Relabelling markers afterwards injects nothing")
    finally:
        engine.stop()


def test_full_pipeline():
    section("4 - Full Authentication Pipeline (Mock)")

    PASSWORD_IDS = [3, 11, 17]

    # Amplitud alta y ruido reducido para que la deteccion no dependa de la
    # alineacion (no determinista, por hilos) entre ruido rosa y marcadores:
    # esto valida el PIPELINE, no la sensibilidad al SNR.
    engine = BrainEngine(device=MockUnicorn(p300_amplitude_uv=20.0, noise_scale=2.0))
    engine.start()
    try:
        pipeline = AuthenticationPipeline(engine, target_ids=PASSWORD_IDS)

        completed_event = [False]

        def on_show(image_id: int, is_target: bool):
            # Nada que hacer: BrainEngine.mark_stimulus avisa al simulador
            # (mismo camino que la app).
            pass

        def on_complete(events):
            completed_event[0] = True

        cfg = ParadigmConfig(
            total_images=20,
            n_targets=len(PASSWORD_IDS),
            target_repeats=5,
            nontarget_repeats=1,
            randomize=False,
        )
        runner = StimulusRunner(engine, cfg)
        runner.set_password_ids(PASSWORD_IDS)
        runner.set_callbacks(on_show=on_show, on_blank=lambda: None, on_complete=on_complete)
        ok("StimulusRunner configured")

        runner.run_async()
        assert runner.wait_for_completion(), "Paradigm did not complete in time"
        assert completed_event[0]
        ok(f"Paradigm completed in ~{runner.total_duration_s:.1f} s")

        # Wait for the last epoch's post-stimulus samples to land in the buffer
        time.sleep(EPOCH_DURATION_S + 0.1)

        result = pipeline.evaluate()
        ok(f"Auth evaluated: granted={result.granted}  "
           f"delta={result.delta_uv:.2f} uV  SNR={result.snr_db:.1f} dB")
        ok(f"Message: {result.message}")

        # Con P300 inyectado el sistema DEBE conceder acceso (delta positivo)
        assert result.granted, f"Mock P300 should be granted: {result.message}"
        assert result.delta_uv > 0, "delta must be positive for a genuine P300"
        assert result.n_target >= 5 and result.n_nontarget >= 5
        assert result.method == "baseline" and result.decision == "ACCEPT"

        # Live session → session log → reanalysis from the files alone gives
        # the same decision (criterion of the session schema).
        import tempfile
        from pathlib import Path
        from neurolock.session_schema import reanalyze
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLogger("TEST", 1, "genuine", log_dir=Path(tmp))
            log.save(pipeline, cfg, engine=engine, result=result)
            again = reanalyze(log.session_dir)
            # Layout logs/<subject>/S<n>/<date>_<type>/ + index.csv
            rel = log.session_dir.relative_to(tmp)
            assert rel.parts[:2] == ("TEST", "S1") and rel.name.endswith("_genuine")
            index = (Path(tmp) / "index.csv").read_text().splitlines()
            assert len(index) == 2 and rel.as_posix() in index[1]
            # Continuous signal shares the marker sample index: the stored
            # window of every stimulus is a slice of it.
            import csv as _csv
            from neurolock.session_schema import load_continuous, load_session
            cont = load_continuous(log.session_dir)
            _, rows, raws = load_session(log.session_dir)
            assert cont["eeg"].shape[1] == 8 and cont["accelerometer"].shape[1] == 3
            for i in (0, len(rows) // 2):
                if i in raws:
                    k = int(rows[i]["buffer_index"]) - BASELINE_SAMPLES - cont["first_sample_index"]
                    assert np.array_equal(cont["eeg"][k:k + len(raws[i])], raws[i])
            with open(log.session_dir / "eeg.csv") as f:
                table = list(_csv.DictReader(f))
            assert len(table) == len(cont["eeg"])
            assert sum(1 for r in table if r["stimulus"]) == len(rows)
        assert again.decision == result.decision
        assert again.delta_uv == result.delta_uv and again.n_target == result.n_target
        ok("Live session reanalysed from its log: identical result")

        # Ruta probabilística (LDA + SPRT).  Entrenar y evaluar con la MISMA
        # sesión solo valida el cableado, no el rendimiento.
        from neurolock.decision import EpochClassifier
        ordered = pipeline.get_epochs_in_order()
        clf = EpochClassifier().fit([e for e, _ in ordered], [t for _, t in ordered])
        sprt_pipeline = AuthenticationPipeline(engine, target_ids=PASSWORD_IDS, classifier=clf)
        sprt_result = sprt_pipeline.evaluate()
        ok(f"SPRT: {sprt_result.message}")
        assert sprt_result.method == "sprt"
        assert sprt_result.decision == "ACCEPT" and sprt_result.granted
        assert sprt_result.log_lr is not None and sprt_result.n_evidence_epochs > 0

        # Con plantilla biométrica (K + B).  La sesión se parte en dos
        # "bloques" de enrolamiento alternando épocas (randomize=False agrupa
        # los targets): de nuevo, solo valida el cableado.
        from neurolock.biometrics import EnrollmentBlock, enroll
        report = enroll([EnrollmentBlock(ordered[0::2]), EnrollmentBlock(ordered[1::2])],
                        "TEST", PASSWORD_IDS)
        tpl_result = AuthenticationPipeline(engine, template=report.template).evaluate()
        ok(f"K+B: {tpl_result.message}")
        assert tpl_result.method == "sprt+template(advisory)"   # default: B does not veto
        assert tpl_result.b_score is not None and tpl_result.decision == "ACCEPT"
    finally:
        engine.stop()


def test_data_logger():
    section("5 - Signal quality heuristic")
    # The session logger and its schema are tested in tests/test_session_schema.py
    checker = ImpedanceChecker()
    snap = np.random.randn(BUFFER_SAMPLES, N_CHANNELS) * 8
    report = checker.check(snap)
    assert len(report) == N_CHANNELS
    ok(f"Impedance check: {[(r['name'], r['status']) for r in report]}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        test_ring_buffer()
        test_filters()
        test_mock_unicorn_p300()
        test_full_pipeline()
        test_data_logger()
        section("SUMMARY")
        print("\n  All tests passed.\n")
    except AssertionError as e:
        print(f"\n  FATAL: {e}")
        raise SystemExit(1)