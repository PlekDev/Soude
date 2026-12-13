#!/usr/bin/env python3
"""
tools/measure_sync.py — sincronía estímulo–señal para la sesión técnica
(docs/PlanAnalisis.md §9.5).  No es una sesión del estudio.

    # 1) tiempos, sin persona (casco encendido sobre la mesa, o el simulador)
    python tools/measure_sync.py --mock
    python tools/measure_sync.py                       # UNICORN_SERIAL del .env

    # 2) potencial visual con una persona del equipo (casco puesto)
    python tools/measure_sync.py --vep --fullscreen

Tiempos: calendario de estímulos frente al SOA, marca → fin del pintado,
alineación de cada marcador con el reloj de muestras (jitter), tasa efectiva y
muestras perdidas (contador del Unicorn).  VEP: destellos blancos de 100 ms con
intervalo aleatorio; latencia del pico occipital (PO7/Oz/PO8) del promedio.
Con el simulador, el modo --vep valida la cadena de análisis con el P300
sintético inyectado (pico esperado ≈ 350 ms: use --vep-window 0.25 0.5).

Salida: logs/sync/<fecha>_<modo>/ con report.md, result.json y sync.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock import sync  # noqa: E402
from neurolock.hardware import SAMPLE_RATE  # noqa: E402
from neurolock.devices import MockUnicorn  # noqa: E402
from neurolock.brain_engine import BrainEngine  # noqa: E402
from neurolock.data_logger import LOG_DIR  # noqa: E402
from neurolock.quality import RATE_TOL, SYNC_TOL_S  # noqa: E402
from neurolock.stimulus_runner import BLANK_S, SOA_S, _precise_wait_until  # noqa: E402

FLASH_ID = 0


def schedule(n: int, vep: bool, seed: int) -> list[tuple[float, float]]:
    """(onset, duration) en s desde el inicio."""
    rng = random.Random(seed)
    out, t = [], 1.0
    for _ in range(n):
        if vep:
            out.append((t, 0.1))
            t += 0.1 + rng.uniform(0.5, 0.8)       # random ISI: no steady-state rhythm
        else:
            out.append((t, SOA_S))
            t += SOA_S + BLANK_S
    return out


def run(engine: BrainEngine, plan, show, blank) -> list:
    """Bucle de estímulos (como StimulusRunner): pedir pintado, marcar."""
    markers = []
    t0 = time.perf_counter()
    for onset, dur in plan:
        _precise_wait_until(t0 + onset)
        show(len(markers))
        markers.append(engine.mark_stimulus(FLASH_ID))
        _precise_wait_until(t0 + onset + dur)
        blank()
    return markers


def run_with_display(engine, plan, fullscreen: bool) -> tuple[list, dict]:
    from PyQt6.QtCore import QObject, Qt, pyqtSignal
    from PyQt6.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication(sys.argv)

    class Win(QWidget):
        def __init__(self):
            super().__init__()
            self.on = False
            self.painted: dict[int, float] = {}
            self.setWindowTitle("Soude — sync measurement")
            self.setStyleSheet("background: black;")
            self.resize(800, 600)

        def paintEvent(self, _):
            from PyQt6.QtGui import QColor, QPainter
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("white" if self.on else "black"))
            p.end()

        def flash(self, i: int):
            self.on = True
            self.repaint()                       # same as the app: synchronous repaint
            self.painted[i] = time.perf_counter()

        def dark(self):
            self.on = False
            self.repaint()

        def keyPressEvent(self, e):
            if e.key() == Qt.Key.Key_Escape:
                self.close()

    class Bridge(QObject):
        show = pyqtSignal(int)
        blank = pyqtSignal()
        done = pyqtSignal()

    win, br = Win(), Bridge()
    br.show.connect(win.flash)
    br.blank.connect(win.dark)
    br.done.connect(win.close)
    win.showFullScreen() if fullscreen else win.show()
    out: dict = {}

    def worker():
        time.sleep(1.0)
        out["markers"] = run(engine, plan, br.show.emit, br.blank.emit)
        time.sleep(0.8)                          # let the last epoch arrive
        br.done.emit()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    app.exec()
    th.join(timeout=5)
    return out.get("markers", []), win.painted


def analyse(engine: BrainEngine, markers, painted: dict, vep: bool, plan,
            vep_window, out: Path) -> dict:
    bidx = [m.buffer_index for m in markers]
    ts = [m.timestamp for m in markers]
    arrivals = engine.arrivals()
    clock = sync.fit_sample_clock(arrivals)
    res: dict = {"mode": "vep" if vep else "timing", "n_stimuli": len(markers),
                 "device": type(engine._device).__name__,
                 "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    if not vep:
        res["schedule"] = sync.soa_stats(ts, SOA_S + BLANK_S)
    res["paint_delay"] = sync.delay_stats(
        [painted[i] - ts[i] for i in range(len(ts)) if i in painted])
    res["clock"] = clock
    if clock:
        res["marker_alignment"] = sync.marker_alignment(bidx, ts, clock)
        recv = [m.received_index for m in markers if m.received_index is not None]
        if len(recv) == len(markers):
            # old assignment (samples received so far), for comparison
            res["received_alignment"] = sync.marker_alignment(recv, ts, clock)
    from neurolock.brain_engine import MARKER_ASSIGNMENT
    res["marker_assignment"] = MARKER_ASSIGNMENT
    res["lost_samples"] = engine.lost_samples
    res["counter_available"] = engine._last_counter is not None   # else losses are invisible
    eeg = None
    if markers:
        first = max(0, bidx[0] - SAMPLE_RATE)
        n = min(engine.buffer.total_written - first, bidx[-1] + SAMPLE_RATE - first)
        eeg = engine.buffer.read_eeg_from(first, n)
        if vep and eeg is not None:
            kw = {"window_s": tuple(vep_window)} if vep_window else {}
            res["vep"] = sync.vep_latency(eeg, first, bidx, **kw)
    np.savez_compressed(out / "sync.npz", buffer_index=np.array(bidx), timestamp=np.array(ts),
                        arrivals=np.array(arrivals, float),
                        eeg=eeg if eeg is not None else np.zeros((0, 8)),
                        eeg_first_index=bidx[0] - SAMPLE_RATE if markers else 0)
    return res


def verdicts(res: dict) -> list[str]:
    """Comparación con las tolerancias de la compuerta (provisionales)."""
    v = []
    clk = res.get("clock")
    if clk:
        dev = abs(clk["fs_hz"] / SAMPLE_RATE - 1)
        v.append(f"{'OK ' if dev <= RATE_TOL else 'FAIL'} effective rate {clk['fs_hz']:.2f} Hz "
                 f"(tolerance {100 * RATE_TOL:.0f} %)")
    ma = res.get("marker_alignment")
    if ma:
        ra = res.get("received_alignment")
        if ra:
            v.append(f"     received-count assignment (block-quantized, for comparison): max "
                     f"deviation {ra['max_abs_dev_ms']:.1f} ms, sd {ra['sd_ms']:.1f} ms")
        dev = ma["max_abs_dev_ms"]
        v.append(f"{'OK ' if dev <= SYNC_TOL_S * 1e3 else 'FAIL'} marker alignment "
                 f"({res.get('marker_assignment')}; same clock, so not an independent check — "
                 f"the VEP is): max deviation "
                 f"{dev:.1f} ms, sd {ma['sd_ms']:.1f} ms, range {ma['max_ms'] - ma['min_ms']:.1f} ms "
                 f"(gate tolerance {SYNC_TOL_S * 1e3:.0f} ms on the max deviation)")
    pd = res.get("paint_delay", {})
    if pd.get("n"):
        v.append(f"{'OK ' if pd['p95_ms'] <= SYNC_TOL_S * 1e3 else 'WARN'} mark → paint "
                 f"p95 {pd['p95_ms']:.1f} ms (lower bound of display delay)")
    if res.get("counter_available"):
        v.append(f"{'OK ' if res['lost_samples'] == 0 else 'WARN'} samples lost in transmission: "
                 f"{res['lost_samples']}")
    else:
        v.append("N/A  this source gives no sample counter: lost samples cannot be detected")
    vep = res.get("vep")
    if vep and vep.get("evaluated"):
        v.append(f"{'OK ' if vep['split_half_diff_ms'] <= SYNC_TOL_S * 1e3 else 'WARN'} VEP peak "
                 f"{vep['latency_ms']:.0f} ms (SNR {vep['snr']:.1f}), split-half difference "
                 f"{vep['split_half_diff_ms']:.0f} ms")
    return v


def report(res: dict, out: Path) -> str:
    L = [f"# Sync measurement — {res['mode']} ({res['device']}, {res['created_at']})", "",
         f"Stimuli: {res['n_stimuli']}", "", "## Verdicts", ""]
    L += [f"- {x}" for x in verdicts(res)]
    L += ["", "## Details", "", "```json",
          json.dumps({k: v for k, v in res.items() if k != "vep"}, indent=2), "```"]
    if res.get("vep"):
        vp = {k: v for k, v in res["vep"].items() if k not in ("times_s", "average_uv")}
        L += ["", "VEP:", "```json", json.dumps(vp, indent=2), "```",
              "", "A physiological flash VEP peaks around 100 ms (varies between people). "
              "A much later peak means extra delay in the chain (display, transmission); a "
              "large split-half difference means jitter."]
    L += ["", "Not measured: the monitor's own input lag and refresh (needs a photodiode) "
          "and a constant transmission latency (invisible to packet timing; the VEP bounds it)."]
    text = "\n".join(L) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    (out / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--mock", action="store_true", help="simulator instead of the headset")
    ap.add_argument("--vep", action="store_true", help="flash VEP with a person wearing the headset")
    ap.add_argument("--n", type=int, default=None, help="stimuli (default 100; 150 with --vep)")
    ap.add_argument("--no-display", action="store_true",
                    help="no window (acquisition timing only; display delay not measured)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--vep-window", type=float, nargs=2, metavar=("FROM_S", "TO_S"),
                    help="peak search window (default 0.06 0.20)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=LOG_DIR / "sync")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    serial = "" if a.mock else os.environ.get("UNICORN_SERIAL", "").strip()
    engine = BrainEngine(serial=serial) if serial else BrainEngine(device=MockUnicorn())
    if not serial and not a.mock:
        print("Aviso: UNICORN_SERIAL vacío — usando el simulador.")
    n = a.n or (150 if a.vep else 100)
    plan = schedule(n, a.vep, a.seed)
    out = a.out / f"{datetime.now():%Y%m%d_%H%M%S}_{'vep' if a.vep else 'timing'}"
    out.mkdir(parents=True, exist_ok=True)
    if a.vep:
        engine.set_targets([FLASH_ID])           # simulator: synthetic response to each flash
    engine.start()
    try:
        if not engine.wait_for_signal():
            print("ERROR: no EEG signal.", file=sys.stderr)
            return 1
        print(f"{n} stimuli (~{plan[-1][0] + 2:.0f} s)…")
        if a.no_display:
            markers = run(engine, plan, lambda i: None, lambda: None)
            time.sleep(0.8)
            painted = {}
        else:
            markers, painted = run_with_display(engine, plan, a.fullscreen)
        res = analyse(engine, markers, painted, a.vep, plan, a.vep_window, out)
    finally:
        engine.stop()
    print(report(res, out).split("## Details")[0])
    print(f"Saved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
