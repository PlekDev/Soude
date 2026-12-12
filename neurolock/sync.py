"""
sync.py — análisis de sincronía estímulo–señal (tools/measure_sync.py).

Cadena de tiempos de un estímulo:

    pantalla ──(retraso de pantalla)── marcador ──(asignación)── muestra
    · el marcador se pone justo después de pedir el pintado (StimulusRunner);
    · su buffer_index es el total de muestras recibidas en ese instante, que
      va detrás del tiempo real por el bloque de lectura (4 muestras) y por la
      transmisión.

Qué se mide y qué no:

    soa_stats          regularidad del calendario (marcas sucesivas vs SOA)
    paint_delay        marca → fin del pintado en la ventana Qt (cota
                       inferior del retraso de pantalla: no incluye el
                       refresco ni el retardo del monitor)
    marker_alignment   error de buffer_index frente al reloj de muestras
                       estimado con las llegadas de paquetes: jitter
                       (desviación) y desfase relativo.  Una latencia de
                       transmisión CONSTANTE no es observable así.
    vep_latency        con una persona: latencia del potencial visual ante
                       destellos en canales occipitales.  Mide TODA la cadena
                       (pantalla + transmisión + asignación) contra una
                       referencia fisiológica (~100 ms, variable entre
                       personas): detecta desfases grandes y jitter, no da
                       una calibración exacta.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from neurolock.brain_engine import CHANNEL_NAMES, SAMPLE_RATE


def soa_stats(timestamps: Sequence[float], nominal_s: float) -> dict:
    """Intervalos entre marcas sucesivas frente al SOA nominal (ms)."""
    t = np.asarray(timestamps, float)
    if len(t) < 2:
        return {"n": int(len(t))}
    d = (np.diff(t) - nominal_s) * 1e3
    return {"n": int(len(d)), "mean_error_ms": float(d.mean()), "sd_ms": float(d.std()),
            "max_abs_ms": float(np.abs(d).max())}


def delay_stats(delays_s: Sequence[float]) -> dict:
    d = np.asarray([x for x in delays_s if x is not None and np.isfinite(x)], float) * 1e3
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "mean_ms": float(d.mean()), "sd_ms": float(d.std()),
            "p95_ms": float(np.percentile(d, 95)), "max_ms": float(d.max())}


def fit_sample_clock(arrivals: Sequence[tuple[float, int]], envelope_q: float = 5.0
                     ) -> Optional[dict]:
    """Reloj de muestras a partir de las llegadas (t, total escrito).

    Cada paquete llega con cierto retraso variable; la envolvente inferior
    (paquetes que llegaron con el menor retraso) aproxima t = a + k / fs.
    Pendiente por mínimos cuadrados; ordenada desplazada al percentil
    ``envelope_q`` de los residuos.  Devuelve fs estimada, a, y el jitter
    de llegada (desviación de los residuos)."""
    if len(arrivals) < 20:
        return None
    t = np.array([a[0] for a in arrivals], float)
    k = np.array([a[1] for a in arrivals], float)
    slope, icpt = np.polyfit(k, t, 1)
    resid = t - (slope * k + icpt)
    a = icpt + np.percentile(resid, envelope_q)
    return {"fs_hz": float(1 / slope) if slope > 0 else 0.0, "slope": float(slope),
            "intercept": float(a), "arrival_jitter_ms": float(1e3 * resid.std()),
            "n_packets": int(len(t))}


def marker_alignment(buffer_index: Sequence[int], timestamp: Sequence[float],
                     clock: dict) -> dict:
    """Error de cada marcador: buffer_index − muestra que correspondía a su
    instante según el reloj estimado.  Negativo = el marcador apunta a una
    muestra anterior al estímulo (va detrás).  En ms."""
    b = np.asarray(buffer_index, float)
    t = np.asarray(timestamp, float)
    k_hat = (t - clock["intercept"]) / clock["slope"]
    err = (b - k_hat) / SAMPLE_RATE * 1e3
    dev = err - err.mean()
    return {"n": int(len(err)), "mean_ms": float(err.mean()), "sd_ms": float(err.std()),
            "min_ms": float(err.min()), "max_ms": float(err.max()),
            # same quantity the quality gate bounds (max |residual| around the fit)
            "max_abs_dev_ms": float(np.abs(dev).max())}


def _bandpass(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [lo, hi], btype="band", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def vep_latency(eeg: np.ndarray, first_index: int, onsets: Sequence[int],
                channels: Sequence[str] = ("PO7", "Oz", "PO8"),
                window_s: tuple[float, float] = (0.06, 0.20),
                band: tuple[float, float] = (1.0, 30.0),
                pre_s: float = 0.1, post_s: float = 0.5) -> dict:
    """Latencia del pico positivo del promedio de destellos.

    eeg: señal continua (n, 8) µV cuyo índice 0 es la muestra ``first_index``
    del búfer; onsets: buffer_index de cada destello.  Devuelve la latencia
    del pico en ``window_s``, su amplitud, la diferencia de latencia entre
    mitades (pares/impares: estabilidad) y la onda promedio."""
    ch = [CHANNEL_NAMES.index(c) for c in channels]
    x = _bandpass(np.asarray(eeg, float), *band)[:, ch].mean(axis=1)
    pre, post = int(pre_s * SAMPLE_RATE), int(post_s * SAMPLE_RATE)
    ep = []
    for o in onsets:
        i = int(o) - first_index
        if i - pre >= 0 and i + post <= len(x):
            seg = x[i - pre:i + post]
            ep.append(seg - seg[:pre].mean())
    if len(ep) < 10:
        return {"n": len(ep), "evaluated": False}
    ep = np.array(ep)
    times = (np.arange(-pre, post)) / SAMPLE_RATE
    w = (times >= window_s[0]) & (times <= window_s[1])

    def peak(avg):
        j = np.argmax(np.where(w, avg, -np.inf))
        return float(times[j]), float(avg[j])

    avg = ep.mean(axis=0)
    lat, amp = peak(avg)
    lat_odd, _ = peak(ep[1::2].mean(axis=0))
    lat_even, _ = peak(ep[0::2].mean(axis=0))
    noise = float(ep[:, :pre].std() / np.sqrt(len(ep)))
    return {"n": int(len(ep)), "evaluated": True, "latency_ms": 1e3 * lat,
            "amplitude_uv": amp, "snr": amp / noise if noise > 0 else float("inf"),
            "split_half_diff_ms": 1e3 * abs(lat_odd - lat_even),
            "times_s": times.tolist(), "average_uv": avg.tolist()}
