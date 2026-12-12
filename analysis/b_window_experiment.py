"""
analysis/b_window_experiment.py — ¿en qué features debe calcularse B?

Experimento offline con el ruido de MockUnicorn y el filtrado/corrección de
línea base reales del pipeline.  Dos usuarios sintéticos con P300 de
distinta latencia y topografía: plantilla con 3 bloques del usuario A,
comparada con un bloque retenido de A (legítimo) y uno de B (impostor que
conoce la contraseña).  Resultado citado en neurolock/biometrics.py.

    python analysis/b_window_experiment.py [amplitud_uV]   # por defecto 8

Ojo: el impostor está construido a mano; con EEG real la separación puede
ser menor.  Sirve para comparar variantes de B, no para estimar el FAR.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import logging; logging.disable(logging.CRITICAL)
import numpy as np
from neurolock.brain_engine import MockUnicorn, SAMPLE_RATE, P300_CHANNELS
from neurolock.signal_processing import filter_epoch, baseline_correct, is_artifact, EPOCH_SAMPLES, BASELINE_SAMPLES
from neurolock.decision import extract_features, FEATURE_WINDOW_SAMPLES

def compare(a, b):
    # Pearson directo sobre el subconjunto ya enmascarado (sin la máscara de B).
    a = a - a.mean(); b = b - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 1e-12 else 0.0

SOA = int(0.575 * SAMPLE_RATE)
n_win = EPOCH_SAMPLES // FEATURE_WINDOW_SAMPLES
win_idx = np.arange(n_win)
# windows whose span lies within 250–500 ms
w_lo, w_hi = int(0.25*SAMPLE_RATE)//FEATURE_WINDOW_SAMPLES, int(0.5*SAMPLE_RATE)//FEATURE_WINDOW_SAMPLES
def mask(windows, chans):
    m = np.zeros((n_win, 8), bool); m[np.ix_(windows, chans)] = True; return m.ravel()
MASKS = {
  "full (16x8)": np.ones(n_win*8, bool),
  "250-500ms, all ch": mask(range(w_lo, w_hi+1), range(8)),
  "250-500ms, Cz/Pz/Oz": mask(range(w_lo, w_hi+1), P300_CHANNELS),
  "0-800ms, Cz/Pz/Oz": mask(range(n_win), P300_CHANNELS),
}
USERS = {
  "A": dict(lat=0.33, topo=np.array([.2,.3,1,.3,.9,.4,.6,.4])),
  "B": dict(lat=0.42, topo=np.array([.5,.4,.6,.4,1,.6,.9,.6])),   # informed impostor: also central-parietal
}
def block(rng, user, amp, seed):
    m = MockUnicorn(p300_amplitude_uv=0.0); m._rng = np.random.default_rng(seed); m._t0 = -1e9
    order = [True]*15 + [False]*85; rng.shuffle(order)
    n = BASELINE_SAMPLES + SOA*len(order) + EPOCH_SAMPLES + 50
    eeg = m.get_data(n).eeg.copy()
    t = np.arange(EPOCH_SAMPLES)
    bump = amp*np.exp(-0.5*((t - user["lat"]*SAMPLE_RATE)/MockUnicorn._P300_SIGMA_SAMPLES)**2)
    out = []
    for i, is_t in enumerate(order):
        s = BASELINE_SAMPLES + i*SOA
        if is_t: eeg[s:s+EPOCH_SAMPLES] += bump[:,None]*user["topo"]
    for i, is_t in enumerate(order):
        s = BASELINE_SAMPLES + i*SOA
        raw = eeg[s-BASELINE_SAMPLES:s+EPOCH_SAMPLES]
        ep = baseline_correct(filter_epoch(raw), BASELINE_SAMPLES)[BASELINE_SAMPLES:]
        if not is_artifact(ep): out.append((ep, is_t))
    return out
def diff(epochs):
    t=[extract_features(e) for e,f in epochs if f]; n=[extract_features(e) for e,f in epochs if not f]
    return np.mean(t,0)-np.mean(n,0)
amp = float(sys.argv[1]) if len(sys.argv)>1 else 8.0
rng = np.random.default_rng(0)
seed = 100
res = {k: {"gen": [], "imp": []} for k in MASKS}
for rep in range(10):
    A = [block(rng, USERS["A"], amp, seed+i) for i in range(4)]; seed += 4
    Bs = block(rng, USERS["B"], amp, seed); seed += 1
    tpl = np.mean([diff(b) for b in A[:3]], 0)   # template from 3 blocks
    gA, gB = diff(A[3]), diff(Bs)
    for k, m in MASKS.items():
        res[k]["gen"].append(compare(gA[m], tpl[m])); res[k]["imp"].append(compare(gB[m], tpl[m]))
print(f"P300 amplitude {amp} µV, 10 repetitions (template 3 blocks, held-out genuine block vs informed impostor)")
for k, r in res.items():
    g, i = np.array(r["gen"]), np.array(r["imp"])
    print(f"  {k:22s} genuine {g.mean():.2f}±{g.std():.2f}  impostor {i.mean():.2f}±{i.std():.2f}  "
          f"genuine>impostor in {np.mean(g>i)*100:.0f}%")
