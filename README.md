# 🧠 Soude — Brainwave Password Manager

> **Your password is in your head. Literally.**

Soude is a **P300 ERP-based authentication system** that verifies users with their own brainwaves using the [g.tec Unicorn Hybrid Black](https://www.unicorn-bi.com/) EEG headset (8 channels, 250 Hz). No keyboard, no passphrase — a brief brain scan against a set of mentally-selected images authenticates the user.

Born at the **Br41n.IO Hackathon** (team SOUDE); now under active development toward congress-grade results.

---

## How it works

1. During enrollment the user privately selects **3 of 20 images** as their "mental password".
2. At login all 20 images flash in random order (**oddball paradigm**, 500 ms SOA + 75 ms blank, ~57.5 s, target rate 15%).
3. Each password image evokes a **P300** — an involuntary positive voltage deflection ~300 ms after a recognized, rare stimulus — strongest on **Cz, Pz, Oz**.
4. Epochs (800 ms post-stimulus) are band-passed 1–10 Hz + 60 Hz notch, baseline-corrected, artifact-rejected (>100 µV p-p) and averaged per class.
5. With an enrolled template, access is **granted** only if both factors pass (primary system **K + ID**):
   - **K** (knowledge): a shrinkage-LDA classifier's evidence that the password images evoked a P300, accumulated by an SPRT;
   - **ID** (identity): a second LDA, trained on the user's own target responses against those of other enrolled participants (background set), must score at or above the user's threshold. The score is normalized against other participants' enrollment responses and cut at a global level set for a 20 % false-accept target on enrollment data (stored in the background set).

   Without a template the app falls back to an amplitude rule (target-vs-non-target difference in 250–500 ms above a fixed threshold and 1.5× the pre-stimulus noise). A template enrolled without a background set (fewer than 5 other participants) decides with K only, and says so.

---

## Project structure

```text
Soude/
├── run.py                       # entry point:  python run.py
├── requirements.txt
├── .env.example                 # plantilla de configuración (copiar a .env)
├── neurolock/                   # paquete núcleo
│   ├── hardware.py              # Unicorn: 250 Hz, montaje de 8 canales, paquete de datos
│   ├── devices.py               # fuentes: RealUnicorn, FreeUnicorn (serie), LSLUnicorn, MockUnicorn
│   ├── brain_engine.py          # adquisición: búfer circular y marcadores sincronizados
│   ├── stimulus_runner.py       # paradigma oddball (tiempos, 20 imágenes, 100 estímulos)
│   ├── filters.py               # filtros SOS (P300 1–10 Hz, notch 60 Hz)
│   ├── signal_processing.py     # épocas, promediado, AuthenticationPipeline
│   ├── decision.py              # clasificador de época (LDA) + SPRT → K
│   ├── identity.py              # factor de identidad (K + ID) y conjunto de fondo cifrado
│   ├── biometrics.py            # enrolamiento, plantilla cifrada, similitud B
│   ├── enrollment.py            # un bloque de enrolamiento (app y CLI)
│   ├── quality.py               # compuerta de calidad de un bloque
│   ├── signal_quality.py        # calidad de contacto por varianza
│   ├── session_schema.py        # esquema de sesión: lectura, validación, reanálisis
│   ├── data_logger.py           # guarda cada bloque en logs/<sujeto>/S<n>/<bloque>/
│   ├── study.py                 # protocolo: plan por sesión, avance, incidencias
│   ├── sync.py                  # medidas de sincronía (tools/measure_sync.py)
│   ├── monitor_core.py          # fuentes local/LSL, calidad, espectro, ERP en vivo
│   └── ui/                      # app PyQt6
│       ├── app.py               # main()
│       ├── config.py            # configuración desde el .env
│       ├── main_window.py       # ventana principal y flujo de autenticación
│       ├── enrollment_flow.py   # enrolamiento biométrico (varios bloques)
│       ├── workers.py           # hilos de un bloque de estímulos
│       ├── screens/             # inicio, estímulos, resultado, elección de contraseña
│       ├── widgets.py, theme.py, stimuli.py
│       ├── monitor.py           # Signal Monitor (también solo: python -m neurolock.ui.monitor)
│       └── erp_viewer.py        # gráfica del ERP
├── analysis/
│   ├── run_study.py             # análisis completo en un comando (o ensayo con --simulate)
│   ├── evaluate.py              # S1 → S2/S3: FRR, FAR T1/T2, H1, H2, bootstrap
│   ├── figures.py               # figuras del artículo
│   ├── simulate_cohort.py       # cohorte simulada con el protocolo
│   ├── scenarios.py             # escenarios pesimistas y tamaño de muestra
│   ├── identity_experiment.py   # variantes del factor de identidad (§9.1 del plan)
│   └── calibrate_mock_noise.py  # escala de ruido del simulador desde EEG real
├── tools/
│   ├── study_console.py         # consola del experimentador
│   ├── enroll.py                # enrolamiento biométrico por consola
│   ├── build_background.py      # conjunto de fondo del factor de identidad
│   ├── measure_sync.py          # medición de sincronía (sesión técnica)
│   ├── debug_viewer/            # visor de sesiones grabadas: python tools/debug_viewer <sesión>
│   ├── lsl_sender.py            # emisor LSL (modo dos máquinas)
│   └── lsl_monitor.py           # monitor de consola (--source mock|lsl|real)
├── tests/                       # pytest (la interfaz, sin pantalla)
├── assets/                      # logo y fuentes (imágenes 00–19.png opcionales)
├── docs/                        # plan de análisis, protocolo, seguridad, diseño
├── data/                        # plantillas, fondo y datasets (fuera de git)
└── logs/                        # sesiones grabadas (fuera de git)
```

---

## Installation

```bash
git clone https://github.com/PlekDev/Soude.git
cd Soude
pip install -r requirements.txt
```

Python 3.10+. For real hardware, install the **g.tec Unicorn Suite** (Windows) — the `UnicornPy` SDK is not pip-installable; point `UNICORN_SDK_PATH` at it (see below).

---

## Running

### Simulator mode (no hardware)

```bash
python run.py
```

Without `UNICORN_SERIAL` the app uses `MockUnicorn` (synthetic pink-noise EEG with realistic injected P300s). Everything — enrollment, biometric enrollment, scan, logging — works.

### Real headset

Copy `.env.example` to `.env` and fill in:

```ini
UNICORN_SERIAL=UN-XXXX.XX.XX
UNICORN_SDK_PATH=C:\Program Files\gtec\Unicorn Suite\Hybrid Black\Unicorn Python\Lib
```

Gel all 8 electrodes, verify impedance in Unicorn Recorder (<10 kΩ), then `python run.py`.

### Two-machine mode (LSL over LAN)

The machine with the licensed dongle runs `python tools/lsl_sender.py` (or the main app — the engine always re-broadcasts as LSL stream `Unicorn_EEG`). The receiving machine sets `UNICORN_SERIAL=LSL` in its `.env` and runs `python run.py` normally.

### Signal Monitor (local or over LSL)

**SIGNAL MONITOR** in the app shows the headset like the Unicorn Suite does: filtered traces with a fixed µV scale, per-channel quality (OK / LINE / NOISY / FLAT), spectrum, and a live **ERP / P300** tab (target vs non-target, Cz/Pz/Oz) built from the stimulus markers while a scan runs.

To watch from a second machine, run the monitor on its own:

```bash
python -m neurolock.ui.monitor      # SCAN LSL → pick Unicorn_EEG (+ Soude_Markers) → CONNECT
```

The EEG is always broadcast as `Unicorn_EEG`. For the remote ERP, the machine running the scan must also set `SOUDE_LSL_MARKERS=1`. **This broadcasts which images are the password**, so use it only for testing on a trusted network.

**● REC** records the continuous signal of the connected source (local or LSL) with its markers, e.g. to check electrode placement or a resting baseline before a session. Type an optional label (`P01_rest`) and press REC; press STOP (or leave the monitor / change source) to save to `logs/monitor/<YYYYmmdd_HHMMSS>_<label>/`: `recording.npz` (8 EEG channels in µV, sample index, markers, LSL timestamps when the source is LSL), `eeg.csv` (the same as a table) and `meta.json` (source, duration, per-channel quality, lost samples). These recordings are not study sessions and the analysis tools ignore them. If the monitor falls behind the source buffer, missing samples are counted (`lost_samples`, `gaps`), never filled in.

### Environment switches

| Variable | Effect |
|---|---|
| `UNICORN_SERIAL` | empty = simulator · serial = real headset · `LSL` = network receiver |
| `UNICORN_SDK_PATH` | folder containing `UnicornPy` (real hardware only) |
| `SOUDE_DEBUG=1` | faulthandler + Qt debug logging |
| `SOUDE_TEMPLATE` / `SOUDE_TEMPLATE_KEY` | encrypted biometric template and its AES-256 key (see `tools/enroll.py` or the app's biometric enrollment) |
| `SOUDE_MARKER_ASSIGNMENT` | `arrival-clock` (default): each stimulus marker gets the sample due at its time, from the packet-arrival clock. `received`: samples received so far, quantized to the 4-sample read block (old behaviour). Recorded in `session.json` (`device.marker_assignment`); `markers.csv` keeps both indices |
| `SOUDE_BACKGROUND` | encrypted background set for the identity factor (default `data/background.bkg`; build it with `python tools/build_background.py` from the S1 sessions in `logs/`). Without it, new templates use K only |
| `SOUDE_ENROLL_BLOCKS` | biometric enrollment blocks in the app (min 3, default 5 as in the study protocol, `neurolock/study.py`) |
| `SOUDE_B_VETO=1` | the template similarity B can veto access. Default: off — B is a secondary analysis, computed and logged only; the identity factor is ID (K + ID) |
| `SOUDE_LSL_MARKERS=1` | also broadcast stimulus markers over LSL (reveals the password on the network) |

---

## Tests

```bash
pytest
```

Runs without hardware in ~40 s: ring buffer, filters (including real 60 Hz attenuation asserts), mock P300 injection, the full authentication pipeline (must GRANT on injected P300s, and its session log must reanalyse to the same result), decision (SPRT), biometric template, monitor and the session schema.

---

## Session logs

Each block — authentication **and** enrollment — is saved per participant and session (schema: `neurolock/session_schema.py`):

```
logs/
  index.csv                                  one row per block: subject, session, type, quality, decision, path
  P01/
    S1/20261212_101500_enrollment/ …
    S2/20261219_093000_genuine/ …
    S2/20261219_094500_impostor_naive/ …
```

Inside each block folder:

- `session.json` — `subject_id` (pseudonym), `session_number` (1–3), `block_type` (`enrollment` | `genuine` | `impostor_naive`), start/end time, software version (git commit + uncommitted-changes flag), device, paradigm and processing parameters, decision policy (SPRT α/β/clip, B veto), template id (sha256, not its content), quality gate report, decision with its K (SPRT) and B scores. Validated before writing.
- `markers.csv` — one row per stimulus: image, target, sample index, timestamp, valid, reject reason
- `epochs.npz` — the **raw** window of every stimulus including the 100 ms pre-stimulus baseline (`raw_<i>`, `pre_samples`): what reanalysis uses
- `continuous.npz` — the whole block as recorded, from 10 s before the first stimulus to the end of the last epoch: 8 EEG channels (µV), accelerometer, gyroscope, battery, and `first_sample_index` in the same sample index as `markers.csv`
- `eeg.csv` — the same 8 EEG channels as a table (`sample_index`, `time_s` from the first stimulus, `Fz … PO8`, `stimulus`, `is_target`), for a spreadsheet or quick plots
- `summary.txt` — human-readable summary

`find_sessions("logs", subject_id="P01", block_type="genuine")` and `load_continuous(dir)` are in `neurolock/session_schema.py`.

**Quality gate** (`neurolock/quality.py`, same rules live, in enrollment and offline): before any decision every block gets `OK`, `RETRY` (transient: > 50 % epochs rejected or < 5 valid epochs per class — the participant tries again) or `ABORT` (setup: a flat or persistently noisy channel, marker–sample misalignment > 20 ms, sampling rate off by > 1 %, missing stimuli — the experimenter fixes it). RETRY/ABORT carry no decision and count toward the failure-to-acquire rate; the report (per-channel σ, sync residual and estimated rate) goes into `session.json`, and `reassess(dir)` recomputes it. The 20 ms sync tolerance is provisional until the timing is measured with the headset (§5.4); a constant display→EEG latency needs a photodiode and is not detected here.

The experimenter sets subject, session and block type on the home screen (`impostor_naive` attempts use the *claimed* subject, i.e. the template being attacked, and the IMPOSTOR field records who actually sat the block as `impostor_id`, so impostors count as participants in the evaluation's bootstrap); `tools/enroll.py --session N` logs enrollment blocks. A session reanalyses from those files alone:

```python
from neurolock.session_schema import reanalyze, enrollment_block
from neurolock.biometrics import enroll
reanalyze("logs/<id>")                                         # baseline rule
tpl = enroll([enrollment_block(d) for d in s1_dirs], "P01", targets).template
reanalyze("logs/<id>", template=tpl)                           # K and B
```

`markers.csv` reveals the password images: `logs/` is sensitive and git-ignored. Inspect a session with `python tools/debug_viewer logs/<subject>/S<n>/<block>`.

---

## Sync measurement (technical session)

```bash
python tools/measure_sync.py                    # timing, no person needed (headset on, or --mock)
python tools/measure_sync.py --vep --fullscreen # flash VEP with a team member wearing the headset
```

Timing mode checks the stimulus schedule, mark → paint delay, each marker's alignment with the sample clock (estimated from packet arrivals), the effective rate and samples lost in transmission (Unicorn counter), against the quality-gate tolerances. VEP mode measures the whole chain (display + transmission + marker assignment) against the occipital flash response (~100 ms). With `--mock --vep --vep-window 0.25 0.5` it validates the analysis on the simulator's injected P300 (≈350 ms). Not measured: monitor input lag (needs a photodiode) and a constant transmission latency. Output: `logs/sync/<date>_<mode>/`.

Samples lost in transmission (device counter jumps) are logged per block (`quality.lost_samples` in `session.json`); epochs whose window contains a gap are rejected (`lost_samples`). The counter is read with UnicornPy and in the simulator; the direct-serial and LSL sources do not provide it.

## Study console (experimenter)

```bash
python tools/study_console.py overview                 # progress and next-session windows (informative)
python tools/study_console.py next P001 2              # next block per the randomized plan
python tools/study_console.py note P001 2 "readjusted Pz"
python tools/study_console.py sheet P001 2             # session sheet (protocol Annex C)
```

Nothing is validated or blocked: the experimenter decides what to record, and the console only reports progress.

Each session's block order and naive-impostor condition (attend 3 other symbols, or none) are drawn once and stored in `logs/<subject>/S<n>/plan.json`; incidents go to `incidents.csv` next to it. The participant sits their own naive-impostor block (protocol §4.3): leave IMPOSTOR empty.

## Evaluation

The whole analysis runs with one command, the same for a dry run and for the study data:

```bash
python analysis/run_study.py --simulate 20 --out results/dry_run   # dry run, simulated cohort
python analysis/run_study.py --logs logs --out results/study       # study data
```

It writes `summary.md` (provenance: commit, dataset hash, seeds; the parameters fixed by the plan, with any deviation marked; inventory; primary-system FRR / FAR-T1 / FAR-T2 with CIs; H1 and H2 verdicts), `inventory.md` / `inventory.csv` (sessions per participant against the protocol, deviations, incidents, excluded blocks), `manifest.csv` (SHA-256 of every file analysed), `run.json`, the full evaluation in `eval/` and the paper figures in `figures/` (one IEEE column wide; PDF with embedded fonts, PNG at 300 dpi and the CSV of the plotted values, plus draft captions): grand-average ERP, ΔP300 per participant (H1), FRR against FAR-T2 per system (H2) and time to the SPRT decision. Figures from simulated data say so in the image. `python analysis/figures.py --run <folder>` redraws them from a finished run. With study data only sessions recorded with the headset (`RealUnicorn`, `FreeUnicorn`, `LSLUnicorn`) are analysed; simulator sessions (`MockUnicorn`, `SimulatedParticipant`) are listed as excluded (`--any-device` keeps them, for tests). The output folder must be new, so every run stays whole. The steps can also be run on their own:

```bash
python analysis/evaluate.py --logs logs --out results/eval [--headset-only]
```

Templates are enrolled **only from each participant's S1 blocks** that passed the quality gate; S2/S3 are only evaluated. With the common password, each genuine block is also scored against every other participant's template (T2, informed impostor); `impostor_naive` blocks give T1. Four systems are compared: baseline amplitude rule, K, K+B (B veto) and the primary system **K+ID**, whose identity model uses the other participants' S1 blocks as background and leaves the attacker of each attempt out of the background and the threshold (a participant needs 5 others for an identity model; attempts without one are left out of the K+ID rates): FRR, FAR-T1, FAR-T2, failure to acquire / enroll, SPRT decision time, and AUC/EER by threshold sweep (labelled optimistic). 95 % intervals come from a participant bootstrap (T2 pairs weighted by both participants). Sensitivity: repetitions per decision and enrollment blocks. Output: `report.md`, `attempts.csv`, `metrics.json`, `roc_T1.png`, `roc_T2.png`. The CNIB September 2026 sessions are excluded.

### Dry run without the headset

`run_study.py --simulate N` does both steps; separately:

```bash
python analysis/simulate_cohort.py --participants 20 --out data/sim_cohort
python analysis/evaluate.py --logs data/sim_cohort --out results/sim_eval
```

Simulated participants differ in P300 latency, width, amplitude, topography, an individual N2 and noise, with day-to-day variation, and follow the ethics protocol (S1: 5 valid enrollment blocks; S2/S3: 2 genuine blocks + one naive impostor attending 3 other symbols or none, in random order). 5 % of blocks get a defect (flat channel, noise bursts, shifted markers) to exercise the quality gate. Everything is saved with the real session schema (device `SimulatedParticipant`, ground truth in `truth.json`) and the report is stamped **SIMULATED DATA**: it tests the analysis, it is not a result of the system.

## Key parameters

| Where | Parameter | Default | Effect |
|---|---|---|---|
| `neurolock/signal_processing.py` | `AUTH_THRESHOLD_UV` | 1.5 µV | Minimum positive ΔP300 for GRANT |
| `neurolock/signal_processing.py` | `MIN_EPOCHS` | 5 | Min clean epochs per class |
| `neurolock/signal_processing.py` | `EPOCH_DURATION_S` | 0.800 s | Post-stimulus window |
| `neurolock/stimulus_runner.py` | `TARGET_REPEATS` | 5 | Repetitions per password image (SNR ∝ √N) |
| `neurolock/stimulus_runner.py` | `SOA_S` | 0.500 s | Stimulus onset asynchrony |
| `neurolock/hardware.py` | `SAMPLE_RATE` | 250 Hz | Unicorn native rate — do not change |
| `neurolock/brain_engine.py` | `BUFFER_SECONDS` | 120 s | Ring buffer span |

---

## Electrode placement (10-20 system)

```text
         Fz (ch 0)
    C3 (ch 1)  C4 (ch 3)
         Cz (ch 2)  ←─ P300
    PO7 (ch 5)  PO8 (ch 7)
         Pz (ch 4)  ←─ P300
         Oz (ch 6)  ←─ P300
```

P300 detection uses **Cz/Pz/Oz**; the classifiers (K, identity) use all 8 channels.

| Error | Meaning | Fix |
|---|---|---|
| Code 1 | Device not found | Check Bluetooth/dongle and serial |
| Code 7 | Acquisition already running | `StopAcquisition()` or reboot headset |
| Flat signal | Electrode contact lost | Re-gel and re-seat |

---

## Team

Built at the **Br41n.IO Hackathon** by team **SOUDE**:

- [Aaron Emmanuel Hernández Rodriguez](https://github.com/AaronHero03)
- [Angel Landin Lopez](https://github.com/AngelLandin)
- [Victor André Velázquez Salcido](https://github.com/Victor-123321)
- [Andrés Guzmán Pérez](https://github.com/andyys27)
- [Jesús Emiliano Hernández Montalvo](https://github.com/EmiMon-456)
- [Diego Huitron Padilla](https://github.com/Huitr0n)
- [Osvaldo Daniel Franco Palafox](https://github.com/Osva-Franco)
- [Aldo Emiliano Galván Gómez](https://github.com/Soy3miliano)
- [Diego Martín Lizárraga Sánchez](https://github.com/DiegoLizarraga)
- Kimberly Chihiro Camarillo Paredes

---

## License

Pendiente de definir por el equipo (aún no hay archivo `LICENSE` en el repo).
