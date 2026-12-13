# Soude — usage guide

How to install, run, record and analyse. The theory behind each step is in [THEORY.md](THEORY.md).

**Contents:**
1. [Installation](#installation)
2. [Running the app](#running-the-app)
3. [Configuration (`.env`)](#configuration-env)
4. [Tests](#tests)
5. [Running a study session](#running-a-study-session)
6. [Session logs](#session-logs)
7. [Sync measurement](#sync-measurement)
8. [Evaluation](#evaluation)
9. [Key parameters](#key-parameters)
10. [Electrodes and troubleshooting](#electrodes-and-troubleshooting)
11. [Project structure](#project-structure)

---

## Installation

```bash
git clone https://github.com/PlekDev/Soude.git
cd Soude
pip install -r requirements.txt
```

You need Python 3.10 or newer. The real headset also needs the **g.tec Unicorn Suite** (Windows). Its `UnicornPy` SDK is not on pip, so `UNICORN_SDK_PATH` must point to it (see [Configuration](#configuration-env)).

---

## Running the app

### Simulator (no hardware)

```bash
python run.py
```

Without `UNICORN_SERIAL`, the app uses `MockUnicorn`: synthetic pink-noise EEG with realistic P300s injected. Everything works the same as with the headset: enrollment, biometric enrollment, scan and logging.

### Real headset

1. Copy `.env.example` to `.env` and fill in:

   ```ini
   UNICORN_SERIAL=UN-XXXX.XX.XX
   UNICORN_SDK_PATH=C:\Program Files\gtec\Unicorn Suite\Hybrid Black\Unicorn Python\Lib
   ```

2. Gel all 8 electrodes and check impedance in Unicorn Recorder (below 10 kΩ).
3. Run `python run.py`.

### Two machines (LSL over the network)

- **Sender:** the machine with the licensed dongle runs `python tools/lsl_sender.py`, or the main app, which always re-broadcasts the EEG as the LSL stream `Unicorn_EEG`.
- **Receiver:** sets `UNICORN_SERIAL=LSL` in its `.env` and runs `python run.py` as usual.

### Signal Monitor

**SIGNAL MONITOR** in the app shows the headset the way the Unicorn Suite does:
- filtered traces on a fixed µV scale;
- per-channel quality (OK / LINE / NOISY / FLAT);
- the spectrum;
- a live **ERP / P300** tab (target vs non-target on Cz/Pz/Oz), built from the stimulus markers while a scan runs.

To watch from a second machine, run the monitor on its own:

```bash
python -m neurolock.ui.monitor      # SCAN LSL → pick Unicorn_EEG (+ Soude_Markers) → CONNECT
```

The remote ERP needs the scanning machine to set `SOUDE_LSL_MARKERS=1`. **That broadcasts which images are the password**: use it only for testing, on a trusted network.

**● REC** records the connected source (local or LSL) with its markers, for example to check electrode placement or a resting baseline before a session.
- Type an optional label (`P01_rest`) and press REC. STOP, leaving the monitor or changing source saves the recording.
- Output goes to `logs/monitor/<YYYYmmdd_HHMMSS>_<label>/`:
  - `recording.npz`: 8 EEG channels in µV, sample index, markers, and LSL timestamps when the source is LSL;
  - `eeg.csv`: the same data as a table;
  - `meta.json`: source, duration, per-channel quality and lost samples.
- These recordings are not study sessions, and the analysis tools ignore them.
- If the monitor falls behind the source, missing samples are counted (`lost_samples`, `gaps`), never filled in.

---

## Configuration (`.env`)

Copy `.env.example` to `.env`. Every variable is optional.

| Variable | Effect |
|---|---|
| `UNICORN_SERIAL` | Empty: simulator. A serial number: real headset. `LSL`: network receiver. |
| `UNICORN_SDK_PATH` | Folder that contains `UnicornPy` (real headset only). |
| `SOUDE_TEMPLATE` / `SOUDE_TEMPLATE_KEY` | Encrypted biometric template and its AES-256 key. Create them with `tools/enroll.py` or the app's biometric enrollment. |
| `SOUDE_BACKGROUND` | Encrypted background set for the identity factor (default `data/background.bkg`). Build it with `python tools/build_background.py` from the S1 sessions in `logs/`. Without it, new templates use K only. |
| `SOUDE_ENROLL_BLOCKS` | Biometric enrollment blocks in the app: minimum 3, default 5 (as in the study protocol). |
| `SOUDE_B_VETO=1` | Lets the template similarity B veto access. Off by default: B is only computed and logged. |
| `SOUDE_MARKER_ASSIGNMENT` | `arrival-clock` (default): each marker gets the sample due at its time, from the packet-arrival clock. `received`: samples received so far, rounded to the 4-sample read block (old behaviour). Recorded in `session.json`; `markers.csv` keeps both indices. |
| `SOUDE_LSL_MARKERS=1` | Also broadcasts stimulus markers over LSL. **Reveals the password on the network.** |
| `SOUDE_DEBUG=1` | Turns on faulthandler and Qt debug logging. |

---

## Tests

```bash
pytest
```

The suite runs in about 40 s without hardware. It covers:
- the ring buffer and the filters (including a real 60 Hz attenuation check);
- simulated P300 injection;
- the full authentication pipeline: it must grant access on injected P300s, and its session log must reanalyse to the same result;
- the SPRT decision, the biometric template and the session schema;
- the monitor and the app window (run offscreen, no display needed).

---

## Running a study session

The experimenter sets subject, session and block type on the app's home screen.
- For `impostor_naive` blocks, the subject is the *claimed* identity (the template under attack). The participant sits their own naive-impostor block (protocol §4.3), so IMPOSTOR stays empty. If someone else sits it, IMPOSTOR records who did it (`impostor_id`).
- Enrollment blocks can also be recorded from the console with `tools/enroll.py --session N`.

The study console tracks progress:

```bash
python tools/study_console.py overview                 # progress and next-session windows
python tools/study_console.py next P001 2              # next block per the randomized plan
python tools/study_console.py note P001 2 "readjusted Pz"
python tools/study_console.py sheet P001 2             # session sheet (protocol Annex C)
```

- Each session's block order and naive-impostor condition (attend 3 other images, or none) are drawn once and saved in `logs/<subject>/S<n>/plan.json`.
- Incidents go to `incidents.csv` next to it.
- Nothing is validated or blocked: the experimenter decides what to record, and the console only reports.

---

## Session logs

Every block, authentication and enrollment alike, is saved per participant and session:

```text
logs/
  index.csv                                  one row per block: subject, session, type, quality, decision, path
  P01/
    S1/20261212_101500_enrollment/ …
    S2/20261219_093000_genuine/ …
    S2/20261219_094500_impostor_naive/ …
```

**Inside each block folder:**

| File | Content |
|---|---|
| `session.json` | Pseudonymous subject ID, session (1–3), block type, start and end time, software version (git commit, and whether there were uncommitted changes), device, paradigm and processing parameters, decision policy, template ID (a hash, not its content), quality report, and the decision with its scores. Validated before it is written. |
| `markers.csv` | One row per stimulus: image, target or not, sample index, timestamp, valid, reason for rejection. |
| `epochs.npz` | The **raw** window of every stimulus, with the 100 ms before it. This is what reanalysis uses. |
| `continuous.npz` | The whole block as recorded, from 10 s before the first stimulus: 8 EEG channels (µV), accelerometer, gyroscope and battery. |
| `eeg.csv` | The 8 EEG channels as a table, for a spreadsheet or quick plots. |
| `summary.txt` | Human-readable summary. |

**Quality gate.** Before any decision each block gets a verdict:
- **OK**: the block can be decided or used for enrollment.
- **RETRY** (transient; the participant tries again): more than 50 % of epochs rejected, or fewer than 5 valid epochs per class.
- **ABORT** (setup problem; the experimenter fixes it): a flat or persistently noisy channel, marker–sample misalignment above 20 ms, sampling rate off by more than 1 %, or missing stimuli.

RETRY and ABORT carry no decision and count towards the failure-to-acquire rate. The report (per-channel σ, sync residual, estimated rate) is saved in `session.json`, and `reassess(dir)` recomputes it. The 20 ms tolerance is provisional until the timing is measured with the headset.

**Reanalysis.** A session can be reanalysed from its files alone:

```python
from neurolock.session_schema import reanalyze, enrollment_block
from neurolock.biometrics import enroll
reanalyze("logs/<id>")                                         # amplitude rule
tpl = enroll([enrollment_block(d) for d in s1_dirs], "P01", targets).template
reanalyze("logs/<id>", template=tpl)                           # K and B
```

Other helpers in `neurolock/session_schema.py`: `find_sessions("logs", subject_id="P01", block_type="genuine")` and `load_continuous(dir)`. To inspect a session visually: `python tools/debug_viewer logs/<subject>/S<n>/<block>`.

> `markers.csv` reveals the password images. `logs/` is sensitive and git-ignored.

---

## Sync measurement

A technical session, done once before the study:

```bash
python tools/measure_sync.py                    # timing; no person needed (headset on, or --mock)
python tools/measure_sync.py --vep --fullscreen # flash VEP, with a team member wearing the headset
```

- **Timing mode** checks against the quality-gate tolerances:
  - the stimulus schedule;
  - the delay from marker to paint;
  - each marker's alignment with the sample clock;
  - the effective sampling rate;
  - samples lost in transmission.
- **VEP mode** measures the whole chain (display, transmission and marker assignment) against the occipital flash response at about 100 ms.
- `--mock --vep --vep-window 0.25 0.5` validates the analysis on the simulator's injected P300 (about 350 ms).
- Not measured: monitor input lag (it needs a photodiode) and a constant transmission latency.
- Output: `logs/sync/<date>_<mode>/`.

Samples lost in transmission are logged per block, and epochs with a gap are rejected. Only UnicornPy and the simulator provide the sample counter; the direct-serial and LSL sources do not.

---

## Evaluation

The whole analysis runs with one command, the same for a dry run as for the study data:

```bash
python analysis/run_study.py --simulate 20 --out results/dry_run   # dry run on a simulated cohort
python analysis/run_study.py --logs logs --out results/study       # study data
```

The output folder must be new, so every run stays whole. It contains:

| Output | Content |
|---|---|
| `summary.md` | Provenance (commit, dataset hash, seeds), the plan's fixed parameters with any deviation marked, FRR / FAR-T1 / FAR-T2 of the primary system with CIs, and the H1 and H2 verdicts. |
| `inventory.md` / `.csv` | Sessions per participant against the protocol, deviations, incidents and excluded blocks. |
| `manifest.csv` | SHA-256 of every file analysed. |
| `eval/` | The full evaluation: `report.md`, `attempts.csv`, `metrics.json`, ROC curves. |
| `figures/` | Paper figures, one IEEE column wide, as PDF, PNG (300 dpi) and the plotted values (CSV), with draft captions: grand-average ERP, ΔP300 per participant (H1), FRR against FAR-T2 per system (H2), and time to the SPRT decision. |

`python analysis/figures.py --run <folder>` redraws the figures from a finished run.

**What is evaluated:**
- Templates are enrolled only from each participant's S1 blocks; S2 and S3 are only scored.
- Attempts:
  - **genuine**: genuine blocks against their owner's template;
  - **T1**: naive-impostor blocks;
  - **T2**: every genuine block scored against every other participant's template, which the shared study password makes possible.
- Systems compared: the amplitude rule, K, K+B and the primary system **K + ID**.
- Metrics:
  - FRR, FAR-T1 and FAR-T2;
  - failure to acquire and failure to enroll;
  - SPRT decision time;
  - AUC/EER, labelled optimistic.

  The 95 % intervals come from a participant bootstrap.
- With study data, only sessions recorded with the headset are analysed. Simulator sessions are listed as excluded; `--any-device` keeps them, for tests.
- The CNIB sessions of September 2026 are excluded.

The evaluation step can also run on its own: `python analysis/evaluate.py --logs logs --out results/eval [--headset-only]`.

### Simulated cohort

`run_study.py --simulate N` simulates and evaluates in one go. The two steps separately:

```bash
python analysis/simulate_cohort.py --participants 20 --out data/sim_cohort
python analysis/evaluate.py --logs data/sim_cohort --out results/sim_eval
```

- Simulated participants differ in P300 latency, width, amplitude and topography, in an individual N2 and in noise, with day-to-day variation.
- They follow the ethics protocol:
  - S1: 5 valid enrollment blocks;
  - S2 and S3: 2 genuine blocks and one naive-impostor block, in random order.
- 5 % of blocks get a defect (flat channel, noise bursts, shifted markers) to exercise the quality gate.
- Everything is saved with the real session schema (device `SimulatedParticipant`, ground truth in `truth.json`). The report is stamped **SIMULATED DATA**: it tests the analysis, not the system.

---

## Key parameters

| Where | Parameter | Default | Effect |
|---|---|---|---|
| `neurolock/signal_processing.py` | `AUTH_THRESHOLD_UV` | 1.5 µV | Minimum ΔP300 for the amplitude rule |
| `neurolock/signal_processing.py` | `EPOCH_DURATION_S` | 0.800 s | Post-stimulus window |
| `neurolock/quality.py` | `MIN_EPOCHS_PER_CLASS` | 5 | Minimum clean epochs per class |
| `neurolock/stimulus_runner.py` | `TARGET_REPEATS` | 5 | Repetitions per password image (SNR ∝ √N) |
| `neurolock/stimulus_runner.py` | `SOA_S` | 0.500 s | Stimulus onset asynchrony |
| `neurolock/hardware.py` | `SAMPLE_RATE` | 250 Hz | Unicorn native rate; do not change |
| `neurolock/brain_engine.py` | `BUFFER_SECONDS` | 120 s | Ring buffer span |

---

## Electrodes and troubleshooting

```text
         Fz (ch 0)
    C3 (ch 1)  C4 (ch 3)
         Cz (ch 2)  ←─ P300
    PO7 (ch 5)  PO8 (ch 7)
         Pz (ch 4)  ←─ P300
         Oz (ch 6)  ←─ P300
```

The amplitude rule uses **Cz/Pz/Oz**; the classifiers (K and ID) use all 8 channels.

| Problem | Meaning | Fix |
|---|---|---|
| Error code 1 | Device not found | Check Bluetooth/dongle and the serial number |
| Error code 7 | Acquisition already running | `StopAcquisition()` or restart the headset |
| Flat signal | Electrode contact lost | Re-gel and re-seat the electrode |

---

## Project structure

```text
Soude/
├── run.py                       # entry point: python run.py
├── requirements.txt
├── LICENSE                      # MIT
├── .env.example                 # configuration template (copy to .env)
├── neurolock/                   # core package
│   ├── hardware.py              # Unicorn: 250 Hz, 8-channel montage, data packet
│   ├── devices.py               # sources: RealUnicorn, FreeUnicorn (serial), LSLUnicorn, MockUnicorn
│   ├── brain_engine.py          # acquisition: ring buffer and synchronized markers
│   ├── stimulus_runner.py       # oddball paradigm (timing, 20 images, 100 stimuli)
│   ├── filters.py               # SOS filters (P300 1–10 Hz, 60 Hz notch)
│   ├── signal_processing.py     # epochs, averaging, AuthenticationPipeline
│   ├── decision.py              # epoch classifier (LDA) + SPRT → K
│   ├── identity.py              # identity factor (K + ID) and encrypted background set
│   ├── biometrics.py            # enrollment, encrypted template, similarity B
│   ├── enrollment.py            # one enrollment block (app and CLI)
│   ├── quality.py               # quality gate of a block
│   ├── signal_quality.py        # contact quality from variance
│   ├── session_schema.py        # session schema: reading, validation, reanalysis
│   ├── data_logger.py           # saves each block to logs/<subject>/S<n>/<block>/
│   ├── study.py                 # protocol: per-session plan, progress, incidents
│   ├── sync.py                  # sync measurements (tools/measure_sync.py)
│   ├── monitor_core.py          # local/LSL sources, quality, spectrum, live ERP
│   └── ui/                      # PyQt6 app
│       ├── app.py               # main()
│       ├── config.py            # settings from .env
│       ├── main_window.py       # main window and authentication flow
│       ├── enrollment_flow.py   # biometric enrollment (several blocks)
│       ├── workers.py           # threads for one stimulus block
│       ├── screens/             # home, stimulus, result, password choice
│       ├── widgets.py, theme.py, stimuli.py
│       ├── monitor.py           # Signal Monitor (standalone: python -m neurolock.ui.monitor)
│       └── erp_viewer.py        # ERP plot
├── analysis/
│   ├── run_study.py             # whole analysis in one command (or a dry run with --simulate)
│   ├── evaluate.py              # S1 → S2/S3: FRR, FAR T1/T2, H1, H2, bootstrap
│   ├── figures.py               # paper figures
│   ├── simulate_cohort.py       # simulated cohort following the protocol
│   ├── scenarios.py             # pessimistic scenarios and sample size
│   ├── identity_experiment.py   # identity-factor variants (plan §9.1)
│   └── calibrate_mock_noise.py  # simulator noise scale from real EEG
├── tools/
│   ├── study_console.py         # experimenter console
│   ├── enroll.py                # biometric enrollment from the console
│   ├── build_background.py      # background set for the identity factor
│   ├── measure_sync.py          # sync measurement (technical session)
│   ├── debug_viewer/            # viewer for recorded sessions: python tools/debug_viewer <session>
│   ├── lsl_sender.py            # LSL sender (two-machine mode)
│   └── lsl_monitor.py           # console monitor (--source mock|lsl|real)
├── tests/                       # pytest (the UI runs offscreen)
├── assets/                      # logo and fonts (OFL.txt); optional images 00–19.png
├── docs/                        # theory, usage, analysis plan, protocol, security
├── data/                        # templates, background set, datasets (not in git)
└── logs/                        # recorded sessions (not in git)
```
