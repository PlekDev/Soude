# 🧠 Soude — Brainwave Password Manager

> **Your password is in your head. Literally.**

Soude recognizes you by how your brain reacts to a set of images. You secretly pick 3 of 20 images as your password. When they flash on screen, your brain produces a **P300** response, which an EEG headset picks up (the [g.tec Unicorn Hybrid Black](https://www.unicorn-bi.com/), 8 channels). No keyboard, no passphrase.

The project started at the **Br41n.IO Hackathon** and is now a research study aimed at a conference paper.

> **Status:** the system and the full analysis are built and tested, but every result so far comes from a simulator. Recording with real participants has not started.

---

## How it works

1. **Pick a password.** The user privately chooses 3 of 20 images.
2. **Watch.** All 20 images flash in random order, 5 times each: about one minute.
3. **The brain answers.** Each password image triggers a P300, a positive brain wave about 300 ms after a rare image the person recognizes.
4. **Two checks decide.** Access needs both:
   - **K, knowledge:** the password images really triggered a P300. A classifier scores each response, and a sequential test stops as soon as the evidence is enough.
   - **ID, identity:** the responses look like *this* person's and not someone else's. This is what stops an impostor who knows the password.

The models, formulas and statistics are in **[docs/THEORY.md](docs/THEORY.md)**.

---

## Quick start

```bash
git clone https://github.com/PlekDev/Soude.git
cd Soude
pip install -r requirements.txt   # Python 3.10+
python run.py                     # runs on the simulator: no headset needed
pytest                            # tests, about 40 s, no hardware
```

- **Real headset:** copy `.env.example` to `.env` and set `UNICORN_SERIAL` and `UNICORN_SDK_PATH` (see the [usage guide](docs/USAGE.md#real-headset)).
- **Full analysis of a simulated study**, in one command:

  ```bash
  python analysis/run_study.py --simulate 20 --out results/dry_run
  ```

---

## Documentation

| Document | What it covers |
|---|---|
| [Usage guide](docs/USAGE.md) | Running the app, configuration, study sessions, logs, sync measurement, evaluation, project structure |
| [Theory and methods](docs/THEORY.md) | EEG, P300, authentication factors, signal processing, models, statistics, references |
| [Analysis plan](docs/PlanAnalisis.md) | Hypotheses, metrics and decisions of the study (Spanish) |
| [Research protocol](docs/ProtocoloSoude.md) | Ethics protocol draft (Spanish) |
| [Security](docs/SECURITY.md) | Threats, controls and data handling (Spanish) |
| [Paper plan](docs/RefactorSoude_EMBC.md) and [technical redesign](docs/RefactorSoude.md) | Planning documents (Spanish) |

---

## Repository layout

```text
neurolock/   core: acquisition, signal processing, decision, enrollment, and the app (ui/)
analysis/    study evaluation, simulated cohorts, paper figures
tools/       experimenter console, enrollment, sync measurement, session viewer
tests/       pytest suite
docs/        theory, usage, analysis plan, protocol, security
```

The full tree is in the [usage guide](docs/USAGE.md#project-structure).

**Privacy:** recorded sessions reveal the password images, so `logs/`, `data/` and `results/` stay out of git. Biometric templates are stored encrypted.

---

## Team

### Research and development

The P300 authentication research and the current system:

- [Aaron Emmanuel Hernández Rodriguez](https://github.com/AaronHero03)
- [Andrés Guzmán Pérez](https://github.com/andyys27)
- [Diego Martín Lizárraga Sánchez](https://github.com/DiegoLizarraga)
- [Victor André Velázquez Salcido](https://github.com/Victor-123321)

### Br41n.IO Hackathon team

The project started at the **Br41n.IO Hackathon** with team **SOUDE**:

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

The code is under the [MIT License](LICENSE), © 2026 the Soude contributors (the authors in the git history).

Not covered by the MIT License:
- the fonts in `assets/fonts/`, which keep their own [SIL Open Font License 1.1](assets/fonts/OFL.txt);
- participant data (EEG, session logs, templates, results), which are not part of the repository.
