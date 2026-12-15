# Plan de reconstrucción de Soude

Guía para rehacer Soude desde cero, a mano, con una estructura más clara, hasta llegar al producto actual y completar lo que falta.

- **Qué debe hacer el sistema:** `ProtocoloSoude.md`, `PlanAnalisis.md` y `RefactorSoude.md`. Este plan no los cambia.
- **Cómo construirlo y en qué orden:** este documento.
- **Referencia de comportamiento:** el código actual (rama `refactor-biometrics`) y sus 93 pruebas. Se consultan, no se copian.

---

## 0. Cómo usar este plan

Cada fase tiene:

| Apartado | Para qué |
|---|---|
| **Objetivo** | Qué existe al terminar la fase. |
| **Conceptos** | Lo que conviene entender antes de escribir código. Son los temas para pedir explicación en modo tutor ("explícame el SPRT"). |
| **Archivos** | Lo que se crea, con su prueba. |
| **Referencia** | Dónde está hoy esa lógica, para comparar resultados. |
| **Terminada cuando** | Criterio verificable, casi siempre pruebas que pasan. |

Forma de trabajo sugerida por fase:
1. Leer los conceptos y aclarar dudas.
2. Escribir primero las pruebas (qué debe pasar).
3. Implementar hasta que pasen.
4. Comparar contra el código viejo con los mismos datos simulados.
5. Pedir revisión y hacer commit.

---

## 1. Principios de diseño

1. **Núcleo puro.** El procesamiento, la decisión y el enrolamiento reciben y devuelven arreglos de numpy y dataclasses. No importan Qt, no leen archivos y no consultan variables de entorno. Así se prueban en milisegundos, y el análisis offline usa exactamente el mismo código que la app.
2. **Dependencias en un solo sentido:**
   - `ui` y `scripts` dependen de `services`;
   - `services` depende de los módulos del núcleo;
   - nunca al revés.
3. **Una sola fuente de configuración.** Los parámetros del protocolo viven en archivos TOML versionados. Los secretos viven en `.env`. Ningún número mágico queda repartido por el código.
4. **Datos con tipo.** Lo que pasa entre módulos son dataclasses congeladas (`Epochs`, `QualityReport`, `Decision`…), no diccionarios sueltos.
5. **Compatibilidad del formato de sesión.** El código nuevo lee y escribe el esquema de sesión v2 actual. Así, lo grabado con cualquiera de las dos versiones se analiza igual.
6. **Cada módulo tiene su prueba** en la ruta espejo dentro de `tests/`.

---

## 2. Estructura del proyecto

```text
soude/
├── pyproject.toml              # dependencias, entry points, configuración de pytest y ruff
├── README.md
├── LICENSE
├── .env.example                # solo secretos y rutas locales
├── .gitignore                  # data/, logs/, results/, .env
│
├── config/                     # parámetros versionados (no secretos)
│   ├── protocol.toml           # lo que congela el plan: bloques, SOA, repeticiones, sesiones
│   ├── processing.toml         # filtros, ventana de época, rechazo, compuerta de calidad
│   ├── decision.toml           # SPRT (α, β, recorte), ID (FAR objetivo), B, regla de amplitud
│   └── app.toml                # UI: tamaños, descanso mínimo, cuenta regresiva, colores
│
├── src/soude/
│   ├── __init__.py             # __version__
│   ├── config.py               # carga y valida los TOML + .env → dataclasses congeladas
│   ├── types.py                # dataclasses compartidas (Epochs, Marker, QualityReport, …)
│   │
│   ├── acquisition/            # hablar con el casco
│   │   ├── device.py           # interfaz Device (Protocol) + paquete de datos
│   │   ├── unicorn.py          # UnicornPy y serie directa
│   │   ├── lsl.py              # receptor y emisor LSL
│   │   ├── simulator.py        # MockUnicorn + participante simulado
│   │   ├── buffer.py           # búfer circular con contador de muestras
│   │   ├── clock.py            # reloj de llegada: marcador → índice de muestra
│   │   └── engine.py           # hilo de adquisición: device + buffer + marcadores
│   │
│   ├── paradigm/               # qué se muestra y cuándo
│   │   ├── sequence.py         # orden pseudoaleatorio (100 estímulos, sin repeticiones seguidas)
│   │   ├── scheduler.py        # temporización precisa (SOA + blanco), callbacks
│   │   └── stimuli.py          # catálogo de 20 símbolos, render, verificación de tinta
│   │
│   ├── processing/             # de señal cruda a épocas limpias
│   │   ├── filters.py          # SOS pasa-banda + notch
│   │   ├── epochs.py           # cortar, línea base, rechazo pico a pico
│   │   ├── features.py         # medias por ventana de 50 ms → 128 características
│   │   ├── quality.py          # compuerta OK / RETRY / ABORT
│   │   └── contact.py          # calidad de contacto por canal (monitor y panel)
│   │
│   ├── decision/               # de épocas a una decisión
│   │   ├── lda.py              # LDA con shrinkage, puntaje por época
│   │   ├── sprt.py             # SPRT: LLR acumulado, umbrales A/B, recorte
│   │   ├── identity.py         # factor ID: LDA contra fondo, z-norm, corte global
│   │   ├── similarity.py       # B: correlación de ondas diferencia
│   │   ├── amplitude.py        # regla de amplitud (baseline sin plantilla)
│   │   └── fusion.py           # K ∧ ID (∧ B opcional) → Decision
│   │
│   ├── enrollment/             # de bloques de S1 a una plantilla
│   │   ├── template.py         # dataclass Template + (de)serialización
│   │   ├── enroll.py           # entrenar K, validación cruzada, umbral de B
│   │   ├── background.py       # conjunto de fondo para ID
│   │   └── crypto.py           # AES-GCM, clave desde el entorno
│   │
│   ├── study/                  # el estudio en disco
│   │   ├── schema.py           # esquema de sesión v2: validar, leer
│   │   ├── storage.py          # escribir un bloque (session.json, markers.csv, npz) + index.csv
│   │   ├── plan.py             # plan sorteado por sesión, progreso, incidencias
│   │   └── attention.py        # registro del conteo
│   │
│   ├── services/               # casos de uso que une la UI con el núcleo
│   │   ├── run_block.py        # correr un bloque: paradigma + adquisición + guardado
│   │   ├── authenticate.py     # bloque → épocas → calidad → decisión
│   │   └── enroll_session.py   # N bloques → plantilla cifrada
│   │
│   ├── ui/                     # PyQt6, solo presentación
│   │   ├── app.py              # main()
│   │   ├── main_window.py      # navegación entre pantallas
│   │   ├── theme.py
│   │   ├── widgets/            # componentes reutilizables (card, chips, erp_plot)
│   │   └── screens/            # panel, participante, estímulo, resultado, contraseña, monitor
│   │
│   └── analysis/               # evaluación del estudio (usa el mismo núcleo)
│       ├── evaluate.py         # FRR, FAR T1/T2, H1, H2, bootstrap
│       ├── simulate.py         # cohorte simulada
│       ├── figures.py
│       └── report.py           # run_study: inventario, manifiesto, summary.md
│
├── scripts/                    # CLIs delgadas (entry points en pyproject)
│   ├── soude_enroll.py
│   ├── soude_study.py          # consola del experimentador
│   ├── soude_sync.py           # medición de sincronía
│   └── soude_lsl_send.py
│
├── assets/                     # fuentes, logo, images/00–19.png
├── tests/                      # espejo de src/soude/
│   ├── conftest.py             # fixtures: sesión sintética, config de prueba
│   ├── acquisition/ processing/ decision/ enrollment/ study/ services/ ui/ analysis/
│   └── data/                   # pequeños archivos de referencia (no datos reales)
└── docs/
```

### Por qué `src/`

Con `src/`, las pruebas importan el paquete *instalado* (`pip install -e .`), no la carpeta suelta. Así se detecta pronto un import roto o un archivo que falta en el paquete. Además, desaparecen los `sys.path.insert` que hoy hay en `analysis/` y en las pruebas.

### Cómo funciona la configuración

```text
config/*.toml  ──┐
                 ├─→  soude.config.load()  ─→  Config (dataclasses congeladas)
.env (secretos) ─┘                                  │
                                                    ├─→ se pasa explícitamente a cada servicio
                                                    └─→ su huella (hash) se guarda en session.json
```

- **TOML** para todo lo que define el experimento. Lo carga `tomllib`, que viene en la biblioteca estándar desde Python 3.11.
- **`.env`** solo para la clave de la plantilla, el serial del casco y rutas locales.
- **Validación al cargar.** Por ejemplo: `alpha` entre 0 y 1, y que el número de repeticiones por el número de imágenes dé 100. Si algo está mal, la app no arranca, en vez de fallar a mitad de una sesión.
- **Sin estado global.** Los módulos del núcleo no leen la configuración por su cuenta; reciben la parte que necesitan, por ejemplo `run(epochs, cfg.decision.sprt)`.
- **La huella del TOML va en cada `session.json`.** Así el reanálisis sabe con qué parámetros se grabó cada bloque, que es lo que pide el plan de análisis §3.

---

## 3. Fases

Fecha límite de NER: 15 mar 2027. Las duraciones suponen unas 10–12 h por semana.

### Fase 0 — Esqueleto y herramientas (½ semana)

**Objetivo:** un paquete instalable, vacío pero con pruebas, linter e integración continua local.

**Conceptos:** estructura `src/`; `pyproject.toml` (dependencias, `[project.scripts]`); entornos virtuales; pytest (fixtures, `parametrize`); ruff.

**Archivos:**
- `pyproject.toml`, `.gitignore`, `.env.example`, `README.md` (mínimo)
- `src/soude/__init__.py`
- `tests/conftest.py`, `tests/test_smoke.py`

**Terminada cuando:** `pip install -e .`, `pytest` y `ruff check` funcionan sin errores.

---

### Fase 1 — Configuración y tipos (1 semana)

**Objetivo:** todos los parámetros del protocolo, cargados y validados. Las estructuras de datos compartidas, definidas.

**Conceptos:** dataclasses congeladas; `tomllib`; validación al construir (`__post_init__`); hash de configuración; diferencia entre parámetro del protocolo y secreto.

**Archivos:**
- `config/protocol.toml`, `config/processing.toml`, `config/decision.toml`, `config/app.toml`
- `src/soude/config.py` + `tests/test_config.py`
- `src/soude/types.py` + `tests/test_types.py`

**Referencia:** constantes dispersas hoy en `hardware.py`, `stimulus_runner.py`, `signal_processing.py`, `decision.py`, `quality.py` y `ui/config.py`.

**Terminada cuando:**
- un TOML inválido produce un error claro;
- `Config.fingerprint()` es estable;
- cada valor coincide con el código viejo (por ejemplo, SOA 0.575 s y A = ln 95).

---

### Fase 2 — Formato de sesión y almacenamiento (1 semana)

**Objetivo:** leer y escribir un bloque en el esquema v2, compatible con lo que graba la app actual.

**Conceptos:** esquema y validación; escritura atómica (`.tmp` + `replace`); seudonimización; por qué `epochs.npz` guarda la señal **cruda**; `index.csv`.

**Archivos:**
- `src/soude/study/schema.py` + `tests/study/test_schema.py`
- `src/soude/study/storage.py` + `tests/study/test_storage.py`
- `src/soude/study/attention.py` + `tests/study/test_attention.py`
- `tests/data/session_v2_sample/` (generada con el simulador viejo)

**Referencia:** `session_schema.py`, `data_logger.py`.

**Terminada cuando:** una sesión grabada por la app vieja se lee, se valida y se reescribe idéntica.

---

### Fase 3 — Procesamiento y compuerta de calidad (1½ semanas)

**Objetivo:** pasar de señal continua y marcadores a épocas limpias, características y veredicto de calidad.

**Conceptos:**
- filtros IIR y SOS; filtrado causal frente a `filtfilt`;
- notch de 60 Hz;
- épocas y línea base; rechazo pico a pico;
- por qué 1–10 Hz para la P300;
- medias de 50 ms como características;
- OK / RETRY / ABORT y la tasa de fallo de adquisición (FTA).

**Archivos:**
- `src/soude/processing/filters.py` + prueba (atenuación real a 60 Hz)
- `src/soude/processing/epochs.py` + prueba
- `src/soude/processing/features.py` + prueba (forma 128)
- `src/soude/processing/quality.py` + prueba
- `src/soude/processing/contact.py` + prueba

**Referencia:** `filters.py`, `signal_processing.py` (épocas y promedios), `quality.py`, `signal_quality.py`, `monitor_core.channel_quality`.

**Terminada cuando:** con la misma sesión de ejemplo, las épocas y la compuerta dan lo mismo que el código viejo (tolerancia numérica).

---

### Fase 4 — Factor K: LDA + SPRT y regla de amplitud (1½ semanas)

**Objetivo:** decidir ACCEPT / REJECT con K, y tener la regla de amplitud como baseline.

**Conceptos:**
- LDA y shrinkage (Ledoit-Wolf);
- puntaje de época como razón de verosimilitud;
- SPRT de Wald: umbrales A = ln((1−β)/α) y B = ln(β/(1−α));
- recorte del LLR; parada temprana;
- por qué SPRT y no DDM (`RefactorSoude_EMBC.md`).

**Archivos:**
- `src/soude/decision/lda.py` + prueba
- `src/soude/decision/sprt.py` + prueba (umbrales, recorte, agotamiento → REJECT)
- `src/soude/decision/amplitude.py` + prueba

**Referencia:** `decision.py`, `signal_processing.AuthenticationPipeline`.

**Terminada cuando:** en una cohorte simulada, las tasas de aceptación coinciden con las del código viejo.

---

### Fase 5 — Adquisición, paradigma y primer bloque de punta a punta (2 semanas)

**Objetivo:** con el simulador y una ventana mínima, correr un bloque completo y guardarlo con el formato de la fase 2.

**Conceptos:**
- hilos en Python y Qt (QThread, señales);
- búfer circular;
- temporización con `perf_counter` y espera activa;
- reloj de llegada: asignar a cada marcador la muestra que le toca;
- LSL;
- por qué el desfase constante no sesga la comparación.

**Archivos:**
- `src/soude/acquisition/device.py`, `simulator.py`, `buffer.py`, `clock.py`, `engine.py` (+ pruebas)
- `src/soude/acquisition/unicorn.py`, `lsl.py` (pruebas con dobles; el casco real, a mano)
- `src/soude/paradigm/sequence.py`, `scheduler.py`, `stimuli.py` (+ pruebas)
- `src/soude/services/run_block.py` + prueba
- `src/soude/ui/app.py`, `ui/main_window.py`, `ui/screens/stimulus.py` (mínimos)

**Referencia:** `devices.py`, `brain_engine.py`, `sync.py`, `stimulus_runner.py`, `ui/workers.py`, `ui/stimuli.py`.

**Terminada cuando:**
- un bloque simulado se graba y la fase 2 lo valida;
- `soude_sync` mide un desfase de marcador comparable al de la app vieja.

> **Hito R (registro).** Al cerrar la fase 5, la versión nueva ya puede grabar. Fecha objetivo: **mediados de enero**. Si para entonces no está, se registra con la app actual (mismo esquema v2) y la reconstrucción sigue en paralelo. La recolección no debe esperar al refactor.

---

### Fase 6 — Enrolamiento, identidad y plantilla cifrada (2 semanas)

**Objetivo:** pasar de los bloques de S1 a una plantilla cifrada con K, ID y B. Decisión fusionada.

**Conceptos:**
- validación cruzada dejando un bloque fuera;
- conjunto de fondo; z-norm; corte global al cuantil 1 − FAR;
- correlación de ondas diferencia (B);
- AES-GCM (nonce, etiqueta);
- por qué la clave nunca va al repositorio.

**Archivos:**
- `src/soude/enrollment/template.py`, `enroll.py`, `background.py`, `crypto.py` (+ pruebas)
- `src/soude/decision/identity.py`, `similarity.py`, `fusion.py` (+ pruebas)
- `src/soude/services/enroll_session.py`, `services/authenticate.py` (+ pruebas)
- `scripts/soude_enroll.py`

**Referencia:** `biometrics.py`, `identity.py`, `enrollment.py`, `tools/enroll.py`, `tools/build_background.py`.

**Terminada cuando:** en la cohorte simulada, FRR y FAR-T2 de K+ID coinciden con las del código viejo.

---

### Fase 7 — Interfaz completa (2 semanas)

**Objetivo:** el producto actual: panel del experimentador, pantallas del participante, contraseña, resultado y monitor.

**Conceptos:**
- QStackedWidget y navegación;
- hojas de estilo de Qt (selectores, `objectName`);
- separar la pantalla de la lógica (la pantalla emite señales, el servicio decide);
- pruebas de UI sin pantalla (`QT_QPA_PLATFORM=offscreen`).

**Archivos:**
- `src/soude/ui/theme.py`
- `ui/widgets/card.py`, `chips.py`, `erp_plot.py`
- `ui/screens/panel.py`, `participant.py` (instrucciones, conteo, descanso), `result.py`, `password.py`, `monitor.py`
- `src/soude/study/plan.py` + prueba
- `tests/ui/test_navigation.py`, `tests/ui/test_participant.py`

**Referencia:** `neurolock/ui/*`, `monitor_core.py`, `study.py`.

**Terminada cuando:** el flujo completo funciona: enrolamiento de 5 bloques con descansos y bloque de autenticación con conteo y resultado.

---

### Fase 8 — Análisis y reproducibilidad (1½ semanas)

**Objetivo:** con un comando, pasar de la carpeta de datos a `summary.md` y las figuras, usando el mismo núcleo.

**Conceptos:**
- separar los datos de entrenamiento (S1) y de evaluación (S2/S3);
- bootstrap por participante;
- Wilcoxon pareado (H1);
- manifiesto SHA-256;
- por qué el árbol de git debe estar limpio.

**Archivos:**
- `src/soude/analysis/evaluate.py`, `simulate.py`, `figures.py`, `report.py` (+ pruebas)
- `scripts/soude_study.py`

**Referencia:** `analysis/*`, `tools/study_console.py`.

**Terminada cuando:** `--simulate 20` reproduce las cifras del plan §9 con las mismas semillas.

---

### Fase 9 — Lo que falta (según el tiempo)

| Tarea | Archivos | ¿Requiere ética? |
|---|---|---|
| Prueba de contraseña antes del enrolamiento (elegir 3 de 6) | `ui/screens/participant.py`, `study/attention.py` | No |
| Retroalimentación del conteo en el descanso | `ui/screens/participant.py` | Avisar |
| Escala de alerta 1–5 entre bloques | `ui/screens/participant.py`, `study/schema.py` | Sí (dato nuevo) |
| Análisis del conteo (plan §8) | `analysis/evaluate.py` | No |
| Descanso mínimo también en S2/S3 | `services/run_block.py`, `config/app.toml` | No |
| Visor de sesiones grabadas | `src/soude/tools/viewer/` | No |

---

## 4. Calendario resumido

| Semanas (desde el 15 dic) | Fases | Hito |
|---|---|---|
| 1 | 0, 1 | Paquete y configuración |
| 2–3 | 2, 3 | Datos y procesamiento |
| 3–4 | 4 | Decisión K |
| 4–5 | 5 | **Hito R**: la versión nueva graba (mediados de enero) |
| 6–7 | 6 | Plantilla completa |
| 7–9 | 7 | Interfaz completa |
| 9–10 | 8 | Análisis |
| — | — | Recolección (unas 3 semanas, tras la aprobación de ética) |
| 11–13 | 9 + artículo | Envío el 15 mar |

Las fases 2–4 no necesitan casco ni interfaz. Pueden avanzar mientras se espera la respuesta de ética.

---

## 5. Correspondencia entre código viejo y nuevo

| Hoy (`neurolock/`) | Nuevo (`src/soude/`) |
|---|---|
| `hardware.py`, `devices.py` | `acquisition/device.py`, `unicorn.py`, `lsl.py`, `simulator.py` |
| `brain_engine.py`, `sync.py` | `acquisition/buffer.py`, `clock.py`, `engine.py` |
| `stimulus_runner.py`, `ui/stimuli.py`, `tools/make_stimuli.py` | `paradigm/` |
| `filters.py`, `signal_processing.py` (épocas) | `processing/filters.py`, `epochs.py`, `features.py` |
| `quality.py`, `signal_quality.py` | `processing/quality.py`, `contact.py` |
| `decision.py` | `decision/lda.py`, `sprt.py` |
| `signal_processing.AuthenticationPipeline` | `services/authenticate.py` + `decision/fusion.py` |
| `identity.py` | `decision/identity.py`, `enrollment/background.py` |
| `biometrics.py` | `enrollment/template.py`, `enroll.py`, `crypto.py`, `decision/similarity.py` |
| `enrollment.py`, `ui/enrollment_flow.py` | `services/enroll_session.py` |
| `session_schema.py`, `data_logger.py` | `study/schema.py`, `storage.py`, `attention.py` |
| `study.py` | `study/plan.py` |
| `monitor_core.py` | `processing/contact.py` + `ui/screens/monitor.py` |
| `ui/config.py` + constantes sueltas | `config.py` + `config/*.toml` |
| `ui/workers.py`, `ui/main_window.py` | `services/run_block.py` + `ui/main_window.py` |
| `analysis/*` | `analysis/*` (dentro del paquete) |
| `tools/*` | `scripts/*` |

---

## 6. Reglas que no cambian

- Las sesiones CNIB del 7 al 10 de septiembre de 2026 no se usan para nada.
- `logs/`, `data/` y `results/` nunca van a git; tampoco la clave ni la contraseña en claro.
- `SOUDE_LSL_MARKERS` sigue siendo opcional (revela la contraseña por la red).
- No hay validaciones que bloqueen la grabación: el experimentador decide.
- El software con el que se graba a los participantes queda congelado (plan §11).
