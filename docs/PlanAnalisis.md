# Plan de análisis — estudio Soude (EMBC)

**Estado: BORRADOR — no congelado.** Se congela cuando el equipo resuelva las decisiones de la §9, antes de recolectar a la primera persona. Al congelarlo se anotan la fecha, el commit del software y quién lo aprueba (§11). Cualquier cambio posterior es una **desviación** y se registra en la §10 con su fecha y su motivo.

Documentos relacionados: `ProtocoloSoude.md` (protocolo de ética: manda en todo lo marcado con †), `RefactorSoude_EMBC.md` (plan del artículo).

---

## 1. Preguntas e hipótesis

Del protocolo (§3):

- **H1.** Las sesiones genuinas producen una diferencia P300 objetivo − no objetivo mayor que las de impostor ingenuo.
- **H2.** La plantilla individual reduce la aceptación de impostores informados (T2) frente a una regla de amplitud sin plantilla.

Preguntas descriptivas, sin prueba de hipótesis: FRR, FAR frente a T1, tasa de fallo de adquisición (FTA), tasa de fallo de enrolamiento (FTE) y tiempo de decisión.

## 2. Datos

| | |
|---|---|
| Participantes | mínimo 20, deseable 30† (se reclutan ~25 para cubrir deserción) |
| S1 | 5 bloques de enrolamiento† |
| S2, S3 | 2 bloques genuinos + 1 de impostor ingenuo† en orden aleatorio; separación de 24 h a 14 días† |
| Bloque | 100 estímulos (3 objetivo × 5 + 17 × 5), SOA 0,575 s† |
| Contraseña | común a todos los participantes† |
| Impostor ingenuo | cuenta 3 símbolos distintos a la contraseña (`other3`) o solo mira sin contar (`none`), según el plan sorteado de la sesión; se registra quién lo hace (`impostor_id`) |
| Tarea | el participante cuenta en silencio las apariciones de sus 3 símbolos y escribe el número al final; se guarda en `session.json` como `attention` (`attended`, `expected`, `reported`, `error`). No hay conteo en `none` |
| Formato | esquema de sesión v2 (`neurolock/session_schema.py`): `session.json`, `markers.csv`, `epochs.npz`, `continuous.npz` |

### 2.1. Exclusiones (fijadas ahora)

- Las sesiones CNIB del 7 al 10 de septiembre de 2026, con etiquetas genuine/impostor incorrectas: no se usan para nada (calibración, umbrales ni tamaño de efecto).
- Las sesiones anteriores al esquema (sin `session.json`) y las que no se grabaron con el casco: `device` distinto de `RealUnicorn`, `FreeUnicorn` o `LSLUnicorn` (el simulador queda como `MockUnicorn` o `SimulatedParticipant`). Con `LSLUnicorn`, la hoja de sesión confirma que la fuente era el casco.
- Los participantes que no completan S1 cuentan como FTE. Si completan S1 pero no S2 o S3, se analiza lo que haya y se reporta cuántos faltan.
- Los bloques que no pasan la compuerta de calidad **no se excluyen en silencio**: cuentan para la FTA y no reciben decisión.
- No se excluye ningún bloque por su resultado ni por inspección visual.
- Tampoco por su conteo: `attention` es un registro de atención, no un criterio de calidad. Un bloque sin conteo (no se respondió, condición `none` o fallo al guardarlo) se analiza igual.

## 3. Procesamiento (fijo)

Lo que ya hace el software en el commit congelado. Cada `session.json` guarda estos parámetros y el reanálisis se niega a correr si no coinciden.

- **Épocas:** 0,8 s después del estímulo, línea base de 100 ms, notch de 60 Hz y pasa-banda de 1–10 Hz; se rechazan las de más de 100 µV pico a pico.
- **Compuerta de calidad** (`neurolock/quality.py`):
  - `ABORT` si hay un canal plano o con σ > 50 µV, desincronía marcador–muestra > 20 ms, tasa de muestreo desviada > 1 % o estímulos faltantes;
  - `RETRY` si se rechaza > 50 % de las épocas o hay < 5 épocas válidas por clase.
  - La tolerancia de 20 ms y el 1 % se confirman con la medición de sincronía (§5.4 del plan) **antes de congelar**.
- **K:** LDA con shrinkage sobre medias de 50 ms por canal (128 características), épocas objetivo vs. no objetivo de S1.
- **SPRT:** α = 0,01, β = 0,05, recorte de 1 nat por época. Si la evidencia se agota sin cruzar un umbral, la decisión es `REJECT`.

## 4. Sistemas comparados (ablación)

| Sistema | Rol |
|---|---|
| Baseline: regla de amplitud (ΔP300 ≥ 1,5 µV y ≥ 1,5 × σ previo) | referencia de H2 |
| K: clasificador + SPRT | factor de conocimiento |
| **Sistema principal: K + ID** (decidido, §9.1) | prueba de H2 |
| Los demás de §9.1 | análisis secundario, rotulado así |

## 5. Umbrales sin fuga de información

- Todo umbral se fija **solo con S1**. Los genuinos salen de los bloques propios retenidos (validación cruzada dejando un bloque fuera); los impostores, de los bloques S1 de otros participantes, que con la contraseña común son intentos T2. Cada bloque se puntúa con un modelo que no lo vio.
- En cada intento T2 o T1 con `impostor_id`, el atacante se excluye del modelo de fondo y del conjunto de impostores del umbral.
- S2 y S3 solo se evalúan. Ningún umbral se ajusta después de verlos.

## 6. Intentos y métricas

- **Genuino:** bloque genuino de S2/S3 contra la plantilla de su dueño.
- **T1:** bloque de impostor ingenuo contra la plantilla reclamada.
- **T2:** bloque genuino del participante j contra la plantilla de i ≠ j.

| Métrica | Definición |
|---|---|
| FRR | rechazos genuinos / genuinos que pasaron la compuerta |
| FAR-T1, FAR-T2 | aceptaciones / intentos que pasaron la compuerta |
| FTA | bloques genuinos y T1 con `RETRY` o `ABORT` / todos esos bloques |
| FTE | participantes sin plantilla válida tras S1 |
| Tiempo de decisión | estímulos hasta que el SPRT decide × 0,575 s (parada temprana evaluada offline) |
| AUC, EER | barrido de umbral; **cota optimista**, solo descriptiva |

**Incertidumbre:** IC 95 % percentil por bootstrap que remuestrea **participantes** (2000 réplicas, semilla 0). Un intento T2 pesa c_i · c_j, igual que un T1 con impostor registrado.

### 6.1. Número de intentos

- **Principal: 1 intento.** Las métricas de arriba son por intento (ISO/IEC 19795), comparables con la literatura.
- **Secundario: hasta 2 intentos por sesión**, medido sin suponer independencia (`transactions()` en `evaluate.py`):
  - genuino rechazado solo si lo son sus 2 bloques genuinos de la sesión, en orden de registro;
  - T2 aceptado si lo es cualquiera de los 2 bloques del atacante en esa sesión contra la misma plantilla;
  - FTA solo si ambos intentos fallan la compuerta; un intento FTA cuenta como intento gastado;
  - T1 tiene un bloque por sesión: se queda en 1 intento.
- No se evalúan 3 o más intentos: el protocolo no tiene datos para medirlos y cada intento cuesta cerca de 1 minuto y otra oportunidad al impostor.

En simulación (semillas 0 / 1), K + ID pasa de FRR 29 / 32 % y FAR-T2 14 / 13 % con 1 intento a FRR 12,5 / 22,5 % y FAR-T2 19 / 18 % con 2. Suponiendo independencia se esperaría un FRR de 8–10 %: los intentos del mismo día están correlacionados, sobre todo en la semilla 1, y por eso se mide en vez de calcularse.

## 7. Pruebas de hipótesis

- **H1:** un valor por participante y condición (ΔP300 medio de sus bloques genuinos y de sus bloques T1), con Wilcoxon de rangos con signo pareado, unilateral (genuino > T1), α = 0,05. Se reportan la mediana de la diferencia en µV, n y p.
- **H2:** se apoya si el IC 95 % bootstrap de FAR-T2(baseline) − FAR-T2(sistema principal) excluye 0. Se reporta junto con el cambio de FRR: reducir FAR-T2 a costa de FRR es un compromiso que se presenta, no se oculta.
- Hay una sola prueba confirmatoria por hipótesis. Todo lo demás es exploratorio y se rotula así.

## 8. Análisis de sensibilidad (exploratorios)

- Repeticiones por decisión: 1 a 5 (primeros k ciclos del bloque).
- Bloques de enrolamiento: 2 y 3 frente a los 4 del protocolo.
- Las variantes de identidad no elegidas en §9.1.
- Opcional: un segundo clasificador de época (regresión logística).
- Registro de atención: distribución del error de conteo (`reported − expected`) por tipo de bloque y por sesión; correlación de Spearman entre |error| y ΔP300 (regla de amplitud, §4) en todos los bloques genuinos, con IC por bootstrap de participantes (cada participante aporta solo 4 bloques genuinos). Solo se describe: no cambia ninguna decisión ni exclusión.

## 9. Decisiones pendientes (antes de congelar)

Las cifras de esta sección vienen de **dos cohortes simuladas** de 20 participantes, con el protocolo de la §2 y las semillas 0 y 1. Dicen si un método funciona *si* las personas difieren como supone el simulador (latencia, topografía, N2 y ruido provisional); no son resultados del sistema.

### 9.1. Sistema principal para H2 — **decidido: K + ID**

| Variante | FRR | FAR-T1 | FAR-T2 |
|---|---|---|---|
| K (actual) | 21 / 22 % | 0 % | 33 / 26 % |
| K + B (correlación con la plantilla, actual) | 31 / 24 % | 0 % | 25 / 23 % |
| K-thr (umbral propio fijado en S1) | 27 / 28 % | 0 % | 27 / 24 % |
| **K + ID** (identidad contra modelo de fondo de S1) | 51 / 39 % | 0 % | **8,5 / 12 %** |
| K-bg (un solo modelo con fondo) | 33 / 19 % | 8 / 10 % | 14 / 19 % |

Comandos: `analysis/identity_experiment.py` y `analysis/evaluate.py` sobre `simulate_cohort.py --seed 0|1`.

- K reconoce "hay P300 ante la contraseña", que cualquiera que la conozca produce. Por eso su FAR-T2 queda alrededor del 30 %.
- B, tal como está, mejora poco.
- K + ID es lo único que baja mucho el FAR-T2 (AUC del puntaje ID frente a T2: 0,90, contra 0,80–0,84 de K), pero con el umbral de igual error de S1 rechaza a 4 o 5 de cada 10 genuinos. El umbral fijado dentro de S1 es optimista porque no ve la variación entre días.
- K-bg queda **descartado** como principal: acepta impostores ingenuos, porque deja de exigir el factor de conocimiento.

**Decisión (2026-12-12):** sistema principal **K + ID**; K y K + B se reportan como secundarios y K-bg queda como análisis exploratorio. Integrado en:
- `neurolock/identity.py` (modelo, umbral de igual error en S1, conjunto de fondo cifrado);
- la plantilla cifrada (formato v3; las v2 siguen cargando y deciden solo con K);
- el enrolamiento (`tools/enroll.py` y la app, con `tools/build_background.py`) y la decisión en línea;
- `analysis/evaluate.py`, donde es el sistema de H2. El atacante de cada intento se excluye del fondo y del umbral; un participante necesita 5 otros en el fondo.

`analysis/identity_experiment.py` usa la misma implementación; en la cohorte simulada 0 ambos scripts dan las mismas cifras (FRR 50,6 %, FAR-T1 0 %, FAR-T2 8,5 %) y la reducción de H2 era de +39,5 puntos [25,2–54,5] con el umbral de igual error (ver §9.2 para el umbral final). SECURITY.md declara el uso de información derivada del EEG de terceros. El protocolo (`docs/ProtocoloSoude.md` §5.5, §7, §9.2, §10 y Anexo A) también lo declara.

### 9.2. Punto de operación de ID — **decidido: normalizado, FAR objetivo 20 %**

Probado en las dos cohortes simuladas (semillas 0 / 1; `identity_experiment.py`):

| Criterio del umbral (solo S1) | FRR | FAR-T1 | FAR-T2 |
|---|---|---|---|
| Igual error por participante (actual) | 51 / 39 % | 0 % | 8,5 / 12 % |
| Normalizado, FAR objetivo 5 % | 55 / 54 % | 0 % | 4,8 / 5,1 % |
| Normalizado, FAR objetivo 10 % | 47 / 43 % | 0 % | 8,0 / 7,7 % |
| Normalizado, FAR objetivo 20 % | 29 / 32 % | 0 % | 13,8 / 13,3 % |
| Regla de amplitud (baseline, referencia) | 52 % | 3 % | 48 % |

**Normalizado:** el puntaje ID de cada participante se expresa como z respecto a los puntajes de los impostores de su S1 (otros participantes puntuados con un modelo que no los vio). Un único umbral global en esa escala se fija como el cuantil (1 − FAR objetivo) de todos esos z de S1.

- Con la normalización, el FAR-T2 observado en S2/S3 sigue al objetivo fijado en S1 (algo por debajo) y es el mismo en ambas semillas. Con el igual error por participante varía entre 8,5 y 12 % y el FRR entre 39 y 51 %.
- El objetivo elige el compromiso. Con el 20 %, K + ID tiene menor FRR **y** menor FAR-T2 que la regla de amplitud, y el FAR-T2 baja a una cuarta parte del de K.

**Decisión (2026-12-12):** umbral normalizado con FAR objetivo del **20 %** como punto de operación principal; 5 y 10 % y la curva DET completa se reportan como secundarios. Implementado en:
- el producto: `tools/build_background.py` calcula el corte global y lo guarda en el conjunto de fondo; al enrolar se convierte en el umbral de la plantilla (μ + z·σ). Sin corte global, se usa el igual error y se avisa;
- `analysis/evaluate.py`: corte global con los S1 de todo el estudio.

`evaluate.py` reproduce las cifras del experimento: K + ID con FRR 28,6 / 32,4 % y FAR-T2 13,8 / 13,3 %; H2 +34,2 puntos [19,8–47,5] y +21,8 [8,3–34,3]. En la semilla 1, la reducción frente a la regla de amplitud es menor porque la regla acepta menos (35 %) a costa de rechazar al 65 % de los genuinos.

**Objetivo del 30 % (escenarios pesimistas, `analysis/scenarios.py --id-far 0.30`):** frente al 20 %, baja el FRR entre 1 y 8 puntos, sube el FAR-T2 entre 3 y 8, y H2 deja de apoyarse en 3 de 10 cohortes (1 de 10 con el 20 %). No compensa: se mantiene el 20 %. Con más deriva entre días, el rechazo de genuinos viene casi todo de K (K solo rechaza 40–45 %), así que ningún umbral de ID lo corrige. Si el FRR real sale alto, las palancas son más bloques de enrolamiento, actualizar la plantilla entre sesiones o revisar el umbral del SPRT; cualquiera se decide antes de congelar.

**6 bloques de enrolamiento en vez de 4 (`analysis/scenarios.py --enroll 6`, umbral del 20 %):**

| Escenario | FRR K + ID (4 → 6) | FRR solo K (4 → 6) | FAR-T2 (4 → 6) | H2 apoyada (4 → 6) |
|---|---|---|---|---|
| Base | 35/29 → 21/23 % | 27/27 → 13/17 % | 13/14 → 15/14 % | 2/2 → 2/2 |
| Personas más parecidas | 52/51 → 49/41 % | 23/19 → 12/16 % | 15/16 → 17/16 % | 2/2 → 2/2 |
| Más deriva entre días | 51/43 → 60/53 % | 45/40 → 42/39 % | 10/12 → 13/12 % | 1/2 → 2/2 |
| Ambas | 74/67 → 77/73 % | 46/40 → 47/32 % | 11/15 → 13/16 % | 2/2 → 2/2 |
| Ambas + ruido 2,0 | 84/81 → 79/73 % | 66/64 → 64/43 % | 9/11 → 11/11 % | 2/2 → 2/2 |

Con poca deriva entre días, 6 bloques bajan el FRR unos 10 puntos (sobre todo por K). Con mucha deriva lo suben unos 9: los bloques extra son del mismo día y el modelo de identidad se ajusta a S1 (su AUC frente a T2 baja). H2 se apoya en 10 de 10 cohortes y el FAR-T2 sube como mucho 3 puntos; S1 dura unos 5 min más. Las cohortes de 4 y 6 bloques comparten personas pero no los sorteos de S2/S3. **Decisión (2026-12-12): 5 bloques** en el protocolo y en el producto, como punto intermedio entre la mejora con poca deriva y el riesgo de ajustarse a S1 con mucha deriva. Simulado después (`analysis/scenarios.py --enroll 5`), FRR de K + ID, promedio de las semillas 0 y 1:

| Escenario | 4 bloques | 5 bloques | 6 bloques |
|---|---|---|---|
| Base | 32 % | 20 % | 22 % |
| Personas más parecidas | 52 % | 49 % | 45 % |
| Más deriva entre días | 47 % | 46 % | 57 % |
| Ambas | 71 % | 57 % | 75 % |
| Ambas + ruido 2,0 | 83 % | 73 % | 76 % |

Con 5 bloques: FAR-T2 10–18 % y FAR-T1 0 % (como con 4 y 6), H2 apoyada en 10 de 10 cohortes, H1 p ≤ 1·10⁻⁴. Cada corrida sortea distinto S2/S3 y las diferencias de 5–10 puntos entre corridas pueden ser azar; lo sólido es que 5 es igual o mejor que 4 en todos los escenarios y no muestra la penalización de 6 con mucha deriva. Tamaño de muestra con 5 bloques (escenario "ambas", cohorte de 40): ancho del IC de H2 de 18–24 puntos con 20 participantes, 15–17 con 30 y 14 con 40; H2 apoyada en todos los subconjuntos.

### 9.3. B: ¿veto o informativo? — **decidido: secundario**

**Decisión (2026-12-12):** B no forma parte del sistema principal ni veta en el producto (`SOUDE_B_VETO` queda como opción explícita, desactivada por defecto). Se sigue calculando y registrando; en el análisis, K + B se reporta como sistema secundario y el AUC del puntaje B como comparación. Motivo: en simulación mejora poco a K (FAR-T2 25 / 23 % contra 33 / 26 %) y su función, verificar que la respuesta es de la persona, la cumple mejor ID (AUC frente a T2 0,90 contra 0,80–0,84).

### 9.4. Tamaño de muestra

Con 20 participantes simulados, la mitad del ancho del IC 95 % fue de ±13–16 puntos para el FRR (K y K + ID) y de ±4–5 para el FAR-T2 de K + ID. Con 30 se reducirían en torno a un 18 % (√(20/30)). Para H2, la diferencia baseline − K + ID fue de 23 y 40 puntos en las dos cohortes (con el umbral normalizado del 20 %: +34,2 [19,8–47,5] y +21,8 [8,3–34,3] puntos). No se hizo un cálculo formal de potencia: si se quiere, se repite la simulación con efectos menores. **Propuesta:** 20 como mínimo para el análisis confirmatorio (meta del protocolo); 30 si el calendario lo permite, sin cambiar el análisis.

**Escenarios pesimistas** (`analysis/scenarios.py`; 20 participantes, semillas 0 / 1, K + ID con el umbral normalizado del 20 %; simulados con 4 bloques de enrolamiento, los resultados con 5 están en §9.2):

| Escenario | FRR | FAR-T1 | FAR-T2 | H2 (IC excluye 0) | H1 p |
|---|---|---|---|---|---|
| Base | 35 / 29 % | 0 % | 13 / 14 % | sí / sí (límite inferior 0) | ≤ 7·10⁻⁶ |
| Personas el doble de parecidas | 52 / 51 % | 0 % | 15 / 16 % | sí / sí | ≤ 1·10⁻⁶ |
| Doble deriva entre días | 51 / 43 % | 0 % | 10 / 12 % | sí / **no** | ≤ 2·10⁻⁵ |
| Ambas | 74 / 67 % | 0 % | 11 / 15 % | sí / sí | ≤ 3·10⁻⁶ |
| Ambas + ruido 2,0 | 84 / 81 % | 0 % | 9 / 11 % | sí / sí | ≤ 1·10⁻⁵ |

- H1 se sostiene en todos los escenarios y H2 en 9 de 10 cohortes. El FAR-T2 queda en 9–16 % gracias al umbral normalizado.
- El costo de los supuestos peores recae en el FRR: con personas más parecidas y más deriva, el sistema rechaza a 7–8 de cada 10 genuinos. H2 puede apoyarse aunque el sistema sea poco usable, así que el artículo reporta FRR y FAR-T2 juntos.
- Tamaño de muestra (escenario "ambas", cohorte de 40, subconjuntos aleatorios): el ancho del IC de H2 pasa de 23–30 puntos con 20 participantes a 21–23 con 30 y 19 con 40; H2 se apoyó en todos los subconjuntos. Con 5 bloques: 18–24 puntos con 20, 15–17 con 30 y 14 con 40, también con H2 apoyada en todos. **Propuesta:** se mantiene 20 como mínimo y 30 como meta; 40 aporta poca precisión adicional para H2.

### 9.5. Tolerancias de la compuerta

Confirmar los 20 ms y el 1 % con la medición de sincronía (`tools/measure_sync.py`: modo de tiempos y modo VEP), y los 5 epochs por clase y los 50 µV con la primera sesión técnica con el casco (sin participantes del estudio).

En el simulador, solo el bloque de lectura de 4 muestras (16 ms) ya produce una desviación máxima de alineación de unos 11 ms. El Bluetooth real añadirá jitter, así que la tolerancia de 20 ms podría quedar justa y abortar bloques válidos. **Hecho:** cada marcador recibe ahora la muestra estimada por el reloj de llegadas (`SOUDE_MARKER_ASSIGNMENT=arrival-clock`, por defecto). En el simulador, la desviación máxima baja de 7,6 a 1,5 ms. `markers.csv` guarda ambos índices, así que la asignación anterior se puede reconstruir. La sesión técnica confirma con el VEP que la cadena real no tiene desfases grandes ni jitter; si el reloj de llegadas fallara con el Bluetooth real, se vuelve a `received` con la variable de entorno.

### 9.6. Ruido del simulador

El `noise_scale` 1,4 es provisional. Recalibrarlo con `calibrate_mock_noise.py --record` en la sesión técnica y repetir esta sección antes de congelar.

## 10. Desviaciones

| Fecha | Cambio | Motivo |
|---|---|---|
| — | — | — |

## 11. Congelamiento

| | |
|---|---|
| Fecha | |
| Commit del software | |
| Aprobado por | |

Comandos del análisis confirmatorio:

```bash
python analysis/run_study.py --logs <datos del estudio> --out results/study --boot 2000 --seed 0
```

Hace inventario frente al protocolo, manifiesto SHA-256 de los datos, evaluación completa (`evaluate.py --headset-only`) y `summary.md` con el commit, la huella de los datos, los parámetros de este plan (marca cualquier desviación) y el veredicto de H1 y H2, más las figuras del artículo (`analysis/figures.py`: ERP promedio, ΔP300 por participante, FRR frente a FAR-T2 por sistema y tiempo hasta la decisión del SPRT). Se corre con el árbol de git limpio: el resumen avisa si hay cambios sin commit. El ensayo con `--simulate 20` recorre los mismos pasos.
