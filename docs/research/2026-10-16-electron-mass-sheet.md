# Hoja de experimento: corrección de la masa del electrón (2026-10-16)

Pendiente de aprobación del usuario. Regla de proceso: hoja antes de cualquier cosa de más de 1 h; máximo 2 fallos
por línea; umbral fijado antes de ver el resultado.

## Hecho de partida (aclaración del organizador, ~2026-10-14)

"The electron-mass correction was applied only to the hidden test set (not the Enveda-180 data in train.parquet or
the Enveda-180 Zenodo release). To apply the same correction to those datasets, subtract 0.000548 Da from
positive-mode m/z values." (`discussion/CLARIFICATIONS/Consolidated open questions…txt`)

Comprobado hoy: el `test.parquet` visible de Kaggle sigue siendo el del 2026-09-15 (mismo tamaño y fecha), es
decir, **sin corregir**. Solo el test oculto, el que se puntúa, está corregido.

## Por qué podría importar

0.000548 Da son ~1.7 ppm a 330 Da. Las tolerancias de picos (0.01 Da en la comparación de espectros, 0.005 Da en
fragmentos) hacen que en los picos el efecto sea despreciable. Pero la **masa del precursor** entra en tres sitios
donde 1.7 ppm no es despreciable:

1. Variable `mass_error_ppm` del ranker (`src/ranker_features.py:66`, valor absoluto). En nuestras cohortes la
   respuesta correcta tiene un error mediano de **0.7-1.5 ppm** (tuning 0.72, internal_val_np 0.68, report A 1.51,
   report B 1.07; medido hoy en `data/processed/ranker_gfi/parts`). El desfase es del mismo tamaño que la señal
   entera.
2. Desempate por error de masa al ordenar (`src/channel2.py:312-317`) y orden de respaldo (`channel2.py:336`).
3. Ventana de 8.5 ppm al buscar espectros de referencia de enveda-180: un desfase de 1.7 ppm mueve qué
   referencias quedan dentro en los bordes.

Lo que no sabemos: si el ranker aprendió algo de la forma "la buena tiene ~1.5 ppm de error" que en el test
corregido ya no se cumple. El report A (enveda-np-examples, medido por Enveda) tiene el error mediano más alto
(1.51), lo que encaja con un desfase sin corregir, pero no está comprobado.

## Paso 0: premisa (CPU, sin envíos; ~3 GB de descarga + <30 min)

Descargar `train.parquet` (3.0 GB; hay ~12 GB libres). Para cada biblioteca y modo de ionización, calcular el error
**con signo** del precursor frente a la masa teórica (fórmula + aducto con `config.ADDUCTS`).

- La premisa se cumple si los espectros en modo positivo de enveda-180 tienen una mediana desplazada en
  ≈ +0.000548 Da (±0.0002) respecto a las bibliotecas públicas y al modo negativo de enveda-180.
- Se mira también enveda-np-examples y el test visible (este último solo en la distribución del mejor candidato,
  sin respuesta), para saber a qué filas aplicar la resta.
- Si no aparece ningún desplazamiento: la línea se cierra aquí (fallo 1 de 2), sin más coste.

## Paso 1: medir el daño hoy (CPU, horas; el usuario lo lanza desde su terminal)

Reconstruir las filas del ranker de report A y report B (`scripts/build_ranker_dataset.py`) con las consultas
**corregidas**, que es lo que el kernel ve en el test oculto. Evaluar el ranker actual (bolsa sin class1_tims) con
consultas corregidas y sin corregir.

- Diferencia ≈ 0: el ranker no depende del desfase. Se cierra (fallo 1 de 2).
- Diferencia negativa (las consultas corregidas puntúan peor): el desajuste nos está costando hoy. Pasar al paso 2.

## Paso 2: arreglo (CPU, horas)

Reentrenar el ranker con la resta aplicada a las filas afectadas del entrenamiento (las que confirme el paso 0) y
evaluar con consultas corregidas.

**Regla (fijada antes de ver datos):** se adopta si, con consultas corregidas, B2 ≥ +0.005 con IC 95 % > 0 frente
al ranker actual y A1 ≥ −0.005. Luego un envío de comprobación, con la misma vara de adopción del LB de siempre.
**Predicción:** entre 0 y +0.010; lo más probable cerca de 0, porque `mass_error_ppm` no es de las variables más
importantes del ranker (no comprobado: mirar su importancia en el paso 1).

## Pendiente aparte (no forma parte de esta hoja)

Subir la bolsa del ranker sin class1_tims (`ranker_gf_ra_notims_0.615_*`) y su envío (~0.362 previsto frente a
0.359). Aprobado en principio el 2026-10-15; pedir confirmación antes de la subida del dataset y del envío.

## Resultado del paso 0 (2026-10-16, `scripts/electron_mass_premise.py`, 25 s; tablas en `data/processed/electron_mass/`)

Error con signo del precursor (masa neutra medida − masa exacta de la estructura), mediana, filas a menos de 0.01 Da
(97.7 % de 2.18 M filas con aductos del test):

| Biblioteca | Positivo | Negativo |
|---|---|---|
| bibliotecas públicas (media ponderada) | +0.000002 Da | −0.000004 Da |
| enveda-180 (610 k / 212 k filas) | **+0.000713 Da (2.2 ppm)** | +0.000248 Da (0.75 ppm) |
| enveda-np-examples (795 / 389 filas) | **+0.000676 Da (1.9 ppm)** | +0.000161 Da (0.45 ppm) |

**La premisa se cumple**: en modo positivo, enveda va +0.00071 Da por encima de las públicas (el umbral era
0.000548 ± 0.0002). La diferencia entre positivo y negativo dentro de enveda-180 es de 0.000465 Da (0.85 masas de
electrón). Lectura (mía): hay un desfase de calibración de enveda de ~+0.0002 Da en ambos modos, más el electrón
en positivo. **También afecta a enveda-np-examples (report A)**, no solo a enveda-180. Tras la corrección, el test
oculto debería quedar en ~+0.00017 Da en positivo, frente a los +0.0007 de todos nuestros datos locales de Enveda.
[M+H]+ es el aducto dominante (588 k filas en enveda-180, +0.00072). Sin comprobar: el test visible (no tiene
respuestas); por el archivo sin cambios, se espera que esté como np-examples.

**Consecuencia para el paso 1**: hoy el kernel compara el test oculto (corregido) con un ranker que aprendió que
en los datos de Enveda la buena respuesta está ~2 ppm "por encima". Hay que medir cuánto cuesta.

Opción barata para el paso 1 (propuesta, no aprobada): recalcular `mass_error_ppm` en las filas guardadas de
report A / report B / internal_val_np restando 0.000548 Da a las consultas positivas de Enveda (masa de cada
candidato desde `pool.parquet`, 34 MB, dataset `alherma7/casmi2026-pool`) y puntuar con la bolsa guardada. Es
aproximado: el modo de cada extracción no se guarda, así que se asumiría el modo dominante de la molécula. Minutos
de CPU, sin reconstruir nada.

## Resultado del paso 1 (2026-10-16, `scripts/electron_mass_step1.py`; tabla en `data/processed/electron_mass/step1.csv`)

Hallazgo del montaje: de todas las tablas del ranker, **solo las consultas del report A vienen de Enveda**
(enveda-np-examples). tuning, internal_val_np y report B consultan bibliotecas públicas, sin desfase. El ranker
aprende `mass_error_ppm` sobre todo de datos públicos (error de la respuesta correcta ~0.7 ppm), que ya se parecen al
test corregido. Las extracciones del report A se reprodujeron exactamente (mismas filas y semillas; comprobado contra
`target_mass` y `mass_error_da` guardados). Con la corrección, el error mediano de la respuesta correcta en el report A
pasa de 1.51 a 0.73 ppm. El control reproduce el `report_a.csv` guardado de notims 0.615.

Brazos (bolsa sin class1_tims, share 0.615, fuera de pliegue, orden de referencia z(ranker) + 0.25 z(ISDB)):
C = entrenado y evaluado sin corregir (lo de siempre); H = modelos de C sobre el report A corregido (lo que pasa hoy
en el test); F = entrenado con el report A corregido y evaluado corregido.

| Corte | Comparación | Δ | IC 95 % |
|---|---|---|---|
| A2 | H − C (efecto del desfase hoy) | +0.0074 | [−0.0005, +0.0158] |
| A1 | H − C | −0.0078 | [−0.0128, −0.0039] |
| A2 | F − H (arreglo) | −0.0024 | [−0.0121, +0.0077] |
| A1 | F − H | +0.0015 | [−0.0070, +0.0097] |
| B2 | F − C (report B sin cambios; solo cambia el entrenamiento) | −0.0058 | [−0.0135, +0.0015] |

**Lectura según la regla: NO SE ADOPTA** (A2 F − H no llega a +0.005). Fallo 1 de 2. Con estos números, la línea
se da por cerrada: no hay daño que arreglar.
- Hoy el desfase no nos cuesta en la Clase 2 (en todo caso +0.007, dentro del ruido) y apenas nada en la Clase 1
  (−0.008: < 1 molécula del LB, y el reentrenamiento no lo recupera).
- Reentrenar con la corrección no aporta nada.
- El B2 F − C (−0.006 con datos idénticos de report B) da una medida del ruido que causa perturbar el entrenamiento:
  ~0.006, coherente con el "~0.02 por semilla" del foro para un solo modelo.
- Para la validación: el desfase no distorsiona de forma apreciable el report A como juez (A2 0.670 → 0.677
  corregido).
