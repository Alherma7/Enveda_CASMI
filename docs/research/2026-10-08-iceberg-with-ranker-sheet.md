# Hoja de experimento: ICEBERG sobre el ranker, simulado en la inferencia (2026-10-08)

Aprobado por el usuario el paso 0 ("prepáralo sí", 2026-10-08). El paso 1 se decide después de leer el paso 0.
Regla de proceso: hoja → script que guarda tablas → notebook que ejecuta el usuario → decisión.

## Por qué se reabre ICEBERG

ICEBERG es un **simulador de espectros**: toma la estructura de un candidato y predice el espectro que daría en el
aparato; si se parece al espectro medido, el candidato sube. Ya usamos uno antiguo (ISDB, hecho con CFM-ID), que
solo tiene espectro para un tercio de los candidatos.

El 2026-10-05 la premisa de ICEBERG no pasó (fallo 1 de 2) y se aparcó. Tres cosas han cambiado:

1. **El listón de entonces era más duro que el que pasó ISDB.** Se pidió a ICEBERG +0.02 *encima* de ISDB en las
   moléculas de report B que el simulador no vio. Releyendo esas mismas tablas
   (`data/processed/iceberg/report_rows_B.parquet`, 274 moléculas, fórmula, mismo peso):

   | Señal añadida a la fórmula | Ganancia |
   |---|---|
   | ISDB solo | +0.010 [+0.001, +0.022] |
   | ICEBERG solo | +0.015 [+0.008, +0.024] |
   | Los dos | +0.021 [+0.011, +0.032] |
   | ICEBERG sobre ISDB | +0.010 [−0.001, +0.021] |

   ISDB, con esa vara, da +0.010, y luego dio +0.013 (fórmula) y +0.019 (ranker) en el LB. En contra: en las 36
   moléculas no vistas de report A, ICEBERG no añade nada sobre ISDB (−0.004 [−0.029, +0.018]).
2. **El coste que lo frenó no aplica.** Se descartó el envío porque simular todo el pool eran ~20 h de GPU. Los
   notebooks públicos de 0.42 simulan **en la inferencia**, solo los ~60 mejores candidatos de cada molécula: unas
   25.000 simulaciones para 400 moléculas, ~10 min de GPU según sus cifras (nuestra medida: 60 espectros/s en T4 × 2).
3. **Ahora ordena un ranker**, y a ese ranker ISDB le sumó +0.019 en el LB por fuera. La premisa del 10-05 se midió
   sobre la fórmula.

## En qué se apoya (etiquetado)

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| Simuladores en la receta pública | notebook público (`casmi26-silent-failures-in-the-public-pipeline`) | con los simuladores caídos 0.393 frente a 0.415 declarado; "roughly +0.03" | no es una ablación limpia; ellos no tienen ISDB, así que parte de ese efecto ya lo tenemos |
| Peso de los simuladores 0.5 → 1.0 | notebooks públicos (escalera entre versiones) | +0.007 | por debajo del ruido |
| ICEBERG frente a ISDB con la misma vara | medida propia (tabla de arriba) | igual o mayor que ISDB en report B no vistas | sobre la fórmula, no sobre el ranker; report A no vistas no lo confirma (n = 36) |
| ISDB sobre el ranker | medida propia en el LB | +0.014 (0.5) y +0.019 (0.25) | — |
| Defecto de ISDB | medida propia (notebooks 15 y 16) | las correctas sin espectro simulado pierden −0.03; ISDB cubre 33–42 % de los candidatos, ICEBERG 98–99 % | — |

Ningún artículo respalda una cifra para esta competición. Revisión del 2026-10-08: los cuatro notebooks públicos
de 0.417–0.421 no traen ablaciones ni importancias de variables; no hay evidencia pública del valor de las
variables de la etapa 2 del segundo motor.

## Paso 0 — Comprobación local (aprobado)

**Pregunta.** Con el ranker de la referencia (v35: z(ranker) + 0.25 · z(ISDB)), ¿sumar ICEBERG por fuera hace daño
en local? Si no lo hace, el paso 1 merece su coste.

**Qué se hace.** Nada de GPU ni de envíos. Los espectros de ICEBERG de los candidatos de report A y B ya están en
disco (simulados el 10-05; `iceberg_library_{pos,neg}.parquet`). Se reconstruyen los mismos sorteos de espectros de
consulta que usaron las tablas del ranker (se comprueba recalculando `isdb_sim` y exigiendo que salga idéntico), se
calcula el parecido con el espectro de ICEBERG de cada candidato y se reordena.

- Puntuaciones del ranker: las de la validación por turnos del control (`--isdb-control`), es decir, cada molécula
  puntuada por modelos que no la vieron. Para report B hay que volver a lanzar ese entrenamiento guardando también
  sus filas (~4 min de CPU; debe reproducir las puntuaciones de report A ya guardadas).
- Script `scripts/iceberg_ranker_posthoc.py` → `data/processed/iceberg/ranker_posthoc/{summary.csv, groups.parquet}`.
- Notebook `17_iceberg_with_ranker`, que ejecuta el usuario.

**Qué se compara** (pareado por molécula, media de sus 5 sorteos):

| Brazo | Orden |
|---|---|
| Referencia local (v35) | z(ranker) + 0.25 · z(ISDB) |
| **ICEBERG a = 0.5 (decide)** | referencia + 0.5 · z(ICEBERG) |
| a = 0.25 y a = 1.0 | igual, solo para ver la forma |
| ICEBERG en lugar de ISDB | z(ranker) + 0.5 · z(ICEBERG); informativo |
| Apagado con librería | a = 0.5, pero sin ICEBERG en las moléculas con coincidencia de librería ≥ 0.9 (como la receta pública); informativo |

"z" pone cada señal en la misma escala dentro de los candidatos de una molécula; un candidato sin espectro
simulado recibe 0. a = 0.5 es el valor inicial de la receta pública, el mismo criterio con el que se fijó ISDB.

**Cortes que se informan:** report A Clase 2 (A2), report A Clase 1 (A1) y report B (B2); cada uno separado en
moléculas que ICEBERG **vio** al entrenarse (MassSpecGym) y **no vio**; y en correctas con y sin espectro de ISDB
(si ICEBERG arregla el defecto de ISDB, la mejora debe estar en las que no lo tienen).

**Lectura fijada antes de ver ningún resultado** (el mismo criterio que el paso 1 de ISDB y que la condición de
sondeo del 10-05: en local solo se veta el daño, la ganancia la juzga el LB):

1. Decide a = 0.5. No se elige el mejor peso.
2. **Se pasa al paso 1 si:** A1 (las 250 moléculas) ≥ −0.005 respecto a la referencia local **y** B2 no vistas
   (274) ≥ 0 respecto a la referencia local.
3. Si falla cualquiera de las dos, la línea ICEBERG se cierra (fallo 2 de 2).
4. A2 no decide: 214 de sus 250 moléculas las vio el simulador, y solo quedan 36 limpias.
5. Comprobación previa: ranker − fórmula debe reproducir A2 +0.088 y A1 −0.002 (±0.002). Si no, se para.

**Predicción (antes de ejecutar).** B2 no vistas: entre +0.003 y +0.012 sobre la referencia. A1: entre −0.005 y
+0.005. A2 en las vistas subirá más (hasta +0.02), inflado por haber visto el espectro real.

**Coste.** ~2 h de trabajo, ~10 min de CPU, 0 GPU, 0 envíos.

## Paso 1 — Solo si el paso 0 pasa (esbozo; se detallará antes de empezar)

- **Kernel de envío con GPU** que simula con ICEBERG, en la inferencia, los mejores candidatos de cada molécula
  (pesos de MassSpecGym, aprobados por el organizador; los entrenados con NIST no se tocan).
- **Riesgo principal:** el kernel de envío no tiene internet; hay que empaquetar `ms-pred`, DGL y sus dependencias
  como dataset. Los notebooks públicos documentan un fallo silencioso por una rueda de RDKit incompatible con la
  versión de Python (−0.03 sin ningún error visible): el kernel debe parar con error si el simulador no corre.
- Sin decidir: si la ejecución de puntuación con GPU consume la cuota semanal de 30 h (comprobar antes).
- Sonda al LB con el listón de siempre: ≥ referencia vigente se adopta; +0.006 mejora demostrada; −0.006 daño y
  cierre de la línea. Las referencias se vuelven a anotar tras el recálculo del LB del 2026-10-09 (cambio de
  métrica y corrección de masas del test).
- Trabajo estimado: 10–15 h.

## Resultado del paso 0 (2026-10-08)

Tablas: `data/processed/iceberg/ranker_posthoc/{summary.csv, groups.parquet}`. Notebook
`notebooks/17_iceberg_with_ranker.ipynb`, pendiente de que lo ejecute el usuario (los hallazgos se rellenan después).

- **Comprobaciones:** el entrenamiento de control repetido reproduce exactamente lo registrado (A2 +0.0882,
  A1 −0.0019 frente a la fórmula; mismas iteraciones por pliegue). Los sorteos de consulta reconstruidos reproducen
  el `isdb_sim` guardado en todas las filas. La referencia local − ranker da A2 +0.044 y A1 +0.018, lo ya medido en
  el notebook 15.
- **Lo que decide (a = 0.5, con ICEBERG − referencia):**

  | Corte | Diferencia | Condición |
  |---|---|---|
  | A1, las 250 | **−0.0048** [−0.015, +0.005] | ≥ −0.005: cumple, por dos diezmilésimas |
  | B2 no vistas (246) | **+0.011** [−0.007, +0.029] | ≥ 0: cumple |

  **Por la regla fijada, el paso 1 queda abierto.** La predicción (B2 no vistas +0.003 a +0.012; A1 ±0.005) acertó
  las dos. B2 no vistas son 246 y no 274 porque en 28 la correcta no está nunca entre los candidatos (acierto 0 en
  todos los brazos).
- **Aviso que la regla no recogía:** en las moléculas de report A que ICEBERG no vio, las más parecidas a la Clase 2
  del test, el signo es negativo: A2 −0.025 [−0.097, +0.038] (n = 34) y A1 −0.024 [−0.048, −0.003] (n = 36). Son
  pocas y el intervalo de A2 incluye el 0, pero no apoyan la ganancia. Juntando las no vistas de A2 y B2 (280): +0.006.
- **Vistas (inflado):** A2 +0.025, B2 +0.052. Es la ventaja de haber entrenado con el espectro real.
- **El mecanismo sí aparece:** donde la correcta no tiene espectro de ISDB, ICEBERG recupera lo que ISDB quita:
  A2 +0.035 [+0.009, +0.064] (ISDB les quitaba −0.033), B2 +0.035 [+0.018, +0.052] (−0.009), A1 +0.008 (−0.031).
  Donde sí lo tiene: A2 +0.013, B2 +0.019, A1 −0.008. Cobertura de la correcta: ISDB 78 % / 42 % (A / B),
  ICEBERG 98–100 %.
- **Forma (no decide):** a = 1.0 daña (A1 −0.021; A1 no vistas −0.098; B2 no vistas −0.016): más peso no es mejor,
  igual que pasó con ISDB. a = 0.25: A1 +0.002, B2 no vistas +0.013, A2 no vistas −0.013. ICEBERG en lugar de ISDB
  es peor que los dos juntos en report A (A1 −0.015, A2 −0.008) y parecido en B. Apagarlo con coincidencia de
  librería ≥ 0.9: A1 −0.002, B2 no vistas +0.010.
- **Lectura:** no hay daño por la regla, pero es un aprobado justo. El efecto esperable en el LB es pequeño y de
  signo incierto en las moléculas tipo test. El paso 1 (10–15 h y un kernel con GPU) se decide con el usuario.
  Elegir ahora a = 0.25 o el apagado con librería porque salen mejor aquí sería afinar contra report A; si se usan
  en el paso 1 debe ser por una razón fijada antes (la receta pública apaga los simuladores con librería ≥ 0.9; a
  ISDB el LB le sentó igual o mejor con 0.25 que con 0.5).

## Paso 1a — Prueba de instalación sin internet (aprobada por el usuario el 2026-10-08)

Es el riesgo que puede tumbar el paso 1, así que se comprueba antes de invertir las 10–15 h.

- `kaggle/iceberg_env_build` (con internet, sin GPU): construye el entorno de ICEBERG (clon de `ms-pred`, su entorno
  de `uv` y el Python 3.11 de `uv`) bajo `/tmp/iceberg_env` y lo empaqueta en `iceberg_env.tar`.
- `kaggle/iceberg_offline_test` (**sin internet**, con GPU, unos minutos): monta la salida del anterior, desempaqueta
  en la misma ruta (así no hay que reescribir ninguna ruta interna), y simula 300 estructuras × 6 espectros con el
  Python del entorno en un subproceso, como haría el kernel de envío. Para con error si falta cualquier pieza.
- **Pasa si** el segundo kernel termina sin error y escribe `offline_test.json`. Se anotan el tiempo de desempaquetar
  y los espectros por segundo, que deciden si cabe en las 9 h del envío.

**Resultado (2026-10-09): PASA.** Los dos kernels terminaron sin error (`casmi2026-iceberg-env-build`, 3 min, tar de
7.5 GB, `ms-pred` fijado en el commit 708148c; `casmi2026-iceberg-offline-test` v1) y el segundo escribió
`offline_test.json`:

| Medida | Valor |
|---|---|
| Espectros simulados sin internet | 1.800 de 1.800 (0 fallos), torch 2.6.0+cu124, una Tesla T4 |
| Desempaquetar el entorno | 172 s |
| Cargar el modelo | 1,8 s |
| Simular | 55 s → **32,7 espectros/s con una GPU** |
| Total del kernel | 250 s |

Lectura: el riesgo de instalación queda resuelto. Con una sola GPU, las ~25.000 simulaciones del test visible (400
moléculas × ~60 candidatos) serían unos 13 min, más 3 min de desempaquetar; cabe con mucho margen en las 9 h. Lo que
esta prueba no mide: el kernel de envío completo (ranker + simulador en el mismo proceso de puntuación) ni si la
ejecución de puntuación con GPU gasta cuota semanal. El paso 1 sigue pendiente de la decisión del usuario.
