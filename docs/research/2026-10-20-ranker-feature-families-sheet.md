# Hoja: familias de variables del ranker que nos faltan (2026-10-20)

**Estado: pre-registro, escrito antes de construir las tablas. Revisión independiente antes de ejecutar (regla del
usuario).** Paso 2 de la auditoría del 20-10 (`2026-10-20-audit-of-closed-lines.md`, fila "Ranker y jueces locales",
punto 3).

## Qué es, en llano

El ranker ordena los candidatos con 38 variables. El motor público de Özer usa ~90. Las que nos faltan nunca se
midieron: la auditoría lo marcó como "la palanca de ordenación sin probar más grande". Esta hoja añade las familias que
faltan (reimplementadas a partir de nuestra lectura del 30-09, `2026-09-30-ozer-ranker-study.md`, sección 1; el código
de Özer no está en este Mac) y mide si el ranker ordena mejor con ellas.

**Qué no es una repetición:** el "ranker de evidencia" del 30-09 (fragmentación + vistas de FPNet, parado con +0,012)
era un ranker con compuerta y fórmula fija; sus variables **ya están dentro** del ranker sin compuerta actual (bloque
`EVIDENCE_FEATURES`). Lo de esta hoja son familias que nunca entraron.

## Bloque nuevo (`src/evidence2.py`, `ranker_features.EV2_FEATURES`, 23 columnas)

| Familia | Columnas | Qué dice |
|---|---|---|
| Subfórmula (9) | `sub_explained`, `sub_count`, `sub_top10`, `sub_rank`, `sub_gap`, `formula_share`, `n_formulas`, `formula_is_top`, `n_heavy` | Qué parte del espectro se explica con trozos de la fórmula del candidato (±0,005 Da, 0..n_H+1 hidrógenos); separa fórmulas, no isómeros |
| FPNet (5) | `fp_softmax`, `fp_entropy`, `fp_top2_gap`, `fp_tan_thr`, `fp_nbits` | Probabilidad del candidato en el grupo, cuán segura está la red, Tanimoto a la huella predicha binarizada |
| Análogos (5) | `analog_top3`, `analog_logsum`, `analog_n05`, `analog_np`, `analog_np_rank` | Varios análogos a la vez (no solo el mejor) y análogos solo de productos naturales (estructura en COCONUT) |
| Prioridades (2) | `mass_error_rank`, `n_query_peaks` | |
| Interacciones (2) | `analog_x_fz`, `frag_x_fz` | z(análogo)·z(FPNet), z(fragmentos)·z(FPNet) |

**Fuera, con motivo:**
- **Verosimilitud de Bernoulli de FPNet (y su rango y hueco):** es f·z más una constante por grupo (Σ b·log p +
  (1−b)·log(1−p) = b·z + Σ log(1−p); prueba `test_bernoulli_likelihood_is_fz_plus_a_constant`). Ordena exactamente
  igual que `fp_raw` (en la prueba de humo, rango medio de la verdad 3,66 en las dos). Sería un duplicado.
- **Cabeza de elementos:** necesita una salida de FPNet que predice recuentos de C/N/O; la nuestra no la tiene
  (reentrenar FPNet queda fuera de este paso).
- Generados y cross-encoder: cero en Özer por defecto.

## Prueba de humo (20 moléculas de report A, Clase 2, antes de la hoja)

- Tiempo: 58 s con y sin el bloque → reconstruir cuesta lo mismo que antes.
- Las 38 columnas existentes salen **idénticas** con y sin `--ev2` (determinista).
- Sin NaN. Rango medio de la verdad: `analog_np_rank` 3,6 (como `analog_rank` 3,4); `sub_rank` 7,5 y
  `formula_is_top` de la verdad 0,45 frente a 0,48 de media: la subfórmula explica ~93 % de la intensidad casi en
  cualquier candidato, probablemente aporta poco. No se cambia nada por esto (20 moléculas, sin ranker).

## Ejecuciones (versión tras la revisión, ver abajo)

**1. Construcción (terminal del usuario, ~2–2,5 h en total, reanudable; mantener el Mac despierto):**

```
caffeinate -i python scripts/build_ranker_dataset.py --evidence --libagg --isdb --ev2 --out data/processed/ranker_gfx
caffeinate -i python scripts/build_ranker_dataset.py --condition class1 --evidence --libagg --isdb --ev2 --out data/processed/ranker_gfx_c1
```

**2. Fusión:** las 23 columnas nuevas se pegan a las tablas de referencia (`ranker_gfi*`), que no cambian en nada más:

```
python scripts/merge_ev2_columns.py data/processed/ranker_gfi data/processed/ranker_gfx data/processed/ranker_gfi_ev2
python scripts/merge_ev2_columns.py data/processed/ranker_gfi_c1 data/processed/ranker_gfx_c1 data/processed/ranker_gfi_ev2_c1
```

**3. Entrenamientos** (configuración de la referencia v42/v43; lecturas con las etiquetas de la métrica, entrenamiento
con la plana). El brazo de control C **es** `results_mk_pm` (mismas tablas, mismas variables, mismas semillas); su
ruido de semilla es `results_mk_pm100`.

```
COMMON="--data data/processed/ranker_gfi_ev2 --data-c1 data/processed/ranker_gfi_ev2_c1 --isdb-control --with-report-a --c1-share 0.615 --metric-labels data/processed/ranker_gfi/metric_twins.parquet"
python scripts/train_ranker_gatefree.py $COMMON --tag _ev2_ctrl                      # C0: debe reproducir results_mk_pm
python scripts/train_ranker_gatefree.py $COMMON --ev2 --tag _ev2                     # X
python scripts/train_ranker_gatefree.py $COMMON --ev2 --seed-offset 100 --tag _ev2_s100   # X′
```

**4. Comparación:** `scripts/metric_labels_compare.py <C> <X> --twins … --libhit` (X − C), `<X> <X′>` (ruido de X).

## Controles (paran si fallan)

1. **Fusión:** por tabla, (molécula, sorteo, candidato) único y el mismo conjunto en las dos construcciones, y la
   misma etiqueta (`merge_ev2_columns.py` para si no). Se anota la parte de filas con deriva de máquina en
   lib/fragmentos/análogos/ISDB (informativo; en report A, prueba del revisor: 0,1–1,5 %).
2. **C0 = results_mk_pm:** las columnas `score` de `oof_rows_report_{a,b}` idénticas (las variables y semillas son
   las mismas; las columnas añadidas no se usan). Si no, se para.

## Regla (fijada antes de construir; enmendada tras la revisión, antes de construir)

Cortes: class2 OOF, class1_np, A2, A1, B2. Ruido de un corte = max(|X′ − X|, |R_pm′ − R_pm|) de ese corte.

- **Pasa a sonda del LB** si:
  (a) B2: X − C ≥ max(+0,005, ruido) con IC inferior > 0, **o** A2: X − C ≥ max(+0,010, ruido) con IC inferior
  > 0; **y**
  (b) el otro de los dos (A2 o B2) con media ≥ 0; **y**
  (c) ni class1_np ni A1 con media < −0,005; **y**
  (d) en el corte que cumple (a), la parte "sin acierto de librería en el 1.º de la fórmula" tiene media ≥ 0 (la
  ganancia de los grupos con acierto de librería es la que no se transfirió en septiembre).
- **Si no pasa:** fallo 1 de 2. Antes de un segundo intento: ablación por familia (exploratoria) y hoja nueva.
- **Sonda del LB (solo si pasa), hoja de envío aparte con URL:** v43 con el ranker reentrenado con las 61 variables
  (`--final-bag`). Trabajo pendiente para eso: añadir EV2 a `ranker.ALL_FEATURES` (si no, `ranker.load` rechaza el
  modelo), un `uses_ev2` y pasar `with_ev2` en `channel2.rank_evidence`, y la comprobación de paridad con el
  `*_check.parquet` del modelo. Se adopta si LB ≥ 0,369 (misma vara que v43 frente a v42). Es una vara de **no
  inferioridad**: con ruido ~0,013, no demuestra ganancia; la prueba de ganancia es la local.

**Predicción:** class2 OOF +0,005 a +0,015; A2 +0,000 a +0,015; B2 +0,000 a +0,010; A1 ±0,005. Base: el bloque
`EVIDENCE` del 30-09 dio +0,012 en el ranker con compuerta; aquí la mayor parte es información parcialmente presente
(análogos y FPNet ya están), así que espero menos. Lo más probable: pequeño, cerca del ruido.

## Revisión independiente antes de ejecutar (2026-10-20): "ejecutar tras pequeños arreglos"

El revisor reconstruyó report A completo en este Mac y lo comparó con la tabla de referencia. Sin fugas de la etiqueta
en ninguna de las 23 columnas; correctos el manejo del electrón, el rango de hidrógenos, la máscara de productos
naturales y las interacciones. Cambios hechos:

- **Bloqueante, arreglado:** el control 1 original (tablas idénticas) no podía pasar: mismas 104.931 filas y claves,
  pero `fp_raw` difiere por ruido de coma flotante en casi todas (máx. 2,4e-3, otra máquina y otras versiones de
  torch/numpy/RDKit) y lib/fragmentos/análogos cambian en el 1–2 % de las filas. Solución: pegar las columnas nuevas
  a las tablas de referencia (`scripts/merge_ev2_columns.py`); C pasa a ser la referencia exacta.
- **Arreglado:** añadido el reparto "con / sin acierto de librería en el 1.º de la fórmula" (`--libhit`) y la
  condición (d).
- **Arreglado:** comandos completos con `--data`/`--data-c1` (sin ellos C entrenaría en las tablas viejas).
- **Arreglado:** la integración en el kernel es más que `submission.py` (ver regla).
- **Menores arreglados:** `analog_np_rank` = n también cuando hay análogos pero ninguno natural; `analog_top3`
  rellena con ceros como `lib_top3`.
- **Anotado, sin cambio:** la verosimilitud de Bernoulli sí añade una constante por grupo (Σ log(1−p), confianza de
  la red en los bits negativos), no solo un duplicado; no se añade ahora. `fp_softmax` ordena igual que `fp_z` y
  `mass_error_rank` igual que `mass_error_ppm` (transformaciones, no información nueva); `sub_*` es constante dentro
  del grupo en el 37 % de los grupos; `fp_nbits` y `n_heavy` son "prioridades" del candidato (riesgo leve de
  aprender "cómo es un ejemplo típico", como la popularidad). Tiempo real ~0,3 s por grupo → ~2–2,5 h.

## Coste

Construcción ~2–2,5 h CPU (terminal del usuario). Tres entrenamientos ~3–5 min cada uno. Sin GPU. Un envío solo si
pasa.

## Resultado (2026-10-21): NO pasa, el bloque EV2 no se adopta

Construcción en el Mac: Clase 2 en 64 min, Clase 1 en 37 min; mismas moléculas, recall y espectros por molécula que
`ranker_gfi*`. **Control 1:** las 7 tablas con las mismas claves y etiquetas; deriva de máquina en las columnas viejas
(informativa): lib 0,03–0,24 %, ISDB 0,03–0,17 %, análogos 0,5–2,2 %, fragmentos 0,8–3,3 % de las filas. **Control 2:**
C0 (`results_ev2_ctrl`) = `results_mk_pm` bit a bit en `oof_rows_report_{a,b}` (diferencia máxima 0). Cada
entrenamiento tardó ~2 min.

| corte | X − C | X′ − C | ruido X (X′ − X) | ruido C (C100 − C) |
|---|---|---|---|---|
| B2 (report B) | +0,0030 [−0,0078, +0,0134] | +0,0039 [−0,0080, +0,0158] | +0,0009 | −0,0031 |
| A2 | −0,0033 [−0,0146, +0,0075] | −0,0084 [−0,0204, +0,0032] | −0,0051 | −0,0080 |
| class2 OOF | −0,0011 [−0,0053, +0,0030] | +0,0031 [−0,0015, +0,0077] | +0,0043 | −0,0020 |
| A1 | +0,0062 | +0,0032 | −0,0030 | +0,0011 |
| class1_np | +0,0003 | +0,0002 | −0,0001 | −0,0006 |

**Regla:** ni B2 (≥ +0,005 con IC > 0) ni A2 (≥ +0,010 con IC > 0) pasan con ninguna de las dos semillas; la Clase 1
no se resiente. Sin sonda de LB. Lo único fuera del ruido: Clase 2 con gemelo de la métrica −0,021 y −0,020
[IC < 0] en las dos semillas (137 moléculas; el total no se mueve). La predicción ("pequeño, cerca del ruido") se
cumplió por abajo: las 23 columnas no traen información que el ranker no tuviera ya por los análogos, FPNet y los
fragmentos. Es el fallo 1 de 2 de la línea "familias de variables del ranker".

El cableado de inferencia (`ranker.uses_ev2`, `ALL_FEATURES` con EV2, `with_ev2` en `rank_evidence`, `EV2_BAG` en el
kernel, sin activar) queda en el código, revisado por un agente independiente sin bloqueantes; tablas
`ranker_gfi_ev2*` conservadas.

### Revisión del negativo (2026-10-21, pedida por el usuario: "me parece raro que nunca hayamos podido mejorar el ranker")

Sobre report B (clase 2, 1.905 grupos con la verdad), con las puntuaciones OOF del control:

- **Las columnas entraron:** 61 variables frente a 38; sin NaN, rangos razonables.
- **Techo de la familia de fórmula:** un oráculo que pone delante los candidatos con la fórmula de la verdad lleva el
  ranker de 0,5326 a 0,5647 en B2 (+0,032) y de 0,6235 a 0,6308 en A2 (+0,007). Mediana del 80 % de los candidatos con
  la misma fórmula que la verdad (isómeros); solo el 19 % de los grupos de B son 100 % isómeros, pero el ranker ya
  separa casi todas las fórmulas distintas.
- **Información residual:** en los 20.196 pares (candidato equivocado por encima de la verdad), las columnas de
  subfórmula empatan en el 97–98 %; `fp_softmax` ≡ `fp_z` (0,196 ambas); las de análogos repiten el error del ranker
  (0,40–0,44). La única con algo propio es `fp_nbits` (0,61 a favor de la verdad sin empates), ya presente en el modelo X.
- **Defecto anotado:** tolerancia fija de 0,005 Da (≈ 25 ppm a m/z 200) sin restricción de hidrógenos por subconjunto;
  una fórmula C23H36N4O6S explica el 30 % de picos al azar (C11H8O3: 2 %). Irrelevante con un techo de +0,03.
- **Lectura:** el negativo se mantiene. Lo que coloca a los equivocados delante es FPNet (`fp_z` prefiere al
  equivocado en el 80 % de esos pares); ninguna columna derivada de FPNet/análogos/fórmula lo corrige. Las mejoras del
  ranker han venido de cómo se entrena (sin compuerta, sin `class1_tims`) y de lo que se le suma (ISDB, popularidad),
  no de columnas nuevas. Siguiente palanca: evidencia estructural por candidato independiente de FPNet.
