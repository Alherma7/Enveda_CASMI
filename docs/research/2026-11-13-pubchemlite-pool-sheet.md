# PubChemLite en el pool, con el ranker reentrenado (hoja, 2026-11-13)

Dirección 1(a) de la revisión independiente (`2026-11-13-fable-strategic-review.md`). Retoma el punto 5b del registro
de decisiones ("aparcado como envío futuro", 2026-10-02), que nunca se construyó. La parte (b), dejar que PubChem suba
al puesto 1–2, **no** entra aquí: tendrá su propia hoja, y solo si esta da señal.

**Versión 2.** Corregida tras la revisión independiente del mismo día: 4 bloqueos y 8 mejoras, todos incorporados.
Lista al final.

## Pregunta, en simple

En cerca de la mitad del test la respuesta no está en nuestra lista de candidatos, así que esas moléculas puntúan 0.
PubChemLite es una selección curada de PubChem: ~470.000 moléculas bien documentadas, de las que ~383.000 no tenemos
(licencia CC BY 4.0). Si la añadimos al pool:

- **gana** con las moléculas del test que están en PubChemLite y no en nuestro pool;
- **pierde** porque cada molécula nueva que cae en la ventana de masa es un señuelo más que puede adelantar a la
  respuesta.

¿Qué pesa más en el test? En local solo podemos medir bien la pérdida. La ganancia solo la ve el LB.

## Qué hay de nuevo respecto a lo ya medido

- **2026-10-02** (`2026-10-02-pubchem-reopen.md`): coste en report A de −0.018 con la **fórmula** de entonces. La
  regla pre-registrada salió GO (+0.079), pero se rebajó con poblaciones que no pueden ver el beneficio. Nunca se
  envió.
- **Desde entonces:**
  - Pipeline nuevo: ranker sin compuerta (bag NOTIMS) + ISDB + popularidad encima; v43 = 0.369. Su coste no está
    medido.
  - Senanur (`discussion/SOLUTIONS/2026-10-24/senanuretin-casmi26-a-bigger-candidate-pool-lowered-my-score.ipynb`),
    con un pipeline de un motor y pool train + COCONUT como el nuestro: LB 0.258 → **0.267**, y **0.273**
    reentrenando el ranker. Su validación local predijo daño (−0.035). En el mismo experimento, ChEBI + LIPID MAPS
    (−0.005) y PubChem top-250k (−0.021) restaron.
- **Estado de la línea:** "catálogos" está abierta, sin evidencia (corrección del 2026-10-20). Este es el **intento 1
  de 2** con PubChemLite.

## Riesgos de nuestro pipeline (se miden, no se suponen)

1. **Popularidad (RANKER_POP 0.15).** El término se suma sin escalar a una puntuación estandarizada
   (`src/channel2.py:343-344`). PubChemLite selecciona justo lo más documentado. En report A la respuesta es famosa
   (popularidad mediana 13.2 frente a 2.3 de un candidato medio), lo que esconde a los señuelos populares; en report
   B es 4.7 frente a 2.2. **Por eso el juez de este riesgo es report B.**
2. **ISDB encima del ranker (0.25).** Las filas de PubChemLite nunca tienen espectro simulado y reciben 0, que es la
   media de las cubiertas (`src/simlib.py:51-59`). Actúa como una marca de origen suave. Ninguna variable del ranker
   NOTIMS lee el origen del pool (revisado).
3. **Duplicados** por la clave tautomérica de la métrica: se resuelven por ventana al construir. El coste de hacerlo
   sobre 383.000 filas se mide en el paso 0 y se anota.
4. **Canal PubChem de puestos fijos** (5, 10, 15, 20, 25). Hoy solo excluye las 25 primeras claves del ranker
   (`src/submission.py:370`). Una fila de PubChemLite que el ranker deje en el puesto 30 volvería a entrar en el
   puesto 5. **Cambio de código:** pasar como exclusión toda la ventana del pool de esa molécula.
5. **Tiempo del kernel:** no preocupa (el commit de v42 tardó 22 min), pero se mide con 12 moléculas antes de enviar.

## Pasos

### Paso 0 — construcción y coste con el ranker actual (CPU local; ~1 día)

1. **Modelos por pliegue de NOTIMS.** El bag final se entrenó con report A dentro (`train_ranker_gatefree.py:263-266`),
   así que puntuar report A con él sería medir dentro de la muestra. Se repite la receta NOTIMS con `--save-folds`
   (~133 s según su `run.json`) y se comprueba que reproduce `oof_groups.parquet` antes de usarlo. Todo report A/B se
   puntúa con el modelo del pliegue en el que esa molécula quedó fuera. La cohorte e180 se puntúa con el bag final
   (convención de `scripts/popularity_posthoc.py`).
2. **PubChemLite:** descarga de Zenodo y md5; si hay versión más nueva que la del 2026-09-25, se usa y se anota.
   - Filas nuevas: masa con RDKit (fragmento mayor), Morgan-2048, bits FPNet con el build de `fp_fpnet.npy`
     (comprobando 200 filas del pool idénticas) y popularidad con los ficheros de `pool_popularity.parquet`.
   - Deduplicación por clave de la métrica, ventana a ventana.
3. **Opción nueva `--pool-extra` en `scripts/build_ranker_dataset.py`.** Añade las filas al pool antes de buscar
   candidatos, reutilizando `ranker_data.augmented_pool` (`src/ranker_data.py:68-84`). Las tablas existentes no se
   pueden reutilizar porque varias variables son relativas al grupo (`fp_rank`, `fp_z`, `n_candidates`…). La opción
   `--extra` actual no sirve: excluye las filas extra de los grupos sin selección
   (`build_ranker_dataset.py:233`).
   - Se reconstruyen `report_a` y `report_b` (clase 2), `report_a` (clase 1) y `e180`, con
     `--evidence --libagg --isdb`, los mismos indicadores que las tablas actuales.
   - **Exclusiones sin cambios:** las mismas verdades que hoy. Las filas de PubChemLite nunca son la respuesta.
   - **Revisión de código (2026-11-13):** las tablas actuales se construyeron en el Windows antiguo, y el Mac difiere
     en ~1 % de los grupos. Por eso el brazo "pool actual" **también se reconstruye en el Mac**
     (`ranker_gfi_mac`, `ranker_gfi_c1_mac`) y es el que se compara. Las filas del pool de los dos brazos deben
     tener idénticas sus variables no relativas (comprobación que detiene el script), y los dos brazos deben tener
     los mismos grupos (molécula, sorteo).
4. **Brazos** (pool actual frente a pool ampliado, configuración v43 completa):
   - **A2, A1:** report A, out-of-fold;
   - **B2:** report B, out-of-fold;
   - **E:** cohorte e180, bag final, sensibilidad;
   - mezcla A 83/17, como el 10-02.

   Se informan además:
   - candidatos por ventana (mediana, p90);
   - cada brazo sin popularidad en las filas nuevas y sin ISDB;
   - un brazo **"anclado"**: los candidatos del pool conservan sus variables relativas de antes. Separa "los
     señuelos adelantan a la verdad" de "al recalcular las variables relativas el ranker se desorienta", el artefacto
     del 08-10.
5. **Cohorte de beneficio (solo informativa).** Estructuras de `internal_val` de librerías de productos naturales
   (`TUNING_LIBS`; no enveda-180, que es sintética) que están fuera de COCONUT y dentro de PubChemLite. Se tratan
   como Clase 2 con un modo propio, como `--e180`: conjunto propio, sin exclusiones. Se mide el RR de su respuesta
   con el pool ampliado; con el actual vale 0.
   - Sin fuga: FPNet no las vio (`internal_val`, `assert_no_leak`) y el ranker tampoco (solo carga
     `internal_val_np`, que es COCONUT).
   - Se imprime n antes de medir; si n < 100, la cohorte se descarta.
   - Sesgo conocido: favorece a patrones de referencia comerciales. No decide nada.

**Veto del paso 0:** decide **solo si se envía P0**, no la línea. El ranker sin reentrenar ve variables relativas
fuera de su distribución, y no debe bloquear el reentrenamiento, que es el arreglo. P0 no se envía si la mezcla A <
−0.03, A1 < −0.005 (el umbral de las hojas anteriores) o B2 < −0.005.

### Paso 1 — reentrenar con el pool ampliado (en la terminal del usuario; ~4–5 h de CPU, reanudable)

- Se reconstruyen `ranker_gfi` y `ranker_gfi_c1` completas con `--pool-extra --evidence --libagg --isdb` en
  directorios nuevos (`ranker_gfi_pcl`, `ranker_gfi_c1_pcl`).
  - La última vez tardaron 5.065 s + 2.580 s; ×1.6 ≈ 3.4 h, más e180 (1.559 s hoy) y los report A del paso 0.
  - El mecanismo de partes ya permite reanudar.
- **Exclusiones sin cambios** (mismas moléculas, mismos pliegues), para que la comparación con NOTIMS sea entre las
  mismas moléculas y no repita el problema de la auditoría de class1x.
- Comando:

  ```
  train_ranker_gatefree.py --data data/processed/ranker_gfi_pcl --data-c1 data/processed/ranker_gfi_c1_pcl
    --data-c1t data/processed/NO_C1T --isdb-control --with-report-a --c1-share 0.615
    --final-bag --save-folds --tag _pcl --save-as ranker_gf_ra_notims_pcl_0.615
  ```

  `--data-c1t` apunta a un directorio que no existe a propósito: así "sin class1_tims" se cumple en cualquier
  máquina.
- Los brazos del paso 0 se repiten con el bag nuevo, out-of-fold.

**Veto de la línea (fijado antes de medir):** con el ranker reentrenado, la pieza **no** entra en el paquete si:

- la mezcla A < **−0.03**;
- A1 < **−0.005**;
- B2 < **−0.010** (algo más amplio que en el paso 0: aquí se espera coste, a cambio del beneficio invisible);
- o E < **−0.010**.

Si salta el veto, cuenta como el **fallo 1 de 2** y se anota la causa.

### Paso 2 — LB (pre-registro; 0 h de GPU, el envío v43 corre en CPU)

- **P1** (v43 + pool ampliado + ranker reentrenado), envío suelto e informativo. Previsión: −0.005 a +0.015 frente a
  0.369 (centro ~+0.005).
- **P0** (v43 + pool ampliado + ranker actual), solo si pasa su veto, y solo como diagnóstico: **no cuenta para la
  línea**. Se registra la diferencia P1 − P0 (lo que aporta reentrenar).
- Antes de enviar: prueba de tiempo con 12 moléculas; el pool ampliado subido como nueva versión del dataset privado
  del pool, esperando ~5 min antes del push.

**Regla de adopción: juicio en paquete (decisión del usuario, 2026-11-13).** Sustituye a la vara suelta del 10-02.

- P1 entra en el **paquete**: v43 + esta pieza + GLACIER (dirección 2) + bibliotecas externas (dirección 3, si
  sobreviven a su comprobación).
- El mismo día se envían el paquete completo y el paquete sin cada pieza.
- **Adopción:** el paquete pasa a ser la nueva referencia si sube **≥ +0.013** frente a v43, es decir, ≥ 0.382.
- **Fallo de la pieza:** el paquete sin ella puntúa igual o más que con ella, o P1 suelto baja de **0.361**.
- Cada pieza mantiene su hoja, sus vetos locales y su contador de fallos.

## Coste total

2–3 días de trabajo, ~5 h de CPU en la terminal del usuario, 0 h de GPU, 1–2 envíos sueltos más los del paquete.

## Cambios de la versión 2 (revisión independiente, 2026-11-13)

**Bloqueos:**

- **B1:** se puntuaba report A con un bag entrenado con él → modelos por pliegue (paso 0.1).
- **B2:** no había forma de calcular las 38 variables con el pool ampliado → `--pool-extra` se adelanta al paso 0.
- **B3:** la cohorte de beneficio no se podía construir → modo propio sin exclusiones, n ≥ 100.
- **B4:** las exclusiones del reentrenamiento estaban sin definir → sin cambios, mismos pliegues.

**Mejoras:**

- **N1:** se añade report B como juez de la popularidad.
- **N2:** el veto del paso 0 decide solo P0; A1 se endurece a −0.005.
- **N3:** P0 no cuenta para la línea.
- **N4:** el canal PubChem excluye toda la ventana del pool.
- **N5:** deduplicación por ventana, con su coste medido.
- **N6:** estimación de tiempo subida a 4–5 h.
- **N7:** comando de reentrenamiento completo.
- **N8:** brazo "anclado".

## Resultado del paso 0 (2026-11-13, A1/A2/B2; e180 y beneficio pendientes)

Construcción: 382.148 estructuras nuevas (469.602 en PubChemLite; 86.537 ya en el pool; 904 gemelas por clave de la
métrica; 13 ilegibles). Candidatos por ventana en report A: mediana 57 → 92. Brazo base reconstruido en el Mac =
Windows (A1 idéntico; B2 difiere en 5 moléculas, MRR 0.5225 frente a 0.5223). `fp_raw` de las filas del pool difiere
≤ 5e-4 entre brazos (redondeo float32), el resto es idéntico. `scripts/pcl_pool_step0.py` →
`data/processed/pubchemlite_pool/step0.csv`.

| Corte | v43 | sin popularidad en filas nuevas | sin ISDB | anclado |
|---|---|---|---|---|
| A2 | −0.014 [−0.026, −0.003] | −0.008 | −0.013 | −0.002 |
| A1 | −0.006 [−0.014, −0.000] | −0.005 | −0.008 | −0.005 |
| B2 | −0.024 [−0.032, −0.016] | −0.011 | −0.025 | −0.015 |
| mezcla A | −0.012 [−0.022, −0.004] | −0.007 | −0.012 | −0.002 |

**Veto del paso 0: P0 no se envía** (A1 −0.0064 < −0.005; B2 −0.024 < −0.005). Según la hoja, esto no es un fallo de
la línea: se pasa al paso 1.

Lectura:
- **La popularidad explica la mitad del coste en B2** (−0.024 → −0.011): los señuelos de PubChemLite están muy
  documentados (mediana de 28 registros en PubChem).
- **El recálculo de variables relativas explica la mayor parte del coste en A** (anclado: −0.002). Es lo que el
  reentrenamiento debería arreglar.
- ISDB no influye.

**Pre-registro añadido antes de medir el paso 1 (2026-11-13):** el paso 1 informa dos órdenes, `v43` y `no_pop_new`
(popularidad 0 en las filas de PubChemLite). La pieza que va al paquete usa `no_pop_new` si su B2 es mayor que el de
`v43` y su A1 no es peor en más de 0.002. Si no, usa `v43`. Los vetos del paso 1 se aplican al orden elegido.

## Resultado del paso 1 (2026-11-14)

Cadena completa en el Mac (`data/processed/pcl_step1.log`): tablas e180, beneficio (352 estructuras, 334 medibles),
clase 2 y clase 1 completas con el pool ampliado. Ranker reentrenado con la misma configuración que NOTIMS
(`ranker_gf_ra_notims_pcl_0.615`, `results_pcl`). Comprobación de fontanería correcta.

| Corte | v43 | no_pop_new | sin ISDB |
|---|---|---|---|
| A2 | −0.031 [−0.046, −0.017] | −0.023 [−0.036, −0.011] | −0.035 |
| A1 | +0.004 [−0.003, +0.011] | +0.004 [−0.003, +0.011] | −0.002 |
| B2 | −0.032 [−0.044, −0.020] | **−0.021 [−0.032, −0.010]** | −0.032 |
| mezcla A | −0.024 [−0.036, −0.013] | −0.018 [−0.029, −0.008] | −0.028 |
| E | −0.028 [−0.036, −0.020] | (no calculado) | — |

Beneficio (informativo): MRR 0.795, top-1 65 %, top-25 99 % en las 334 moléculas cuya respuesta solo llega por
PubChemLite (hoy: 0).

**Regla pre-registrada:** `no_pop_new` tiene mejor B2 (−0.021 frente a −0.032) y su A1 no es peor (+0.0038 frente a
+0.0036) → orden elegido `no_pop_new`.

**Veto del paso 1: salta** (B2 −0.021 < −0.010; también E con `v43`). La pieza no entra en el paquete. **Fallo 1 de
2 de la línea.**

Lectura:
- **El reentrenamiento no recupera el coste; lo empeora.** Frente al paso 0 (sin reentrenar): A2 −0.014 → −0.031,
  B2 −0.024 → −0.032, aunque A1 mejora (−0.006 → +0.004). En OOF, el MRR del ranker en clase 2 baja de 0.630 a
  0.587. Las iteraciones por pliegue son muy desiguales (66 a 349, frente a 143–234 en NOTIMS). **Diagnóstico
  (Fable, `2026-11-14-pcl-step1-retrain-diagnosis.md`): no es un fallo de código.** Mismos pliegues, grupos,
  etiquetas y variables. Con el mismo reparto 0.615, el reentrenamiento cae en un punto más inclinado a clase 1
  (equivale a un reparto ~0.70). Con el reparto ajustado (0.52) o sin filas nuevas en el entrenamiento, iguala
  al paso 0, que ya estaba vetado. La parada temprana añade ~0.004 de ruido. El coste real de los señuelos es
  ~−0.04 en clase 2 con cualquier número de rondas. **El fallo 1 de 2 se mantiene.** Un segundo intento no
  debe ser otro reentrenamiento: necesita menos señuelos (un subconjunto de PubChemLite) o una variable que los
  separe, con hoja propia.
- **El beneficio es grande cuando existe:** 0.80 de MRR. Con el coste de `no_pop_new` (≈ 0.021 por molécula de
  clase 2 con respuesta en nuestro pool), el empate llega cuando ~2.6 % de las moléculas de clase 2 del test
  tienen su respuesta solo en PubChemLite. La vara local no puede medir esa fracción.
