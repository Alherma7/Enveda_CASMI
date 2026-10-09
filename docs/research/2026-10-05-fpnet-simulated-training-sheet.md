# Hoja de experimento: FPNet entrenada con espectros simulados por ICEBERG (2026-10-05)

**Estado (2026-10-09): MEDIDA, LA PREMISA NO PASA. Hoja cerrada.** Detalle en "Resultado" al final.

**Estado anterior (2026-10-08): REABIERTA por el usuario, solo el brazo T (3–4 h de GPU).** Motivo: dos alternativas
baratas se cerraron el 10-08 (comparación pico a pico, PubChem compitiendo tal como se midió), el mapa de pérdidas
dice que en el 30–43 % de los fallos ninguna señal propia prefiere a la correcta, y los cambios en la red de huellas
son los únicos en los que el local ha acertado siempre el signo. Las reglas de abajo no cambian. Preparado y con
tests: `fpnet_train --sim-keys/--sim-lib` (las moléculas de evaluación solo aportan espectros simulados; la
validación interna nunca consulta con simulados), `scripts/build_iceberg_training.py` (327.372 espectros de 54.562
estructuras; 246 correctas de report A y 434 de report B entre ellas; 12 % de simulados), kernel
`kaggle/fpnet_train_m_ctr_aug_icesim` y dataset privado `casmi2026-iceberg-sim`. Los simulados se etiquetan como
aparato QTOF con energía conocida (20/40/60 eV). **Precisión sobre la regla 3 (lectura de Claude, a confirmar):** un
fallo aquí cierra esta hoja (entrenar la red con simulados), no el uso de ICEBERG en la inferencia, que se reabrió
el 10-08 con su propia hoja y su paso 0 ya pasó. Falta: subir el dataset y lanzar el kernel (lo ejecuta el usuario),
y después la comparación en report A y B y el notebook 14.

**Estado anterior (2026-10-06, más tarde): APARCADA SIN EJECUTAR por decisión del usuario.** Motivo: aun saliendo bien, la
mejora esperada en el LB es pequeña (el informe local llega al LB reducido a la mitad o menos) y usarla en el envío
cuesta unas 25 h de GPU. No cuenta como fallo de la línea del simulador (no se midió). El diseño de abajo queda
listo por si se reabre.

**Estado anterior (2026-10-06): versión simplificada acordada con el usuario. Nada lanzado.**

**Decisiones del usuario (2026-10-06):**

1. Horas de GPU: **solo el brazo T** ("como en el test"), unas 3-4 h de Kaggle. El brazo I se quita. **Aprobado.**
2. Un fallo aquí cuenta como el fallo 2 de 2 de la línea del simulador y la cierra (regla 3). **Aprobado.** El
   notebook 14 debe dejar escrito por qué falla si falla (ver "Lectura del resultado"); eso no reabre la línea.
3. Permiso para subir los espectros simulados como dataset privado de Kaggle desde su cuenta. **Pendiente.**

Las tres comprobaciones de diseño están resueltas en "Decisiones de diseño (resueltas 2026-10-06)".

Es el "paso 2b" de la hoja `2026-10-05-iceberg-experiment-sheet.md`, que quedó sin decidir.

## La pregunta, en llano

FPNet es nuestra red: mira un espectro y predice una "huella" de la molécula, que luego se compara con la de cada
candidato. Aprende de espectros reales, y solo hay espectros reales de unas 275,000 moléculas. Un simulador puede
fabricar espectros de cualquier molécula. La pregunta es: **si a FPNet le enseñamos también espectros simulados de
los candidatos, ¿ordena mejor?**

No es lo mismo que lo medido hoy. En el notebook 13 ICEBERG puntuaba candidatos directamente y no pasó. Aquí ICEBERG
solo fabrica material de estudio para FPNet.

## Base (qué evidencia hay y de quién)

| Evidencia | Origen | Efecto | Por qué no basta |
|---|---|---|---|
| Una red parecida (MIST) pasa de 9.6 % a 53.8 % de aciertos a la primera al añadir espectros de ICEBERG | artículo: auditoría de MassSpecGym, arXiv 2606.19624 (leído en el original) | muy grande | el 9.6 % no es una repetición controlada: la versión con simulados es además una red mejor entrenada. Mezcla de 92 % simulados |
| En el mismo artículo, simular también las moléculas del test da 63.9 % frente a 53.8 % | mismo artículo | +10 puntos | allí es trampa; **aquí es legal para la Clase 2**: la respuesta es un candidato del pool y podemos simular el pool |
| Pista del foro: "entrena también un predictor de espectros" | foro (`discussion/SOLUTIONS/trick train a smiles to MSMS predictor too.txt`) | sin cifra | sin medida |
| FPNet (R2) entrenada con 148,000 espectros de ISDB | medida propia (notebook 10, 2026-10-01) | +0.0004 [−0.008, +0.008] | simulador antiguo (CFM-ID), solo 6 % de simulados, y sin los candidatos de las cohortes |
| ICEBERG solo pone la correcta primera el 30 % de las veces en moléculas que no vio | medida propia (notebook 13) | — | dice que los espectros simulados llevan información; no dice que FPNet la aproveche |

Lectura honesta: el único número grande viene de un artículo y no es una comparación limpia. Nuestro único intento
propio fue nulo, con un simulador peor y otra mezcla. La probabilidad de pasar el listón es baja o media, no alta.

## Qué se probaría

Se reentrena solo **R2** (la red de vista fusionada), misma semilla y misma configuración que el control "R2
semilla 1", añadiendo espectros simulados. Así lo único que cambia son los datos, igual que en la prueba de ISDB.
El mecanismo ya existe (`--extra-keys` en `src/fpnet_train.py`, kernel `kaggle/fpnet_train_m_ctr_aug_isdb`).

Los espectros ya están hechos: los 327,372 de hoy (54,562 estructuras, dos modos, tres energías). **No hace falta
simular nada más para la premisa.**

Dos brazos, porque responden a preguntas distintas:

- **Brazo T ("como en el test"):** FPNet ve los espectros simulados de **todos** los candidatos de las cohortes,
  incluida la respuesta correcta. Imita lo que haríamos en el envío (simular el pool entero). Requiere saltarse a
  propósito la comprobación de fugas del entrenamiento, con una opción explícita.
- **Brazo I ("limpio"):** igual, pero **sin** las moléculas de las cohortes. Dice si la mejora es aprendizaje general
  o solo haberle enseñado la respuesta simulada. Aviso: este brazo puede salir negativo por un artefacto (la red
  memoriza a los competidores y nunca ve a la correcta), así que por sí solo no cierra nada.

**Cómo se mide:** fórmula completa de la referencia local (R1 semilla 1 + R2 nuevo frente a R1 semilla 1 + R2
semilla 1, v = 4, ISDB a u = 8), en report A y report B, cinco sorteos, con el corte de hoy entre moléculas que el
simulador vio y no vio. Notebook 14, que ejecuta el usuario.

## Reglas que se fijarían antes de entrenar (a confirmar)

1. **Pasa si el brazo T da, en las 274 moléculas no vistas de report B, ≥ +0.02 con IC > 0**, y la Clase 1 de
   report A no baja más de 0.005. Mismo listón que hoy. Report A (36 no vistas) solo informa.
2. El brazo I no decide. Sirve para interpretar: si T pasa e I no, la ganancia depende de simular el pool del test.
3. Si T no pasa: **fallo 2 de 2 de la línea del simulador y la línea se cierra.** (A confirmar: la hoja anterior
   decía que 2b "se decidiría aparte"; propongo contarlo como el segundo intento de la misma línea.)
4. No se ajusta nada después de ver el resultado (ni mezcla, ni pasos, ni peso v).

## Decisiones de diseño (resueltas 2026-10-06, leyendo el código)

- **Proporción de simulados: se deja tal cual (12 % de los espectros), sin tocar el muestreo.** El lote sale de una
  permutación de todas las filas (`fpnet_train.train`); forzar la mitad exigiría código nuevo. Motivo para no
  hacerlo: cada estructura simulada tiene 6 espectros y en 3 épocas se ve 18 veces, parecido a una molécula real
  (unos 8 espectros × 3 = 25). Forzar el 50 % las enseñaría unas 4 veces más que las reales. Diferencia con la
  prueba de ISDB: allí los simulados no eran los candidatos de las cohortes; aquí sí.
- **Picos: no se recorta nada.** `spectra_store.prep_peaks` ya limita a 128 picos y quita los de intensidad
  < 0.001; los simulados traen 100, así que entran enteros, como los usan los autores.
- **Fuga real que hay que evitar (cambio de código necesario).** `training_rows` elige filas por molécula, no por
  origen. Si se añaden las moléculas de report A/B a `--extra-keys`, entrarían también sus espectros **reales** de
  train, y el resultado no valdría. Lo mismo en `validation_rows` con las de la validación interna. Cambio: las
  moléculas de las cohortes de evaluación solo aportan filas de la librería simulada (`ingest_lib`), y la
  validación interna excluye esa librería. Opción explícita nueva, con su test; sin ella `assert_no_leak` sigue
  parando el entrenamiento como hasta ahora.
- **Comparación en report B:** `compare_fpnet_report_a.py` solo mide report A. `scripts/iceberg_report.py
  --cohort B` ya reconstruye report B con los pesos de FPNet fijos; se le añade elegir los pesos y se reutiliza
  el corte vista / no vista de `data/processed/iceberg/massspecgym_folds.csv`.

## Lectura del resultado (fijada antes de entrenar)

Además del número que decide, el notebook 14 muestra, sin que decidan nada: FPNet sola (sin fórmula) en vistas y
no vistas, y cuántas veces la red nueva pone primera a la correcta cuando la de control no. Sirve para saber si un
fallo es "la red no aprende de los simulados" o "aprende pero la fórmula no lo aprovecha".

## Coste

- **GPU de Kaggle:** unas 3 horas por brazo (lo que tardó R2), 6 en total, de las 30 semanales. Esta semana se han
  gastado unas 2 en ICEBERG. Cero horas de simulación.
- **Trabajo:** 3–5 horas (dataset con los espectros, kernel, opción del brazo T, comparación, notebook 14).
- **Envíos:** 0 en la premisa.
- **Si pasa, el coste de verdad viene después:** para el envío habría que simular el pool entero (unas 20 horas de
  GPU, dos sesiones) y reentrenar R1 y R2 con todo (unas 5.5 horas, o más con tantos datos). Es más de una semana
  de cuota. Por eso el listón de la premisa es +0.02 y no "no daña".

## Riesgos

- **La premisa es optimista respecto al envío.** En la premisa los simulados son justo los candidatos de las
  moléculas evaluadas; en el envío serían 740,000 estructuras y la respuesta quedaría más diluida.
- **La Clase 3 no se beneficia** del brazo T: su respuesta no está en el pool y no se puede simular.
- **Ruido de semilla:** entre dos entrenamientos iguales medimos ~0.01. Un delta por debajo de eso no es señal.

## Qué necesito de ti

- Visto bueno a la premisa (6 horas de GPU, dos brazos) o solo al brazo T (3 horas).
- Confirmar la regla 3 (que un fallo aquí cierre la línea del simulador).
- Permiso para subir los espectros simulados como dataset privado de Kaggle desde tu cuenta.

## Recomendación

Hacer solo la premisa, con los dos brazos. Es barata porque los espectros ya existen, y es la última pregunta
abierta de la línea que salió de la revisión de literatura. Si no pasa, la línea queda cerrada con evidencia propia
y toca volver a la revisión: los modelos que generan la molécula para la Clase 3, que siguen sin tocar.

## Resultado (2026-10-09)

Kernel `casmi2026-fpnet-train-m-ctr-aug-icesim` v1 (3,7 h de GPU; el log confirma 327.372 espectros simulados,
12,4 % del total). Pesos en `models/fpnet/m_ctr_aug_icesim_seed1/`. Tablas de
`scripts/compare_fpnet_simtrain.py` en `data/processed/iceberg/simtrain/`. Notebook
`notebooks/21_fpnet_simulated_training.ipynb` (la hoja lo llamaba "14", número ya ocupado), pendiente de que lo
ejecute el usuario; los hallazgos se rellenan después.

**Lo que decide (nueva − control, fórmula completa, 5 sorteos):**

| Corte | Diferencia | Condición |
|---|---|---|
| B2 no vistas (274) | **−0.007** [−0.019, +0.004] | ≥ +0.02 con intervalo > 0: **no cumple** |
| A1, las 250 | +0.002 [−0.005, +0.008] | ≥ −0.005: cumple |

**La premisa no pasa.** Por la regla 4 no se ajusta nada (ni mezcla, ni pasos, ni peso).

- **Resto de cortes:** B2 vistas (209) +0.011 [+0.002, +0.022]; B2 todas +0.001; A2 todas +0.001; A2 no vistas (36)
  −0.000; A1 no vistas (36) +0.005. Todo dentro del ruido entre dos entrenamientos iguales (~0.01) salvo B2 vistas.
- **Validación interna** (moléculas reales, sin sus candidatos simulados): igual que el control (0.743 frente a
  0.748; aciertos frente a competidores difíciles 0.660 frente a 0.669). Los simulados no estropean la red.
- **La red sola** (sin la fórmula) pone primera a la correcta algo más a menudo en las moléculas que el simulador
  vio (A: 32 % → 35 %; B: 23 % → 25 %) y casi igual en las no vistas (B: 32,2 % → 33,5 %; A: 33 % → 32 %, n = 36).
- **Lectura:** la red aprende algo de los simulados solo cuando el espectro simulado es casi una copia del real
  (moléculas con las que ICEBERG entrenó). En las moléculas tipo test no hay ganancia. Coincide con la prueba de
  ISDB del 10-01 (+0.0004) y con lo que avisaba la hoja: la cifra grande del artículo no era una comparación limpia.
- **Qué se cierra:** entrenar la red de huellas con espectros simulados. No se intenta en el envío (habría costado
  ~25 h de GPU). Según la lectura de Claude de la regla 3 (pendiente de confirmar por el usuario), esto no cierra
  el uso de ICEBERG en la inferencia sobre el ranker, que tiene su propia hoja (`2026-10-08-iceberg-with-ranker-sheet.md`:
  paso 0 pasado por poco, paso 1a pasado).
