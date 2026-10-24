# Hoja de viabilidad: FRIGID dentro del envío (2026-10-22)

Sigue a `2026-10-21-frigid-np-sheet.md` (pasó: 5 de 20 productos naturales no vistos por MIST con la estructura
exacta en el top-25, 4 en top-1; controles 7/10). Esa hoja fijaba como siguiente paso esta hoja. Pedida por el usuario
("yes prepare it"). **Estado: revisada por un agente independiente y enmendada (sección final); sin ejecutar.** La
línea FRIGID lleva 1 fallo de 2 (el 0/97 del 17-10).

## Qué es, en llano

En la prueba de ayer le dimos a FRIGID **la fórmula verdadera** y tiempo de sobra. En el envío real no hay fórmula,
hay 9 h para todo y 400 moléculas. Esta hoja pregunta si la vía cabe en el envío y cuánto puede dar, y lo mide en
pasos baratos antes de construir nada caro (instalar FRIGID sin internet dentro del kernel de envío).

## Lo que ya sabemos

| Hecho | Fuente |
|---|---|
| 5/20 no vistos en top-25 con fórmula verdadera (4 en top-1); 3 de los 5 son fármacos famosos (sesgo a favor) | hoja 10-21, resultado |
| 333 s por espectro de media en los 20 (42–919 s); el tiempo crece con el tamaño, no con acertar (331 s aciertos, 336 s fallos) | `data/external/frigid_np_run_out/frigid_out_unseen/detailed_results.csv` |
| Los 5 aciertos salieron en rango 1, 1, 2, 1, 1 | `frigid_scores_unseen.csv` |
| El kernel de envío actual (v43, CPU) tarda 56 min **en el test visible (dummy)**; en el oculto no lo vemos | log de la última versión de `alherma7/casmi2026-fpnet-submission` (3.360 s) |
| Límite del envío: 9 h, sin internet | reglas |
| Pesos de FRIGID (Zenodo 19685145) permitidos citando el código de entrenamiento; el modelo de longitudes es nuestro (código en el repo, datos de MassSpecGym) | aclaraciones del host, 10-16/10-17 |
| LB público ≈ 130 moléculas: 1 molécula ≈ 0,008 | medida propia 10-12 |

## Los cinco obstáculos

1. **Fórmula.** FRIGID genera moléculas *con una fórmula dada*, y la entrada de MIST (la anotación de subfórmulas de
   los picos) también depende de ella: una fórmula errónea estropea a la vez la huella y la generación. En el test
   hay que estimarla. Probar 3 fórmulas por molécula triplica el coste.
2. **Tiempo.** 9 h − ~1 h de la tubería actual − ~10 min de instalación − 1 h de margen ≈ 6,5 h ≈ **70 espectros** a
   333 s. FRIGID solo cabe para ~1 de cada 6 moléculas del test. Riesgo: el test oculto tiene moléculas más grandes
   (157–1.159 Da) que el visible (246–439 Da) y el tiempo de FRIGID crece con el tamaño; ni ese tiempo ni el de la
   tubería en el oculto se observan nunca.
3. **Qué moléculas.** Las ~70 donde más probable es que acertemos con FRIGID y fallemos sin él: las que no tienen buen
   candidato de librería ni del pool (posible Clase 3) y tienen un espectro [M+H]+ (FRIGID se probó solo en [M+H]+;
   se usa el de más picos, como el 10-21).
4. **Instalación.** El kernel de envío no tiene internet ni GPU hoy. La imagen de GPU es Python 3.13 y la instalación
   de FRIGID baja numpy a 1.26 y quita jax/tensorflow: puede romper la tubería v43 si comparten entorno.
5. **Dónde poner las propuestas.** En el rango 1 gana más si acierta, pero quita el rango 1 a nuestro candidato
   cuando el nuestro era correcto. En el rango 2 casi no cuesta (nuestros rangos 2–24 bajan uno) y, si acierta,
   vale 0,5.

## Cuánto puede dar (cuenta antes de medir)

Ganancia en MRR ≈ N × s × h × f × r / 400 (N = moléculas procesadas, s = fracción en que hoy fallamos, h = acierto
de FRIGID con la fórmula buena en moléculas de verdad nuevas, f = fracción con fórmula buena, r = valor del rango
donde se inserta).

- **Caso central:** N 70, s 0,8, h 0,10 (el 20 % de top-1 de ayer, rebajado por el sesgo de fármacos famosos), f 0,5,
  r 0,5 (rango 2) → **+0,0035**.
- **Rango:** +0,001 (h 0,03, f 0,3) a +0,015 (h 0,2, f 0,7, r 0,75).
- **Sesgo de la cuenta (a favor de seguir):** s, h y f se multiplican como si fueran independientes; las moléculas
  difíciles que elige el selector probablemente tienen también peor fórmula y son más grandes (más lentas).
- **En el LB público:** de las ~23 moléculas procesadas que caerían en él, esperamos ~0,5–0,9 aciertos; **hay un 40–50 %
  de probabilidad de 0 aciertos públicos** aunque la vía funcione. Lo que importa es el privado (~270 moléculas).

## Plan por pasos

### Paso 0: premisas baratas (CPU local, sin GPU, ~1–2 h)

- **P0a, fórmula.** En report A (243 moléculas × 5 sorteos = 1.213 grupos, `data/processed/ranker_gfi/parts/report_a_000*.parquet`;
  la columna `candidate` es InChIKey14 → SMILES por `data/processed/pool/pool.parquet` → fórmula con RDKit). Para
  simular la Clase 3 se quita **la verdad y todo candidato con Tanimoto ≥ 0,7 a ella** (Morgan; sus vecinos
  cercanos, que en la Clase 3 tampoco estarían). Se mide con qué frecuencia la fórmula de la verdad es: (i) la del
  mejor candidato restante; (ii) una de las 3 fórmulas distintas más altas. **En todo report A y, sobre todo, en el
  subconjunto que elegiría el selector (P0c).** Intervalo por bootstrap por molécula.
  Comprobación previa del revisor: quitando solo la verdad, (i) 88,8 % y (ii) 94,6 % → sin quitar vecinos el proxy
  pasa por construcción. **Predicción con vecinos quitados, en el subconjunto del selector:** (i) 45–70 %, (ii) 65–85 %.
- **P0b, [M+H]+.** En enveda-np-examples (lo más parecido al test oculto): fracción de moléculas con al menos un
  espectro [M+H]+, y fracción con solo espectros negativos.
- **P0c, selector.** Con la puntuación **fuera de pliegue** del ranker (`data/processed/ranker_gfi/results_with_ra_notims_0.615/oof_rows_report_a.parquet`,
  columna `score`; v43 se entrenó con report A, así que su puntuación sobre report A no vale). Primero se comprueba
  que sus filas casan con las de `parts/` (grupo + orden) para recuperar el `candidate`. Se mide, entre el 17 % de
  moléculas con la puntuación de top-1 más baja, la fracción en que nuestro top-1 es erróneo (s). Se anota: el orden
  final de v43 añade la z de ISDB y la popularidad sobre esa puntuación; y report A no tiene Clase 3 real, así que esto
  mide "fallamos", no "es Clase 3".
- **P0d, inserción.** Sobre las 30 moléculas de ayer (están en report A; tenemos nuestra lista y la de FRIGID):
  simular "FRIGID top-1 en rango 1", "en rango 2" y "rango 1 solo si nuestro top-1 tiene puntuación baja",
  deduplicando las propuestas de FRIGID por InChIKey14 contra nuestra lista. En todo report A: coste de desplazar
  nuestros rangos 2–24 un puesto (debe ser ≥ −0,003).

**Regla del paso 0** (en el subconjunto del selector, con vecinos quitados):
- **Sigue con 1 fórmula** si P0a(i) ≥ 60 %.
- **Sigue con 3 fórmulas** si P0a(i) < 60 % pero P0a(ii) ≥ 75 % (N se divide por 3 en la cuenta).
- **Para** en otro caso, o si P0b < 40 %, o si la cuenta rehecha con s, f y cobertura medidas da un caso central
  < +0,002. **Una parada aquí cuenta como fallo 2 de 2 de la línea FRIGID: queda cerrada** (no hay otra forma de usar
  FRIGID en la competición que dentro del envío).

### Paso 1: velocidad (GPU de Kaggle, ~1 h de cuota)

Mismo kernel `casmi2026-frigid-np-run`, mismos 30 espectros, con `--formula-matches 10 --max-attempts 150` y, si la
máquina tiene 2 GPU, `--n-gpus 2`; se registra `nvidia-smi` (el tipo de GPU no consta en los logs del 10-21).
**Regla:** se adopta la configuración rápida si conserva ≥ 4 de los 5 aciertos no vistos **y** ≥ 6 de los 7 aciertos
de control **y** baja el tiempo por espectro ≥ 40 %; si no, se queda la actual. Con la elegida se recalcula N.

### Paso 2: construcción (sin cuota de GPU salvo la prueba)

- **Dataset privado** con: el código de FRIGID en `d242a2c` (copiado, no clonado), ruedas de pip para Python 3.13
  construidas en la misma imagen de GPU, el tokenizador de Hugging Face ya descargado (el 10-21 salió "Error loading
  tokenizer from HF cache": hay que fijar su ruta), checkpoints y modelo de longitudes (se comprueba que carga con el
  sklearn/ngboost de esa imagen).
- **Entorno aislado:** FRIGID se instala en una carpeta aparte (`pip install --target`) y corre en un subproceso
  **después** de que v43 haya escrito `submission.csv`; la tubería v43 nunca ve el numpy 1.26.
- **Kernel de envío con GPU:** (1) tubería v43 igual que hoy, escribe `submission.csv`; (2) elige las moléculas
  (P0c), estima la fórmula (P0a), anota subfórmulas y genera con FRIGID por orden de prioridad; (3) inserta (regla de
  P0d) y reescribe `submission.csv` tras cada molécula; (4) solo empieza una molécula si quedan > 1,5 × 919 s (el
  espectro más lento) más la escritura final antes de 8 h 30.
- **Pruebas:** (a) ensayo completo con internet desactivado; (b) sobre el test visible, las moléculas no procesadas
  dan la misma lista que v43; (c) inyección de fallos: un error al importar FRIGID o un tiempo agotado dejan un
  `submission.csv` idéntico byte a byte al de v43; (d) las filas procesadas están bien formadas (≤ 25 SMILES
  distintos, sin nulos, un `molecule_id` por fila).

### Paso 3: sonda al LB (1 envío, ~7–9 h de GPU en la ejecución de commit)

**Pre-registro:** referencia v43 = 0,369. Predicción 0,365–0,377. Se registran los `molecule_id` modificados.

**Criterio (se mantiene la barra de siempre para "adoptar"):** pasa a ser la nueva referencia solo si LB ≥ 0,369 con
al menos una molécula pública ganada. Como la ganancia esperada está por debajo de lo que el LB público puede mostrar,
**la decisión de fondo es otra: usar la segunda selección final de Kaggle para v43 + FRIGID** y mantener v43 (o la
referencia de ese momento) como la primera, salvo que el LB baje más de una molécula (< 0,361, fallo). Así no se
rebaja la barra para esta línea y no se apuesta la primera selección a una mejora invisible. Lo decide el usuario
cuando lleguemos.

## Coste

- Paso 0: CPU local, 1–2 h, sin GPU.
- Paso 1: ~1 h de cuota de GPU (30 h/semana).
- Paso 2: 1–2 días de trabajo; ~1–2 h de GPU para el ensayo sin internet.
- Paso 3: **la ejecución de commit sobre el test visible (400 moléculas) gasta ~7–9 h de cuota de GPU** (no sé si la
  re-ejecución sobre el test oculto también cuenta). Como mucho 2–3 sondas por semana.
- Fecha límite de envío final: 2026-12-14.

## Riesgos y reglas de la competición

- Pesos oficiales (Zenodo 19685145) + nuestro modelo de longitudes; para un envío final se adjunta la referencia al
  código de entrenamiento de FRIGID/MIST y nuestro `kaggle/frigid_np_setup/`.
- La GPU del envío puede no ser la de nuestras pruebas: el paso 1 registra cuál es.
- Sesgo ya anotado: los aciertos de ayer son el mejor caso. El paso 3 es la única medida en Clase 3 real, y con ~23
  moléculas públicas procesadas.

## Enmiendas tras la revisión independiente (2026-10-22, antes de ejecutar nada)

- **Bloqueante, arreglado:** P0a no era calculable tal cual (`candidate` es InChIKey14; hace falta el pool para la
  fórmula) y pasaba por construcción (88,8 % quitando solo la verdad). Ahora quita también los vecinos cercanos, se
  mide en el subconjunto del selector, lleva predicción y el umbral sube a 60 % / 75 %.
- **Bloqueante, arreglado:** P0c era dentro de muestra (v43 se entrenó con report A). Ahora usa la puntuación fuera
  de pliegue.
- **Bloqueante, arreglado:** el criterio del paso 3 (adoptar con LB ≥ 0,366) rebajaba la barra solo para esta línea.
  Ahora se mantiene ≥ 0,369 para adoptar y se propone la segunda selección final.
- **Arreglado:** la cuenta (rango 2 → r 0,5, central +0,0035; techo +0,015; sesgo por dependencia; probabilidad de
  0 aciertos públicos), la regla del paso 1 (controles, aceleración mínima, tipo de GPU), el tiempo (tamaño del test
  oculto, guarda de 1,5 × el espectro más lento), los huecos del paso 2 (tokenizador, Python 3.13, entorno aislado,
  ensayo sin internet, inyección de fallos, deduplicación), P0b (solo negativos), cómo cuenta una parada (fallo 2 de
  2), report A = 243 moléculas.

## Resultado del paso 0 (2026-10-22): pasa por la letra de la regla, en el límite

`scripts/frigid_feasibility_step0.py` (20 s) y `scripts/frigid_feasibility_insert_curve.py`; salida en
`data/processed/frigid_feasibility/` (`step0.json`, `step0_groups.parquet`, `insert_curve.txt`). Comprobado antes de
leer: las filas fuera de pliegue casan 1:1 con las de `parts/` (molécula, etiqueta, `fp_raw`, error de masa);
`formula_score` es el nombre de una puntuación combinada, no la fórmula molecular; el error de masa de la verdad
nunca es 0 (masas medidas, mediana 1,5 ppm) → no hay fuga de la fórmula verdadera.

- **P0a, fórmula (T = 0,7, cuarto del selector):** (i) **73,9 % [64,3, 83,1]**, (ii) 81,4 % [71,5, 90,0]. En todo
  report A 90,2 % / 94,5 %. Quitar vecinos casi no cambia nada (T 0,6: 77,2 %; solo la verdad: 76,9 %): en estas
  listas casi no hay candidatos con Tanimoto ≥ 0,6 a la verdad; lo que baja la cifra es el selector (moléculas
  difíciles), no los vecinos. Por encima de la predicción (45–70 %). **Sigue con 1 fórmula (≥ 60 %).**
- **P0b, [M+H]+:** 84,0 % de las 250 moléculas de np-examples tienen un [M+H]+; 7,2 % solo negativos. **Pasa
  (≥ 40 %).** Cubre ~336 de 400 → N lo limita el tiempo, no la cobertura.
- **P0c, selector (fuera de pliegue):** en el 25 % de puntuación más baja nuestro top-1 falla en el **78,3 %
  [69,6, 85,8]** (17 %: 85,1 %; todos: 51,4 %). s = 0,78, como se supuso (0,8).
- **P0d, inserción, el dato que cambia la cuenta:** insertar una propuesta **errónea** cuesta, por molécula elegida:
  rango 1 −0,154, **rango 2 −0,046**, rango 3 −0,015, rango 5 −0,003, rango 10 −0,0005. En el cuarto elegido la verdad
  está en el rango 2–5 en el 36 % de los casos, así que desplazarla duele. Aplicado al 17,5 % del test, el rango 2
  costaría ≈ −0,008 si FRIGID fallase siempre: **el criterio de la hoja (rango 2, coste ≥ −0,003) falla**; el rango 3
  (−0,0026) lo cumple. Elegir el rango 3 se decide después de ver esta curva; la curva usa solo nuestras listas, no
  resultados de FRIGID. En las 30 moléculas del 10-21 nuestra tubería ya acierta casi todas (RR base 0,75 en las no
  vistas: están en el pool), así que no representan la Clase 3; FRIGID en rango 1 las empeora (0,53).
- **Cuenta rehecha con coste** (`ganancia = N/400 × [s·h·f/k + (1 − p3)·coste_k·(1 − h·f)]`, N 70, s 0,78, f 0,74;
  p3 = parte de Clase 3 entre las elegidas, sin coste porque la verdad no está en nuestra lista):

  | h | p3 | rango 1 | rango 2 | rango 3 | rango 5 |
  |---|---|---|---|---|---|
  | 0,05 | 0,5 | −0,008 | −0,001 | +0,0005 | +0,0007 |
  | **0,10** | **0,5** | −0,002 | +0,001 | **+0,0022** | +0,0018 |
  | 0,10 | 0,7 | +0,003 | +0,003 | +0,0027 | +0,0019 |
  | 0,20 | 0,5 | +0,009 | +0,007 | +0,0057 | +0,0038 |

**Lectura según la regla:** P0a y P0b pasan con margen; el caso central con el coste medido es **+0,0022 en rango 3,
justo sobre el corte de +0,002** → por la letra, sigue al paso 1. Pero el margen es nulo y depende de h, que no está
medido en Clase 3 real (con h 0,05 la vía no gana nada). El paso 1 es la palanca: si la configuración rápida dobla N,
el caso central sube a ~+0,004. **Propuesta para el usuario:** hacer el paso 1 (~1 h de GPU) y no construir (paso 2)
salvo que, con su N, el caso central llegue a ≥ +0,003; si no, cerrar la línea (fallo 2 de 2). Este umbral es nuevo y
más estricto que el de la hoja; lo decide el usuario.

## Paso 1: enmiendas tras la revisión del código (2026-10-22, antes de subir)

- **Bloqueante, arreglado:** sin `--n-gpus`. En `d242a2c` el camino de varias GPU desempaqueta 7 de los 8 valores que
  devuelve la generación: cada proceso muere y el principal espera para siempre (habría quemado cuota hasta el límite
  de 12 h). La velocidad se mide en una GPU, que es además lo que el envío puede reproducir.
- **Arreglado, la regla cuenta top-1:** el envío inserta solo la primera propuesta (`pred_smiles_1`, ordenada por
  similitud con la huella), así que la regla pasa a ser: conserva ≥ 3 de los 4 top-1 no vistos (np_004, np_011,
  np_016, np_018) **y** ≥ 5 de los 6 top-1 de control **y** ≥ 40 % más rápido en los no vistos. El top-25 se registra
  solo como información. Con 10 propuestas por espectro, "top-25" es en la práctica top-10.
- **Coste real:** la ejecución v2 tardó 2,4 h; con un 40 % menos, ~1,5 h de GPU (no ~1 h).
- **Condición del usuario (2026-10-22):** se construye el envío (paso 2) solo si, con la N que salga de esta velocidad
  (espectros en ~6,5 h a los segundos por espectro de los no vistos), el caso central llega a ≥ +0,003; si no, línea
  FRIGID cerrada (fallo 2 de 2).

## Resultado del paso 1 (2026-10-22): configuración rápida adoptada; condición del usuario cumplida

Kernel `alherma7/casmi2026-frigid-np-run` v3 (59 min, 2 × Tesla T4 en la sesión, se usó una). Salida en
`data/external/frigid_np_step1_out/`.

- **Regla del paso 1:** top-1 conservados 3 de 4 no vistos (np_004, np_011, np_016; se pierde np_018) y 5 de 6
  controles; ningún top-1 nuevo; **125 s por espectro en los no vistos (63 % más rápido)**, 69 s en los controles →
  **se adopta 10/150.** Top-25 (informativo): 3 de 5 no vistos, 6 de 7 controles.
- **Cuenta rehecha** (`scripts/frigid_feasibility_step1_recount.py`, salida `data/processed/frigid_feasibility/step1_recount.txt`):
  N = 6,5 h / 125 s = **187 espectros (47 % del test)**; con esa profundidad el selector coge moléculas menos difíciles,
  así que s, f y el coste se vuelven a medir: a 47 % s 0,70, f 0,82, coste de una inserción errónea en rango 3 −0,012
  por molécula. h se rebaja en proporción a lo perdido (0,10 × 3/4 = 0,075).
  **Caso central (h 0,075, p3 0,5, rango 3): +0,0042** (+0,0035 si el selector se queda en el 25 %; +0,0039 a 65 %).
  Con h 0,05: +0,0012–0,0019. Con h 0,15: +0,010–0,011. El rango 3 sigue siendo el mejor o casi en todos los casos; el
  rango 1 pierde salvo con h alto.
- **Condición del usuario (≥ +0,003): cumplida** → siguiente = paso 2 (construcción). Advertencias que siguen en pie:
  h no está medido en Clase 3 real (es lo que más mueve la cuenta) y el tiempo por espectro en el test oculto, con
  moléculas más grandes, puede ser mayor (menos N).

## Paso 2: diseño construido (2026-10-22, antes de revisión y de ejecutar)

- **`src/channel2.py` / `src/submission.py`:** argumento opcional `diagnostics` que guarda, por molécula, la mayor
  puntuación cruda del ranker (el selector de P0c). Sin él, nada cambia (test nuevo: mismo orden con y sin él).
- **`src/frigid_stage.py`** (entorno de la tubería): `select` ordena por esa puntuación ascendente las moléculas con
  [M+H]+ (el de más picos) y una fórmula neutra válida para MIST entre nuestros 3 primeros candidatos; `write_inputs`
  escribe la carpeta de FRIGID (comprobado: mismos picos y misma anotación que la ejecución medida, salvo el 7.º
  decimal de las intensidades por el redondeo del `.ms` usado en la comprobación); `merge` pone la primera propuesta
  de FRIGID en el rango 3 (si su clave de la métrica ya está en los rangos 1–2 no hace nada; si está más abajo la
  sube) y reescribe `submission.csv` de forma atómica solo si cambia algo y pasan las comprobaciones de formato.
  9 tests.
- **`src/frigid_driver.py`** (entorno de FRIGID, subproceso): los mismos pasos que `benchmark_spec2mol.py` en una GPU
  (codificador → huella binarizada → `generate_with_formula_filter` con el modelo de longitudes, semilla 42, 10/150),
  pero carga los modelos una vez, sigue el orden del selector, solo empieza un espectro si quedan ≥ 1.200 s (el más
  lento del paso 1: 419 s) y escribe cada resultado al momento. Comprobado en el código de FRIGID: las propuestas se
  ordenan por similitud con la huella **predicha**, nunca con la verdad (sin fuga en las medidas del 10-21/10-22).
- **Kernel `alherma7/casmi2026-frigid-env`** (`kaggle/frigid_env/`, GPU con internet, ~10 min): instala como el
  kernel medido, apunta qué paquetes añadió o cambió (pip freeze antes/después), descarga esas versiones como ruedas,
  empaqueta FRIGID en `d242a2c` y guarda el tokenizador SAFE de Hugging Face; comprueba que todo se resuelve sin red.
- **Kernel `alherma7/casmi2026-frigid-submission`** (`kaggle/frigid_submission/`, GPU sin internet): el script de v43
  con la etapa FRIGID, que se enciende sola si el entorno está montado. Orden: v43 escribe `submission.csv` → entradas
  de FRIGID → instalación sin red en el sistema (baja numpy a 1.26; la tubería ya terminó) → generación y fusión en
  subprocesos nuevos → plazo 8 h 20 desde el arranque, con tiempo máximo en el subproceso. Cualquier excepción deja el
  `submission.csv` de v43. **Ejecución de commit (test de prueba): solo 3 moléculas** (`KAGGLE_IS_COMPETITION_RERUN`
  ausente) = ensayo sin internet barato (~1,3 h de GPU); la re-ejecución sobre el test oculto usa el reloj.
- **Desviación de la revisión anterior:** no se instala en una carpeta aislada (`--target`) sino en el sistema
  después de que v43 haya escrito su fichero, porque es exactamente la instalación probada en los kernels medidos y
  todo lo que corre después lo hace en procesos nuevos.

### Paso 2: enmiendas tras la revisión del código (2026-10-22, antes de ejecutar)

- **Bloqueante, arreglado:** la imagen de GPU es Python 3.13 y la rueda de RDKit del calificador solo estaba en cp312
  → el kernel habría muerto sin `submission.csv`. El kernel de entorno descarga también `rdkit==2026.3.3` cp313 y
  `ensure_rdkit` busca exactamente esa versión para la Python en uso (nunca la RDKit de FRIGID).
- **Bloqueante, arreglado:** la fusión importaba `src.evaluate`, que exige la RDKit del calificador; tras instalar
  FRIGID (RDKit 2026.09.1) habría fallado siempre y se habría enviado v43 sin avisar. Ahora `frigid_stage` tiene su
  propia clave de la métrica sin esa comprobación (solo decide qué SMILES son repetidos; el calificador recalcula).
- **Arreglado:** la parte v43 corre en la CPU también en el kernel de GPU (`CUDA_VISIBLE_DEVICES=""`; FPNet en CUDA usa
  fp16 y daría otras listas); el subproceso de FRIGID recupera la GPU. Se guarda `submission_v43.csv` antes de la
  fusión: en el ensayo se compara con la salida del kernel de CPU (tienen que coincidir; las versiones de lightgbm /
  pandas de la imagen 3.13 pueden diferir).
- **Arreglado:** caché del tokenizador copiada sin enlaces simbólicos (y comprobado); la comprobación sin red usa
  `pip download --no-index` (el `--dry-run` no miraba la carpeta); versiones medidas fijadas y comprobadas (numpy
  1.26.4, sklearn 1.6.1, ngboost 0.3.12, transformers 4.52.4, rdkit 2026.09.1, torch sin cambiar); el marcador guarda
  Python y torch y el envío los compara antes de instalar; el conductor comprueba las versiones del modelo de
  longitudes.
- **Arreglado:** una fila inválida ya no tumba toda la fusión (se queda con su lista v43 y se cuenta); se ignora una
  última línea cortada por un `kill`; fórmulas solo con los elementos de FRIGID (C, O, P, N, S, Cl, F, H); sin
  moléculas elegibles no se instala nada.
- **Anotado, sin cambiar:** si FRIGID no encuentra ninguna molécula con la fórmula, su primera propuesta es la de
  relleno (otra fórmula); se mantiene como en lo medido. El orden de los espectros cambia el estado aleatorio: el 3/4
  es una expectativa, no reproducible exacto.

## Ensayo del paso 2 (2026-10-22): funciona de punta a punta

- Kernel de entorno `casmi2026-frigid-env` v1 (24 min en cola, 5 min de ejecución): 27 paquetes como ruedas cp313
  (numpy 1.26.4 incluido, versiones medidas comprobadas), todo se resuelve sin red, FRIGID en `d242a2c`, tokenizador
  sin enlaces simbólicos (carga sin red), RDKit del calificador cp313; 92 MB. Salida en `data/external/frigid_env_out/`.
- **Ensayo** `casmi2026-frigid-submission` v1 (GPU, sin internet, 29 min): parte v43 1.339 s; 400 moléculas con
  puntuación, 358 elegibles; instalación sin red 58 s; FRIGID 73 / 38 / 81 s en las 3 moléculas del commit (10, 12 y 6
  coincidencias de fórmula); fusión: 3 filas cambiadas, 0 rechazadas; en las 3, rangos 1–2 intactos, la propuesta en
  el 3 y el resto desplazado uno; las otras 397 filas idénticas byte a byte. Salida en `data/external/frigid_rehearsal_out/`.
- **Efecto de la imagen:** la parte v43 en la imagen de GPU frente al kernel de CPU (v45 = configuración v43, 36 min,
  salida en `data/external/v43_cpu_out/`): rango 1 idéntico en las 400; 37 filas con otro orden a partir del rango
  2–24 (casi siempre ≥ 5). Probablemente empates casi exactos que otras versiones de librerías (Python 3.13) ordenan
  distinto. En el test oculto, con más moléculas de Clase 2/3 y puntuaciones más apretadas, puede pesar más. **Para no
  mezclar ese efecto con FRIGID:** interruptor `FRIGID_SKIP` = el mismo kernel de GPU sin generación, como línea base
  en el LB.

## Paso 3: pre-registro de las sondas (2026-10-22, antes de enviar)

Cuota de GPU al empezar: 25 h 58 min de 30 h (usuario). Referencia v43 = 0,369.

- **Sonda B** (`casmi2026-frigid-submission` con `FRIGID_SKIP = True`: misma imagen de GPU, v43 en la CPU, sin
  generación). Predicción 0,364–0,374. Si |B − 0,369| ≤ 0,004 el efecto de la imagen se da por nulo; si no, F se
  compara con B.
- **Sonda F** (mismo kernel con FRIGID: ~7 h 30 de generación en la re-ejecución oculta, ~180–190 moléculas a
  ~125 s). Predicción B + 0,000 a B + 0,010 (caso central +0,004 ≈ media molécula pública: lo más probable es que el LB
  público no lo distinga).
  - **Nueva referencia** solo si F ≥ max(0,369, B) con al menos una molécula pública ganada (barra de siempre,
    medida contra B por el efecto de la imagen).
  - **Segunda selección final** si F está entre B − 0,008 y esa barra.
  - **Fallo** (línea FRIGID cerrada, 2 de 2) si F < B − 0,008 (más de una molécula pública perdida).
  - Se registran: moléculas procesadas, tiempo por espectro en el test oculto y si la ejecución terminó en plazo
    (`[frigid] total` en el log no se ve en la re-ejecución; se infiere de que el envío puntúe).

### Sonda B: 0,369 (2026-10-22)

Kernel v2, tercer intento. Los dos primeros terminaron en "Kaggle Error" (error del sistema) mientras otra sesión de
GPU del mismo kernel (F v3, atascada 2 h 30 sin escribir una línea de log) seguía viva; canceladas todas las
sesiones, B solo puntuó **0,369 = v43** (1 h 30 de puntuación, cola incluida). Efecto de la imagen nulo
(|B − 0,369| = 0 ≤ 0,004) → F se compara con 0,369. Regla operativa desde aquí: una sola sesión de GPU a la vez
(nada de commits mientras puntúa un envío de GPU).

## Paso 3, intento F (v5, 2026-10-22): ERROR de Kaggle

Envío 57533408 → `SubmissionStatus.ERROR`, texto "A system error. Please try resubmitting" (el mismo de los dos errores
de B, pero esta vez sin otra sesión del kernel viva). El `submission.csv` del commit está bien: 400 filas, 25 candidatos
por fila, sin vacíos ni duplicados, 3 filas cambiadas con la propuesta en el rango 3, fórmulas coherentes con su lista;
log limpio (1.804 s). El fallo está en la re-ejecución oculta, que no se ve. Lo único que esa re-ejecución hace y el
commit no: FRIGID hasta la hora límite (~8 h, peor caso ~8 h 35 + arranque frente al límite de 9 h) sobre moléculas
más grandes (157–1.159 Da).

**Sonda F3 (idea del usuario):** misma v5 con `FRIGID_RERUN_N = 3` (la re-ejecución oculta también hace solo 3
moléculas). Pre-registro: predicción LB 0,361–0,377 (3 moléculas cambian a lo sumo ~1 molécula pública); no es una
medida de FRIGID sino del camino de re-ejecución. Lectura: COMPLETE → el camino funciona en el test oculto y el fallo
de F fue el tiempo o Kaggle → siguiente envío con reloj y margen (hora límite 7 h 30); ERROR otra vez → el fallo no es
el tiempo: buscar en el camino de re-ejecución (datos ocultos) antes de gastar más GPU.

**Resultado F3 (2026-10-23, envío 57556120, kernel v6):** COMPLETE, **LB 0,369** (= v43, dentro de la predicción
0,361–0,377). Puntuó en ~55 min. El camino de re-ejecución oculta (instalación sin internet, MIST/DLM, generación,
fusión) funciona sobre los datos ocultos → el error de F fue el tiempo (peor caso ~8 h 35 + arranque frente a 9 h) o
un fallo de Kaggle. Siguiente según lo pre-registrado: F con reloj y hora límite 7 h 30 (misma regla del paso 3).

**Resultado F con reloj (2026-10-23, envío 57558500, kernel v7, hora límite 7 h 30):** COMPLETE, **LB 0,367**
(−0,002 frente a B = v43 = 0,369; ≈ un cuarto de molécula pública, dentro del ruido). La ejecución completa con
FRIGID terminó dentro del límite de 9 h en el test oculto (confirma que el error de F v5 fue el tiempo o Kaggle).
Aplicando la regla pre-registrada: no llega a nueva referencia (< 0,369, ninguna molécula pública ganada visible);
tampoco es fallo (≥ 0,361) → **candidata a la segunda selección final de Kaggle (v43 + FRIGID)**, con v43 como primera.
La decisión de usar ese hueco es del usuario. Línea FRIGID: no cerrada, sin mejora demostrada en el LB público.
