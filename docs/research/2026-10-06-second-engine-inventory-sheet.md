# Hoja de inventario: segundo modelo siguiendo la receta pública, para contrastar (2026-10-06)

**Estado: inventario para decidir. Nada construido ni lanzado. Pendiente de aprobar por el usuario.**

Idea del usuario: en vez de injertar piezas del pipeline público en nuestro motor, montar un **segundo modelo
independiente** con la receta que a ellos les funciona (motor + ranker de Özer v2, 0.354 en el LB sin simuladores
ni PubChem) y contrastarlo con el nuestro (fórmula, 0.336).

Aviso de proceso: la línea de rankers se cerró el 2026-10-01 con una condición de reapertura que no se cumple. Esto
la reabre por decisión del usuario y con otro planteamiento (modelo de contraste, juzgado en el LB), no como una
variante más.

## La pregunta, en llano

Nuestro sistema suma tres señales con pesos fijos (librería, análogos, FPNet). El suyo calcula unas 90 medidas por
candidato y deja que un modelo aprenda a ordenarlos. La pregunta es: **con nuestros datos y nuestra FPNet, ¿su
receta ordena mejor que nuestra suma, y en qué moléculas?**

## Base

| Evidencia | Origen | Qué dice | Límite |
|---|---|---|---|
| Motor + ranker de Özer v2 = 0.354 | LB público, notebook suyo | la receta funciona en este test | no hay versión suya sin ranker: no se sabe cuánto es ranker y cuánto variables |
| Todo lo publicado por encima de 0.40 está montado sobre ese ranker | notebooks públicos (2026-10-06) | es la base de los demás pasos (PubChem compitiendo, simuladores encima, fusión) | — |
| Fusión de dos motores distintos: +0.014 | LB público, un envío | tener dos modelos tiene valor propio | dentro del ruido |
| Nuestro ranker sin compuerta (2026-10-01) | medida propia, `data/processed/ranker_gf/results/` | ver abajo | no se envió al LB |

## Lo que ya tenemos (más de lo que parecía)

El ranker sin compuerta del 2026-10-01 ya sigue buena parte de su receta **sobre nuestro motor**:

- Ordena todos los candidatos, sin compuerta de librería.
- Misma configuración del modelo que el suyo (63 hojas, tasa 0.03, varias semillas).
- Entrena mezclando Clase 1 y Clase 2.
- 38 de sus 90 variables, incluidas las de librería por espectro y fragmentación.
- Tablas guardadas para todas las cohortes, report A incluido; entrenar tarda unos 4 minutos en CPU.

Lo que dio (validación cruzada por molécula, ranker menos fórmula):

| Grupo | Diferencia | Lectura |
|---|---|---|
| Clase 2 | +0.139 | gana, pero el local exagera con modelos entrenados |
| Clase 1 de librerías públicas | −0.101 | **pierde aunque se entrenó con ese tipo de grupos** |
| Clase 1 timsTOF (enveda-180) | +0.069 | con fuga: FPNet había visto esos espectros |
| Report A, Clase 1 (nunca vista al entrenar) | −0.400 | hundimiento; por esto no se envió |
| Report A, Clase 2 sin coincidencia de librería | +0.031 | lo único que es separar isómeros de verdad |

Es decir: el problema conocido no es la Clase 2, es que sin compuerta el ranker estropea la Clase 1, que hoy
resolvemos a 0.83–0.90. El de Özer no puede estar estropeándola así (perdería unos 0.06 de LB y no llegaría a 0.354).
**Esa es la diferencia que hay que explicar.**

## Lo que nos falta respecto a su receta

Horas de trabajo estimadas a ojo; ninguna pieza usa GPU salvo la marcada.

| Pieza | Qué tienen ellos | Qué tenemos | Trabajo |
|---|---|---|---|
| **Grupos de entrenamiento de Clase 1** | esconden solo los espectros de la **misma librería** que la consulta; los de otras librerías siguen como referencia y como análogo de la misma masa. Sus pliegues reservados se llaman `np`, `nplib`, `syn`, `plusk`, `twin` (inferido: `np` = enveda-np-examples, es decir, **nuestro report A**) y los modelos finales se entrenan con todo train | Clase 1 con consulta de la librería mayor; report A siempre fuera del entrenamiento del ranker | 1–2 h (las tablas existen) |
| Variables de librería que faltan | similitud coseno además de entropía, indicador de acierto | 8 de 10 | 2 h |
| Variables de análogos que faltan | variantes solo con librerías de productos naturales, suma, recuento de análogos fuertes, medias | unas 7 de 16 | 4 h |
| Variables de FPNet que faltan | verosimilitud, Tanimoto con la huella predicha, softmax y su entropía, diferencia entre los dos primeros | unas 7 de 17 | 3 h |
| Subfórmulas | qué parte del espectro se explica con trozos de la fórmula del candidato (9 variables) | nada | 6–8 h |
| Fragmentación, variantes | recuento, 10 picos mayores, versión estricta | 5 de 9 | 4 h |
| Datos generales e interacciones | átomos pesados, bits, espectros por polaridad, productos entre señales | parte | 2 h |
| Cabeza de elementos de FPNet (5 variables) | la red predice cuántos C, N, O | no existe; exige reentrenar FPNet (**GPU**) | se omite |
| Candidatos generados y codificador cruzado (14 variables) | apagados en la v2 | — | se omiten |
| Reglas del motor | ventana de ±10 ppm (30 si queda vacía), solo pool; librería por masa de la estructura y polaridad; un análogo representante por (estructura, polaridad, librería); hasta 16 espectros de consulta | ±8.5 ppm más aciertos de librería fuera de ventana; un representante por molécula; 2–3 espectros | 10–15 h |
| Reconstruir tablas | — | `scripts/build_ranker_dataset.py` | sin medir; CPU |
| Kernel y envío | — | el kernel ya admite `RANKER` | 4–6 h |

Total aproximado: **40–50 horas de trabajo, 0 de GPU**. Lo que no es público y hay que inferir: cómo fabrican sus
grupos (cuántos, de qué librerías, en qué proporción).

## Plan por etapas, de lo barato a lo caro

Cada etapa se lee antes de empezar la siguiente.

1. **Report A dentro del entrenamiento (1–2 h, CPU, tablas ya guardadas).** Reentrenar el ranker sin compuerta
   incluyendo las moléculas de report A en los pliegues, y medir cada una solo con modelos que no la vieron.
   Pregunta: ¿el hundimiento de −0.40 en la Clase 1 de report A se debe a que el ranker nunca vio consultas
   timsTOF de productos naturales? Coste: report A deja de ser juez independiente para este modelo.
2. **Variables que faltan (unas 20 h).** Por bloques, reconstruyendo tablas una vez al final.
3. **Reglas del motor (10–15 h).** Solo si tras la etapa 2 la Clase 1 sigue perdiendo.
4. **Envío al LB.** Obligatorio al terminar la etapa 2, aunque el local diga que no: el local se equivoca con modelos
   entrenados y el ranker sin compuerta nunca llegó al LB.

## Reglas que se fijarían antes de empezar (a confirmar)

1. **Primero fiel, luego mejoras.** Nada de ideas propias hasta tener la receta entera medida.
2. **Lectura por clases**, como hace su código: Clase 1 y Clase 2 por separado, y la Clase 2 partida en "con
   coincidencia de librería" y "sin ella". Nunca un solo número.
3. **Parada tras la etapa 1:** si la Clase 1 de report A sigue perdiendo más de 0.10 con el ranker entrenado en
   ese tipo de grupos, se sigue a la etapa 2 solo con tu visto bueno.
4. **El juez es el LB.** Listón propuesto para darlo por válido como modelo de contraste: ≥ 0.336 (no peor que el
   nuestro). Por debajo de 0.31, la línea se cierra.
5. **El contraste se entrega en un notebook** que ejecutas tú: molécula a molécula, dónde acierta cada modelo y
   cuánto se solapan sus fallos (de eso depende que fusionarlos sirva).

## Riesgos

- **Sexto ranker.** Los cinco anteriores fallaron. La diferencia aquí es el planteamiento (receta entera, juzgada en
  el LB), no una garantía.
- **La pieza no publicada** (sus grupos de entrenamiento) es justo donde fallaron los nuestros.
- **Puede que la diferencia sea su FPNet** (cabeza de elementos, entrenada con todo) y no el ranker.
- **Perdemos report A como juez** de este modelo desde la etapa 1.

## Qué necesito de ti

- Visto bueno a la etapa 1 (1–2 h, CPU, sin envíos).
- Confirmar las reglas 3 y 4.

## Resultado de la etapa 1 (2026-10-06)

Aprobada por el usuario ("de acuerdo, continúa"; cabeza de elementos de FPNet aplazada a después de la etapa 2).
`scripts/train_ranker_gatefree.py --with-report-a` (3 min, CPU) → `data/processed/ranker_gf/results_with_ra/`;
notebook `14_second_engine_stage1` (`scripts/build_notebook14.py`), pendiente de que lo ejecute el usuario.

| Report A, ranker − fórmula | antes (nunca vista) | ahora (por turnos) |
|---|---|---|
| Clase 1 | −0.400 | **−0.239** [−0.276, −0.202] |
| Clase 2 | +0.176 | +0.168 [+0.139, +0.199] |
| Clase 2, sin coincidencia de librería en cabeza | +0.031 | +0.027 [+0.001, +0.053] |

- **Regla 3: no cumple** (listón −0.10). Ver consultas como las del test explica unos 0.16 de los 0.40, no todo.
- La Clase 1 de librerías públicas sigue en −0.090 aunque el ranker se entrena con ese tipo de grupo: con nuestras
  38 variables, un ranker sin compuerta pierde contra la compuerta en la Clase 1, con o sin ejemplos parecidos.
- Contraste en la Clase 1 de report A (250 moléculas): el ranker gana en 25, empata en 79 y pierde en 146; elegir
  el mejor de los dos por molécula daría +0.016 sobre la fórmula. En la Clase 2: fórmula 0.529, ranker 0.697.
- Descartado al revisar el código: que las tablas de Clase 1 quitaran a la propia molécula de los análogos (no lo
  hacen; sus espectros de otras librerías siguen como referencia y como análogo).

Pendiente del usuario: ejecutar el notebook 14 y decidir si se pasa a la etapa 2.

## Después de la etapa 1: por qué pierde en la Clase 1 (2026-10-06, sin cerrar)

El usuario aprobó seguir con la parte de Clase 1. Antes de escribir variables se miró candidato a candidato
(`results_with_ra/oof_rows_report_a.parquet`, nueva salida del script):

- En los 729 grupos de Clase 1 de report A que el ranker pierde (de 1,250), la correcta tiene coincidencia de
  librería mediana 0.81 y un análogo casi idéntico (0.97); el candidato que gana **no tiene coincidencia de librería
  en el 88 %** de los casos. Con librería ≥ 0.9, la correcta solo queda primera el 55 % de las veces.
- Lectura: no falta evidencia de librería; el ranker la ignora. En los grupos de Clase 2 un candidato con
  coincidencia de librería siempre es incorrecto, y esos grupos pesan mucho más.
- **Sonda de pesos** (misma orden con `--c1-share`, salida en `results_with_ra_c1_<valor>/`): con la Clase 1 al
  50 % del peso (antes 26 %), Clase 1 de report A −0.239 → **−0.088** [−0.122, −0.054] (cumpliría el listón −0.10),
  Clase 1 de librerías públicas −0.090 → −0.041, Clase 2 de report A +0.168 → +0.140, y Clase 2 sin coincidencia de
  librería +0.021 [−0.005, +0.048]. Con el 80 %: Clase 1 de report A **−0.002** [−0.031, +0.028] (empate con la fórmula), Clase 1 de librerías públicas −0.003, Clase 2 de report A +0.088, y Clase 2 sin coincidencia de librería −0.004 [−0.032, +0.022]: con la Clase 1 a salvo, lo que queda de ganancia está solo en los grupos con coincidencia de librería (+0.203).
- Consecuencia para el plan: la Clase 1 parece cuestión de pesos, no de variables de librería. La ganancia real de
  separar isómeros sigue siendo pequeña (+0.02 a +0.03 en local), y es ahí donde apuntan las variables que faltan
  (subfórmulas, fragmentación, vistas de FPNet). Pendiente de hablar con el usuario antes de seguir. Aviso: elegir
  el peso mirando report A es ajustar sobre report A; solo el LB lo juzga.

## Sonda al LB antes de la etapa 2 (2026-10-06, kernel v30 lanzado)

Decisión del usuario: enviar el ranker tal como está (38 variables, Clase 1 al 80 % del peso) antes de invertir las
~20 h de la etapa 2. Cambia el orden de la hoja (el envío iba al final de la etapa 2).

- **Modelo:** `scripts/train_ranker_gatefree.py --with-report-a --c1-share 0.8 --final-bag --save-as ranker_gf_ra_c1_0.8`
  → 5 semillas × 272 rondas en `models/ranker/ranker_gf_ra_c1_0.8_s{0..4}.txt`, entrenadas con todos los grupos,
  report A incluido (como la receta pública). Las cifras por turnos reproducen las de la sonda de pesos.
- **Kernel:** `RANKER = GATEFREE_BAG`, `RUN = "r1r2"` (la FPNet con la que se construyeron las tablas del ranker),
  sin ISDB y sin canal de PubChem.
- **Con qué se compara:** el ranker no tiene la señal de ISDB entre sus variables, así que el envío no lleva ISDB,
  ni la FPNet entrenada con todo, ni PubChem. La fórmula en esas mismas condiciones dio **0.317** en el LB; la
  referencia completa (0.336) lleva tres piezas que el ranker todavía no puede usar.
- **Lectura fijada antes del resultado (confirmada por el usuario):** ≥ 0.336, válido sin más;
  entre 0.323 y 0.336, gana a la fórmula en igualdad de condiciones por encima del ruido (0.006) y la etapa 2 sigue;
  entre 0.311 y 0.323, empate, decide el usuario; por debajo de 0.31, la línea se cierra (regla 4).
- **Predicción:** empate o ligera pérdida (0.30–0.32). Motivo: toda la ganancia local está en los grupos con
  coincidencia de librería, la misma regla que ya dio bien en local y no llegó al LB en septiembre.

### Resultado: LB 0.333 (kernel v30, 2026-10-06)

- **+0.016 sobre la fórmula en igualdad de condiciones (0.317)**, por encima del ruido. Tramo "0.323–0.336": la
  etapa 2 sigue. No se adopta como referencia (0.333 < 0.336), pero queda a 0.003 sin ISDB, sin la FPNet entrenada
  con todo y sin PubChem.
- **La predicción falló** (0.30–0.32). La ganancia en grupos con coincidencia de librería sí llegó al LB. Diferencia
  con los rankers de septiembre: aquellos estropeaban la Clase 1; este la deja como la fórmula.
- Lo que no dice el resultado: cuánto se debe a cada clase (el LB da un solo número), ni si el peso 80 % es el
  mejor (se eligió mirando report A y solo se ha enviado este).
- **Curva del peso en local** (report A por turnos, ranker − fórmula; 65 % y 90 % medidos después del envío):

  | Peso de la Clase 1 | Clase 1 | Clase 2 |
  |---|---|---|
  | 26 % | −0.239 | +0.168 |
  | 50 % | −0.088 | +0.140 |
  | 65 % | −0.050 | +0.117 |
  | 80 % (enviado) | −0.002 | +0.088 |
  | 90 % | +0.028 [−0.000, +0.058] | +0.067 |

  Es un intercambio continuo: lo que gana una clase lo pierde la otra. Con la mezcla que encaja con el LB (Clase 1
  ~16 % del test y Clase 2 dentro del pool ~18 %, supuesto no verificable), 65 / 80 / 90 % darían +0.013 / +0.016 /
  +0.017: diferencias por debajo del ruido. El peso no es una palanca que merezca un envío.
- **El usuario propuso comprobar el peso en el LB de todos modos** (es cambiar un parámetro y sobraban envíos):
  ver la tabla de abajo.
- Kernel: 13 min sobre el test visible, 1,5 s por molécula en la parte del ranker.
- Siguiente, a acordar con el usuario: dar al ranker las piezas que la referencia ya tiene (ISDB como variable,
  FPNet entrenada con todo, PubChem) frente a las variables de la etapa 2.

### Más envíos del mismo día: nueva referencia 0.340 (kernel v31)

Lecturas fijadas antes de enviar: en las pruebas de peso, menos de 0.006 de diferencia con el v30 es empate; el v31
pasa a referencia con ≥ 0.336.

| Kernel | Configuración | LB |
|---|---|---|
| v29 (referencia anterior) | fórmula + ISDB + FPNet entrenada con todo + PubChem | 0.336 |
| v30 | ranker, Clase 1 al 80 %, FPNet `r1r2` | 0.333 |
| v32 | igual que v30, Clase 1 al 90 % | 0.332 |
| v33 | igual que v30, Clase 1 al 65 % | 0.326 |
| **v31** | ranker al 80 % + FPNet entrenada con todo + PubChem, sin ISDB | **0.340** |

- **v31 = nueva referencia** (≥ 0.336). Es +0.004 sobre la anterior, dentro del ruido: adoptada por el listón, no
  demostrada como mejora. Sobre el v30 son +0.007, lo mismo que esas dos piezas dieron a la fórmula (+0.006): el
  ranker entrenado con la FPNet `r1r2` aguanta el cambio a la FPNet entrenada con todo.
- **Peso:** 80 % y 90 % empatan (0.333 / 0.332), como apuntaba la curva local. El 65 % da 0.326: −0.007 respecto
  al 80 %, justo por encima del listón de empate (0.006), así que pierde. La curva local preveía solo −0.003 entre
  65 % y 80 %: acertó el sentido y se quedó corta en el tamaño. El peso se queda en 80 % y la línea de pesos se
  cierra.
- El ranker llega a 0.340 **sin ISDB**, la pieza que más dio a la fórmula (+0.013). Darle ISDB como variable es el
  siguiente paso natural; exige reconstruir las tablas.

## ISDB con el ranker (2026-10-06, propuesta; código listo, nada lanzado)

**Pregunta.** La referencia (v31, 0.340) es el ranker **sin** ISDB. ISDB son espectros simulados por ordenador
(CFM-ID) para ~149.000 productos naturales: se compara el espectro medido con el simulado de cada candidato. ¿Le
suma algo al ranker, como le sumó a la fórmula?

**En qué se apoya (etiquetado).**

- *Medición propia en el LB:* ISDB dio a la fórmula **+0.013** (0.317 → 0.327 → 0.330, kernels v22 y v23). En local
  (report A) se había previsto +0.036: report A acertó el signo y exageró el tamaño unas 3 veces.
- *Notebook público (no es ciencia revisada):* la receta de Özer no mete los simuladores dentro del ranker; los suma
  a su salida: z(ranker) + 0.5 · z(simulador). Otro notebook público (skomuro) cifra ese reordenado en ~+0.03 con
  simuladores más fuertes (ICEBERG/GLACIER) y avisa de que un simulador débil como término extra les dio nulo.
- Ningún artículo respalda la cifra.

**Corrección de coste.** Dije "~1 h" para reconstruir las tablas del ranker. Son tres tablas (63 + 62 + 130 min):
**4,3 h de CPU**. Por eso hay un primer paso que no las necesita.

**Paso 1: sumar ISDB a la salida del ranker, sin reentrenar.** Orden = z(puntuación del ranker) + a · z(similitud
ISDB), con **a = 0.5** (el valor de la receta pública). Un candidato sin espectro simulado recibe 0, que es la media
de los que sí lo tienen: estar en ISDB no da ventaja por sí mismo. Coste: reconstruir solo report A (dos comandos,
~15–20 min cada uno, en tu terminal), 1 min de script, notebook 15 y 1 envío.

**Paso 2: ISDB como variables del ranker.** Reconstruir las tres tablas (4,3 h, reanudable; los trozos de report A
del paso 1 se reutilizan), reentrenar con y sin el bloque ISDB (~4 min cada uno), notebook y envío. Se decide
contigo después de ver el paso 1.

**Lectura fijada antes de ver ningún resultado.**

- Decide a = 0.5. Los valores 0.25 y 1.0 se calculan solo para ver la forma; no se elige el mejor.
- En local solo se mira si hace daño: Clase 1 de report A (A1) ≥ −0.005 respecto al ranker solo. La ganancia local
  no decide, porque report A exagera el efecto de ISDB.
- LB, kernel v34 = v31 + `ISDB_RANKER_U = 0.5`: **≥ 0.340 se adopta** (el mismo listón que v27, v29 y v31: igualar
  la referencia); ≥ 0.346 sería mejora demostrada (por encima del ruido, 0.006); ≤ 0.334 es daño y el paso 1 cuenta
  como fallo (máximo dos fallos en esta sublínea).
- **Predicción:** entre +0.003 y +0.010 (0.343–0.350). A la fórmula le dio +0.013; el ranker ya exprime mejor el
  resto de señales y CFM-ID es un simulador débil.

**Hecho hasta ahora (2026-10-06).** `Channel2Params.ranker_u` y `simlib.zscore` (el kernel lo aplica solo con el
ranker sin puerta; error si falta la librería); `build_ranker_dataset.py --isdb` guarda por candidato la similitud
ISDB sin centrar (`isdb_sim`) y, de paso, la clave del candidato (`candidate`), que las tablas anteriores no
guardaban; `scripts/isdb_ranker_posthoc.py` hace la comparación pareada; interruptor `ISDB_RANKER_U` en el kernel
(apagado: el fichero sigue en la configuración de referencia). 409 tests en verde. Prueba de humo con 20 moléculas
de report A y una puntuación de relleno en lugar del ranker: no adelanta el resultado. La tabla reconstruida sale
idéntica a la anterior en todas las columnas compartidas, así que las puntuaciones del ranker ya guardadas se pueden
emparejar fila a fila (el script lo comprueba y se para si no coinciden).

### Resultado del paso 1: LB 0.354 (kernel v34, 2026-10-06) = nueva referencia

- **Local (notebook `15_isdb_with_ranker`, ejecutado por el usuario):** con a = 0.5, Clase 2 de report A +0.048
  [+0.026, +0.071] y Clase 1 +0.009 [−0.009, +0.029] respecto al ranker solo. Condición fijada (A1 ≥ −0.005):
  cumplida.
- **LB: 0.354**, +0.014 sobre el v31 (0.340). Supera el listón de adopción (≥ 0.340) y el de mejora demostrada
  (≥ 0.346, más de dos veces el ruido de 0.006). **v34 = nueva referencia.**
- **La predicción (0.343–0.350) se quedó corta.** ISDB le da al ranker lo mismo que le dio a la fórmula (+0.013).
  Report A volvió a exagerar el tamaño (+0.048 en la Clase 2 local frente a +0.014 en total en el LB), esta vez
  con el signo y el orden de magnitud habituales.
- **Salvedad encontrada después de fijar la lectura:** la ganancia sale de las moléculas cuya estructura correcta
  tiene espectro simulado (Clase 2 +0.067 con / −0.048 sin; Clase 1 +0.021 con / −0.072 sin). En report A la
  cobertura es del 78 %, en report B del 42 %. Que el LB suba indica que la cobertura del test oculto no es baja,
  pero el LB no la mide.
- **Coste en el kernel:** 26 min sobre el test visible (v30: 13 min). No está separado cuánto es ISDB y cuánto la
  máquina.
- **Siguiente, a acordar con el usuario:** paso 2 (ISDB como variables del ranker, con una variable de cobertura
  para que el ranker no penalice a las correctas sin espectro simulado; 4,3 h de CPU), o antes una sonda del peso
  (0.25 / 1.0 son un cambio de un número en el kernel).

## Sonda del peso 0.25 (2026-10-07, fijada antes del envío)

**Qué es.** El mismo kernel v34 con `ISDB_RANKER_U = 0.25` en lugar de 0.5: ISDB pesa la mitad al reordenar la
salida del ranker. Un número cambiado, sin reentrenar; 1 envío.

**En qué se apoya (medición propia, notebook 15).** En local 0.25 y 0.5 empatan en la Clase 2 (+0.044 y +0.048) y
0.25 sale algo mejor en la Clase 1 (+0.018 [+0.004, +0.033] frente a +0.009), porque castiga menos a las correctas
sin espectro simulado (−0.031 frente a −0.072). 0.5 era el valor de la receta pública; no se eligió mirando esto.

**Lectura fijada.** El mismo listón de todas las sondas sobre la referencia: **≥ 0.354 se adopta** 0.25; ≥ 0.360
sería mejora demostrada; por debajo de 0.354 se queda 0.5. No cuenta como fallo de la sublínea (es una sonda de
forma, no un experimento). **Predicción:** 0.350–0.357, empate dentro del ruido (0.006).

### Resultado: LB 0.359 (kernel v35, 2026-10-07) = nueva referencia

- **LB 0.359**, +0.005 sobre el v34 (0.354). Cumple el listón de adopción (≥ 0.354): **v35 (peso 0.25) = nueva
  referencia**. No llega al de mejora demostrada (≥ 0.360): la diferencia está dentro del ruido (0.006), así que
  0.25 y 0.5 son, con lo que sabemos, equivalentes; el v34 queda como alternativa para la selección final.
- **La predicción (0.350–0.357) se quedó corta** por tercera vez seguida en esta línea.
- El kernel tardó 24 min sobre el test visible. No se prueban más pesos: sería afinar un número contra el LB.
- **Consecuencia para el paso 2 (fijada antes de entrenar nada):** la referencia local pasa a ser control + 0.25 ·
  z(ISDB), y el listón del LB es 0.359 (≥ 0.359 se adopta, ≥ 0.365 mejora demostrada, ≤ 0.353 daño).

## ISDB paso 2: ISDB como variables del ranker (2026-10-07, fijado antes de construir las tablas)

**Pregunta.** En el paso 1 ISDB se suma por fuera, con el mismo peso para todas las moléculas. ¿Lo aprovecha mejor
el ranker si lo recibe como variables propias y puede decidir cuándo fiarse?

**Variables (6, por candidato).** Similitud con el espectro simulado (`isdb_score`), si el candidato tiene espectro
simulado (`isdb_covered`), la similitud estandarizada dentro de la molécula (`isdb_z`), su puesto entre los
cubiertos (`isdb_rank`), la distancia al mejor (`isdb_gap`) y qué parte de los candidatos de la molécula está
cubierta (`isdb_cov_share`).

**En qué se apoya (etiquetado).**

- *Medición propia (notebook 15):* la ganancia del paso 1 sale solo de las moléculas cuya estructura correcta tiene
  espectro simulado; las demás pierden (Clase 2 −0.048, Clase 1 −0.072 con a = 0.5). Una variable de cobertura es
  la forma directa de que el ranker no trate "sin espectro simulado" como "mala similitud".
- *En contra, notebook público (no es ciencia revisada):* la receta de Özer deja los simuladores fuera del ranker y
  los suma a la salida. No sabemos si lo probó dentro.
- Ningún artículo respalda una cifra.

**Qué se compara (report A, fuera de pliegue, pareado por molécula; Clase 1 al 80 %).**

1. *Control:* el ranker de siempre entrenado sobre las tablas nuevas, sin las variables ISDB. Debe reproducir lo de
   ayer (Clase 2 +0.088 y Clase 1 −0.002 frente a la fórmula, ±0.002). Si no, se para: las tablas no son
   comparables.
2. *Referencia local:* control + 0.25 · z(ISDB) por fuera (lo que es el v35, referencia desde el 2026-10-07; al
   escribir esta sección era 0.5, el v34; se muestran los dos).
3. *Paso 2:* ranker con las 6 variables ISDB, sin nada por fuera.

**Lectura fijada antes de ver ningún resultado.**

- En local solo se mira si hace daño: Clase 1 de report A del paso 2 ≥ −0.005 **respecto a la referencia local**
  (brazo 2). La ganancia local no decide: report A exagera ISDB unas 3 veces.
- LB, un envío con el ranker del paso 2 (bolsa entrenada con todos los grupos) en la configuración del v34 sin el
  término por fuera: **≥ la referencia vigente se adopta** (0.354, o lo que deje la sonda 0.25); +0.006 sobre ella
  es mejora demostrada; −0.006 o peor es daño y cuenta como **fallo 1 de 2** de la sublínea ISDB-con-ranker.
- **Predicción:** 0.350–0.358, lo más probable un empate. El ranker ya recibe la señal por fuera con buen
  resultado; lo nuevo es solo dejar de castigar a las no cubiertas.

**Riesgo que se mirará aparte (no decide).** El ranker puede aprender "estar en ISDB" como pista por sí misma: la
estructura correcta está cubierta el 78 % de las veces en report A y solo el 42 % en report B, mientras que ISDB
cubre ~20 % del pool. Si el test oculto se parece a report B, esa pista engaña. El notebook 16 separa el resultado
por "correcta con / sin espectro simulado" y muestra cuánto pesan `isdb_covered` e `isdb_cov_share` en el modelo.

**Coste.** 4,3 h de CPU en la terminal del usuario (tres tablas, reanudable; los trozos de report A ya existen),
~4 min por entrenamiento, notebook 16, 1 envío. Sin GPU.

**Estado.** Código en el commit 0ca92fc (413 tests en verde). Comandos de la reconstrucción entregados al usuario el 2026-10-07;
nada entrenado todavía.

**Dato de las tablas nuevas (2026-10-07, descripción de los datos, no resultado).** Parte de las estructuras
correctas con espectro simulado frente a parte de los candidatos: tuning 40 % / 34 %, report B 42 % / 42 %,
validación interna 43 % / 34 %, **report A 78 % / 39 %**. En los datos de entrenamiento "estar en ISDB" casi no
distingue a la correcta, así que el riesgo de arriba es menor de lo temido; report A es la cohorte rara, lo que
explica que exagere el efecto de ISDB.

### Resultado del paso 2: LB 0.353 (kernel v37, 2026-10-07) = daño, no se adopta (fallo 1 de 2)

- **Comprobación:** el control sobre las tablas nuevas reproduce exactamente lo anterior (A2 +0.0882, A1 −0.0019
  frente a la fórmula). Las tablas tardaron 3,9 h (84 + 43 + 108 min).
- **Local (notebook `16_isdb_as_ranker_features`, ejecutado por el usuario), paso 2 − referencia local (0.25 por
  fuera):** Clase 2 +0.014 [−0.002, +0.029], Clase 1 +0.004 [−0.011, +0.019]. Condición fijada (A1 ≥ −0.005):
  cumplida, sin veto.
- **El defecto que se quería corregir no se corrige.** Ganancia sobre el control con la correcta cubierta: A2
  +0.078, A1 +0.043 (por fuera: +0.060, +0.029); sin cubrir: A2 −0.021, **A1 −0.071** (por fuera: −0.033, −0.031).
  Revisión de errores a petición del usuario: variables recalculadas desde cero, 0 discrepancias en 211.912 filas;
  el bloque ISDB es el 2,0 % de la ganancia del modelo y las dos variables de cobertura el 0,4 %. No es un fallo
  de código: un candidato sin espectro simulado no puede recibir puntos de ISDB, lo sepa o no el ranker. La
  hipótesis del paso 2 estaba mal planteada.
- **LB: 0.353**, −0.006 respecto al v35 (0.359). Por el listón fijado (≤ 0.353) es **daño: no se adopta y cuenta
  como fallo 1 de 2** de la sublínea ISDB-con-ranker. La predicción (0.352–0.360, riesgo a la baja) acertó el
  sentido. Report A volvió a equivocarse de signo en un cambio de ISDB (+0.014 / +0.004 local, −0.006 en el LB):
  coherente con que el test oculto tenga menos correctas cubiertas que report A (78 %).
- **Incidencia:** el v36 (mismo fichero) falló a los 2 min con el log vacío, lanzado justo después de reversionar
  los datasets; el v37, idéntico, corrió bien en 13 min. Esperar unos minutos tras reversionar antes de subir el
  kernel.
- **Qué queda:** la referencia sigue siendo el v35 (ranker + 0.25 · z(ISDB) por fuera). Tres envíos seguidos dicen
  lo mismo: menos peso de ISDB va igual o mejor (0.5 → 0.354, 0.25 → 0.359, dentro del ranker → 0.353). Lo
  sencillo ya saca lo que este simulador puede dar; para sacar más haría falta un simulador que cubra a todos los
  candidatos (ICEBERG, medido el 10-05: señal insuficiente) y no otra forma de combinar el mismo.
