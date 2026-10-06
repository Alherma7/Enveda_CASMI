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
