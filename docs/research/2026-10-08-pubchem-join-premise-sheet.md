# Hoja de experimento: candidatos de PubChem ordenados por el ranker (2026-10-08)

Aprobada por el usuario como punto 2 del mapa de mejora (`2026-10-08-improvement-map.md`). Solo CPU, sin GPU ni
envíos. Regla de proceso: hoja → scripts que guardan tablas → notebook que ejecuta el usuario → decisión.

## Qué problema es

Parte de las moléculas del test no está en nuestra lista de candidatos (el "pool": train + COCONUT, 727.000
estructuras) pero sí en PubChem (90 millones). Hoy esas moléculas solo pueden entrar por cinco **puestos fijos**
(5, 10, 15, 20 y 25): las cinco estructuras de PubChem que más gustan a la red de huellas ocupan esos puestos,
pase lo que pase. Una molécula recuperada así vale como mucho 1/5.

La alternativa del notebook público de 0.421 ("PubChem join", su mayor paso: +0.011 en su LB, un solo envío) es
dejar que las mejores de PubChem **compitan por puntuación** con las del pool, ordenadas todas por el ranker.

El 2026-10-06 se descartó con una cota hecha con la fórmula antigua: si solo las puntúa la red de huellas, las de
PubChem pasan por delante de la correcta en el 77–85 % de los casos. La auditoría del 2026-10-08 lo señala como
línea cerrada con una prueba que ya no es la justa: ese mismo día el ranker pasó a ser la referencia, y el ranker
tiene más señales que la red de huellas para defender a la correcta.

## Pregunta

Con el ranker de la referencia, ¿qué gana y qué pierde meter las 50 mejores estructuras de PubChem como candidatos
normales, frente a los puestos fijos de hoy?

- **Coste:** cuando la correcta ya estaba en el pool, 50 señuelos más compiten con ella.
- **Beneficio:** cuando la correcta solo está en PubChem, puede llegar al primer puesto en vez de al quinto.

## Qué se hace

1. **Selección** (`scripts/pubchem_join_select.py`, minutos): para cada molécula de report A y B y cada sorteo, las
   50 estructuras de solo-PubChem con mejor puntuación de la red de huellas (las huellas de esas ventanas ya están
   calculadas del 10-03). Se descartan las que la métrica consideraría la misma molécula que la correcta.
2. **Tablas** (`scripts/build_ranker_dataset.py --extra …`, ~1 h de CPU en la terminal del usuario): las mismas
   tablas del ranker, con esas estructuras añadidas a la lista de cada molécula y todas las variables recalculadas
   (huella, análogos, fragmentación, librería, ISDB).
3. **Comparación** (`scripts/pubchem_join_posthoc.py`): se puntúan con los modelos del ranker que no vieron cada
   molécula (se vuelven a entrenar guardándolos, ~4 min) y se ordena como la referencia: z(ranker) + 0.25 · z(ISDB).
4. Notebook `19_pubchem_join`, que ejecuta el usuario.

**Beneficio simulado:** la correcta "solo en PubChem" se simula como en la hoja del 10-03: se supone que no está en
el pool y sí en PubChem. Entra en la lista solo si queda entre las 50 mejores de PubChem para la red de huellas
(medido: 66 % en report A, 71 % en report B); si entra, su puesto es el que le da el ranker en la lista conjunta.
Aviso que ya constaba: las moléculas que de verdad solo están en PubChem pueden ser más difíciles que las de
COCONUT con las que se simula (el foro habla de una exageración de hasta 3 veces).

## En qué se apoya (etiquetado)

- *Notebook público:* +0.011 en el LB con un envío (dentro del ruido); otro notebook público midió sus reglas de
  promoción de PubChem en +0.004 en el LB frente a +0.20 en su panel local. Una sonda de solo-PubChem dio 0.037.
- *Medida propia:* los puestos fijos dieron 0.000 en el LB (v29 frente a v27); la red de huellas pone a la correcta
  primera entre las de solo-PubChem el 15–24 % de las veces y entre las 50 primeras el 66–71 %.
- Ningún artículo.

## Lectura fijada antes de ejecutar

Supuestos de mezcla, los mismos de la hoja del 10-03: 17 % del test es Clase 1, 40 % es Clase 2 dentro del pool, y
una fracción **f** está fuera del pool y dentro de PubChem (no la conocemos; se informa para f = 5, 10 y 20 %).

Efecto neto de un diseño = 0.17 · (cambio en Clase 1) + 0.40 · (cambio en Clase 2) + f · (acierto medio de una
correcta que solo está en PubChem).

1. **La premisa pasa si el neto de "competir" supera al de "puestos fijos" con f = 10 %, en report A y en report B.**
   En report A se usa su Clase 1 y su Clase 2; en report B, su Clase 2 y la Clase 1 de report A (B no tiene Clase 1).
2. Además la Clase 1 de report A no puede bajar más de 0.005 respecto a la referencia sin PubChem.
3. Diseño que decide: competir con 50 candidatos, **solo cuando la mejor coincidencia de librería es menor que 0.7**
   (la condición del notebook público). "Competir siempre" y los umbrales 0.5 y 0.8 se informan sin decidir.
4. Si pasa: se propone construirlo en el kernel y una sonda al LB, que es quien juzga. Si no pasa: la línea se
   cierra, esta vez medida con el ranker.
5. Se informa también el **punto de equilibrio**: la fracción f a partir de la cual competir gana a los puestos fijos.

**Límites conocidos:** el tamaño del beneficio depende de f, que el local no puede medir; el ranker se entrenó sin
ver nunca señuelos de PubChem (son más parecidos a la correcta, según la red, que los del pool); report A y B están
en los pliegues del ranker, se leen por turnos.

**Predicción:** coste en Clase 2 entre −0.02 y −0.06; beneficio por molécula recuperada entre 0.15 y 0.30 (hoy
0.03); punto de equilibrio entre el 5 y el 15 %. Probabilidad de pasar, alrededor del 50 %.

**Coste:** 4–5 h de trabajo, ~1 h de CPU.

## Resultado

**Paso 1 (selección), hecho el 2026-10-08.** 52.077 estructuras de solo-PubChem distintas; mediana de 50 por
molécula y sorteo. La correcta quedaría entre las 50 mejores de PubChem para la red de huellas en el 66,2 % de los
casos de report A (1.250 grupos) y el 70,6 % de report B (2.388 grupos): igual que lo medido el 10-03. En 33
moléculas se retiraron 168 filas que la métrica contaría como la propia molécula.

Notas para los pasos siguientes:

- Report A tiene una sola librería de consulta, así que sus tablas de Clase 1 usan los mismos sorteos y la misma
  selección (comprobado: mismo número de espectros en los 1.250 grupos).
- Ninguna estructura añadida tiene espectro simulado en ISDB (prueba reducida: 100 % sin cobertura). En la
  comparación, la correcta simulada como "solo en PubChem" debe tratarse igual, sin cobertura de ISDB.
- Prueba reducida del paso 2 (22 moléculas de A, 135 de B): los candidatos del pool no cambian, cada grupo recibe
  solo sus estructuras, y con la fórmula antigua el acierto baja de 0,495 a 0,274 (A) y de 0,269 a 0,138 (B), en
  línea con la cota del 10-06. Falta ver qué hace el ranker.

Precisiones del paso 3, fijadas al escribir `scripts/pubchem_join_posthoc.py` y antes de tener ningún resultado real:

- "Competir con condición" significa: competir si la mejor coincidencia de librería del grupo es menor que el
  umbral, y **puestos fijos** en caso contrario (la hoja no decía qué pasa por encima del umbral).
- La correcta simulada como "solo en PubChem" no tiene espectro de ISDB; con puestos fijos solo se ofrece si la red
  de huellas la deja entre las 5 mejores de solo-PubChem, y compitiendo, entre las 50 (desplaza a la número 50).
- En 27 grupos de report B (9 con la correcta entre los candidatos) la red de huellas no da salida para ese sorteo:
  no hay estructuras de PubChem que ofrecer, los diseños coinciden con la referencia y el beneficio es 0.
- La diferencia de neto con los puestos fijos lleva un intervalo por remuestreo de moléculas (las de Clase 1 y las
  de Clase 2 por separado). La regla sigue siendo la del punto 1: diferencia mayor que 0 en A y en B.
- Comprobación incorporada: los modelos guardados por pliegue deben reproducir las puntuaciones fuera de pliegue ya
  guardadas (en la prueba reducida, diferencia 0).

Órdenes, en este orden (terminal del usuario):

1. `scripts/build_ranker_dataset.py --libagg --evidence --isdb --cohorts report_a report_b --extra data/processed/pubchem_join`
2. `scripts/build_ranker_dataset.py --libagg --evidence --isdb --condition class1 --cohorts report_a --extra data/processed/pubchem_join`
3. `scripts/train_ranker_gatefree.py --with-report-a --c1-share 0.8 --isdb-control --save-folds --tag _with_ra_ctrl_folds`
   (debe reproducir A2 +0,0882 y A1 −0,0019)
4. `scripts/pubchem_join_posthoc.py`
5. Notebook `19_pubchem_join.ipynb` (lo escribe `scripts/build_notebook19.py`).

**Resultado de los pasos 2 a 4 (2026-10-08): la premisa NO pasa. Línea cerrada.**

Comprobaciones: las tablas nuevas conservan la cobertura de las originales (0,9704 en A, 0,7888 en B, 1,0 en A1); el
reentrenamiento reproduce A2 +0,0882 y A1 −0,0019; los modelos por pliegue reproducen las puntuaciones guardadas
(diferencia 0). Cinco moléculas de report A no tienen ninguna estructura de solo-PubChem en su ventana de masa.

| | A2 (243 mol.) | A1 (250) | B2 (426) |
|---|---|---|---|
| Referencia sin PubChem (MRR) | 0,661 | 0,851 | 0,496 |
| Coste, puestos fijos | −0,003 | −0,001 | −0,005 |
| Coste, competir siempre | −0,183 | −0,017 | −0,186 |
| Coste, `compete_0.7` (decide) | −0,145 | −0,019 | −0,173 |
| Beneficio, puestos fijos | 0,040 | | 0,064 |
| Beneficio, competir siempre | 0,319 | | 0,280 |
| Beneficio, `compete_0.7` | 0,261 | | 0,256 |

- **Regla 1:** con f = 10 %, `compete_0.7` menos puestos fijos = −0,038 en report A (intervalo −0,053 a −0,024) y
  −0,051 en report B (−0,062 a −0,041). No pasa. Tampoco con f = 20 % (−0,016 y −0,032).
- **Regla 2:** la Clase 1 de report A baja −0,019 (límite −0,005). No pasa.
- **Punto de equilibrio:** f = 27 % en report A y 37 % en report B; ningún diseño de competir baja del 27 %.
- **Frente a la predicción:** el beneficio cae dentro de lo previsto (0,15–0,30); el coste en Clase 2 es de 3 a 4
  veces el previsto (−0,02 a −0,06); el punto de equilibrio, el doble o más del previsto (5–15 %).
- La correcta se ofrece entre las 5 mejores de solo-PubChem el 32–34 % de las veces y entre las 50 el 65–68 %;
  cuando se ofrece entre las 50, el ranker la pone primera el 30 % de las veces (acierto medio 0,45–0,49).

**Decisión:** se mantienen los puestos fijos; nada al kernel, ningún envío. No medido y fuera de esta hoja: un
ranker entrenado con señuelos de PubChem y diseños con menos competidores (5 o 10 en vez de 50).

Tablas en `data/processed/pubchem_join/posthoc/`; notebook `19_pubchem_join.ipynb`.

## Diagnóstico posterior (2026-10-08, exploratorio: hecho después de ver el resultado)

Pedido por el usuario como análisis de cómo continuar. **No cambia el veredicto de la hoja** (la premisa no pasa);
deja una hipótesis para una hoja nueva. Script `scripts/pubchem_join_anchored.py`, tablas en
`data/processed/pubchem_join/anchored/`, notebook `20_pubchem_join_anchored.ipynb`.

**Por qué costaba tanto.** Las tablas con PubChem recalculan las variables relativas a la lista (puesto según la red
de huellas, distancia al mejor, tamaño de la lista…) de todos los candidatos, también los del pool. Como las 50 de
PubChem se eligieron por gustarle a la red de huellas, la correcta pasa de ser de media la 8.ª a la 32.ª en esa
señal, y su puntuación del ranker cae de 0,86 a −0,41 (A2) y de −0,07 a −0,85 (B2) sin que ella haya cambiado. La
mejor de PubChem puntúa alrededor de 0.

**Variante "anclada"** (los candidatos del pool conservan la puntuación de hoy; solo las de PubChem toman la suya de
la lista conjunta), 50 compitiendo:

| | Coste A2 | Coste A1 | Coste B2 | Beneficio A / B | Equilibrio A / B |
|---|---|---|---|---|---|
| Lista conjunta (lo medido en la hoja) | −0,183 | −0,017 | −0,186 | 0,32 / 0,28 | 27 % / 35 % |
| Anclado, sin rebaja | −0,023 | −0,014 | −0,057 | 0,27 / 0,26 | 4 % / 11 % |
| Anclado, rebaja 0,5 a las de PubChem | −0,010 | −0,005 | −0,021 | 0,20 / 0,22 | 2 % / 4 % |

- El diseño más cercano al de la hoja (anclado, condición de librería 0,7, sin rebaja) da frente a los puestos fijos,
  con f = 10 %: +0,011 [+0,005, +0,017] en report A y −0,001 [−0,007, +0,003] en report B; Clase 1 −0,007.
  **Tampoco pasa la regla de la hoja.**
- Con una rebaja fija a las de PubChem (elegida mirando estos datos): con 10 o más competidores y rebaja entre 0,5 y
  1,5, el neto frente a los puestos fijos queda entre +0,005 y +0,011 en las dos cohortes, intervalo por encima de 0
  en todas esas casillas, Clase 1 ≥ −0,003, equilibrio por debajo del 4 %. Con f = 5 %: +0,002 a +0,007.
- Tamaño esperado en el LB: como mucho +0,01, menos si el beneficio simulado está exagerado. Del orden del ruido de
  un envío.

**Lección general:** el ranker es frágil a cambios en la composición de la lista; cualquier idea que añada candidatos
paga este coste lateral si no se anclan las variables de los que ya estaban.

**Sin medir:** un ranker entrenado con señuelos de PubChem; el coste en el kernel de calcular las variables de 50
candidatos más por espectro.

## Sonda de calibración "solo PubChem" (aprobada por el usuario el 2026-10-08; se envía tras el recálculo del LB)

**Qué es.** Un envío de diagnóstico, no un candidato: la lista de cada molécula del test contiene **solo** sus 25
mejores estructuras de solo-PubChem según la red de huellas (sin candidatos del pool, sin relleno, sin compuerta de
librería). Kernel: `PUBCHEM_ONLY = True` (`PubChemParams.only`), resto igual que la referencia.

**Qué mide.** Su nota S es (parte del test fuera del pool y dentro de PubChem) × (acierto real de esa lista). En
local, con la correcta simulada fuera del pool, esa misma lista acierta 0,21 (report A) y 0,24 (report B). S / 0,23
es por tanto la "f efectiva" con la que leer las tablas de neto de esta hoja, ya descontada la exageración de la
simulación. Referencia pública: la lista equivalente de otro participante dio 0,037 (f efectiva ≈ 16 % si su orden
es tan bueno como el nuestro).

**Lectura fijada antes de enviar:**

- S ≥ 0,025 (f efectiva ≥ 11 %): se escribe la hoja de "competir anclado" y se construye para el paquete.
- S < 0,015 (f efectiva < 7 %): la línea de alcance por PubChem se cierra del todo; se quedan los puestos fijos.
- Entre medias: entra en el paquete solo si su coste en el kernel es bajo.
- Aviso: con una nota tan baja el error típico es de alrededor de 0,008–0,010; la sonda distingue "casi nada" de
  "como la pública", no matices.

**Resultado (2026-10-12): S = 0,011** (kernel v39, envío 57102831). Por debajo de 0,015: **la línea de alcance por
PubChem se cierra del todo; se quedan los puestos fijos.** f efectiva ≈ 0,011 / 0,23 ≈ 5 %. Predicción escrita antes
de la nota: 0,00–0,03. La lista equivalente pública dio 0,037; con un error de ~0,008–0,010 la sonda no distingue
entre "pocas respuestas en PubChem fuera del pool" y "no sabemos ordenarlas". El "competir anclado" no se construye.
Detalle en `2026-10-12-status-and-plan.md`, sección 11.5.
