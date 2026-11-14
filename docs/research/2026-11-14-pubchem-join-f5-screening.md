# ¿Se puede revivir el "PubChem join" con las lecciones de F5? (cribado, 2026-11-14)

Investigación independiente, solo lectura: no se tocó código, tablas ni modelos del repositorio, no se reconstruyó
ninguna tabla, no se reentrenó nada, no se descargó nada y no se cargó `train.parquet`. Scripts y salidas en la
carpeta temporal indicada al final.

## En simple

Hoy pasó el veto un catálogo pequeño y filtrado (F5: 78.043 moléculas de PubChemLite con alguna anotación biológica o
de uso). La pregunta era si el mismo truco, filtrar por lo documentada que está una molécula, permite reabrir la
línea cerrada del "PubChem join": dejar que candidatos de todo PubChem (90 millones) compitan por puntuación y
puedan llegar a los primeros puestos.

**Respuesta: no. Recomendación (b): mantener la línea cerrada; no merece hoja.** Pero el motivo no es que F5 ya lo
cubra:

1. **F5 cubre poco de lo que PubChem puede alcanzar.** De nuestras moléculas más parecidas al test (cohorte E), el
   97 % está en PubChem y el 0 % en F5. En COCONUT, 95 % en PubChem y 12 % en F5.
2. **El filtro no se puede trasladar.** El filtro de F5 (categorías de anotación) aplicado a todo PubChem **es**
   PubChemLite: no queda nada nuevo que filtrar por ahí. Los únicos filtros disponibles fuera de PubChemLite son
   recuentos (artículos, patentes, número de depósitos), y fallan por los dos lados: las moléculas tipo test que
   están en PubChem y no en F5 casi no tienen documentación (3 % con algún artículo, 0,4 % con patente, mediana de 4
   depósitos), y aun así esos filtros dejan entre 2 y 9 millones de señuelos (F5 deja 78.000).
3. **Lo que queda del join es la parte difícil**, la que ya se midió el 08-10: moléculas sin documentación, donde
   solo decide el espectro. Para esa parte no hay evidencia nueva hoy.

Lo que no pude medir: el coste real de un join filtrado. La tabla de PubChem (el "tier" de 90,6 M) y la selección
del 08-10 no están en este Mac. Las cifras de señuelos de abajo son extrapolaciones, y lo digo en cada una.

## Comprobación del historial (obligatoria)

Leído entero: `docs/decision-log.md`, `2026-10-08-pubchem-join-premise-sheet.md`, `2026-10-02-pubchem-reopen.md`
(entrada 5b del registro), `2026-10-20-pubchem-channel-popularity-sheet.md`, `2026-11-13-fable-strategic-review.md`,
las tres hojas de PubChemLite del 11-14, `src/pubchem_channel.py`, `scripts/pubchem_join_*.py` y los notebooks
públicos del join (`discussion/SOLUTIONS/2026-10-06/…v4n-fusion-pubchem…`, `2026-10-12/…v45…main-engine-join`).

### Qué se probó, con qué resultado y por qué se cerró

| Fecha | Qué | Resultado | Estado |
|---|---|---|---|
| 10-03 | **Canal de puestos fijos**: las 5 mejores de solo-PubChem según la red de huellas, en los puestos 5/10/15/20/25 | LB 0,336 = empate con v27; neto esperado +0,001 a +0,006 | En v43, sin ganancia demostrada |
| 10-06 | Join, cota con la fórmula antigua | Las de PubChem adelantan a la correcta el 77–85 % de las veces | Descartado |
| 10-08 | **Join con el ranker** (50 de solo-PubChem elegidas por la red de huellas, compiten si la mejor coincidencia de librería < 0,7; todas las variables recalculadas) | Coste A2 −0,145, B2 −0,173, A1 −0,019. Beneficio simulado 0,26 por molécula (0,04–0,06 con puestos fijos). Equilibrio: 27 % (A) / 37 % (B) del test fuera del pool | **Premisa no pasa. Cerrada** |
| 10-08 | Diagnóstico exploratorio, posterior al resultado: **pool "anclado"** (los candidatos del pool conservan su puntuación) + rebaja de 0,5–1,5 a las de PubChem | Neto frente a puestos fijos +0,005 a +0,011 si el 10 % del test está solo en PubChem; +0,002 a +0,007 si es el 5 %. Rebaja elegida mirando esos datos | Hipótesis abierta, nunca enviada |
| 10-12 | **Sonda "solo PubChem"** (lista = 25 de solo-PubChem) | LB 0,011. Regla fijada: < 0,015 → "la línea de alcance por PubChem se cierra del todo". Fracción efectiva ≈ 5 %. La lista pública equivalente dio 0,037 | **Cerrada del todo** |
| 10-20 | Popularidad dentro del canal (sonda P1) | LB 0,014 frente a 0,011; regla < 0,024 → cierra | Fallo 1 de 2 de esa sublínea |
| 10-20 | Auditoría: diferencias con el canal público (10 ppm frente a 8,5; primera pasada 5.000 frente a 2.000; duplicados por la clave de la métrica) | **Nunca se hizo** | Pendiente |
| 11-13 | Revisión estratégica, sección 1.3 punto 1: el cierre del 12-10 se apoya en una sola sonda con error ~0,008–0,010 que no separa "hay pocas respuestas" de "no sabemos ordenarlas" | Proponía 1(b), promoción de PubChem al puesto 1–2, solo si PubChemLite daba señal | Opinión, sin medida |
| 11-13/14 | PubChemLite entero en el pool (pasos 0 y 1) | Vetado, fallo 1 de 2 | — |
| 11-14 | **F5** (subconjunto anotado de PubChemLite, ranker actual sin reentrenar, `no_pop_new`) | Sin veto: A2 −0,0005, A1 +0,0007, B2 +0,0012, E +0,0013. Entra en el paquete | Vigente |

**Por qué se cerró, en una frase:** el coste local era 3–4 veces el previsto y la única medida en el LB del beneficio
(0,011 y 0,014) quedó por debajo del umbral fijado.

### Qué es nuevo ahora, exactamente

- **Nuevo y medido hoy:** qué parte de las respuestas alcanzables por PubChem cubre ya F5, y qué documentación
  tienen las que F5 no cubre (tablas de abajo). No estaba en ningún documento.
- **Nuevo como idea:** filtrar los candidatos del join por anotación o recuentos. Ningún intento anterior lo hizo:
  el join nuestro y el público usan PubChem sin filtrar, elegido solo por la red de huellas. Este cribado concluye
  que la idea no funciona.
- **No es nuevo:** medir coste y beneficio por separado (ya lo hacía la hoja del 08-10); "rebaja a las de PubChem"
  y "pool anclado" (diagnóstico del 08-10); popularidad dentro del canal (P1, 10-20); catálogos por número de
  artículos (LB ajeno, −0,021).
- **Parcialmente nuevo:** el método exacto de hoy (quitar filas y recalcular las 19 variables relativas) sustituye
  al "anclado", que era una aproximación. No lo he podido aplicar al join porque faltan sus tablas.

## Qué analizamos

- **Las respuestas de nuestras cohortes** (report A y B de clase 2, cohorte E, cohorte de beneficio de
  PubChemLite) y las dos fuentes del pool (COCONUT, `train`).
- **Su presencia en PubChem**: `data/processed/popularity/pool_popularity.parquet` (17-10), que da para cada
  estructura del pool cuántos registros de PubChem comparten su clave (`n_cid`), cuántos depósitos (`sid_sum`),
  artículos (`pmid_sum`) y patentes (`patent_sum`). Es la misma definición que usa el tier.
- **Su presencia en PubChemLite y en F5**: `pubchemlite_pool/pcl_keys.parquet` (469.589 claves) y
  `pubchemlite_pool_f5/pcl_keys.parquet` (144.230).
- **Lo que ya se sabe del tier** (90,6 M de estructuras de PubChem fuera del pool): hoja del 20-10.
- **Las tablas guardadas del 08-10**: `data/processed/pubchem_join/anchored/` (solo los resúmenes del diagnóstico).

**Qué no hay en este Mac:** el tier (`data/external/pubchem/tier/`, 6,2 GB; está en el dataset privado de Kaggle
`alherma7/casmi2026-pubchem`), su popularidad por fila (salida del kernel `casmi2026-tier-popularity`), las huellas
de las ventanas (`data/processed/pubchem_channel/fp/`) y la selección del join (52.077 estructuras). Sin ellos no se
puede contar cuántos candidatos de PubChem caen en cada ventana ni puntuarlos.

## Qué buscamos

1. **Solape:** ¿las respuestas que el join podría recuperar están ya en pool + F5?
2. **Población solo-PubChem:** ¿cuántas respuestas son alcanzables solo por PubChem (ni pool ni F5)? Si eran muy
   pocas, parar.
3. **Filtros:** ¿hay alguna señal de la ficha de PubChem que conserve esas respuestas y quite la mayoría de los
   señuelos, como hizo F5 dentro de PubChemLite?

Criterio para decidir si un filtro merece cribado completo: que conserve al menos la mitad de las respuestas "en
PubChem y no en F5" en la cohorte E **y** en COCONUT, y que deje menos estructuras que PubChemLite entero (382.000),
que ya estaba en el borde del veto. **Lo escribí después de ver los perfiles, no antes**; no es un pre-registro. Los
resultados quedan lejos del criterio por los dos lados, así que la conclusión no depende de dónde se ponga el corte.

## Qué encontramos

### 1. F5 cubre una parte pequeña de lo que PubChem alcanza

"En PubChem" = la clave de la estructura tiene al menos un registro en PubChem.

| Población | n | En PubChem | En PubChemLite | En F5 | **En PubChem y no en F5** |
|---|---|---|---|---|---|
| Respuestas de report A | 243 | 99,6 % | 96,3 % | 88,5 % | 11 % (27) |
| Respuestas de report B | 426 | 98,4 % | 42,7 % | 35,0 % | 63 % (270) |
| **Respuestas de la cohorte E** | 497 | **96,8 %** | **0 %** | **0 %** | **97 % (481)** |
| Cohorte de beneficio de PubChemLite | 334 | 100 % | 100 % | 73 % | 27 % (90) |
| COCONUT (productos naturales) | 477.252 | 95,3 % | 15,9 % | 12,4 % | 83 % |
| `train` fuera de COCONUT | 249.548 | 93,3 % | 4,2 % | 2,6 % | 91 % |

- **La población solo-PubChem no es pequeña**, así que no aplica la parada temprana por tamaño. En report A casi
  todo está ya en F5 (son moléculas famosas); en la cohorte E, nada.
- En nuestras cohortes la respuesta está siempre en el pool, así que "alcanzable solo por PubChem" es una
  simulación (se supone que no estuviera en el pool). Cuántas respuestas reales del test están en ese caso sigue
  sin poder medirse en local.
- Solape por el lado de los candidatos: el tier excluye el pool por construcción, y F5 son 78.043 de sus 90,6 M
  de estructuras (0,09 %). F5 añade una mediana de 2 candidatos por ventana; la ventana de PubChem tiene miles
  (por eso el canal recorta a 2.000 en la primera pasada). El solape por ventana no lo pude contar (falta el tier),
  pero con esas proporciones es despreciable.

### 2. Las que F5 no cubre apenas tienen documentación

Perfil de las respuestas que están en PubChem y **no** en F5:

| Señal | Cohorte E (481) | Report B (270) | COCONUT (395.291) | `train` fuera de COCONUT (226.526) |
|---|---|---|---|---|
| Algún artículo | **3,3 %** | 35 % | 24 % | 6 % |
| 5 o más artículos | 1,2 % | 16 % | 4 % | 2 % |
| Alguna patente | **0,4 %** | 36 % | 19 % | 5 % |
| 5 o más depósitos | 36 % | 97 % | 74 % | 42 % |
| 10 o más depósitos | **3,3 %** | 90 % | 50 % | 15 % |
| Mediana de depósitos | **4** | 22 | 9 | — |

Referencia: en el tier completo la mediana es de ~2 depósitos y el 2,4 % tiene algún artículo (hoja del 20-10).

- Una respuesta de la cohorte E se parece, en su ficha de PubChem, a un señuelo cualquiera: sin artículos, sin
  patentes, 4 depósitos.
- Las de report B sí están documentadas, pero report B son librerías públicas de patrones, no la población del
  test.
- Esto encaja con la sonda P1 del 20-10: ordenar el canal por popularidad dio 0,014 frente a 0,011.

### 3. Los filtros posibles, y por qué ninguno cumple el criterio

| Variante | Qué deja pasar | Estructuras nuevas | Respuestas "PubChem y no F5" que conserva: E / COCONUT / B | ¿Cumple el criterio? |
|---|---|---|---|---|
| V0 (referencia) | F5, ya en el paquete | 78.043 | — | — |
| V1 | Anotación biológica o de uso en todo PubChem | **0 nuevas** | 0 / 0 / 0 | No: es F5 |
| V2 | Algún artículo | ~2,2 M | 3 % / 24 % / 35 % | No, por los dos lados |
| V3 | 8–10 o más depósitos | 7–9 M | 3 % / 50 % / 90 % | No, por los dos lados |
| V4 | 5 o más depósitos | no medible aquí; más que V3 | 36 % / 74 % / 97 % | No |

- **V1 es F5 por construcción.** PubChemLite se define como las moléculas de PubChem con al menos una de esas
  categorías de anotación (comprobado en el fichero: las 469.602 filas tienen alguna categoría). Pedir "anotación
  biológica o de uso" a todo PubChem devuelve las mismas 144.230 claves.
- **Tamaños de V2 y V3:** salen de la hoja del 20-10. V2 = 2,4 % de 90,6 M. V3: el percentil 90 del término de
  popularidad del tier equivale a 8 depósitos sin artículos, así que entre el 7,6 % y el 10 % del tier tiene 8 o
  más. No tengo los recuentos por fila aquí; son cotas, no medidas.
- **Coste esperado (extrapolación, no medida).** Dentro de PubChemLite, ir más allá de F5 cuesta en B2: −0,005 con
  118.000 estructuras (F4), −0,007 con 204.000 (F6) y −0,011 con 382.000 (entero, borde del veto de −0,010). V2
  son 5,7 veces PubChemLite entero y V3 unas 20 veces. Referencias en el LB: un catálogo "top-250.000 por
  artículos" perdió −0,021 a otro participante; PubChem entero en el pool, 0,335 → 0,205.
- **Rendimiento por señuelo:** F5 trae el 12 % de COCONUT con 78.000 estructuras nuevas. V2 traería un 20 % más
  con 2,2 M: unas 17 veces menos respuestas por señuelo, y casi ninguna de tipo E.

No hice el cribado de A2/A1/B2/E con mitades S/H: ninguna variante cumple el criterio, y para puntuarlas
harían falta las tablas del join.

### 4. Lo que queda: el join sin filtrar, que ya está medido

Si el filtro no sirve, lo que queda es el diseño del 08-10 (50 o menos elegidas por la red de huellas, pool
anclado, rebaja a las de PubChem). Releí su rejilla guardada (`pubchem_join/anchored/grid.csv`, ranker del 08-10):

| Cohorte | Mejor diseño (elegido mirando los datos) | Coste clase 2 | Coste clase 1 | Neto frente a puestos fijos, 5 % del test | Con 10 % |
|---|---|---|---|---|---|
| Report A | 50 candidatas, rebaja 0,75 | −0,005 | −0,005 | +0,005 [+0,002, …] | +0,012 |
| Report B | 50 candidatas, librería < 0,7, rebaja 1,5 | −0,003 | −0,002 | +0,007 [+0,005, …] | +0,012 |

- La fracción que mide el LB es ~5 % (0,011 / 0,23; 6 % con 0,014). Con ella, lo esperable es **+0,002 a +0,007**,
  por debajo del ruido de un envío (0,013).
- Esas cifras están infladas por la elección posterior de la rebaja y porque el beneficio se simula con moléculas
  de COCONUT (el foro habla de una exageración de hasta 3 veces).
- F5 quita además una parte del beneficio del join: las respuestas de solo-PubChem que estén en F5 entran ya en el
  pool con todos los derechos (beneficio 0,81 por molécula, frente a 0,26 del join). Según la población, eso es
  entre el 0 % (E) y el 36 % (B) de lo alcanzable.

## Qué significa para el proyecto

### Recomendación: (b) mantener cerrado el PubChem join. No escribir hoja.

- **No es "cubierto por F5".** F5 cubre la parte documentada de lo que PubChem alcanza. La parte no documentada
  sigue fuera, y en la cohorte E es casi todo.
- **La lección de F5 no se traslada.** F5 funcionó porque dentro de PubChemLite la anotación separaba respuestas de
  señuelos. Fuera de PubChemLite esa señal no existe, y los recuentos no separan a las moléculas tipo test.
- **Lo que queda no tiene evidencia nueva.** Es la hipótesis del 08-10 (anclado + rebaja), con ganancia esperada
  de +0,002 a +0,007 y la sonda del LB en contra.

### ¿Cambia lo de hoy mi opinión del 13-11 (sección 1.3, punto 1)?

En parte.

- **Se mantiene:** el cierre del 12-10 se apoya en una sonda ruidosa que no distingue "pocas respuestas en PubChem"
  de "no sabemos ordenarlas". Hoy no se ha medido nada que lo resuelva.
- **Cambia:** la salida que yo proponía entonces, la dirección 1(b) (subir la mejor de PubChem al puesto 1–2 cuando
  encaja muy bien **y está bien documentada**), pierde casi todo su contenido. Las bien documentadas son,
  aproximadamente, las de F5, y con F5 ya compiten desde dentro del pool. Las demás no tienen documentación que
  usar. Retiro 1(b) como siguiente paso.
- **Consecuencia:** el cierre era débil como medida, pero hoy no veo una palanca concreta para reabrirlo.

### Cuándo se reabriría

1. **Si el paquete con F5 sube claramente en el LB** (más que el ruido atribuible a F5 en el envío sin ella). Sería
   la primera evidencia de respuestas fuera del pool recuperables. Aun así solo hablaría de las documentadas.
2. **Si aparece una señal nueva para ordenar moléculas sin documentación** (un simulador en el envío, por ejemplo
   GLACIER, que es otra pieza del paquete). El join depende de eso más que de cualquier filtro.
3. **Si el usuario quiere gastar el segundo y último intento de la línea de todos modos.** El único diseño
   defendible es el ya anotado: join con rebaja, ranker actual sin reentrenar, popularidad 0 en las filas de
   PubChem, medido con el método exacto de hoy, y con la comprobación 4 de la auditoría del 20-10 (10 ppm, primera
   pasada 5.000, duplicados por la clave de la métrica) hecha antes. Juicio solo dentro del paquete.

### Coste de un intento en condiciones (opción 3), si se decidiera

Estimaciones mías, no medidas, salvo donde se indica.

| Paso | Qué | Coste |
|---|---|---|
| Datos | Bajar el tier del dataset privado de Kaggle (6,2 GB; hay 27 GB libres) y `tier_sid.npy` / `tier_pmid.npy` del kernel de popularidad (~0,7 GB) | Internet; ~20–40 min |
| Huellas | Huellas de las ventanas de PubChem para A, B y E (`pubchem_channel_report.py`; la cohorte E no se hizo en octubre) | 1–2 h de CPU |
| Selección | `pubchem_join_select.py`, adaptado a la cohorte E y al pool con F5 | minutos; medio día de código y revisión |
| Tablas | Reconstruir A2, B2, A1 y E con `--extra` sobre el pool + F5 | ~1 h de CPU (medido hoy para F5) |
| Lectura | Lector con el ranker actual, `no_pop_new`, mitades S/H | minutos; medio día de código |
| Total | | **~1,5 días de trabajo, 3–4 h de CPU, 0 h de GPU, ~7 GB de descarga** |

En el kernel habría que calcular además las variables de hasta 50 candidatos más por espectro; ese tiempo no está
medido.

## Límites

- **No medido: el coste de ningún join filtrado.** Las cifras de la sección 3 son extrapolaciones desde
  PubChemLite y desde LB ajenos.
- **Tamaños de V2–V4:** cotas a partir de los cuantiles de la hoja del 20-10, no recuentos.
- **La cohorte E está en el pool.** Uso su ficha de PubChem como indicio de cómo son las respuestas del test que
  están fuera del pool; puede no serlo. Si esas respuestas estuvieran más documentadas que la cohorte E, F5 y los
  filtros por recuentos valdrían más de lo que digo aquí.
- **"En PubChem" es por clave de 14 caracteres**, que no distingue estereoisómeros (igual que la métrica), con el
  volcado de PubChem del 17-10.
- **La rejilla del 08-10 es del ranker de entonces** (A2 0,661; hoy 0,830). No sé cómo cambiaría con el actual.
- **Sin filtros estructurales:** no probé "parecido a producto natural" sobre el tier. Necesita el tier y varias
  horas de RDKit, y no tiene evidencia previa.
- No se cargó `train.parquet`.

## Ficheros

Carpeta temporal:
`/private/tmp/claude-501/-Users-gustavohernandezbecerra-Projects-Enveda-CASMI/430c8703-c3d0-4ad8-bd83-685b0081e59b/scratchpad/pubchem_join`

- `t1_truths.py`, `t1_truths.csv`: presencia en PubChem / PubChemLite / F5 por población y perfil de las que
  quedan fuera de F5.
- `t2_profile.py`: cuantiles de depósitos y lectura de la rejilla del 08-10.
