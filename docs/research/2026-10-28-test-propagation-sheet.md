# Hoja de experimento: propagación entre moléculas del test (2026-10-28)

Línea nueva, contador de fallos 0 de 2. Origen: el organizador confirmó el 2026-10-26 que se puede procesar el test
de forma automática y sin etiquetas relacionando unos espectros del test con otros (hilo "Rules question: automated
processing across test spectra at inference", `discussion/CLARIFICATIONS/`). Petición del usuario (2026-10-28):
"prepara la hoja de experimento". Reglas de proceso vigentes: umbrales fijados antes de ver datos, máximo 2 fallos
por línea, revisión de la hoja y del código por un agente nuevo antes de ejecutar, envíos con predicción y vara
escritas antes de subir, notebook en castellano al cerrar.

**v2 (2026-10-28), tras la revisión independiente** (resumen al final): se añaden al pseudo-test las moléculas cuya
respuesta no está en nuestra lista (sin ellas no se mide el daño), los pseudo-tests pasan a ser los pliegues del
ranker, u y la temperatura se eligen en unos pliegues y se juzgan en otros, y hay un umbral mínimo de similitud.

## Qué es, en llano

Hoy, para cada molécula del test, buscamos en `train` espectros parecidos de moléculas **conocidas** ("análogos") y
favorecemos a los candidatos que se parecen estructuralmente a ellas. Fue el paso que más subió la nota (+0,094 en el
LB, 2026-09-23).

La idea nueva es hacer lo mismo **dentro del propio test**. Las ~400 moléculas del test salen de muestras naturales, y
en una muestra natural suele haber familias de compuestos emparentados (la misma molécula con un azúcar más, un
metilo de menos...). Si la molécula A del test se parece mucho en el espectro a la molécula B, y B la identificamos
con seguridad (por ejemplo, porque está en una librería pública), eso es una pista sobre la estructura de A:
favorecemos a los candidatos de A que se parecen a la respuesta de B. Es lo que hacen los químicos de productos
naturales con las "redes moleculares" de GNPS.

Las respuestas de B no las conocemos: usamos nuestra propia predicción para B, pesada por lo segura que es. Por eso
el riesgo es propagar un error: si B está mal, arrastra a sus vecinos hacia la familia equivocada. Medir ese riesgo
es la mitad de esta hoja. Las anclas equivocadas más peligrosas son las moléculas cuya respuesta **no está** en
nuestra lista de candidatos (en el test, cerca de la mitad): aun así tienen un primer candidato, a veces con mucha
seguridad, y ese primer candidato es falso por fuerza.

**Glosario mínimo.**
- *Fuera de pliegue*: puntuación dada por un modelo que no vio esa molécula al entrenar (como en el test).
- *Pliegue*: cada uno de los 5 trozos en que se reparten las moléculas para eso.
- *Régimen Clase 1 / Clase 2*: la misma molécula simulada con espectros suyos en la librería (Clase 1) o sin
  ninguno (Clase 2).
- *Softmax con temperatura*: convierte las puntuaciones de una lista en probabilidades que suman 1; la temperatura
  decide lo concentradas que quedan en el primero.
- *Oráculo*: la versión tramposa que usa la respuesta verdadera, para saber el máximo posible.
- *IC*: intervalo de confianza del 95 %.

## Evidencia previa

- **Propia:** la propagación desde `train` (análogos) es la mayor ganancia que hemos medido en el LB (+0,094). El
  mecanismo es el mismo; cambia la fuente de los vecinos.
- **Literatura (práctica estándar en productos naturales):** NAP, Network Annotation Propagation (da Silva et al.,
  PLoS Comput Biol 2018, e1006089): reordena los candidatos de cada nodo de una red molecular usando la similitud
  estructural con los candidatos de sus vecinos espectrales del mismo experimento. ZODIAC (Ludwig et al., Nat Mach
  Intell 2020): reordena fórmulas con la similitud entre compuestos del mismo conjunto de datos y reduce los errores
  en un extracto de planta (16,2 veces en el artículo, "más o menos a la mitad" en el resumen de sus autores; no lo
  hemos comprobado). Test-time training (arXiv 2510.23746, nuestras notas de Clase 3): agrupar las huellas predichas
  del test ayuda en NPLIB1 (top-1 del 3,8 % al 12,2 %).
- **Foro:** los equipos 28.º y 44.º preguntaron por esto pensando en su selección final. Ningún notebook público lo
  usa (búsqueda en `discussion/SOLUTIONS/`, 2026-10-28).
- **No es una línea cerrada:** la fusión por posiciones y las reglas de combinación del registro de decisiones son
  mecanismos distintos (recombinan señales que ya tenemos; esta trae información nueva). La "red interna del test" del
  informe de Clase 3 del 2026-10-18 (fila 2 de su tabla) se propuso y no se midió: es la premisa P0a de abajo, con
  su regla original.
- **Lo que no se puede saber desde local:** cuántas familias hay dentro del test oculto. Nuestras validaciones son
  moléculas elegidas de librerías, probablemente con menos parientes que un extracto natural. Lo local mide el daño
  (si incluye las anclas sin respuesta, ver paso 1) y subestima el beneficio.

## Diseño

**Tablas.** Las del ranker (`data/processed/ranker_gfi*`), construidas con el índice de análogos y la librería
**sin ningún espectro del conjunto retenido** (todas las cohortes de Clase 2 a la vez,
`build_ranker_dataset.py:166`). Es la condición del test: los parientes de una molécula del test no están en `train`.
Hoy esas tablas **solo guardan candidatos de las moléculas cuya respuesta está en la lista** (`ranker_data.py:54-59`).
En `tuning` (Clase 2) son 517 de 1.465 moléculas: las otras dos terceras partes no tienen la respuesta en la lista a
propósito (simulan moléculas fuera de nuestro pool) y hoy no tienen lista guardada. Para el paso 1 hace falta
guardarlas (paso 0b).

**Pseudo-tests = pliegues.** Un pseudo-test es el conjunto de moléculas de una cohorte que caen en el mismo pliegue del
ranker y el mismo sorteo de espectros (`draw`). Así todas las moléculas del conjunto se puntúan con los mismos
modelos, que no vieron a ninguna (si no, el ancla j vendría de un modelo que entrenó con la respuesta de i). `tuning`
da 5 conjuntos de ~293 moléculas por sorteo (el test tiene ~400).

**Mezcla de clases en `tuning` y report A.** 28 % de las moléculas en régimen Clase 1 (reparto del foro ajustado al
LB), elegidas al azar con semilla 0 **entre las que tienen tabla de Clase 1** (681 de 1.465 en `tuning`; las 250 en
report A); el resto en Clase 2. Los recuentos reales se anotan al ejecutar. Cada molécula usa los espectros de
consulta de su régimen y sorteo (en `tuning` difieren entre regímenes; en report A son los mismos).

| Juez | Conjuntos | Uso |
|---|---|---|
| `tuning`, pliegues 0–2 | 3 × 5 sorteos | **elegir** u y la temperatura |
| `tuning`, pliegues 3–4 | 2 × 5 sorteos | **decidir** el paso 1 |
| A (report A, productos naturales del aparato del test) | pliegues × sorteos, mezcla 28/72 | veto; A1 y A2 por separado |
| B2 (report B, 483 moléculas, 426 con lista hoy) | pliegues × sorteos, solo Clase 2 | veto |
| E (cohorte E, `enveda-180`, 497 moléculas) | 5 trozos aleatorios × sorteos, solo Clase 2, bolsa final de v43 | veto (E no entró al entrenamiento) |

**A1 solo sirve de veto:** en la tabla de Clase 1 los espectros de otras librerías de las moléculas siguen en el índice
de análogos, así que una molécula A1 ya ve a sus parientes por la vía de `train`; su ganancia saldrá ~0 por
construcción.

**Referencia.** El orden de v43: `z(ranker) + 0,25·z(ISDB) + 0,15·popularidad`.

**Vecinos.** Para la molécula i y cada otra molécula j del mismo pseudo-test: similitud espectral `s_ij` con la misma
función que los análogos de `train` (entropía, máximo entre directa y desplazada por la diferencia de masas, ventana
±200 Da, tolerancia 0,01). Del lado de j, su espectro más rico del sorteo; del lado de i, todos los suyos. Se guarda
en un almacén de espectros **identificado por molécula, sin huellas**: el término solo lee las huellas de los
candidatos de j (con una comprobación en el código de que nunca lee la estructura verdadera). **Umbral fijo:
solo cuentan vecinos con `s_ij ≥ 0,5`** (por debajo, cualquier molécula de ±200 Da es "vecina" débil y el término
movería todas las listas). Se informa cuántas moléculas toca el término.

**Etiqueta provisional de j.** Softmax de la puntuación de referencia sobre sus 5 primeros candidatos, con temperatura
τ. La escala de la referencia depende del tamaño de la lista y la popularidad añade hasta ~3 unidades; con τ = 1 la
probabilidad mediana del primero es 0,49 (A1) / 0,38 (A2) y está mal calibrada (medida de la revisión). Por eso **τ se
ajusta en `tuning` pliegues 0–2** (pérdida logarítmica de "el primero es la respuesta", incluidas las moléculas sin
respuesta en la lista, donde el primero siempre es falso), rejilla {0,5, 1, 2, 4}.

**Término de propagación (brazo T).** Para cada candidato c de i:
`T_i(c) = max_j  s_ij · Σ_k π_jk · Tanimoto(c, c_jk)` (j con `s_ij ≥ 0,5`; potencia de la similitud 1,0 como los
análogos enviados), con las huellas del pool. Orden final = referencia + **u · T_i(c)**. Una sola vuelta. Si i no
tiene vecinos sobre el umbral, su lista no cambia.

**Brazo X (solo información).** Si j está segura (π_j1 ≥ 0,5) de que es la estructura c, se resta x = 1,0 a c en la
lista de i (dos `molecule_id` distintos serían estructuras distintas). Supuesto **sin confirmar** para el test. En
local casi no se activará (las respuestas retenidas de fuera de COCONUT no están en ninguna lista). No se envía.

**Ajuste.** u en {0,25, 0,5, 1, 2, 4, 8} y τ, elegidos juntos en `tuning` pliegues 0–2 (máximo MRR). Los jueces
solo se miran con esa pareja; el resto, información.

## Pasos y reglas (fijadas antes de ver datos)

### Paso 0a — primera mirada con las tablas de hoy (CPU local, sin reconstruir nada)

Barata y sin riesgo; sus cifras de beneficio son un **techo optimista** (faltan las anclas sin respuesta).

- **Mismos espectros:** los sorteos se reproducen con `query_draws` sobre la cohorte **entera** y los mismos recuentos
  (el sorteo consume números aleatorios molécula a molécula; con un subconjunto cambiaría todo). Prueba: la similitud
  ISDB recalculada coincide con la guardada (`add_iceberg`). Si no coincide, se para.
- **P0a — densidad de parientes:** fracción de moléculas con algún vecino j del mismo pseudo-test con `s_ij ≥ 0,5`
  y Tanimoto ≥ 0,7 entre las respuestas verdaderas. En report A, sobre las 250 moléculas juntas (el sustituto más
  parecido al test), se aplica la regla del informe de Clase 3: **< 5 % → se descarta la línea** (fallo 1 de 2, se le
  presenta al usuario antes de cerrar); ≥ 20 % → señal fuerte; entre medias, se sigue. Se informa también en
  `tuning`, B y E.
- **P0b — techo con anclas perfectas:** el brazo T con π = respuesta verdadera de j (con su huella calculada aunque no
  esté en el pool), u elegida en `tuning` pliegues 0–2 y leída en los pliegues 3–4. Si el techo es **< +0,005**, las
  cohortes locales no tienen parientes suficientes para medir el beneficio: se para y se le presenta al usuario (no
  cuenta como fallo; quedaría una sonda de LB a ciegas, que decide el usuario).

### Paso 0b — tablas con las moléculas sin respuesta (CPU, en la terminal del usuario)

- `build_ranker_dataset.py`: opción nueva para guardar también las listas de las moléculas cuya respuesta no está
  (todas las etiquetas a 0). Reconstruir `ranker_gfi` (Clase 2, ~85 min según `build.json`). La tabla de Clase 1 no
  hace falta (en `tuning` el 97 % ya tiene la respuesta). Reanudable.
- Volver a entrenar el ranker de v43 con la misma configuración (`train_ranker_gatefree.py`, c1 0,615, sin
  `class1_tims`, 2 semillas fuera de pliegue) **sin tocar el entrenamiento**: las filas nuevas (sin respuesta) se
  quitan explícitamente del conjunto de entrenamiento (aunque un grupo sin positivo no aporta a lambdarank, sí
  cambiaría los cortes de los histogramas de LightGBM) y solo se puntúan fuera de pliegue, con el modelo de su
  pliegue. Cambio de código para
  volcar las puntuaciones de `tuning` en los dos regímenes y las filas nuevas.
- **Comprobación de que el ranker es el mismo:** frente a lo guardado el 2026-10-13 (`results_with_ra_notims_0.615`,
  hecho en Windows, otra versión de LightGBM posible), MRR de report A y B a ±0,002 y la misma puntuación recíproca
  por molécula en ≥ 99 % de las moléculas. Todas las puntuaciones del paso 1 salen de esta ejecución nueva (no se
  mezclan dos ejecuciones).

### Paso 1 — brazo T con etiquetas provisionales reales (CPU local)

- Pseudo-tests con todas las moléculas (con y sin respuesta en la lista); u y τ elegidos en `tuning` pliegues 0–2.
- **Pasa** si en `tuning` pliegues 3–4 la ganancia es **≥ +0,003 con IC > 0** y no hay veto.
- **Veto:** A1 < −0,005, A2 < −0,005, B2 < −0,005 o E < −0,010 (varas de la hoja de popularidad).
- **Falla** (fallo 1 de 2) si la ganancia no llega o hay veto.
- Se informa: cuántas listas toca el término; cuántas veces cambia el primer puesto, cuántas lo arregla y cuántas lo
  estropea; el resultado según la seguridad del ancla (π_j1 en tercios) y según si el ancla tenía la respuesta en su
  lista.
- **Predicción:** P0a en report A entre 5 % y 20 %; techo pequeño en A, B2 y E, algo mayor en `tuning`; brazo T real
  entre la mitad y un tercio del techo; E es el juez de riesgo (`enveda-180` tiene series sintéticas y anclas muy
  seguras).

### Paso 2 — sonda de LB (kernel CPU, sin GPU)

- **Requiere un cambio en `src`**, no solo un interruptor: hoy `predict_channel2` devuelve solo las listas ordenadas
  (`submission.py:345-350`). La segunda pasada necesita, por candidato, la puntuación de referencia, la clave, su
  huella y el error de masa (desempate de `order_candidates_free`). El reordenado va **antes** del canal de PubChem
  (que lee `ranked[:topn]`, `submission.py:366`). Interruptor `TEST_PROPAGATION_U` (None = v43). Revisión
  independiente del código antes de subir.
- El dataset de FRIGID **desconectado** del kernel (se activa solo si está, `fpnet_submission.py:22`).
- Comprobación del commit: con el test de relleno, CSV válido y cambios solo en las moléculas con vecinos sobre el
  umbral.
- **Pre-registro (fijado aquí antes de enviar):** predicción LB 0,369–0,385 (abajo si el test tiene pocas familias,
  arriba si tiene muchas). **Se adopta si LB ≥ 0,369** (misma vara "no peor que la referencia" que v43 frente a
  v42); mejora demostrada solo si ≥ 0,382 (vara de ruido 0,013). Si LB < 0,361, fallo de la línea aunque lo local
  pasara.

## Coste

- Paso 0a: CPU local, ~30–60 min (espectros de consulta de ~2.700 moléculas × 5 sorteos y similitudes dentro de cada
  pseudo-test).
- Paso 0b: ~1,5–2 h de CPU en la terminal del usuario, más un cambio pequeño en dos scripts.
- Paso 1: minutos.
- Paso 2: cambio en `src` + revisión, una versión del kernel de envío (CPU, ~40 min de commit) y 1 envío de los 5
  diarios.
- Sin GPU.

## Qué queda fuera (posibles continuaciones, no parte de esta hoja)

- Iterar la propagación (varias vueltas) o resolverla de forma conjunta al estilo ZODIAC.
- Usar a los hermanos del test como anclas para **generar** candidatos de Clase 3 (el informe de Clase 3 midió un
  alcance del 53–55 % con anclas de la misma fuente frente al 6–11 % con anclas de otra fuente).
- Brazo X en el envío (requiere confirmar que cada `molecule_id` es una estructura distinta).
- Meter el término como variable del ranker (necesitaría simular etiquetas provisionales al entrenar).

## Revisión independiente (2026-10-28) y qué se cambió

Bloqueantes: (1) las tablas no guardaban las moléculas sin respuesta en la lista (dos tercios de `tuning`), justo
las anclas equivocadas que pueden hacer daño → paso 0b; (2) la mezcla 28/72 en `tuning` no era construible tal cual
(solo 681 moléculas tienen tabla de Clase 1) → se sortea entre ellas. Corregido además: umbral `s_ij ≥ 0,5` (sin él
el término tocaba casi todas las listas); comprobación de reproducción más laxa y todas las puntuaciones de una
misma ejecución; pseudo-tests por pliegue (fuga pequeña por el ancla); A1 solo veto; sorteos reproducidos con la
cohorte entera y prueba ISDB; almacén de espectros sin huellas; u y τ elegidos en pliegues distintos de los que
deciden; τ ajustada en vez de 1; regla < 5 % de P0a recuperada del informe de Clase 3; alcance real del paso 2
(cambio en `src`, FRIGID desconectado). Matiz comprobado por nosotros: `src/ranker.py:26` ya fija
`deterministic: True`; la comprobación laxa se mantiene por si cambió la versión de LightGBM.

## Resultado

Pendiente.
