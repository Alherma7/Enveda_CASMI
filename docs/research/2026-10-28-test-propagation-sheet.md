# Hoja de experimento: propagación entre moléculas del test (2026-10-28)

Línea nueva, contador de fallos 0 de 2. Origen: el organizador confirmó el 2026-10-26 que se puede procesar el test
de forma automática y sin etiquetas relacionando unos espectros del test con otros (hilo "Rules question: automated
processing across test spectra at inference", `discussion/CLARIFICATIONS/`). Petición del usuario (2026-10-28):
"prepara la hoja de experimento". Reglas de proceso vigentes: umbrales fijados antes de ver datos, máximo 2 fallos
por línea, revisión de la hoja y del código por un agente nuevo antes de ejecutar, envíos con predicción y vara
escritas antes de subir, notebook en castellano al cerrar.

**v3 (2026-10-28), tras leer NAP completo** (decisión del usuario: "añade las dos formas... podríamos hacer dos
submissions"): se fijan dos formas del término, la nuestra y la de NAP tal como está publicada; la elección entre
ellas se hace en los mismos pliegues de ajuste que u, y al LB van las dos. Predicción de LB rebajada (ver "Lectura
de NAP").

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
- **Lectura de NAP (texto completo, PMC5927460, 2026-10-28).** Dos modos: *Fusion* (el vecino tiene coincidencia
  de librería y su estructura hace de ancla) y *Consensus* (sin librería: se usan los 10 primeros candidatos del
  vecino). Puntuación: `0,3·MetFrag + 0,7·Σ_vecinos sig(coseno · Tanimoto)`; en Consensus el Tanimoto es el máximo
  frente a esos 10 candidatos (n = 10 por defecto, probado de 1 a 20, "hay que ajustarlo en cada estudio"). La
  sigmoide sale de MetFusion (β = −9, γ = 0,6; en la página no está definida del todo: la leemos como
  `1/(1+exp(−9(x−0,6)))`, inferencia nuestra). Resultados en una red de NIST de 5.467 espectros: puesto medio de la
  respuesta 14,7 → 4,7 (Fusion) / 6,3 (Consensus); primeros puestos +29 % / +19,8 %. En CASMI 2016, 157 / 101
  primeros. **Límites:** la red de prueba se eligió para que todos tuvieran un vecino (la premisa venía hecha); no
  informan de casos en que dañe; rinde peor en familias con muchos isómeros (flavonoides); buena parte del acierto
  es de familia (subestructura correcta en el 84 %), más que de molécula exacta. **Consecuencia para nosotros:**
  nuestros candidatos de una molécula ya tienen todos la misma masa y muchos son de la misma familia; ahí el término
  separa poco. La predicción de LB baja de 0,369–0,385 a 0,369–0,378.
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
da 5 conjuntos por sorteo; con las tablas de hoy solo entran las 892 moléculas con lista (~178 por conjunto; el test
tiene ~400). En el paso 0b entran todas (~293).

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

**Término de propagación: dos formas fijadas antes de ver datos.** En las dos, j recorre los vecinos con
`s_ij ≥ 0,5`, las huellas son las del pool, orden final = referencia + **u · T_i(c)**, una sola vuelta, y si i no
tiene vecinos sobre el umbral su lista no cambia.

- **Forma M (la nuestra):** `T_i(c) = max_j  s_ij · Σ_{k≤5} π_jk · Tanimoto(c, c_jk)`. El mejor vecino manda; cada
  ancla pesa según lo segura que es (π, con temperatura τ).
- **Forma N (NAP Consensus, tal como está publicada):**
  `T_i(c) = Σ_j sig(s_ij · max_{k≤10} Tanimoto(c, c_jk))`, `sig(x) = 1/(1+exp(−9(x−0,6)))`. Suman todos los
  vecinos; los 10 primeros candidatos de cada vecino cuentan igual (sin pesar la seguridad, sin τ). Diferencias
  con NAP que no se pueden evitar: nuestra similitud es la de entropía (no coseno), el umbral 0,5 sustituye a las
  aristas de la red de GNPS, y la base sobre la que se suma es la referencia v43, no MetFrag.

Las moléculas del test con coincidencia de librería (el modo Fusion de NAP) no llevan un tratamiento aparte: entran
como anclas muy seguras en la forma M y como anclas normales en la forma N.

**Brazo X (solo información).** Si j está segura (π_j1 ≥ 0,5) de que es la estructura c, se resta x = 1,0 a c en la
lista de i (dos `molecule_id` distintos serían estructuras distintas). Supuesto **sin confirmar** para el test. En
local casi no se activará (las respuestas retenidas de fuera de COCONUT no están en ninguna lista). No se envía.

**Ajuste.** Para cada forma, sus parámetros se eligen en `tuning` pliegues 0–2 (máximo MRR): forma M, u en
{0,25, 0,5, 1, 2, 4, 8} y τ; forma N, u en la misma rejilla. La forma "preferida" es la de mayor MRR en esos mismos
pliegues. Los jueces solo se miran con los parámetros elegidos de cada forma; el resto, información.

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
- **P0b — techo con anclas perfectas:** cada forma con la respuesta verdadera de j como único candidato del ancla
  (con su huella calculada aunque no esté en el pool), u elegida en `tuning` pliegues 0–2 y leída en los pliegues
  3–4. Decide la mejor de las dos formas en los pliegues 0–2. Si su techo en los pliegues 3–4 es **< +0,005**, las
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

### Paso 1 — las dos formas con etiquetas provisionales reales (CPU local)

- Pseudo-tests con todas las moléculas (con y sin respuesta en la lista); parámetros de cada forma elegidos en
  `tuning` pliegues 0–2.
- **Cada forma pasa** si en `tuning` pliegues 3–4 su ganancia es **≥ +0,003 con IC > 0** y no tiene veto.
- **Veto:** A1 < −0,005, A2 < −0,005, B2 < −0,005 o E < −0,010 (varas de la hoja de popularidad).
- Al LB va cada forma que pase. **Falla** la línea (fallo 1 de 2) si no pasa ninguna.
- Se informa: cuántas listas toca el término; cuántas veces cambia el primer puesto, cuántas lo arregla y cuántas lo
  estropea; el resultado según la seguridad del ancla (π_j1 en tercios) y según si el ancla tenía la respuesta en su
  lista.
- **Predicción:** P0a en report A entre 5 % y 20 %; techo pequeño en A, B2 y E, algo mayor en `tuning`; brazo T real
  entre la mitad y un tercio del techo; E es el juez de riesgo (`enveda-180` tiene series sintéticas y anclas muy
  seguras).

### Paso 2 — sondas de LB, una por forma que pase (kernel CPU, sin GPU)

- **Requiere un cambio en `src`**, no solo un interruptor: hoy `predict_channel2` devuelve solo las listas ordenadas
  (`submission.py:345-350`). La segunda pasada necesita, por candidato, la puntuación de referencia, la clave, su
  huella y el error de masa (desempate de `order_candidates_free`). El reordenado va **antes** del canal de PubChem
  (que lee `ranked[:topn]`, `submission.py:366`). Interruptores `TEST_PROPAGATION_FORM` ("M", "N" o None = v43)
  y sus parámetros. Revisión independiente del código antes de subir.
- **Dos envíos** (uno por forma, el mismo día si caben en la cuota, uno detrás de otro: una sesión de Kaggle a la
  vez). Si solo pasa una forma en local, un envío.
- El dataset de FRIGID **desconectado** del kernel (se activa solo si está, `fpnet_submission.py:22`).
- Comprobación del commit: con el test de relleno, CSV válido y cambios solo en las moléculas con vecinos sobre el
  umbral.
- **Pre-registro (fijado aquí antes de enviar):** predicción LB 0,369–0,378 para cada forma (rebajada tras leer NAP;
  abajo si el test tiene pocas familias o muchos isómeros). **Se adopta la forma con mayor LB si ese LB ≥ 0,369**
  (misma vara "no peor que la referencia" que v43 frente a v42); si empatan, la preferida en local. Mejora demostrada
  solo si ≥ 0,382 (vara de ruido 0,013). **Aviso de selección:** quedarse con la mejor de dos notas ruidosas
  favorece al azar (con ruido de ~0,011 por envío, el máximo de dos sale ~0,006 por encima sin ningún efecto real);
  por eso la vara de mejora demostrada no se rebaja y la otra forma queda anotada como alternativa, no descartada.
  Si las dos dan < 0,361, fallo de la línea aunque lo local pasara.

## Coste

- Paso 0a: CPU local, ~30–60 min (espectros de consulta de ~2.700 moléculas × 5 sorteos y similitudes dentro de cada
  pseudo-test).
- Paso 0b: ~1,5–2 h de CPU en la terminal del usuario, más un cambio pequeño en dos scripts.
- Paso 1: minutos.
- Paso 2: cambio en `src` + revisión, una o dos versiones del kernel de envío (CPU, ~40 min de commit cada una) y
  1–2 envíos de los 5 diarios.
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

## Revisión del código del paso 0a (2026-10-28)

Sin bloqueantes. La revisión comprobó con datos sintéticos que los vecinos salen idénticos a los de la vía de
análogos de `train`, y que los sorteos, la referencia v43 y los pliegues coinciden con el constructor de las tablas.
Corregido: (1) en las porciones de `tuning` que se puntúan hoy, el 54 % de las moléculas están en régimen Clase 1 (el
28 % del sorteo pesa más porque casi todas las de Clase 1 tienen lista y solo un tercio de las de Clase 2); la regla
no cambia, pero se informan aparte "pliegues 3–4, solo Clase 2" y "solo Clase 1", y los recuentos van a `run.json`;
(2) en el paso 0a, que el ranker reentrenado no reproduzca el guardado (hecho en Windows) es un aviso, no una parada
(`--strict-ranker` la activa; en el paso 0b es obligatoria); (3) comprobaciones nuevas: los sorteos de report A son los
mismos en los dos regímenes, todas las respuestas están en el pool, y P0a de report A por sorteo (mínimo y máximo).

## Incidencia en la primera ejecución del paso 0a (2026-10-28): ISDB del Mac frente a las tablas de Windows

- **Ranker:** el reentrenado en el Mac reproduce el guardado en Windows exactamente (mismas iteraciones por pliegue,
  misma posición de la respuesta en el 100 % de las moléculas de A1, A2 y B2).
- **Comprobación de espectros:** en `tuning` Clase 2, 56 de 2.431 grupos dan una similitud ISDB distinta de la
  guardada (máximo 0,0094); 55 tienen picos empatados justo en el corte de 256 picos (la limpieza usa un orden no
  estable y el pico que entra depende de la máquina; no se puede reproducir el comportamiento de Windows para
  probarlo del todo). El grupo 56 (AWFZJSUJFSUBQU, sorteo 4; 0,0006 sobre 0,066) quedó **sin explicar** tras el
  diagnóstico (`scripts/test_propagation_isdb_diag.py`): mismo número de espectros por sorteo, mismas masas
  precursoras (float32 exactas en los 2.431 grupos), misma cobertura, el código compilado da lo mismo que Python
  puro, sin empates, sin m/z repetidas, lejos del umbral de entropía y del borde de tolerancia. Hipótesis sin
  comprobar: el espectro simulado de ese candidato en la librería ISDB no es idéntico en las dos máquinas.
- **Decisión del usuario (después de ver el fallo): se acepta** con `--accept-isdb-drift 0.01` (diferencias sin
  empate permitidas hasta 0,01, como aviso guardado en `run.json`). Motivo: la comprobación existe para demostrar que
  se usan los mismos espectros, y eso está demostrado; la referencia usa los valores ISDB guardados por igual en
  todas las versiones comparadas, y los vecinos se calculan con espectros idénticos. Efecto esperado en P0a / P0b:
  nulo.

## Resultado

### Paso 0a (2026-10-28): P0a sigue, P0b para (no es fallo; decide el usuario)

Comprobaciones: ranker idéntico al guardado; sorteos idénticos en las seis tablas; ISDB distinto en 130 de 12.599
grupos, 128 con empate en el corte y 2 sin explicar (≤ 0,001, aceptados con `--accept-isdb-drift 0.01`; el segundo,
IECPWNUMDGFDKC sorteo 3 de A1, apareció en esta ejecución); cohorte E sin ninguna diferencia. `tuning`: 420 de
1.500 moléculas en régimen Clase 1; puntuadas en los pliegues 3–4, 171 de 313 (55 %).

**P0a (densidad de parientes, Tanimoto ≥ 0,7 con un vecino de similitud ≥ 0,5):**

| Conjunto | Con algún vecino | Con un pariente |
|---|---|---|
| report A, 250 juntas | 49,4 % | **10,3 %** (sorteos 9,6–11,6 %) |
| report A, por pliegue (~50) | 21,6 % | 1,1 % |
| `tuning`, por pliegue | 17,1 % | 0,9 % |
| report B, por pliegue | 17,8 % | 0,05 % |
| E, por trozo | 8,7 % | 0 % |

Regla: 10,3 % → **se sigue** (entre 5 % y 20 %). Dos lecturas: (1) en el sustituto más parecido al test, una de cada
diez moléculas tiene un pariente en su conjunto; (2) solo una de cada cinco moléculas con un vecino espectral
≥ 0,5 lo tiene: el resto de los vecinos no son parientes estructurales.

**P0b (techo con anclas perfectas), elegida en `tuning` pliegues 0–2:** forma M u = 4 (+0,0017), forma N u = 4
(+0,0009); preferida M. **Pliegues 3–4: M −0,0006 [−0,0027, +0,0010]** → **< +0,005: PARA** (no cuenta como fallo).
Información con u = 4: M — solo Clase 2 −0,0014, solo Clase 1 0,0000, A2 −0,0012, A1 +0,0002, B2 +0,0016, E
+0,0004; N — −0,0026, 0,0000, −0,0022, −0,0003, +0,0003, 0,0000. Todo dentro de ±0,003; con u = 8 empiezan los
daños (A2 −0,005, A1 −0,005).

**Lectura.** Con anclas perfectas el techo es ~0, pero por una razón de diseño: los pseudo-tests por pliegue tienen
~1 % de moléculas con pariente (repartir report A en 5 pliegues de 50 rompe sus parejas: 10,3 % juntas frente a 1,1 %
por pliegue). El reparto por pliegues hacía falta para las anclas reales (paso 1), no para el oráculo, cuyas anclas
son las respuestas verdaderas. La medida, tal como se fijó, no puede ver el beneficio; sí muestra que donde no hay
parientes el término apenas mueve nada con u ≤ 4 (los vecinos no emparentados no hacen daño apreciable).

### Cambio de plan tras el paso 0a (2026-10-28, usuario): el LB decide

El usuario: "recuerda que tenemos muchas submissions para hacer test si es necesario para validar nuestras
suposiciones". Lo local no puede ver la densidad de familias del test (lección FPNet: si el filtro local dice no,
preguntar al LB es barato). Se saltan los pasos 0b y 1 y se envían las dos formas directamente, con los parámetros
que eligió el procedimiento fijado en los pliegues 0–2 de `tuning` (u = 4 en las dos; τ = 1 sin ajustar, porque el
paso 1 no se ejecutó). El techo en tablas completas (opción 1 del paso 0a) queda como información, si se hace.

**Pre-registro de las dos sondas (fijado antes de construir y enviar):**

| Sonda | `TEST_PROPAGATION` | Resto |
|---|---|---|
| **TP-M** | `{"form": "M", "u": 4.0, "tau": 1.0, "top_k": 5}` | igual que v43 (kernel CPU, FRIGID desconectado) |
| **TP-N** | `{"form": "N", "u": 4.0, "top_k": 10}` | igual que v43 |

- **Predicción:** 0,369–0,378 cada una (la lectura de NAP y el techo local ~0 empujan hacia abajo; el test puede
  tener más familias que report A, donde el 10 % de las moléculas tiene pariente).
- **Adopción:** la de mayor LB si ≥ 0,369; empate → TP-M (preferida en local). Mejora demostrada solo si ≥ 0,382.
  Aviso de selección: el máximo de dos notas ruidosas sale ~0,006 alto sin efecto real.
- **Fallo de la línea** (fallo 1 de 2) si las dos < 0,361. Entre 0,361 y 0,369: no se adopta, no cuenta como fallo.
- **Registro del kernel:** cuántas moléculas tienen vecinos, cuántas listas se reordenan y en cuántas cambia el
  primer puesto (del commit con el test de relleno; el oculto no deja registro).
- Orden: TP-M primero; TP-N cuando TP-M esté puntuada o en cola sin errores (una sesión de Kaggle a la vez).

**Revisión del código de las sondas (2026-10-28) y cambios antes de enviar (fijados antes de ver ningún LB):**
sin bloqueantes; con `TEST_PROPAGATION = None` el kernel es v43 sin cambios (comprobado con peso 0 = v43 en un test
nuevo). Cambios: (1) el kernel importa `src.propagation` solo si la propagación está encendida; (2) **un candidato
que es exactamente una de las estructuras ancla de un vecino no recibe impulso de ese vecino** (en las dos formas):
dos `molecule_id` distintos son estructuras distintas, y el término debe subir parientes, no la respuesta del propio
vecino (con isómeros en el test, la versión anterior empujaba hacia una respuesta segura y falsa). Es una desviación
de NAP; (3) `top_k` por defecto según la forma (5 M, 10 N); anclas con puntuaciones no finitas se descartan.
**Aviso de escala de la forma N:** suma sobre vecinos, y el test (~400 moléculas) tiene más vecinos por molécula que
los pseudo-tests donde se eligió u = 4 (~50–180); M (un máximo) no tiene ese problema. **Regla fijada ahora:** si el
registro del commit de TP-N cambia el primer puesto en > 30 % de las moléculas, se vuelve a subir TP-N con u = 1
antes de enviarla (el test de relleno no tiene etiquetas: es una comprobación de escala, no un ajuste). El registro
del commit sale del test de relleno (filas de `enveda-180`, casi todo Clase 1): sirve de prueba de que corre y de
escala, no representa al test oculto.

### Sonda TP-M (2026-10-28): LB 0,366 → no se adopta, no cuenta como fallo

Kernel v46, envío 57739369. Commit con el test de relleno: CSV válido (400 × 25), 137 de 400 moléculas con vecinos
y lista reordenada, 0 primeros puestos cambiados. **LB 0,366** frente a 0,369 de v43: −0,003, menos de media
molécula del LB público; dentro de la franja 0,361–0,369 → por la regla, ni se adopta ni es fallo. Sigue TP-N.

### Sonda TP-N (2026-10-28): LB 0,366 → lectura conjunta de las dos sondas

Kernel v47, envío 57741692. Commit: CSV válido, 137 listas reordenadas, 0 primeros puestos cambiados (< 30 %: se
envió con u = 4, como estaba fijado). **LB 0,366**, igual que TP-M.

**Regla:** la mejor de las dos (0,366) no llega a 0,369 → **no se adopta**; ninguna baja de 0,361 → **no es fallo**
(contador de la línea sigue en 0 de 2). Kernel de vuelta a `TEST_PROPAGATION = None` (v43).

**Lectura.** Dos formas distintas dan exactamente la misma nota, 0,003 por debajo de v43 (menos de media molécula de
las ~130 del LB público). Lo más probable es que en el test oculto el término cambie muy pocos primeros puestos y
que esos pocos cambios se compensen o caigan fuera de las moléculas públicas. Con el LB no se puede ver un efecto
menor de ~0,008; lo que sí queda descartado es una ganancia grande: si el test tuviera muchas familias que nuestro
término aprovechara, se habría visto en alguna de las dos. Coherente con lo local: los vecinos espectrales casi
nunca son parientes estructurales (1 de cada 5 en report A) y nuestros candidatos de una molécula ya son de la misma
familia (la advertencia de NAP).

**Estado:** línea aparcada sin fallo. Se reabriría solo con algo nuevo: anclas de librería tratadas aparte (modo
Fusion de NAP), un umbral de similitud más estricto medido antes, o usar a los hermanos del test para generar
candidatos de Clase 3 (fuera de esta hoja).
