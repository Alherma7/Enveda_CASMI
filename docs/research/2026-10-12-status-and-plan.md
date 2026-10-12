# Estado del proyecto y plan para continuar (2026-10-12)

Documento de orientación y de plan, pedido por el usuario tras cuatro días de pausa. No sustituye a las hojas de
experimento: cada fase de este plan que se apruebe tendrá su propia hoja, su script y su notebook, como hasta ahora.

Fuentes: `docs/decision-log.md`, `docs/research/2026-10-08-improvement-map.md`, las hojas de `docs/research/`, las
tablas guardadas en `data/processed/`, la clasificación pública descargada hoy, los seis hilos del foro pegados hoy
(`discussion/CLARIFICATIONS/`, `discussion/SOLUTIONS/`) y 24 notebooks públicos descargados hoy
(`discussion/SOLUTIONS/2026-10-12/`). Las cifras de otros participantes son afirmaciones suyas salvo que se diga
"comprobado".

Vocabulario mínimo:

- **Clase 1 / 2 / 3:** la molécula del test tiene espectros publicados / existe en una base de estructuras pero sin
  espectro / no existe en ninguna base.
- **Pool:** nuestra lista de estructuras candidatas (las de `train` más COCONUT, unas 710.000).
- **Red de huellas (FPNet):** nuestro modelo que, a partir de un espectro, predice rasgos de la estructura.
- **Ranker:** modelo que ordena los candidatos de cada molécula combinando todas las señales.
- **Simulador (ISDB, ICEBERG, GLACIER):** predice el espectro que daría cada candidato para compararlo con el medido.
- **LB:** clasificación pública. Puntúa unas 130 moléculas; que una sola pase de fallo a acierto mueve la nota ~0,008.
- **Report A / report B:** nuestras dos validaciones locales (250 productos naturales del aparato del test / 500
  estructuras poco estudiadas de librerías públicas).

## 1. En una página

- **Dónde estamos:** 0,359 en el LB (kernel v35), puesto 1.320 de 3.111. Quedan 63 días (cierre el 2026-12-14).
- **Dónde están los demás:** 1.º 0,491; mejor notebook público 0,438 (0,433–0,435 comprobado al re-ejecutarlo); la
  línea del 10 % mejor (medalla de bronce) está hoy en 0,44, es decir, en el nivel del notebook público; el 25 % mejor
  empieza en 0,421; la mediana es 0,335.
- **Qué explica la distancia:** no es una idea grande que nos falte, es una suma de cinco o seis piezas de +0,005 a
  +0,016 cada una. Nosotros tenemos aproximadamente la mitad.
- **Qué propongo:** cinco fases, de barato a caro. Las tres primeras no necesitan GPU y caben en una o dos semanas.
  Con las fases 0–3 mi estimación es llegar a 0,38–0,40. Pasar de ahí depende de una apuesta mayor (fase 4) cuyo
  sentido se decide con dos envíos de diagnóstico de la fase 1.
- **Lo que tienes que decidir tú** está en la sección 8. La más importante es el objetivo: aprender con un pipeline
  propio (lo acordado hasta ahora) o subir puestos usando piezas públicas ya hechas.

## 2. Qué hemos conseguido

| Fecha | Paso | LB | ¿Demostrado? |
|---|---|---|---|
| 09-23 | Búsqueda en librería de espectros (Canal 1) | 0,151 | sí (base) |
| 09-23 | Candidatos del pool y propagación por análogos (Canal 2) | 0,245 | sí, +0,094 |
| 09-25 a 09-27 | Red de huellas propia, dos redes, peso 4 | 0,317 | sí, +0,072 en conjunto |
| 10-02 | Espectros simulados ISDB como señal extra | 0,327 → 0,330 | probable (+0,010 y +0,003) |
| 10-03 | Red de huellas entrenada con todo `train` | 0,336 | probable (+0,006) |
| 10-03 | Canal de PubChem en huecos fijos (5, 10, 15…) | 0,336 | no (empate) |
| 10-06 | Ranker sin compuerta sustituye a la fórmula | 0,340 | sí en igualdad de condiciones (0,333 frente a 0,317) |
| 10-06 | ISDB sumado a la salida del ranker (peso 0,5) | 0,354 | sí por poco (+0,014) |
| 10-07 | ISDB a mitad de peso | 0,359 | no (+0,005) |

Lo que esto enseña (auditoría del 10-08):

- El 73 % de la subida total vino de dos señales nuevas tempranas (análogos y red de huellas).
- Lo que dio puntos fueron **fuentes de información nuevas y un combinador aprendido**. Afinar pesos, semillas,
  arquitectura, más cobertura y más candidatos no dio nada demostrable.
- Report A exagera los efectos y falla con modelos aprendidos; report B acierta el signo más a menudo (5 de 5).

Líneas cerradas con medida propia (no se reabren sin evidencia nueva): promediar semillas, red de huellas v2, MIST,
más peso a ISDB, ISDB dentro del ranker, ISDB ampliado (Wikidata), red de huellas entrenada con espectros simulados
(ISDB y ICEBERG), PubChemLite en el pool, PubChem compitiendo con el ranker ("join"), generar moléculas nuevas,
comparación pico a pico contra la librería.

## 3. Qué teníamos planeado cuando paramos (2026-10-09)

| Pendiente | Estado hoy |
|---|---|
| Re-anotar las referencias tras el recálculo del LB (métrica nueva) | Hecho hoy: nuestras notas no han cambiado (v35 sigue en 0,359) |
| Poner `src/evaluate.py` al día con la métrica nueva (quita la estereoquímica antes de comparar) | **Sin hacer** |
| Sonda "solo PubChem" (un envío de diagnóstico, aprobado el 10-08, lectura ya fijada) | **Preparada y sin enviar** (`PUBCHEM_ONLY = True`) |
| ICEBERG en la inferencia, paso 1 (10–15 h de trabajo, kernel con GPU) | En pausa. El riesgo de instalación sin internet quedó resuelto el 10-09 (32,7 espectros/s en una T4) |
| Confirmar la lectura de la regla 3 de la hoja de espectros simulados | Sin contestar |
| Notebooks 17, 18, 19, 20 y 21 | Construidos y con hallazgos; **tú no los has ejecutado** |
| Aprobar las reglas de medida del mapa de mejora (una sola vara de ruido) | Sin aprobar |
| Columna "origen" de la tabla de descartes (notebook 12) | Sin revisar |

## 4. Qué hemos descubierto hoy

### 4.1 De los hilos del foro

1. **Reglas.** NIST sigue prohibido. Permitidos por nombre: GNPS-NIST14-MATCHES, versiones nuevas de GNPS, MassBank y
   MoNA, Enveda-180 de Zenodo, GLACIER, DreaMS, ChEBI, LIPID MAPS, subconjuntos de PubChem. **Sin respuesta:** si los
   recuentos de artículos de PubChem ("popularidad") son válidos, y si se puede dar la fórmula del candidato a un
   modelo preentrenado.
2. **MarvinTMB (2.º, 0,484):** "no hace falta NIST ni datos adicionales"; techo teórico ~0,76, realista ~0,55.
3. **El LB es pequeño** (~130 moléculas) y el linaje público se ha construido mirando solo ese LB.
4. **Trampa de popularidad:** ordenar por "molécula muy estudiada" acierta el 67 % en `enveda-np-examples` (que es
   nuestro report A) y ~0 % en moléculas sin espectros públicos. En validación daba +0,50; en el LB, +0,075.

### 4.2 De los notebooks públicos

Pasos del linaje público, ordenados por lo sólida que es su evidencia:

| Pieza | Efecto en su LB | Solidez | Nosotros |
|---|---|---|---|
| Fusión por posiciones de dos motores independientes | +0,016 | la mejor: barrido de pesos coherente | no |
| Simulador GLACIER solo en `[M+H]+`, sobre los 40–80 primeros, apagado con librería ≥ 0,9 | +0,005 a +0,007 | media: tres notebooks, cada vez menos de una molécula | no (tenemos ISDB, que cubre parte) |
| Popularidad sobre candidatos del pool | +0,010; +0,005 más al subir el peso; peor si se sube más | media | no; elegibilidad sin respuesta |
| PubChem "join" | +0,011 en uno, +0,001 en otro | débil | medida y cerrada el 10-08 |
| Quitar duplicados por la clave de la métrica y rellenar huecos | +0,008 comprobado en un caso; otros ~0 | débil, pero no puede empeorar | a medias |
| ICEBERG | +0,013 en uno, −0,015 en otro | contradictoria; un fallo de instalación lo dejó a cero días sin avisar | paso 0 propio: pasa por poco |
| DreaMS como señal | dos negativos públicos | — | descartado |
| Reglas que suben un candidato al 1.er puesto, ajustadas con `enveda-np-examples` | validación 0,519 → 0,718; LB −0,012 | negativo claro | no hacerlo |

Otros datos útiles:

- **Casi toda la nota es el primer puesto.** Quien envió su lista recortada estima que del 3.º en adelante vale como
  mucho 0,002. Nuestros huecos fijos de PubChem (5, 10, 15…) no pueden mover nada.
- **Cobertura:** un participante estima que solo ~18 % de las respuestas de Clase 2/3 están en COCONUT + `train`
  (nuestro pool). Nuestra estimación del 10-03 era que el 30–50 % del test está fuera del pool. Ninguna de las dos
  está medida directamente; la sonda "solo PubChem" es precisamente esa medida.
- **Exposición:** una red de huellas que ya vio la molécula la pone primera el 89 % de las veces; una que no, el 42 %.
- **Un tercer juez local posible:** estructuras de `enveda-180` sin espectros públicos. Son del aparato del test y,
  como la Clase 2, nadie ha publicado sus espectros. La popularidad no puede inflarlas.

## 5. Diagnóstico: de qué está hecha la distancia

Nuestro 0,359 se descompone más o menos así: la Clase 1 es ~16 % del test y la acertamos casi siempre (~0,14 de
nota); el resto, ~0,22, viene de la Clase 2 que está en nuestro pool. Hay tres sitios donde se pierden puntos:

1. **La correcta está en la lista pero no es la primera** (isómeros: misma fórmula, distinta estructura). En local es
   la pérdida mayor (0,17 en report A, 0,16 en report B solo en los puestos 2–5). Aquí actúan los simuladores, la
   fusión de motores y la popularidad.
2. **La correcta no está en nuestro pool pero sí en PubChem.** No sabemos cuánto pesa en el test. Si es mucho, la
   distancia con los de arriba es sobre todo esto y hay que ordenar bien miles de candidatos de PubChem; si es poco,
   la línea de alcance se cierra.
3. **La correcta no está en ninguna base** (Clase 3). Nadie ha mostrado ganancia real. Fuera del plan.

No sabemos qué hacen los de 0,48–0,49: no hay nada publicado. Lo único que sabemos es que el 2.º dice no usar datos
adicionales, lo que apunta a un modelo mejor (punto 1) más que a más bases.

## 6. Plan

Reglas que se mantienen: hoja antes de cualquier experimento de más de una hora; listón fijado antes de ver el
resultado; script que guarda tablas y notebook que ejecutas tú; máximo dos fallos por línea; los envíos y subidas a
Kaggle los lanzas tú; aprender de los notebooks públicos sin copiar su pipeline.

Regla nueva que propongo fijar (estaba pendiente desde el 10-08): **una sola vara de ruido para el LB, 0,013.** Una
diferencia menor se anota como "no se sabe": ni se adopta como mejora ni cuenta como fallo. Los cambios pequeños con
mecanismo comprobado en local se juzgan **en paquete**, no de uno en uno.

### Fase 0 — Poner la casa en orden (medio día, sin GPU, sin envíos)

| Tarea | Por qué | Hecho cuando |
|---|---|---|
| 0.1 Métrica local al día: quitar la estereoquímica antes de la clave, como la métrica v14 | Todas las medidas locales usan una métrica que ya no es la del LB | test nuevo en `tests/` con un par de estereoisómeros que deben contar como iguales; suite en verde |
| 0.2 Quitar duplicados de la lista enviada por la clave de la métrica y rellenar los huecos con los siguientes candidatos | No puede empeorar; evita gastar puestos en la misma molécula | test que comprueba que ningún candidato existente baja de puesto; diferencia medida en report A y B |
| 0.3 Guardar en git lo de hoy (hilos, notebooks públicos, este plan) | Ahora está todo sin commitear | commit en `reach-channels` |
| 0.4 Ejecutar tú los notebooks 17–21 (leen tablas guardadas, minutos cada uno) | Cierra el rastro de aprendizaje de la semana del 10-08 | los cinco ejecutados; me dices si algún hallazgo no cuadra |

Base de la fase: medida propia y la definición oficial de la métrica. Ganancia esperada: ~0 a +0,005. No se envía
sola; entra en el paquete de la fase 2.

### Fase 1 — Dos envíos de diagnóstico (un día, sin trabajo nuevo de modelo)

Son envíos para aprender dónde están los puntos, no candidatos. Sobran envíos (5 al día).

| Envío | Qué mide | Lectura fijada de antemano |
|---|---|---|
| 1.1 La referencia v35 recortada a un solo candidato por molécula | Cuánta de nuestra nota viene del primer puesto | Si da ≥ 0,33 (la cola vale ≤ 0,03), todo el trabajo posterior se juzga solo por el primer puesto y se dejan de construir cosas para los puestos 5–25. Si da < 0,31, la cola importa y se revisa el relleno |
| 1.2 Sonda "solo PubChem" (ya preparada y aprobada el 10-08) | Qué parte del test está fuera de nuestro pool y dentro de PubChem, multiplicada por lo bien que la ordenamos | La de la hoja del 10-08: ≥ 0,025 el alcance importa y decide la fase 4; < 0,015 la línea de alcance por PubChem se cierra del todo; entre medias, solo si sale barato |

Coste: el 1.1 necesita un interruptor de una línea en el kernel; el 1.2 solo cambiar `PUBCHEM_ONLY`. Unos 15–25
minutos de kernel cada uno, sin GPU. Base: medida propia; la idea del recorte viene de un notebook público.

### Fase 2 — Paquete barato sin GPU (tres a cinco días)

**2.1 Fusión por posiciones de nuestros dos motores.** Tenemos dos formas de ordenar los mismos candidatos: la
fórmula (v29, 0,336) y el ranker (v35, 0,359). La receta pública suma `1/(3 + puesto en A) + 0,6/(3 + puesto en B)`
y solo la aplica cuando no hay coincidencia fuerte de librería.

- Premisa en local, con filas ya guardadas (`data/processed/ranker_gfi/results_with_ra_ctrl_rb/`, que traen las dos
  puntuaciones por candidato): minutos de CPU, sin entrenar.
- Peso fijado en 0,6 (el público), sin barrer; solo grupos con coincidencia de librería < 0,9.
- **Listón:** entra en el paquete si en report B (Clase 2) la diferencia es ≥ +0,005 y en la Clase 1 de report A no
  baja más de 0,005. Si no, se anota y se cierra; cuenta como fallo 1 de 2 solo si además daña.
- Aviso: nuestros dos motores comparten señales (misma red de huellas, mismos análogos), así que son menos
  independientes que los públicos. Espero entre 0 y +0,010. El 10-03 probamos fusionar por puestos las *señales* de
  la fórmula y no sirvió; esto es distinto (dos listas finales), pero el antecedente pesa.
- Base: notebook público (mejor evidencia del linaje) más medida propia por hacer.

**2.2 Tercer juez local: `enveda-180` sin espectros públicos.** Una cohorte de estructuras de la validación interna
de la red de huellas (ya apartadas de su entrenamiento) que solo aparecen en `enveda-180`. Sirve para juzgar
cualquier señal de tipo "prior" y cualquier orden sobre candidatos de PubChem sin el sesgo de report A.

- Trabajo: un script que construye la cohorte y sus candidatos con el código actual; medio día de CPU en tu terminal.
- No tiene listón: es una herramienta de medida. Se valida comprobando que reproduce el signo de un resultado de la
  red de huellas que ya conocemos del LB (dos redes mejor que una: 0,303 → 0,317).
- Límites conocidos: son moléculas sintéticas, no productos naturales, y casi ninguna tendrá espectro simulado en
  ISDB (que es de productos naturales), así que no sirve para juzgar ISDB.

**2.3 Popularidad, solo si el organizador dice que sí.** Si llega el visto bueno: medirla en report A, report B y la
cohorte de 2.2, con peso fijo 0,15 (el público menor); entra en el paquete solo si no daña en la cohorte 2.2. Si el
organizador dice que no o no contesta antes de cerrar el paquete, no se toca.

**Envío del paquete:** fase 0 + lo que pase de 2.1 (y 2.3 si procede), un solo envío contra v35. Se adopta si
≥ 0,359; se llama mejora demostrada solo si ≥ 0,372. Espero 0,36–0,37.

### Fase 3 — Simulador en la inferencia (una a dos semanas, GPU ligera)

Retomar el paso 1 de ICEBERG con lo aprendido hoy, en lugar de como estaba esbozado:

- Simular solo los **40 primeros** candidatos de cada molécula y solo para espectros `[M+H]+` (los pesos públicos
  solo conocen modo positivo); reordenar únicamente dentro de grupos de la misma fórmula; **apagado cuando la mejor
  coincidencia de librería es ≥ 0,9**. Son las tres restricciones que aparecen en todos los notebooks que lo usan.
- El kernel debe parar con error si el simulador no corre o devuelve todo ceros (el fallo silencioso público).
- Antes de construir: repetir el paso 0 del 10-08 con esas tres restricciones sobre las tablas guardadas (CPU,
  minutos). **Listón:** se construye el kernel si report B no vistas ≥ +0,010 y la Clase 1 de report A ≥ −0,005.
  El paso 0 original dio +0,011 [−0,007, +0,029] y −0,0048 sin las restricciones.
- GLACIER como segundo simulador solo después, y solo si ICEBERG llega al LB sin dañar.
- Coste: 10–15 h de trabajo; ~15–30 min de GPU por ejecución del kernel. Falta comprobar si la ejecución de
  puntuación gasta cuota semanal.
- Base: medida propia (paso 0, pasa por poco), notebooks públicos (contradictorios para ICEBERG, coherentes para
  GLACIER) y el artículo de ICEBERG. Espero entre 0 y +0,02; se juzga con la vara de 0,013.
- Es el fallo 1 de 2 de la línea de simuladores en inferencia si daña (≤ referencia − 0,013).

### Fase 4 — Una apuesta mayor, elegida con los datos de la fase 1 (dos a tres semanas)

Con las fases 0–3 no se pasa de ~0,40. Para ir más allá hace falta una señal nueva, y cuál depende de la sonda 1.2:

- **Si la sonda da ≥ 0,025 (mucho test fuera del pool):** el trabajo es ordenar bien candidatos de PubChem. Dos
  piezas: la variante "anclada" del join que ya diagnosticamos el 10-08 (los candidatos del pool conservan su
  puntuación) y mejorar la red de huellas **medida en recuperación sobre PubChem** con la cohorte 2.2, que es donde
  un participante dobló su acierto con cambios sencillos. Nuestra red es mayor que la suya, así que su ganancia no se
  traslada tal cual; habría que medir primero dónde estamos en esa misma prueba.
- **Si la sonda da < 0,015 (casi todo lo recuperable está en el pool):** el trabajo es separar isómeros dentro del
  pool. Candidatas, del mapa del 10-08: ajustar un simulador con nuestros propios datos del aparato del test y modo
  negativo (vía D), o un comparador aprendido espectro contra espectro para la confusión con la librería (vía A).
- En ambos casos: una sola apuesta, con hoja propia, premisa barata primero y máximo dos fallos.

No la detallo más porque depende de un número que aún no tenemos.

### Selección final (última semana)

Dos envíos finales elegidos por mecanismo y robustez, no por el máximo del LB público: la mejor configuración con
mejoras demostradas y una alternativa conservadora (hoy serían v35 y v29).

## 7. Calendario orientativo

| Semana | Trabajo |
|---|---|
| 12–18 oct | Fase 0, fase 1 (los dos envíos), premisa de 2.1, construir la cohorte 2.2 |
| 19–25 oct | Envío del paquete de la fase 2; premisa de la fase 3 con restricciones; decisión de la fase 4 con los datos de la sonda |
| 26 oct – 8 nov | Fase 3 (kernel con simulador) y su envío |
| 9–29 nov | Fase 4: hoja, premisa y, si pasa, construcción |
| 30 nov – 13 dic | Margen, repetición de lo que haga falta, selección final |

## 8. Decisiones que necesito de ti

1. **Objetivo.** (a) Seguir con un pipeline propio y aprender: realista 0,38–0,40 con las fases 0–3, más lo que dé la
   fase 4; hoy eso es el puesto ~1.100. (b) Usar además piezas públicas ya hechas (pesos, datasets o el segundo motor
   de otros): se llegaría antes a ~0,43, que es donde están hoy 450 equipos y la línea de bronce, a costa de aprender
   menos y de depender de un linaje sin validar. Este plan está escrito para (a).
2. **Vara de ruido 0,013 y juicio por paquetes** (sección 6): ¿aprobada?
3. **Los dos envíos de diagnóstico de la fase 1:** ¿los lanzas cuando estén preparados?
4. **Fase 3:** ¿la dejamos aprobada condicionada a su premisa, o la decidimos después del paquete de la fase 2?
5. **Lectura de la regla 3** de la hoja de espectros simulados (que el fallo del 10-09 no cierra ICEBERG en la
   inferencia): sigue pendiente; la fase 3 la da por buena.

## 9. Qué no vamos a hacer y por qué

| Idea | Motivo |
|---|---|
| DreaMS como señal | dos negativos públicos; solo se usa de relleno |
| PubChem "join" tal como se midió | cerrado el 10-08; la evidencia pública es +0,011 en uno y +0,001 en otro |
| Reglas que suben un candidato al primer puesto | ajustadas con report A fallan en el LB (−0,012 público) |
| Más bases de candidatos (ChEBI, LIPID MAPS, HMDB, NPAtlas) | nuestras medidas de alcance y las públicas dan casi cero |
| Generar moléculas nuevas (Clase 3) | sin evidencia de ganancia; premisa propia negativa |
| Afinar pesos de lo que ya hay | nunca ha dado nada demostrable |
| Copiar o enviar el pipeline público | regla del proyecto |

## 10. Avance

**2026-10-12 — decisiones del usuario:** vara de ruido 0,013 y juicio por paquetes, aprobadas; los dos envíos de
diagnóstico de la fase 1, aprobados ("sí, adelante"). Siguen abiertas las decisiones 1 (objetivo), 4 (fase 3) y 5
(regla 3); el plan sigue escrito para pipeline propio.

**Fase 0, hecha el 2026-10-12 (424 tests en verde):**

- 0.1 `src/evaluate.py` quita la estereoquímica antes de la canonicalización de tautómeros, igual que la métrica v14
  (copia de la métrica oficial en `discussion/SOLUTIONS/2026-10-12/metric/`). Test con el par de regresión de la
  propia métrica oficial. Las etiquetas de las tablas locales ya guardadas siguen con la clave antigua; no se han
  rehecho.
- 0.2 `submission.dedup_by_metric_key` y el argumento `metric_dedup` de `format_submission` /
  `build_channel2_submission` (apagado por defecto = todos los envíos hasta v37); interruptor `METRIC_DEDUP` en el
  kernel. Medido sobre la última salida real del kernel (test visible, 400 moléculas): 8 moléculas tienen alguna
  identidad repetida, 11 puestos liberados, y la primera repetición está en los puestos 5, 8, 10, 20, 22, 24, 24 y
  25. Ninguna en los cuatro primeros: **la ganancia esperada es prácticamente cero** (techo ~0,001), como ya
  estimaba el registro de decisiones. Entra en el paquete de la fase 2 por higiene, no por nota. Aviso: el test
  visible es `enveda-180`, no productos naturales.
- 0.3 Guardado en git.
- 0.4 Pendiente del usuario: ejecutar los notebooks 17–21.

**Fase 1, preparada:** interruptor `TOP_K` en el kernel (recorta cada lista ya construida a sus primeros K
candidatos; no toca el orden). El dataset `casmi2026-src` de Kaggle es idéntico al `src/` local de antes de hoy
(comprobado fichero a fichero), así que las dos sondas no necesitan volver a subirlo.

| Sonda | Configuración | Kernel | LB |
|---|---|---|---|
| 1.1 Primer puesto | referencia v35 + `TOP_K = 1` | _(pendiente)_ | _(pendiente)_ |
| 1.2 Solo PubChem | referencia v35 + `PUBCHEM_ONLY = True` | _(pendiente)_ | _(pendiente)_ |

**Fase 2.1, fusión por posiciones de la fórmula y el ranker — medida el 2026-10-12: NO pasa, no entra en el paquete.**
`scripts/rank_fusion_premise.py` → `data/processed/ranker_gfi/fusion/`; notebook `22_rank_fusion` (construido y con
hallazgos; pendiente de que lo ejecute el usuario). Con a = 0,6 (el que decide), fusión − referencia: B2 −0,003
[−0,008, +0,002] (listón ≥ +0,005), A1 −0,008 [−0,017, −0,001] (listón ≥ −0,005), A2 −0,003. Empeora de forma
monótona con el peso (a = 1,0: −0,011 / −0,013 / −0,013). Motivo: en la Clase 2 la fórmula casi no sabe nada que el
ranker no sepa (la correcta es primera en alguno de los dos en el 54,1 % de los grupos de A2 frente al 51,7 % de la
referencia sola; 42,6 % frente a 38,9 % en B2). No son motores independientes. No cuenta como fallo de línea; tampoco
contradice la fusión pública, que junta motores de autores distintos. Queda anotado un dato: en la Clase 1 sí hay
complementariedad (alguno 86,0 % frente a 77,7 %), el mismo techo de "confusión con la librería" del mapa del 10-08,
que una fusión por posiciones no sabe aprovechar.

Consecuencia para el paquete de la fase 2: hoy solo contiene la higiene de la fase 0, que no justifica un envío.
