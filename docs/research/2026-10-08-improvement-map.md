# Mapa de mejora (2026-10-08): dónde se pierden los puntos y qué vías hay

Documento de análisis, no de decisión. Pedido por el usuario ("no tomemos decisiones precipitadas"). Referencia
actual: kernel v35, LB 0.359 (ranker + 0.25 · ISDB). Todas las cifras de LB son anteriores al recálculo anunciado
para el 2026-10-09 (cambio de métrica y corrección de masas del test).

Fuentes de este documento:

- **Anatomía de pérdidas:** medida propia sobre las tablas del ranker guardadas (report A y B, puntuaciones por
  turnos; scripts exploratorios en el scratchpad de la sesión, no versionados).
- **Auditoría de calibración:** un sub-agente independiente leyó el registro de decisiones, las 11 hojas, el README
  y el checkpoint; citas comprobadas por muestreo contra `data/processed/bench/backtest.csv`.
- **Revisión de literatura:** un sub-agente con búsqueda web; leyó las fuentes mediante resúmenes automáticos, así
  que sus cifras son pistas a comprobar, no hechos verificados por nosotros.
- **Notebooks públicos de 0.417–0.421:** cuatro sub-agentes; ninguno trae ablaciones ni importancias de variables.

## 1. Dónde pierde puntos la referencia (local)

Acierto = recíproco del puesto de la molécula correcta. "Pérdida" = lo que se ganaría si esas moléculas quedaran
primeras.

| | Clase 1 (A1) | Clase 2 (A2) | Clase 2, report B |
|---|---|---|---|
| Acierto actual | 0.851 | 0.642 | 0.418 |
| Correcta en 1.ª posición | 78 % | 50 % | 31 % |
| Pérdida: correcta en puestos 2–5 | 0.093 | 0.174 | 0.158 |
| Pérdida: correcta en puestos 6–25 | 0.043 | 0.111 | 0.134 |
| Pérdida: correcta fuera de las 25 | 0.014 | 0.043 | 0.078 |
| Pérdida: correcta no es candidata | 0 | 0.030 | 0.211 |

**Quién le gana a la correcta** (grupos con la correcta en la lista y otro candidato primero):

| | A1 | A2 | B2 |
|---|---|---|---|
| El ganador tiene la misma fórmula | 95 % | 96 % | 87 % |
| Parecido estructural ganador–correcta (Tanimoto, mediana) | 0.54 | 0.50 | 0.28 |
| Pérdida debida a ganadores casi idénticos (≥ 0.85) | 0.005 | 0.014 | 0.016 |
| Pérdida con ganador **sin** coincidencia de librería | 0.060 | 0.140 | 0.265 |
| Pérdida con ganador **con** coincidencia de librería ≥ 0.5 | 0.077 | 0.163 | 0.071 |
| Ninguna señal propia (huella, fragmentación, análogos) prefiere a la correcta | 20 % | 30 % | 43 % |

Lecturas:

1. **El techo no lo pone el aparato.** Los ganadores equivocados son isómeros, pero de estructura bastante distinta;
   los casi gemelos explican una parte mínima de la pérdida.
2. **Hay dos problemas distintos de tamaño parecido en productos naturales timsTOF (report A):**
   - **Confusión con la librería.** El espectro medido se parece al de un isómero conocido. En la Clase 1 esa pista
     es la buena (la correcta tiene coincidencia mediana 0.84); en la Clase 2 es falsa (el mejor candidato de
     librería tiene mediana 0.56 y nunca es la correcta). En la zona 0.5–0.8 se solapan.
   - **Orden entre candidatos sin librería.** Aquí es donde actúan la huella, la fragmentación y los simuladores.
3. **En report B domina el segundo problema y el alcance** (un 21 % de las correctas no es candidata).
4. Más espectros por molécula ayudan mucho en la Clase 1 (0.76 con uno, 0.93 con cuatro) y poco en la Clase 2.

### Techo de la confusión con la librería

Si supiéramos siempre si "el mejor candidato de librería es el correcto" (oráculo), report A subiría **+0.079 en la
Clase 1 y +0.068 en la Clase 2**. Con lo que ya calculamos no se puede sacar casi nada más:

| Decidir "¿es correcto el mejor candidato de librería?" | Acierto de la decisión (AUC) | En la zona 0.5–0.8 |
|---|---|---|
| Solo con la puntuación de librería | 0.856 | 0.613 |
| Modelo dedicado con todas las variables del candidato | 0.895 | 0.779 |

El ranker actual toma esa decisión bien el 80 % de las veces; el modelo dedicado, el 81 %. Actuar con el modelo
dedicado daría A1 +0.032 y A2 +0.006 (optimista: se entrena y se mide en report A, con la mezcla 50/50 de este
experimento, que no es la del test). **Para acercarse al techo hace falta una señal nueva que compare mejor
espectro con espectro**, no otra forma de combinar las actuales.

## 2. Cuánto fiarse del local (auditoría)

28 experimentos tienen medida local y resultado en el LB. Restringiendo a los 15 cuyo efecto en el LB fue ≥ 0.010:

| Tipo de cambio | Report A acierta el signo | Report B | Sirve para |
|---|---|---|---|
| Red de huellas (pesos, arquitectura) | 5 de 5 (≈ 3 hechos independientes) | 2 de 2 | filtro de signo; no para el tamaño (cociente LB/local de 0.3 a 4) |
| Parámetros de la fórmula | 1 de 3; la Clase 1 de report A falló las 5 veces | 2 de 2 | report A, nada; report B, solo dirección |
| Señal nueva no aprendida (ISDB) | 2 de 2 | 1 de 1 | filtro de signo; report A exagera 2–3 veces |
| Modelos aprendidos (rankers, MIST) | 1 de 4 | 0 de 1 | nada |
| Afinados de ISDB (más peso, menos peso, dentro del ranker) | 0 de 3 | — | nada (todos dentro del ruido) |

En conjunto: report B acierta el signo en 5 de 5; la Clase 2 de report A en 11 de 15; la Clase 1 de report A en 6
de 13. Otras conclusiones de la auditoría:

- **El 73 % de la subida total (0.151 → 0.359) vino de dos pasos**, ambos antes del 27-09 y ambos señales nuevas:
  los análogos (+0.094) y encender la red de huellas (+0.058). Los 8 pasos adoptados después suman +0.056 y ninguno
  supera por sí solo el ruido de un envío.
- **Qué tipo de cambio ha dado puntos:** fuentes de información nuevas y un combinador aprendido. Afinar parámetros,
  semillas, arquitectura, más cobertura y más alcance no han dado nada demostrable.
- **La vara del ruido ha cambiado sin aviso:** 0.002, 0.006, 0.013, 0.014 y "solo ≥ 0.03 es claro" según el día.
  Desde el 10-06 se usa 0.006; con ella se han llamado "demostrada" una subida de +0.014 y "daño" una bajada de
  −0.006, que con la vara de 0.013 son ambas "no se sabe".
- **Adoptar con "igual o mejor que la referencia" acumula ruido:** v23, v27, v29, v31 y v35 entraron con +0.003,
  +0.006, 0.000, +0.004 y +0.005.
- **Las predicciones escritas fallaron el rango en 8 de unos 13 casos.**
- **Report A ya no es juez independiente:** está dentro del entrenamiento de la red de la referencia y de los
  pliegues del ranker.
- Líneas cerradas con evidencia débil que hoy tendrían una prueba justa distinta: PubChem como candidatos normales
  (se midió con la fórmula el mismo día que el ranker pasó a referencia), ICEBERG (listón más duro que el de ISDB),
  la red v2 (envío confundido con un cambio de semilla), MIST (solo se probó promediado, nunca como variable).

## 3. Qué vías hay

| Vía | Qué problema ataca | Techo local | Evidencia | Coste | Estado |
|---|---|---|---|---|---|
| **A. Comparar mejor espectro con espectro** (distinguir "misma molécula en otro aparato" de "isómero") | confusión con la librería | A1 +0.079, A2 +0.068 (oráculo) | **premisa medida el 2026-10-08:** las variables de comparación pico a pico no añaden nada (AUC en la zona +0.010 [−0.022, +0.042]); un comparador aprendido queda sin medir | modelo propio: ~1 día + GPU | versión hecha a mano **cerrada**; ver `2026-10-08-library-confusion-premise-sheet.md` |
| **B. ICEBERG en la inferencia** | orden sin librería; arregla el hueco de cobertura de ISDB | B2 no vistas +0.011 [−0.007, +0.029]; A no vistas −0.025 (n = 34) | paso 0 hecho hoy; notebooks públicos (~+0.02–0.03 para quien no tiene ISDB) | 10–15 h + kernel con GPU; riesgo de instalación sin internet | paso 0 pasa por poco |
| C. Segundo simulador (GLACIER) | orden sin librería | sin medir | escalera pública: +0.004 a +0.007; solo [M+H]+ | se apoya en B | depende de B |
| D. Simulador ajustado con nuestros datos (modo negativo, timsTOF) | orden sin librería | sin medir | artículo de ICEBERG (su propio dato); los pesos públicos solo conocen modo positivo | GPU alta, sin medir | sin probar |
| **E. Red de huellas entrenada con espectros simulados de los candidatos** | orden sin librería | sin medir | una tabla de un artículo (9.6 % → 53.8 % de aciertos; comparación no limpia); nuestro intento con ISDB dio +0.0004 con solo un 6 % de simulados | ~20 h GPU simular + 6–11 h entrenar | hoja aparcada (`2026-10-05-fpnet-simulated-training-sheet.md`) |
| F. Variables de la etapa 2 del ranker | orden en general | ≤ +0.015 en el LB (diferencia entre su ranker solo y el nuestro) | ninguna ablación pública | ~20 h + 4 h CPU | sin probar |
| G. PubChem como candidatos normales, ordenados por el ranker | alcance | sin medir con el ranker | público +0.011 (su mayor paso); otro notebook midió +0.004 en LB frente a +0.20 en su panel | medio; premisa barata con filas guardadas | cerrada con la fórmula, no con el ranker |
| H. Priors de "molécula conocida" (popularidad, nº de referencias) | orden | sin medir | LB público: +0.002 y +0.005, y −0.002 dos veces; nuestro indicio: "estar en ISDB" distingue a la correcta en report A (78 % frente a 39 %) y no en report B (42 % frente a 42 %) | bajo; hay que bajar datos de PubChem/COCONUT | riesgo alto de que report A lo exagere |
| I. ISDB ampliado (Wikidata) sobre el ranker | cobertura de ISDB | **medido hoy: A2 +0.003, B2 +0.003, A1 −0.003, todos con el 0 dentro** | medida propia | nulo | **descartado con prueba justa** |
| J. Movilidad iónica, tiempo de retención, taxonomía | orden | — | la literatura da ganancias, pero los ficheros no traen esas columnas ni el organismo | — | **no aplicable** (comprobado en `test.parquet`) |
| K. SIRIUS / CSI:FingerID, pesos de terceros (JESTR, MVP, FLARE) | orden | — | SIRIUS entrena con NIST; el resto, licencia y datos sin verificar y peores que una buena red de huellas en candidatos de la misma fórmula | — | no usable o sin base |
| L. Generar moléculas nuevas (Clase 3) | alcance | — | 3–18 % de aciertos en benchmarks; el foro dice que no llega al LB | alto | sin base |

Sobre I: la librería ampliada sube la cobertura de la correcta de 78 % a 94 % (report A) y de 42 % a 56 % (report B)
y ayuda donde la correcta gana un espectro (+0.036 y +0.044), pero lo pierde en el resto. ICEBERG rinde más en ese
mismo corte (+0.046 y +0.071): su efecto no es solo cobertura.

## 4. Lo que dice el conjunto

1. **Ninguna vía a nuestro alcance tiene evidencia de valer más de ~+0.01–0.02 en el LB por sí sola.** Eso está por
   debajo o al borde de lo que un envío puede distinguir (error típico ~0.013 con ~133 moléculas públicas). La
   distancia a los notebooks públicos (0.42) es, según sus propias escaleras, una suma de pasos de ese tamaño.
2. **Por tanto el LB no puede juzgar los pasos de uno en uno.** O se juzga un paquete de varios cambios con
   mecanismo comprobado en local, o se acepta que cada adopción individual es "no se sabe".
3. **Las dos pérdidas grandes y medibles son la confusión con la librería y el orden sin librería.** La segunda es
   donde todo el mundo trabaja (simuladores, huellas). La primera no aparece en ningún notebook público que hayamos
   leído y tiene un techo comparable; es la única idea propia con margen medido.
4. **Lo que históricamente nos dio puntos fueron señales nuevas**, no afinados. Las vías A, B, D y E son señales
   nuevas; F y H son más variables sobre las mismas señales.
5. **Falta un juez local independiente.** Report A está dentro de la referencia. Report B acierta el signo más a
   menudo, pero sus moléculas vienen de librerías públicas y no del aparato del test.

## 5. Propuesta de siguiente paso (para decidir con el usuario)

Antes de construir nada, tres comprobaciones baratas, sin GPU ni envíos, cada una con su hoja y su listón fijado
antes de ejecutar:

1. **Premisa de la vía A (1–2 h de CPU).** ¿Existe información en los espectros para separar "coincidencia de
   librería correcta" de "falsa" mejor que la similitud actual? Se usaría la red de huellas que ya tenemos como
   comparador aprendido entre el espectro medido y los espectros de referencia del mejor candidato de librería.
   Medida: acierto de la decisión en la zona 0.5–0.8 (hoy 0.61 con la similitud sola, 0.78 con todo). Si no mejora,
   la vía A se cierra barato.
2. **Premisa de la vía G (CPU, filas guardadas).** Los candidatos solo-PubChem ordenados por el ranker en lugar de
   por huecos fijos.
3. **Fijar las reglas de medida** (sección 6) antes del recálculo del LB de mañana.

**Actualización (2026-10-08, tarde):** la comprobación 1 está hecha. La comparación pico a pico no separa mejor que la similitud actual, así que esa versión de la vía A se cierra. Apareció un efecto grande de otro tipo (el candidato correcto tiene mucho más material de referencia: 7 librerías frente a 2), pero solo existe en report A y no en las otras cohortes; queda como hipótesis de prior, no como señal. Quedan las comprobaciones 2 y 3.

La vía B (ICEBERG) queda en espera, no cerrada: su paso 0 pasa, su efecto esperado es pequeño y su coste es el
mayor de las tres. Tiene más sentido decidirla junto con A y G, como parte de un paquete, que sola.

La vía E es la única apuesta con techo potencialmente grande según la literatura, y la más cara (casi una semana de
cuota de GPU). No la propongo ahora; sí una premisa pequeña cuando se decida el paquete.

## 6. Reglas de medida propuestas (de la auditoría; pendientes de aprobación)

1. **Una sola vara de ruido para el LB**, tomada del error típico emparejado (~0.013), y un solo listón para todas
   las sondas. Lo que caiga dentro se anota como "no se sabe": ni se adopta como mejora ni cuenta como fallo.
2. **Ninguna línea se cierra con un panel local que no tiene historial de acierto para ese tipo de cambio**
   (modelos aprendidos, parámetros, afinados de ISDB). Se cierra con el LB o se anota "sin medir".
3. **Un cambio por envío** contra una referencia en igualdad de condiciones, o un paquete declarado como tal.
4. **Cruzar cada modelo preentrenado y cada valor afinado con la cohorte de evaluación antes de medir.**
5. **Las afirmaciones del foro se anotan como hipótesis**, no como descartes.
6. Para la selección final (dos envíos): elegir por mecanismo y robustez, no por el máximo del LB público, que es un
   tercio del test.
