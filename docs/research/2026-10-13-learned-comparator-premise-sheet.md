# Hoja de experimento: un comparador aprendido para la confusión con la librería (2026-10-13)

Línea "mejorar el ranker" (dirección del usuario, 2026-10-13). Es la vía A del mapa del 10-08, la única de ese mapa
que ataca la pared encontrada hoy y que sigue sin medir. Regla de proceso: hoja → script que guarda tablas →
notebook que ejecuta el usuario → decisión. **Estado: ejecutada el 2026-10-13. Tercera lectura del mismo día: el "pasa" de la ejecución corregida se explica casi entero por el recuento de referencias (sección final). Queda como NO DEMOSTRADO y no se sigue.**

## La pregunta

Tres medidas de hoy acaban en el mismo sitio: el orden se pierde cuando el espectro medido se parece mucho al
espectro de librería de **otra** molécula, y ninguna de nuestras señales distingue ese caso de "es la misma
molécula". Recombinar lo que tenemos no da más (ISDB, simuladores, detector de clase).

**¿Aporta información nueva sobre esa coincidencia un modelo entrenado para comparar dos espectros?**

Nuestra comparación actual cuenta picos que coinciden. Un comparador aprendido (MS2DeepScore) recibe los dos
espectros y predice cuánto se parecen las **estructuras** de las dos moléculas. Si dos isómeros dan espectros
parecidos pero el modelo ha aprendido qué diferencias pequeñas delatan una estructura distinta, su predicción
separaría los dos casos.

## En qué se apoya (etiquetado)

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| MS2DeepScore | artículo revisado (Huber et al., J. Cheminformatics 2021); versión de dos polaridades, Nature Communications 2026 (leídos por resumen) | predice el parecido estructural mejor que las medidas clásicas; error típico ~0,15 sobre una escala de 0 a 1 | ese error es grande justo donde lo necesitamos: distinguir "idéntica" (1,0) de "muy parecida" (0,7–0,9). Ningún dato publicado sobre isómeros |
| Techo de acertar esta decisión | medida propia (10-08) | +0,079 en la Clase 1 y +0,068 en la Clase 2 de report A | oráculo, y report A exagera |
| Comparación pico a pico hecha a mano | medida propia (10-08, notebook 18) | no añade nada: +0,010 [−0,022, +0,042] de acierto en la zona dudosa | es el antecedente en contra: lo que un modelo vería tendría que ser algo que esas variables no ven |
| DreaMS como señal general | notebook público | un resultado nulo (−0,001) | no era para esta decisión |

Comprobado hoy:

- **El modelo:** `ms2deepscore_model.pt`, 115 MB, Zenodo 10.5281/zenodo.13897744, licencia CC BY 4.0; código
  Apache-2.0. Funciona en CPU y con Python 3.11.
- **Con qué se entrenó:** más de 500.000 espectros de GNPS, MoNA, MassBank y MSnLib. No menciona NIST.
- **Elegibilidad:** GNPS, MoNA y MassBank están permitidos por el organizador. **MSnLib no se le ha preguntado.**
  Solo importaría si esto pasa; para la medida local no hace falta.
- **Ya tenemos el andamiaje:** `scripts/libmatch_premise.py` (10-08) empareja cada espectro medido con los
  espectros de referencia del mejor candidato de librería. Solo hay que añadir la puntuación del modelo.

## La trampa de hoy, tratada antes de empezar

El modelo se entrenó con las librerías públicas, que es de donde salen nuestras moléculas de validación. En report A
como Clase 2 escondemos los espectros públicos de la molécula, pero **el modelo sí los vio**: puede "reconocer" la
molécula medida aunque nosotros la tratemos como nueva. En el test, una molécula de Clase 2 no la ha visto nadie.
Report A puede por tanto salir inflado, como nos pasó con GLACIER.

Por eso hace falta un segundo juez donde eso no ocurra, y existe en disco:

- **Casos "es la misma molécula":** la Clase 1 del aparato del test (`class1_tims`). Sus moléculas tienen espectros
  públicos y el modelo pudo verlos, igual que pasará con la Clase 1 del test.
- **Casos "es una parecida":** la cohorte E construida hoy (497 moléculas que solo existen en `enveda-180`). No
  están en ninguna librería pública, así que el modelo no las vio, igual que la Clase 2 del test.
- Los dos grupos son del mismo aparato y del mismo origen, así que la comparación no mezcla fuentes.

Límite conocido: son moléculas sintéticas, no productos naturales.

## Qué se hace

1. Entorno aparte en la carpeta temporal (no se toca el entorno del proyecto): instalar `ms2deepscore` y descargar
   el modelo.
2. Para cada grupo, puntuar con el modelo cada espectro medido contra los espectros de referencia del candidato con
   mejor coincidencia de librería; quedarse con el máximo y la media.
3. Medir si esa puntuación mejora la decisión "¿el mejor candidato de librería es la molécula correcta?".

## Lectura fijada antes de medir

La medida es el acierto (AUC) de esa decisión en la **zona dudosa** (mejor coincidencia de librería entre 0,5 y
0,8), comparando un clasificador con lo que ya tenemos frente al mismo con las puntuaciones del modelo añadidas.

| Juez | Base | Listón |
|---|---|---|
| Report A (A1 + A2), el mismo de 10-08 | 0,779 con las variables actuales | subir ≥ +0,03 con el intervalo por encima de 0 |
| Aparato del test (`class1_tims` frente a E) | solo la coincidencia de librería (las demás variables difieren ahí por construcción) | subir ≥ +0,03 con el intervalo por encima de 0 |

- **Pasa** solo si pasan los dos. Entonces: hoja para meterlo en el ranker (reconstruir tablas, ~4 h de CPU) y
  pregunta al organizador sobre MSnLib.
- **Si pasa report A y no el aparato del test:** se anota como inflado por lo que el modelo vio; no pasa.
- **Si no pasa:** el comparador preentrenado se cierra. Quedaría sin medir uno entrenado por nosotros, con todavía
  menos base.

El +0,03 es el mismo listón que se fijó el 10-08 para las variables hechas a mano; no se ha movido.

**Qué valdría, dicho antes.** El techo de acertar siempre esta decisión, llevado al LB, es del orden de +0,03
(Clase 1 16 % × 0,079 más Clase 2 en la lista ~35 % × 0,068). Un modelo real recogerá una parte. Como ayer: en el
mejor caso realista, una pieza de paquete.

**Predicción (antes de ejecutar).** Report A entre +0,00 y +0,04; aparato del test entre −0,01 y +0,03. Doy a
"pasa" una posibilidad entre cinco. Mi duda principal: el modelo acierta el parecido estructural con un error de
0,15 y aquí hay que distinguir 1,0 de 0,8.

## Coste

| Concepto | Estimación |
|---|---|
| GPU | 0 |
| Envíos | 0 |
| CPU local | minutos (unos miles de espectros por un modelo pequeño) |
| Instalación | un paquete en un entorno aparte; descarga de 115 MB |
| Trabajo | ampliar el script del 10-08 y notebook 25: unas 2–3 h mías |
| Tu parte | ejecutar el notebook 25 |

## Resultado (2026-10-13)

### Primera ejecución: "no pasa", con un error mío

Se ejecutó pasando al modelo los espectros tal cual. Dio report A +0,015 [−0,020, +0,049] y aparato del test +0,030
[+0,013, +0,047], y se anotó como "no pasa, cerrado". **Esa conclusión era incorrecta.** El usuario pidió una
revisión fresca de la línea y la auditoría independiente encontró el fallo: la documentación del modelo exige limpiar
los espectros antes, y no se hizo. El modelo toma la raíz cuadrada de la intensidad en cada tramo de 0,1 Da, así que
los cientos de picos de ruido por debajo del 1 % de un espectro de timsTOF (el 80 % de sus picos) lo ahogan. El
resumen de esa ejecución se conserva en `data/processed/comparator/raw_run/summary.json`.

### Ejecución corregida: pasa en los dos jueces

Mismo modelo, mismos pares, mismos jueces y mismo listón. Único cambio: cada espectro pasa por la limpieza de picos
con la que se entrenó el modelo (la de `matchms`: quitar picos por debajo del 0,1 %, los cercanos al precursor y el
ruido de intensidades repetidas). No se eligió entre variantes por su resultado: es la que indica la documentación.
`scripts/comparator_embed.py` la aplica ahora por defecto.

| Juez | Base | Con el comparador | Diferencia | Listón (+0,03, intervalo > 0) |
|---|---|---|---|---|
| Report A (874 grupos en la zona) | 0,779 | 0,850 | **+0,071 [+0,027, +0,116]** | **pasa** |
| Aparato del test (5.665 grupos) | 0,695 | 0,750 | **+0,056 [+0,035, +0,076]** | **pasa** |

**Por la regla fijada antes de medir, la premisa pasa.**

### Lo que esto vale, sin inflarlo

- **En orden, es pequeño.** Actuando sobre la decisión en report A (poner primero al candidato de librería cuando
  el clasificador dice que es el correcto y bajarlo si no), el comparador añade **+0,011 [+0,002, +0,021] en la
  Clase 1 y +0,010 [+0,001, +0,021] en la Clase 2** sobre lo que ya se consigue con las variables actuales. El techo
  (acertar siempre) es +0,079 y +0,069. Es optimista: el clasificador se ajusta y se mide en el propio report A.
- **En el LB** serían del orden de +0,005 (16 % de Clase 1 y ~35 % de Clase 2 en la lista). Una pieza de paquete,
  como decía la hoja antes de medir.
- **El acierto de la decisión** pasa del 81 % al 84 %.

### Cautelas

- **El juez del aparato del test está mezclado con el aparato de la referencia**, y no puede decidir por sí solo. En
  la zona, la referencia de un caso "es la misma" nunca es de timsTOF; la de un caso "es una parecida" lo es en más
  del 90 %. Saber solo eso separa los dos casos con un acierto de 0,97. La hoja decía que los dos grupos eran del
  mismo aparato: es cierto para los espectros medidos y falso para las referencias. En report A ese problema casi no
  existe (8 % de referencias de `enveda-180`), así que el juez que sostiene el resultado es report A.
- **La lectura sin esa mezcla** (solo referencias de otros aparatos) da +0,034 [−0,015, +0,092]: apunta en el mismo
  sentido y no decide, porque solo tiene 94 casos de "parecida" en la zona.
- **Report A puede estar inflado** por lo que el modelo vio en su entrenamiento. No se ha podido comprobar con un
  juez limpio, por lo anterior.
- **Se han mirado varias limpiezas** después de conocer el primer resultado (la auditoría probó tres umbrales: report
  A entre +0,027 y +0,038, sin que el intervalo superara 0; aparato del test entre +0,053 y +0,070). La que se
  adopta es la documentada, pero report A se mueve bastante entre variantes (+0,027 a +0,071): el tamaño exacto no
  es firme.
- **La predicción** (report A entre 0,00 y +0,04; aparato del test entre −0,01 y +0,03) quedó corta en los dos.

### Decisión

El comparador **no se cierra**: aporta información nueva sobre la decisión que más falla, que es lo que la línea
buscaba, aunque en pequeña cantidad. Pasos siguientes posibles, a decidir con el usuario:

1. Preguntar al organizador por MSnLib (parte de los datos con los que se entrenó el modelo). Sin eso no se puede
   enviar nada que lo use.
2. Hoja para llevarlo al ranker como variables: hay que puntuar los pares de todas las tablas de entrenamiento y del
   envío (CPU, sin GPU: 105.677 espectros tardaron 20 segundos) y reentrenar.
3. Antes de eso, una medida que no dependa del clasificador ajustado sobre report A.

### Comprobación previa para llevarlo al ranker (2026-10-13, exploratoria)

Antes de diseñar las variables se midió el riesgo que tumbó la hoja de GLACIER: el comparador se entrenó con las
librerías públicas, y los espectros medidos de casi todos nuestros grupos de entrenamiento del ranker salen de ahí.
Si con ellos acertara de memoria, el ranker aprendería a fiarse de más. Se repitieron los pares en el grupo
`tuning` (espectros medidos de librerías públicas, 879 moléculas) y se comparó con report A (espectros de Enveda,
que el comparador no vio):

| | Report A | Tuning |
|---|---|---|
| Acierto del comparador por sí solo en la zona dudosa | 0,61–0,66 | 0,46–0,50 |
| Coincidencia de librería sola → con el comparador (zona) | 0,580 → 0,777 (+0,197 [+0,119, +0,279]) | 0,527 → 0,592 (+0,065 [−0,021, +0,156]) |

- **No hay inflación por memoria: pasa lo contrario.** Donde el comparador vio los espectros no distingue nada en la
  zona dudosa; donde ayuda es al comparar un espectro de Enveda con referencias públicas de otros aparatos, que es
  justo la situación del test.
- **Consecuencia para el diseño:** los grupos grandes de entrenamiento del ranker (tuning, `internal_val_np`,
  report B) no le enseñarían a usar esta señal. Los únicos datos con espectros de Enveda son report A (250
  moléculas, que es también nuestro juez), `class1_tims` (solo Clase 1, y es el grupo que acabamos de quitar) y la
  cohorte E (solo Clase 2, demasiado fácil). Meterlo como una variable más del ranker no es el diseño evidente;
  hay que pensarlo en una hoja propia, con revisión antes de ejecutar.

### Tercera lectura (2026-10-13, revisión de la hoja de la etapa de confianza): el "pasa" no se sostiene

Al revisar la hoja que iba a usar este resultado (`2026-10-13-library-trust-stage-sheet.md`), una revisión
independiente encontró dos cosas, comprobadas después por mí con las tablas de esta hoja:

- **La ganancia en report A es el recuento de referencias.** Las puntuaciones del comparador son un máximo sobre
  los espectros de referencia del candidato; con más referencias, más alto. Añadiendo el recuento a la base, el
  comparador aporta +0,002 [−0,013, +0,015] en la zona dudosa, no +0,071. Solo el número de referencias ya da
  +0,185 sobre la coincidencia de librería. Es el efecto de "molécula muy estudiada" apartado el 10-08.
- **Las cifras de "actuar" (+0,011 en A1 y +0,010 en A2) no cobraban nada por bajar a la correcta** y no son
  alcanzables con una acción real.

La "comprobación previa" de arriba (el comparador solo ayuda con espectros de Enveda) tiene la misma explicación
alternativa: el efecto del recuento solo existe en report A. Su conclusión queda sin apoyo.

**Estado final:** el comparador preentrenado no ha demostrado aportar información más allá del recuento de
referencias. Puede quedar un resto de +0,01 a +0,03 en acierto, por debajo del listón. No se sigue.

