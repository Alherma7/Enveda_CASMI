# Hoja de experimento: premisa de la confusión con la librería (2026-10-08)

Aprobada por el usuario como punto 1 del mapa de mejora (`2026-10-08-improvement-map.md`, sección 5). Solo CPU, sin
GPU ni envíos. Regla de proceso: hoja → script que guarda tablas → notebook que ejecuta el usuario → decisión.

## Qué problema es

Cuando el espectro medido se parece al de una molécula de la librería, hay dos situaciones que hoy no sabemos
separar bien:

- **Clase 1:** es la misma molécula, medida en otro aparato. El parecido típico es 0.84.
- **Clase 2:** es un isómero (misma fórmula, otra estructura). El parecido típico es 0.56, pero más de la mitad
  supera 0.5.

En la zona de parecido 0.5–0.8 se solapan. Medido el 2026-10-08 en report A: acertar siempre esa decisión valdría
+0.079 en la Clase 1 y +0.068 en la Clase 2. Con las variables actuales la decisión se acierta con AUC 0.895 en
total y 0.779 en la zona 0.5–0.8 (0.613 usando solo el parecido). AUC = probabilidad de que una coincidencia
correcta reciba más puntuación que una falsa; 0.5 es azar, 1 es perfecto.

## Pregunta

¿Hay información **en los propios espectros** que separe la coincidencia correcta de la falsa mejor que el parecido
de entropía que usamos, sin entrenar ningún modelo nuevo?

La similitud actual resume todo en un número. Un isómero comparte muchos fragmentos con la molécula correcta, pero
debería tener algún pico intenso propio que el espectro medido no tiene, o al revés. Eso es lo que se mide aquí.

## Qué se hace

Para cada grupo de report A (Clase 1 y Clase 2, 5 sorteos) se toma el candidato con mejor coincidencia de librería
y se comparan, pico a pico, los espectros medidos con sus espectros de referencia. Variables nuevas, del mejor par
medido–referencia:

- parte de la intensidad del espectro medido que la referencia explica, y al revés;
- cuántos de los 5 picos mayores de cada uno aparecen en el otro;
- el pico más intenso sin pareja en cada lado;
- lo mismo solo con fragmentos pesados (más de la mitad de la masa), que son más específicos;
- coseno además de entropía; número de picos y de picos emparejados;
- diferencia de energía de colisión entre los dos espectros, si se conoce; mismo aducto;
- cuántos espectros de referencia tiene el candidato y cuántos de ellos se parecen al medido.

**Comprobación previa:** el parecido de entropía recalculado debe reproducir la columna `lib` de las tablas del
ranker. Si no, los espectros no son los mismos y se para.

**Medida:** un clasificador pequeño ("¿es correcta la mejor coincidencia?") con las variables actuales, y otro con
las actuales más las nuevas; 5 pliegues por molécula (las dos versiones de una molécula, Clase 1 y Clase 2, van al
mismo pliegue).

- Script `scripts/libmatch_premise.py` → `data/processed/libmatch/{groups.parquet, summary.json}`.
- Notebook `18_library_confusion`, que ejecuta el usuario.

## En qué se apoya (etiquetado)

- *Medida propia:* el techo (+0.079 / +0.068) y el solapamiento. Nada más.
- *Literatura:* los modelos de similitud aprendida (MS2DeepScore, DreaMS) mejoran al coseno para parecido
  estructural, pero no hay dato sobre "misma molécula frente a isómero", y los pesos de similitud de DreaMS están
  entrenados con NIST (no usables).
- Ningún notebook público de los leídos trata este problema.

## Lectura fijada antes de ejecutar

1. **La premisa pasa si el AUC en la zona 0.5–0.8 sube al menos +0.03** al añadir las variables nuevas, con
   intervalo al 95 % (remuestreo por molécula) por encima de 0.
2. Si pasa: se propone al usuario meter esas variables en el ranker (reconstruir tablas, ~4 h de CPU) y, aparte,
   valorar un comparador aprendido.
3. Si no pasa: la versión "variables hechas a mano" se cierra. La versión "modelo aprendido" queda **sin medir** (no
   refutada), pero con menos motivos para invertir en ella.
4. Se informa también, sin que decida: AUC total, y el acierto que resultaría de actuar con cada clasificador (poner
   primero al candidato de librería o quitarlo).

**Límites conocidos:** se entrena y se mide en report A, con mezcla 50/50 de Clase 1 y Clase 2 que no es la del
test; mide si la información existe, no cuánto valdría en el LB. Report A son productos naturales bien documentados.

**Predicción:** subida de AUC en la zona entre +0.01 y +0.04; probabilidad de pasar, alrededor del 40 %.

**Coste:** 1–2 h de trabajo, minutos de CPU.

## Resultado (2026-10-08)

Tablas en `data/processed/libmatch/`. Notebook `notebooks/18_library_confusion.ipynb`, pendiente de que lo ejecute
el usuario.

- **Comprobación:** el parecido recalculado reproduce la columna `lib` en los 2.423 grupos (diferencia máxima
  3 · 10⁻⁸). Se compararon 77.457 espectros de referencia.
- **Por la letra de la regla, pasa:** AUC en la zona 0.5–0.8 de 0.779 a 0.875, +0.096 [+0.040, +0.155].
- **Pero no por lo que se preguntaba.** Al separar las variables nuevas en dos grupos (separación hecha después de
  ver el primer resultado, en el sentido que endurece la prueba):

  | Variables añadidas | AUC en la zona | Diferencia |
  |---|---|---|
  | Solo las de comparación pico a pico | 0.789 | +0.010 [−0.022, +0.042] |
  | Solo "cuánto material de referencia tiene el candidato" | 0.881 | +0.102 [+0.046, +0.160] |

  **La comparación pico a pico no aporta nada medible sobre lo que el ranker ya tiene.** Por separado, alguna
  variable separa algo mejor que el parecido solo (0.69 en la zona la mejor, frente a 0.61), pero juntas no mejoran
  al clasificador con las variables actuales. Esa versión de la vía queda **cerrada**.
- **Todo el efecto viene de un recuento:** en report A, cuando el mejor candidato de librería es el correcto tiene
  de mediana 146 espectros de referencia en 7 librerías; cuando es falso, 15–29 espectros en 2–4.
- **Ese recuento es una particularidad de report A.** Misma medida en otras cohortes:

  | Cohorte | Librerías del candidato, correcto / falso (mediana) | AUC del recuento | AUC en la zona |
  |---|---|---|---|
  | Report A | 7 / 2 | 0.897 | 0.817 |
  | Tuning | 1 / 1 | 0.467 | 0.437 |
  | Validación interna | 3 / 1 | 0.619 | 0.530 |

  Las 250 moléculas de report A son productos naturales muy medidos (están en 6–7 librerías). No sabemos si las
  de Clase 1 del test oculto se les parecen en eso. Es una pista de "molécula muy documentada", el mismo tipo de
  prior que en los notebooks públicos dio entre −0.002 y +0.005 en el LB y que su propio autor advierte que el
  panel de productos naturales exagera unas 10 veces.
- **Lectura:**
  1. Variables de comparación de espectros hechas a mano: **cerradas** (no pasan).
  2. Comparador aprendido: **sin medir**, y con menos base que antes: si la comparación pico a pico no añade nada,
     un modelo tendría que encontrar algo que estas variables no ven.
  3. Recuento de material de referencia: **hipótesis anotada, no adoptada**. Solo el LB puede juzgarla, porque
     nuestro único panel donde funciona es justo el que la exagera. Sería una sonda barata (dos variables), pero
     del tipo que la auditoría muestra que el local no sabe medir.
  4. El techo de la confusión con la librería (+0.079 / +0.068) sigue siendo real, pero hoy no tenemos con qué
     alcanzarlo.
- La predicción (+0.01 a +0.04, 40 % de pasar) acertó para las variables espectrales y no previó el recuento.
