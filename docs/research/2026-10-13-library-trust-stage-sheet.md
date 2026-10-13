# Hoja de experimento: etapa de "confianza en la librería" con el comparador (2026-10-13)

Pieza 2 del camino "pipeline propio, pieza a pieza" (decisión del usuario, 2026-10-13). Regla de proceso: hoja →
revisión independiente → script que guarda tablas → notebook que ejecuta el usuario → decisión. **Estado: NO SE
CONSTRUYE. La revisión independiente tumbó la premisa y el diseño (sección "Resultado"). El texto se conserva.**

## Qué se quiere conseguir

El ranker falla sobre todo en una decisión: cuando un candidato tiene un espectro de librería muy parecido al
medido, ¿es la molécula correcta o una parecida? (cuaderno 24). El comparador MS2DeepScore aporta información nueva
sobre esa decisión cuando el espectro medido es de Enveda y las referencias son públicas, que es la situación del
test (cuaderno 25 y la comprobación del final de `2026-10-13-learned-comparator-premise-sheet.md`).

**Pregunta: ¿se puede convertir esa información en mejor orden, de una forma que se pueda llevar al envío?**

## Por qué no "una variable más del ranker"

Era la idea inicial y la comprobación previa la desaconseja:

- Los grupos grandes con los que se entrena el ranker (tuning, `internal_val_np`, report B) tienen espectros
  medidos de librerías públicas, y ahí el comparador no distingue nada (acierto 0,46–0,50 en la zona dudosa). El
  ranker aprendería que la señal no sirve.
- Los únicos datos con espectros de Enveda son report A (250 moléculas), `class1_tims` (solo Clase 1; lo acabamos
  de quitar del entrenamiento por otra razón) y la cohorte E (solo Clase 2).

## Diseño propuesto: una etapa pequeña después del ranker

Solo toca a un candidato por molécula: el que tiene la mejor coincidencia de librería.

1. Un clasificador pequeño estima la probabilidad de que ese candidato sea la molécula correcta.
2. **Si está muy seguro de que sí (≥ 0,8), lo pone el primero. Si está muy seguro de que no (≤ 0,2), lo baja un
   puesto por debajo de donde estaría la siguiente alternativa. En el resto de casos no toca nada.** Los dos
   umbrales se fijan aquí y no se ajustan.
3. Todo lo demás de la lista queda como lo deja el ranker (pieza 1) con ISDB.

**Con qué variables.** Solo las que describen la coincidencia: la mejor coincidencia de librería, la segunda, la
media sobre los espectros de referencia de ese candidato, si coincide el tipo de ion, y las cinco puntuaciones del
comparador. Quedan fuera a propósito:

- las de la red de huellas y los análogos, porque en el test la red está "algo expuesta" a las moléculas de Clase 1
  y en nuestros datos no (riesgo anotado en la hoja de la pieza 1);
- los recuentos de material de referencia, que en report A separan muy bien y en el resto de cohortes no (10-08):
  es un efecto de "molécula muy estudiada" que report A exagera.

**Con qué datos se entrena.** Solo con report A (como Clase 1 y como Clase 2), que es donde la señal existe. Para
medir, en validación cruzada por molécula.

## Qué se compara

Tres versiones de la etapa, todas frente al orden del ranker de la pieza 1 con ISDB:

| Brazo | Variables del clasificador |
|---|---|
| Solo librería | las cuatro de la coincidencia, sin comparador |
| **Librería + comparador (decide)** | las cuatro más las cinco del comparador |
| Oráculo | acierta siempre; es el techo |

El primer brazo importa: si casi toda la ganancia sale sin el comparador, la pieza se puede construir sin depender
de un modelo ajeno ni de la respuesta del organizador.

**Dónde se mide:**

| Corte | Para qué | Clasificador |
|---|---|---|
| Report A como Clase 1 (A1) y como Clase 2 (A2) | ganancia | en validación cruzada por molécula |
| Clase 1 del aparato del test (`class1_tims`, puntuada con el ranker de la pieza 1, que ya no entrena con ella) | que no dañe; es Clase 1 con espectros de Enveda | el entrenado con todo report A |
| Cohorte E (Clase 2 con espectros de Enveda, moléculas que el comparador no vio) | que no promocione parecidas | el entrenado con todo report A |

## Lectura fijada antes de medir

Decide el brazo "librería + comparador".

| Resultado | Condición | Consecuencia |
|---|---|---|
| **Pasa** | A1 ≥ +0,010 con el intervalo por encima de 0, **y** A2 ≥ −0,003, **y** `class1_tims` ≥ −0,003, **y** cohorte E ≥ −0,003 | la etapa entra en el paquete; se prepara su integración en el kernel |
| **Zona gris** | sin daño en ningún corte, pero A1 por debajo de +0,010 | no se construye |
| **Falla** | algún corte por debajo de −0,003 | no se construye; fallo de esta idea |

Y aparte, **si el comparador se queda o no:** se mantiene solo si "librería + comparador" supera a "solo librería"
en al menos +0,005 en A1 o en A2, con el intervalo por encima de 0. Si no, la etapa se construye sin él.

De dónde salen las cifras: actuando de esta forma en report A, el comparador añadía +0,011 (A1) y +0,010 (A2) a lo
que ya se conseguía con las variables de siempre (cuaderno 25, medida optimista). Aquí la regla es más prudente
(solo actúa cuando está muy seguro) y usa menos variables, así que se espera menos.

**Qué valdría.** Con A1 +0,010 y A2 en torno a 0: 16 % de Clase 1 × 0,010 ≈ **+0,002 en el LB**. Con las cifras
del cuaderno 25 enteras, +0,005. Es la pieza más pequeña de las tres.

**Predicción (antes de ejecutar).** A1 entre +0,005 y +0,025; A2 entre −0,005 y +0,010; `class1_tims` y E en
torno a 0. Doy a "pasa" una posibilidad entre tres.

## Lo que esta hoja no puede resolver

1. **No hay juez independiente para la ganancia.** Report A es donde se entrena y donde se mide (en validación
   cruzada, pero la misma cohorte, 250 moléculas). Es el corte que más exagera. `class1_tims` y E solo pueden decir
   si daña.
2. **La mezcla de clases del test es otra.** En report A la mitad de los casos son "es la correcta"; en el test, la
   Clase 1 se estima en el 16 %. Actuar solo con mucha seguridad reduce ese problema, no lo elimina.
3. **En la cohorte E las referencias de las parecidas son casi siempre de `enveda-180`**, y en el test casi nunca
   lo serán. Como comprobación de daño vale; como medida de tamaño, no.
4. **El coste real está en el envío**, no aquí: instalar el comparador sin internet en el kernel y calcular sus
   puntuaciones para los candidatos con referencias. Sin GPU, pero uno o dos días de trabajo. Y hace falta la
   confirmación del organizador sobre el modelo.

## Coste de la medida

| Concepto | Estimación |
|---|---|
| GPU | 0 |
| Envíos | 0 |
| CPU local | minutos |
| Trabajo | script y notebook 27: unas 3 h mías. Reutiliza los pares ya calculados de A1, A2, `class1_tims` y E |
| Tu parte | ejecutar el notebook 27 |

## Resultado (2026-10-13): no se construye. La revisión independiente la tumba antes de programar nada

La revisión ejecutó el diseño de esta hoja con los datos en disco (sin ajustar umbrales ni variables; sus scripts
están fuera del repositorio). Comprobé por mi cuenta sus dos hallazgos principales y salen idénticos.

**1. La premisa se cae: la ganancia del comparador en report A es el recuento de referencias.** Las puntuaciones del
comparador son un máximo sobre los espectros de referencia del candidato, así que crecen con cuántas referencias
tiene. En report A la molécula correcta tiene 146 referencias de mediana y una parecida 15–29. Acierto en la zona
dudosa, mismo código y mismo listón que la premisa:

| Comparación | Cambio |
|---|---|
| Variables actuales → + comparador (la premisa que "pasaba") | +0,071 [+0,027, +0,116] |
| Variables actuales + recuento de referencias → + comparador | **+0,002 [−0,013, +0,015]** |
| Coincidencia de librería → + solo el número de referencias | +0,185 |
| Coincidencia de librería + número de referencias → + comparador | +0,011 [−0,016, +0,039] |

Es el efecto de "molécula muy estudiada" que ya se apartó el 10-08 porque solo existe en report A. Dejar fuera las
variables de recuento, como hacía esta hoja, no servía: el comparador las lleva dentro. Puede quedar un resto real de
+0,01 a +0,03, sin demostrar. La "comprobación previa" de la hoja del comparador (que la señal solo existe con
espectros de Enveda) tiene la misma explicación alternativa: el efecto del recuento solo existe en report A.

**2. Las cifras de "actuar" de las que partía esta hoja no cobraban nada por bajar a la correcta.** En
`scripts/libmatch_premise.py`, bajar al candidato de librería cuando en realidad era el correcto dejaba el acierto
igual. Con una bajada real de un puesto, la ganancia de +0,031 en A1 pasa a −0,021. El "+0,011 y +0,010" del
cuaderno 25 no es alcanzable con ninguna acción real.

**3. Ejecutada tal como está escrita, falla su propia regla** (medida por la revisión, frente al ranker de la pieza
1 con ISDB):

| Corte | Librería + comparador | Solo librería | Listón |
|---|---|---|---|
| A1 | +0,0005 [−0,010, +0,011] | −0,007 | ≥ +0,010 |
| A2 | +0,005 [−0,004, +0,016] | −0,003 | ≥ −0,003 |
| `class1_tims` | **−0,058 [−0,064, −0,052]** | −0,018 | ≥ −0,003 |
| Cohorte E | **−0,014 [−0,022, −0,006]** | −0,025 | ≥ −0,003 |

El daño en `class1_tims` es el relevante: son moléculas de Clase 1 con pocas referencias públicas, que es como
pueden ser las del test, y el comparador baja a la correcta en el 31 % de los casos de la zona dudosa. Las otras
variantes que miró la revisión (solo promocionar, solo bajar, una corrección suave) cambian una clase por otra o
usan la misma probabilidad contaminada.

**Decisión.** No se construye. No hace falta preguntar al organizador por el modelo. Cuenta como un fallo de la
línea "mejorar el ranker" (1 de 2).
