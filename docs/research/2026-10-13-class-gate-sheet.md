# Hoja de experimento: detector prudente de clase para elegir entre dos rankers (2026-10-13)

Primer experimento de la línea "mejorar el ranker" (dirección pedida por el usuario el 2026-10-13). Línea nueva:
contador 0 de 2. Regla de proceso: hoja → revisión independiente → script que guarda tablas → notebook que ejecuta el
usuario → decisión. **Estado: NO EJECUTADA. La revisión independiente aplicó el corte previo de la propia hoja y falla (sección
"Resultado"). El texto de abajo se conserva como se escribió.**

## De dónde sale

El diagnóstico de hoy (notebook 24, solo tablas guardadas) encontró tres cosas:

1. Cuando la respuesta correcta queda segunda, el ranker se equivoca por una sola decisión: fiarse o no de una
   coincidencia de librería. En la Clase 2 (molécula sin espectros publicados) se fía de una coincidencia que es de
   otra molécula parecida; en la Clase 1 (con espectros publicados) desoye a veces una que era la buena.
2. Tenemos dos versiones del mismo ranker, entrenadas en su día con distinto peso para cada clase. La de peso 0,26
   para la Clase 1 es mejor en la Clase 2; la de 0,8 es la referencia (kernel v35).
3. Si supiéramos la clase de cada molécula y usáramos para la Clase 2 el ranker de 0,26, la Clase 2 ganaría
   **+0,051 [+0,044, +0,058]** (1.911 moléculas) y +0,080 en report A.

En el test no sabemos la clase. Las reglas escritas a mano no la adivinan lo bastante bien (medido hoy: todas ganan
en la Clase 2 y pierden más en la Clase 1). **Pregunta: ¿un detector aprendido, usado con prudencia, recoge una
parte útil de ese premio sin dañar la Clase 1?**

## Cuánto puede valer, dicho antes de empezar

Esta cuenta es la que decide si merece la pena, así que va primero.

- El premio máximo (sabiendo la clase) es +0,051 sobre moléculas de Clase 2 con la correcta en la lista.
- En el LB esas moléculas son entre el 30 % y el 42 % (envíos de diagnóstico del 10-12, menos una Clase 1 estimada
  en el 16 %, no medida). Techo en el LB: **+0,015 a +0,021**.
- Un detector real recoge una parte. Con un tercio o la mitad: **+0,005 a +0,010 en el LB, por debajo del ruido
  (0,013).**

Es decir: en el mejor caso realista esto es una pieza de paquete, no una mejora que el LB pueda demostrar sola. Se
propone medirlo porque es barato (CPU, datos en disco, ningún envío) y porque es la única palanca de orden con un
techo medido por encima del ruido. Si la revisión o el usuario consideran que ni así compensa, se para aquí.

## En qué se apoya (etiquetado)

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| Premio de saber la clase | medida propia (notebook 24) | +0,051 en la Clase 2, intervalo estrecho | es un oráculo; compara rankers sin el término de ISDB |
| El peso global no sirve | medida propia en el LB (10-06) | Clase 1 al 65 %, 80 % y 90 %: 0,326, 0,333, 0,332 | plano dentro del ruido |
| Reglas a mano | medida propia de hoy | ninguna mejora las dos clases en report A | probadas sobre report A |
| Decidir "¿es correcta la mejor coincidencia de librería?" | medida propia (10-08) | modelo dedicado: acierto 0,895; 0,78 en la zona dudosa | es una decisión parecida, no la misma |
| Modelos aprendidos, en general | auditoría propia (10-08) | el local acertó el signo en 1 de 4 | es el tipo de cambio que peor predecimos |
| Reglas de promoción públicas | notebooks públicos | +0,20 en su validación, −0,002 a +0,004 en el LB | ajustadas sobre los mismos datos que report A |

Ningún artículo respalda esto. La última fila es el aviso más serio: reglas de este tipo, afinadas sobre productos
naturales conocidos, no han llegado al LB.

## Diseño

**Prudente por construcción.** El orden por defecto es la referencia de hoy. Solo se cambia al ranker de Clase 2
cuando el detector está muy seguro de que la molécula es de Clase 2. Una molécula que no se cambia queda
exactamente igual que ahora, así que el daño posible está acotado a las que se cambian.

**El detector.** Un clasificador pequeño por molécula (no por candidato) que estima la probabilidad de Clase 1 a
partir de pistas que existen igual en el test:

- la mejor coincidencia de librería, la distancia a la segunda y cuántos candidatos superan 0,5;
- para el candidato con mejor coincidencia: su parecido medio sobre sus espectros de referencia, si coincide el
  tipo de ion, y qué puesto le dan la red de huellas, los análogos y los fragmentos;
- cuántos espectros medidos tiene la molécula.

Quedan fuera a propósito el número de candidatos y la masa, que pueden diferir entre clases por cómo construimos
las validaciones y no por nada que exista en el test.

**Con qué se entrena.** Con los grupos de entrenamiento del ranker (tuning, `internal_val_np`, `class1_tims`), en
validación cruzada por molécula con los mismos pliegues del ranker. **Report A y report B no se usan ni para
entrenar el detector ni para fijar su umbral**: son los jueces.

**El umbral, fijado sin mirar a los jueces.** Sobre los grupos de entrenamiento, se elige el umbral que más
moléculas manda al ranker de Clase 2 con la condición de que ninguno de los dos grupos de Clase 1 de entrenamiento
(productos naturales públicos y aparato del test) pierda más de 0,003 respecto a la referencia. Ese umbral se
congela y se aplica una sola vez a los jueces.

**Los dos rankers.** Los de peso 0,26 y 0,8 ya entrenados, con sus puntuaciones fuera de pliegue guardadas
(`data/processed/ranker_gf/results_with_ra*`). No se entrena ningún ranker.

## Qué se compara

Pareado por molécula, ranker elegido por el detector menos el ranker de referencia (0,8):

| Juez | Qué mide | Moléculas |
|---|---|---|
| Report B como Clase 2 (B2) | ganancia | 426 |
| Report A como Clase 2 (A2) | ganancia | 243 |
| Report A como Clase 1 (A1) | daño | 250 |

Se informa además, sin decidir: el acierto del detector (en total y en la zona dudosa, coincidencia entre 0,5 y
0,8), qué parte de cada clase se cambia de ranker, qué pistas usa, y el resultado con el oráculo al lado.

## Lectura fijada antes de medir

| Resultado | Condición | Consecuencia |
|---|---|---|
| **Pasa** | B2 ≥ +0,020 y A2 ≥ +0,020, los dos con el intervalo por encima de 0, **y** A1 ≥ −0,005 con el límite inferior del intervalo ≥ −0,015 | se prepara la sonda al LB como pieza de paquete (segundo ranker y detector en el kernel; un envío) |
| **Zona gris** | las dos ganancias positivas pero alguna por debajo de +0,020, sin daño | no se construye; no cuenta como fallo |
| **Falla** | A1 < −0,005, o alguna de las dos ganancias ≤ 0 | fallo 1 de 2 de la línea |

**Corte previo, para no seguir si no hay nada:** si con el umbral congelado la ganancia de la Clase 2 en los
propios grupos de entrenamiento (en validación cruzada) es menor que +0,015, se para ahí sin mirar a los jueces: en
el LB serían menos de +0,006.

De dónde sale el +0,020: es el 40 % del premio máximo, y en el LB unos +0,006 a +0,008. Por debajo de eso ni
siquiera sirve como pieza de paquete.

**Predicción (antes de ejecutar).** Acierto del detector en torno a 0,90 en total y bastante menor en la zona
dudosa. B2 entre +0,010 y +0,030 (un tercio de sus moléculas no tiene ninguna coincidencia de librería: ahí es
fácil). A2 entre +0,005 y +0,020. A1 entre −0,010 y 0. Doy a "pasa" en torno a una posibilidad entre cuatro; lo más
probable, zona gris por A2.

## Riesgos conocidos

1. **El detector puede aprender cómo construimos las clases, no la clase.** En local, "Clase 2" significa que
   escondemos todos los espectros de la molécula; "Clase 1", que usamos como medidos los de una librería y dejamos
   los demás. Eso cambia qué hay en la librería de referencia. Comprobaciones: lista corta de pistas, importancia
   de cada una en la tabla, y el resultado repetido quitando de una en una las más sospechosas.
2. **La mezcla de clases del test es otra.** En local hay tantas moléculas de Clase 1 como de Clase 2; en el test la
   Clase 1 se estima en el 16 %. El umbral se fija por daño acotado, no por acierto, para depender menos de eso.
3. **La Clase 1 de entrenamiento no es la del test.** La del aparato del test (`class1_tims`) apenas nota el cambio
   de ranker (0,957 frente a 0,969); la de productos naturales públicos lo nota mucho (0,815 frente a 0,901). Report
   A como Clase 1 es el juez más parecido al test y el más sensible (0,596 frente a 0,833): por eso decide el daño.
4. **Report A exagera y falla con modelos aprendidos.** Por eso hacen falta los dos jueces de Clase 2 a la vez.
5. **El término de ISDB no está en la comparación.** Los rankers se comparan solos; la referencia real suma ISDB
   por fuera. Si pasa, hay que repetir la medida con ISDB antes del envío.
6. **Comprobación que solo se puede hacer en el kernel:** en el test visible todas las moléculas son de Clase 1
   (son copias de espectros de entrenamiento); el detector debe dejarlas casi todas con la referencia. Se
   comprobaría antes de cualquier envío.

## Coste

| Concepto | Estimación |
|---|---|
| GPU | 0 |
| Envíos | 0 en este paso; 1 si pasa |
| CPU local | minutos (el detector entrena en segundos; no se entrena ningún ranker) |
| Trabajo | script, tests y notebook 25: unas 3–4 h mías. Si pasa, llevarlo al kernel son otras 3–5 h |
| Tu parte | ejecutar el notebook 25 |

## Resultado (2026-10-13): parada por el corte previo, sin construir nada

La revisión independiente ejecutó el corte previo de esta hoja sobre los grupos de entrenamiento, **sin aplicar
ningún detector ni umbral a report A ni a report B** (los jueces siguen sin tocar). Volví a ejecutar su
comprobación y sale lo mismo. Sus scripts están fuera del repositorio; no se añadió código.

**El corte falla con mucha distancia.** Detector entrenado en validación cruzada con los mismos pliegues del ranker
(1.485 moléculas de Clase 2 de tuning e `internal_val_np` frente a las dos Clases 1 de entrenamiento); umbral
elegido con la regla de la hoja (ninguna Clase 1 pierde más de 0,003):

| Pistas del detector | Acierto (total / zona dudosa) | Clase 2 que se cambia | Ganancia en la Clase 2 |
|---|---|---|---|
| Las de esta hoja | 0,917 / 0,912 | 14–28 % | **+0,001 [−0,001, +0,003]** |
| Solo las de librería | 0,874 / 0,808 | 20–23 % | +0,001 |
| Todas, incluidas las descartadas | 0,948 / 0,951 | 25–32 % | +0,001 |

El listón del corte era +0,015 y el premio máximo en esos grupos, +0,054. Se recoge en torno al 2 %. Aflojando el
límite de daño a 0,005 sale +0,003, y a 0,010, +0,008.

**Por qué, y es lo que hay que recordar.** El detector acierta bien la clase, pero **el premio no está donde la
clase se adivina**:

- La mitad de las moléculas de Clase 2 que el detector reconoce con más seguridad (mejor coincidencia de librería
  ≤ 0,36) tiene solo el 9 % del premio: ahí los dos rankers ya ordenan casi igual.
- El 63 % del premio está en el 20 % de moléculas de Clase 2 que el detector toma por Clase 1: las que tienen una
  coincidencia de librería muy alta (0,87–0,93) con **otra** molécula.
- Mi predicción ("en report B un tercio no tiene coincidencia: ahí es fácil") estaba mal en el mecanismo: es fácil,
  pero no vale nada.

**Además, el detector no mejora lo que el LB ya descartó.** Con un umbral más atrevido da Clase 2 +0,015 y Clase 1
de productos naturales −0,022; bajar el peso para todas las moléculas a 0,65 da +0,018 y −0,016, y eso puntuó
0,326 frente a 0,333 en el LB. El detector ve la misma información que el ranker ya tiene, así que solo vuelve a
elegir el mismo equilibrio molécula a molécula; no añade evidencia.

**Otros hallazgos de la revisión, comprobados por ella sobre las tablas:**

- El +0,051 es correcto y se sostiene en cada grupo por separado (tuning +0,062, `internal_val_np` +0,050, report B
  +0,039), sin artefacto de comparación. Con el término de ISDB, que es como funciona la referencia real, el premio
  en A2 baja de +0,080 a +0,067.
- Entre un cuarto y un tercio del premio en los grupos de entrenamiento viene de coincidencias ≥ 0,95 con otra
  molécula, una situación que casi no existe en las cohortes parecidas al test (0 % en A2).
- Las pistas de la hoja distinguen los dos grupos de Clase 1 entre sí casi a la perfección (0,973): codifican de
  qué cohorte es la molécula, no solo su clase. Varias difieren por construcción (la red de huellas entrenó con las
  moléculas de `class1_tims`; el número de coincidencias de librería es 70 de mediana ahí y 9–13 en el resto).
- Los tres envíos con distinto peso de clase (65 %, 80 %, 90 %) se explican mejor si la Clase 1 del test es tan
  sensible como la de report A. Con esa lectura, cambiar todo al ranker de Clase 2 costaría entre −0,004 y −0,026
  en el LB; con la lectura contraria ganaría entre +0,010 y +0,032. No lo sabemos, y decide el signo.
- Error de esta hoja: "en local hay tantas moléculas de Clase 1 como de Clase 2" es falso para el detector (1.485
  frente a 3.561).

**Decisión.** No se construye. La idea de elegir entre rankers con las pistas que ya tenemos queda cerrada: no es
un fallo por la regla de los jueces (no se llegó a ellos), es el corte previo de la propia hoja. Lo que queda en
pie es el hallazgo: **el premio del orden en la Clase 2 está en moléculas con una coincidencia de librería ≥ 0,65
con otra molécula, y ninguna de nuestras señales distingue ese caso de una Clase 1**. Es la misma pared que el
modelo de "confusión con la librería" del 10-08. Seguir mejorando el orden exige información nueva sobre esa
coincidencia, no otra forma de combinar lo que hay.
