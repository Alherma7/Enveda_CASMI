# Hoja de experimento: entrenar el ranker sin el grupo `class1_tims` (2026-10-13)

Línea "mejorar el ranker". Sale de la segunda revisión independiente del 2026-10-13 (registro de decisiones, punto
17). Aprobada por el usuario ("sí, sigue"). **Estado: ejecutada el 2026-10-13. PASA (sección "Resultado").**

## La pregunta

El ranker se entrena con cinco grupos de moléculas. Uno de ellos, `class1_tims` (Clase 1 con espectros de
`enveda-180`), lleva el **47,6 % del peso total** con la receta actual (comprobado) y tiene una particularidad: la
red de huellas se entrenó con esos mismos espectros, a propósito (comentario del constructor de tablas). Ahí la red
acierta casi sola. En el test no puede pasar, porque los espectros son mediciones nuevas.

**¿Ordena mejor el ranker si se entrena sin ese grupo?**

## En qué se apoya (etiquetado)

- *Medida exploratoria de la revisión independiente* (configuración ligera, 2 semillas, no repetida): al quitarlo,
  Clase 2 +0,005 a +0,010, A2 +0,006 a +0,018, A1 +0,007 a +0,024; ningún corte fiable peor que −0,001.
- *Medida propia (cuaderno 24):* ese grupo casi no cambia con el peso entre clases (0,957 frente a 0,969), señal de
  que el ranker aprende poco de él sobre la decisión difícil.
- *Medida propia (esta mañana):* incluso moléculas de `enveda-180` que la red no vio son fáciles (cohorte E: 0,938).
  Así que la facilidad no es solo fuga: ese origen es homogéneo. En los dos casos, no se parece al test.
- Ningún artículo ni notebook público.

## Qué se compara

- **Control:** la receta de la referencia, ya guardada (`results_with_ra_ctrl_rb`; es determinista).
- **Sin `class1_tims`, peso de Clase 1 = 0,615 (decide).** Ese valor deja entre la Clase 1 fiable y la Clase 2 la
  misma proporción de peso que tienen hoy (0,324 frente a 0,200); lo único que cambia es que desaparece el grupo.
- Sin `class1_tims` con 0,45 y 0,8: solo para ver la forma.

Todo fuera de pliegue, pareado por molécula. Report A y report B con el término de ISDB (la forma de la referencia);
los grupos de entrenamiento, con el ranker solo.

## Lectura fijada antes de medir

| Resultado | Condición | Consecuencia |
|---|---|---|
| **Pasa** | Clase 2 de entrenamiento (1.911 moléculas) ≥ +0,005 con el intervalo por encima de 0, **y** ni A1 ni la Clase 1 de productos naturales (`class1_np`) por debajo de −0,005 | entra en el paquete junto al comparador; el ranker final se reentrena así |
| **Zona gris** | sin daño, pero Clase 2 por debajo de +0,005 | no se cambia nada |
| **Falla** | A1 o `class1_np` por debajo de −0,005 | fallo de esta idea; no se cambia nada |

`class1_tims` bajará (hacia 0,88, lo que da la fórmula): se informa y no decide, porque es justo el grupo que se
quita. El test visible, que son copias de `enveda-180`, bajaría igual; no puntúa.

**Qué valdría.** +0,005 a +0,010 en local son +0,002 a +0,004 en el LB: solo como parte de un paquete. No cuesta
nada en la inferencia (es el mismo ranker, entrenado con otros datos).

**Riesgo que el local no puede medir.** En el test, las moléculas de Clase 1 tienen espectros públicos de otros
aparatos con los que la red sí entrenó: está "algo expuesta". En nuestros grupos fiables no lo está nada, y en
`class1_tims` lo está del todo. Ese grupo es el único que enseña al ranker cómo se ve la red cuando conoce la
molécula. Si eso importa en el test, quitarlo puede dañar, y solo el LB lo diría.

**Predicción (antes de ejecutar).** Clase 2 entre +0,003 y +0,010; A2 entre +0,005 y +0,020; A1 entre 0 y +0,020.
Doy a "pasa" una posibilidad entre dos.

## Coste

Tres entrenamientos de unos 5 minutos de CPU. Sin GPU, sin envíos.

## Resultado (2026-10-13): PASA

Tres entrenamientos con la configuración completa de la referencia (2 minutos cada uno), fuera de pliegue.
`scripts/ranker_notims_compare.py` → `data/processed/ranker_gfi/notims/summary.csv`; notebook
`26_ranker_without_tims`, pendiente de que lo ejecute el usuario.

**Lo que decide** (sin `class1_tims`, peso 0,615, menos la referencia):

| Corte | Diferencia | Condición |
|---|---|---|
| Clase 2 de entrenamiento (1.911) | **+0,0089 [+0,003, +0,015]** | ≥ +0,005 con intervalo > 0: cumple |
| Clase 1 de productos naturales (1.303) | −0,0013 [−0,006, +0,004] | ≥ −0,005: cumple |
| A1 (250) | +0,0136 [−0,003, +0,031] | ≥ −0,005: cumple |
| A2 (243) | +0,0086 [−0,007, +0,025] | informa |
| B2 (426) | +0,0065 [−0,005, +0,018] | informa |

**Por la regla fijada antes de medir, pasa.** La predicción acertó los tres rangos (Clase 2 +0,003 a +0,010; A2
+0,005 a +0,020; A1 0 a +0,020).

**No es otro punto del mismo intercambio.** Los otros dos pesos sin el grupo sí lo son (0,45: Clase 2 +0,022 y A1
−0,020; 0,8: Clase 2 −0,023 y A1 +0,045). Y sin quitar el grupo, ganar +0,017 en la Clase 2 bajando el peso a 0,65
cuesta −0,016 en la Clase 1 de productos naturales y −0,048 en A1 (cuaderno 24). Quitarlo con 0,615 da +0,009 en la
Clase 2 sin pagar en ninguna Clase 1. Es la única de las medidas de hoy que mejora las dos clases a la vez.

**Lo que no dice.**

- Los tres cortes de report A y B van en el mismo sentido, pero sus intervalos incluyen el 0. Lo demostrado es la
  Clase 2 de entrenamiento, que incluye a report B.
- En el LB serían del orden de +0,003: una pieza de paquete, no una mejora visible sola.
- El riesgo anotado arriba sigue sin medir: `class1_tims` era el único grupo donde el ranker veía a la red de
  huellas "conociendo" la molécula, que es parcialmente lo que pasa con la Clase 1 del test. Solo el LB lo dirá.
- El test visible (copias de `enveda-180`) bajará con este ranker; no puntúa, pero conviene saberlo al mirar el
  kernel.

**Decisión.** Entra en el paquete. Para enviarlo hay que entrenar la bolsa final con esta receta (un entrenamiento
con `--final-bag`, minutos de CPU) y subirla al dataset de rankers. No se hace hasta decidir el paquete con el
usuario.

## Envío al LB (2026-10-16)

Kernel v42 = v35 con `RANKER = NOTIMS_BAG` (bolsa final `ranker_gf_ra_notims_0.615_s0..4`, dataset
`alherma7/casmi2026-ranker`). **LB 0.363** frente a 0.359 de la v35; regla fijada antes: adoptar si ≥ 0.359.
**ADOPTADO: nueva referencia v42, LB 0.363.** La predicción era 0.359-0.365. +0.004 es media molécula del LB:
cuadra con lo previsto, pero no lo demuestra por sí solo.
