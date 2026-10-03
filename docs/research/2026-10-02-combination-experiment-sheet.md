# Hoja de experimento: cómo combina la fórmula sus señales (2026-10-02)

Pendiente de revisión del usuario (2026-10-03). Regla de proceso (decision log 1b-C): hoja antes de cualquier cosa de
más de 1 h, cómputo solo en cambios que report A sabe medir, máximo 2 fallos por línea.

## Por qué ahora

FPNet v2 (decision log 1c, "Intento 1") dejó una observación nueva:

- La red v2 es **mejor**: validación interna +0.019 hardneg con la función de inferencia de report A; FPNet sola en
  las 250 moléculas de report A, R1+R2v2 0.513 vs R1+R2 0.501, gana en los 5 sorteos (revisión Opus, logs
  verificados).
- Dentro de la fórmula esa mejora **desaparece**: report A mezcla −0.007 [−0.016, +0.003]; LB 0.315 vs 0.330.
- El barrido de v no lo arregla: v2 − control al mismo v cambia de signo (v 2 +0.003, v 4 −0.007, v 8 +0.002,
  v 1000 +0.007). v = 4 sigue siendo el óptimo del control (mezcla 0.570; v 1000 0.501; v 0 0.511).

Pregunta: ¿la fórmula `lib + 16·analog + 4·z(FPNet) + 8·ISDB` (con compuerta de librería ≥ 0.8) desperdicia
información que las señales ya tienen? Si es así, cualquier mejora futura de FPNet (incluido DreaMS) también se
diluiría, y arreglar la combinación es previo a seguir mejorando la red.

## Palanca

La fórmula usa pesos fijos para todas las moléculas. `z(FPNet)` se estandariza dentro de la ventana de cada molécula
(`channel2.standardize`), así que pesa lo mismo cuando la red está segura (un candidato muy destacado) que cuando duda
(muchos candidatos empatados). Candidatos a cambio, de 1-2 parámetros cada uno (no un modelo aprendido):

1. **Peso de FPNet según su confianza**: v mayor cuando el margen top-1/top-2 de FPNet es grande, menor cuando no.
2. **Fusión por puestos** (sumar rangos en vez de puntuaciones), que no depende de la escala de cada señal.
3. **Análogos acotados**: w = 16 es el peso mayor; ver si en las moléculas donde v2 mejoraba a FPNet es el término de
   análogos el que la tapa.

## Ganancia esperada (con prueba) — débil, por eso el primer paso es un techo

- En contra: la línea "rankers sobre la fórmula" está **cerrada** (decision log 1b: 0.247-0.316 en LB, toda su
  ganancia era la regla de librería). Esto se diferencia en que no aprende nada de la librería, no toca la compuerta y
  tiene 1-2 parámetros; aun así, report A sobrevalora lo que se ajusta en él.
- En contra: la ganancia de la red v2 era +0.012 con FPNet sola; aunque se transfiriera entera, queda por debajo del
  ruido del LB (~0.013).
- A favor: hay margen real de ordenación (decision log 1b: la verdad está en los puestos 2-5 en el 30-43 % de los
  grupos de Clase 2), y hoy no sabemos cuánto de ese margen se pierde en la combinación y cuánto falta en las señales.
- Estimación honesta: 0 a +0.02 en report A. Sin base para esperar más hasta medir el techo.

## Premisa barata a comprobar primero (sin cómputo nuevo de modelos)

**Techo con oráculo**: en report A (mismos sorteos y filas guardadas en `data/processed/bench/`,
`v_sweep_rows.parquet`), elegir para cada molécula el mejor v de la rejilla. Esto da el máximo que podría sacar
cualquier regla que solo reparta el peso de FPNet.

- Si el techo es < +0.02 sobre la fórmula enviada → **cerrar la línea sin construir nada** (las señales, no su
  combinación, son el límite).
- Si es ≥ +0.02 → diagnóstico (paso 2) para ver qué molécula pierde y por qué término.

Coste: ~15 min; las filas por molécula, sorteo y v ya existen.

## Diseño si el techo lo permite

1. **Diagnóstico (~1-2 h CPU local, 0 GPU):** en las moléculas donde FPNet sola mejora con v2 pero la fórmula no,
   qué término (análogos, ISDB, librería) decide el top-1. Tabla por término.
2. **Una sola regla** (de las 3 de arriba) elegida por el diagnóstico, con sus 1-2 parámetros fijados en report A A2
   y comprobados en report B (otra cohorte) para no ajustar al ruido de A.
3. **Regla pre-registrada:** enviar solo si report A mezcla ≥ +0.02 con IC > 0 **y** report B > 0 con IC > 0;
   adopción en LB con el mismo listón que v22/v23 (no empeorar la referencia 0.330).
4. Máximo 2 fallos; si falla, esta línea se cierra y FPNet/DreaMS se reevalúan sabiendo que la combinación no limita.

## Coste

- Trabajo: techo 15 min; diagnóstico + regla + reports ~3-4 h. GPU: 0. Envíos: como mucho 1.

## Otra pregunta barata, independiente (1 envío, 0 cómputo)

Los dos envíos con pesos de semilla 1 han quedado por debajo de su referencia (bag4 0.310, r1s1_r2v2 0.315). Enviar
el control exacto de report A (R1 s1 + R2 s1, + ISDB pos+neg) separaría "v2 peor" de "semilla 1 peor". Solo
informativo; nada se adopta por él. Útil si sobra un envío algún día.

## Recomendación

Hacer solo el techo con oráculo (15 min) y decidir con ese número. Si sale < +0.02, cerrar la línea en el decision
log y pasar a otra cosa; no construir nada antes.

## Resultado (2026-10-03)

Scripts: `data/processed/bench/v_sweep.py` (filas ya guardadas), `scripts/dump_combination_components.py` (vuelca por
molécula y sorteo las piezas de la fórmula de referencia v23: R1+R2, ISDB positivo + negativo) y
`scripts/combination_rules.py`. Referencia local: A2 0.5495, A1 0.8322, mezcla 0.5975; B2 0.3698.

**1. Techo con oráculo (paso previo):** eligiendo el mejor v por molécula, mezcla +0.082 (control) → supera el umbral
de +0.02, se pasa al diagnóstico. El mismo techo para w da +0.073 y para u +0.075. Es un techo con trampa (usa la
respuesta): mide cuánto se mueve el orden al tocar un peso, no cuánto se puede ganar.

**2. Diagnóstico (Clase 2, la verdad no queda primera):** término que más aporta a la ventaja del candidato ganador:

| | report A (749 casos) | report B (1,302 casos) |
|---|---|---|
| FPNet | 250 | 888 |
| análogos | 286 | 167 |
| compuerta de librería (un candidato equivocado con lib ≥ 0.8) | 164 | 215 |
| librería sin compuerta / ISDB | 29 / 20 | 15 / 17 |

Cuando la verdad pierde, FPNet prefiere a la verdad frente al ganador solo en el 25 % (A) / 6 % (B) de los casos, y
los análogos en el 26 % / 39 %. Es decir: casi siempre las señales mismas señalan al candidato equivocado; no es que
la fórmula tape una señal que acierta.

**3. Reglas de combinación (delta de mezcla frente a la referencia, IC 95 % pareado):**

| Regla | report A | report B |
|---|---|---|
| peso de FPNet según su dispersión (`v·sd`) | +0.008 [+0.000, +0.016] | −0.008 [−0.017, +0.001] |
| peso de FPNet según el margen top-1/top-2 | −0.021 [−0.034, −0.008] | −0.002 |
| peso de análogos según la similitud del mejor análogo | −0.003 | +0.000 |
| análogos estandarizados (z) | −0.001 a −0.021 | +0.008 a −0.007 |
| fusión por puestos (k = 10) | **+0.034 [+0.014, +0.055]** | **−0.016 [−0.031, −0.000]** |

Ninguna regla pasa en las dos cohortes. La fusión por puestos gana en A y pierde en B (en A, A1 −0.016). **La línea
"cambiar la forma de combinar" queda cerrada**: el límite son las señales.

**4. Lo único que se sostiene: más peso al término ISDB.** Rejilla conjunta v ∈ {2, 3, 4}, w ∈ {16, 24, 32},
u ∈ {8, 12, 16, 24, 32} (45 combinaciones, las mismas piezas):

| v, w, u | report A mezcla | report B |
|---|---|---|
| 4, 16, 16 (solo u) | +0.022 [+0.013, +0.033] | +0.004 [−0.001, +0.009] |
| 4, 24, 16 | +0.027 [+0.016, +0.039] | +0.006 [+0.000, +0.012] |
| 3, 16, 16 | +0.028 [+0.017, +0.041] | +0.006 [+0.001, +0.012] |
| 4, 32, 16 | +0.022 [+0.010, +0.035] | +0.010 [+0.002, +0.019] |
| 4, 24, 24 (máximo de A) | +0.037 [+0.024, +0.051] | +0.005 [−0.002, +0.012] |

Todo el vecindario con u ≥ 12 es positivo en A (IC > 0) y positivo en B (IC rozando 0). Cuatro combinaciones cumplen
la regla pre-registrada (A ≥ +0.02 con IC > 0 y B > 0 con IC > 0), pero se han mirado 45: en B el margen es mínimo y
no descarta el azar. B ve poco el efecto por la misma razón que con el ISDB negativo (cobertura de la verdad ~43 %
frente a ~81 % en A).

**Propuesta (pendiente de decisión del usuario): una sonda de LB** con v = 4, w = 24, u = 16 (cambia dos pesos, deja
FPNet igual; vecinos en la misma dirección). Esperado: +0.005 a +0.02 sobre 0.330, es decir, en el borde del ruido de
un envío (~0.013). Listón: el mismo que v22/v23 (se adopta si LB ≥ 0.330).

**Resultado de la sonda (2026-10-03): LB 0.327** (kernel v25, ref 56799857; v = 4, w = 24, u = 16) < 0.330 → **no se
adopta**; el kernel vuelve a w = 16, u = 8. −0.003 frente a v23 es ruido de un envío (~0.013), pero la ganancia local
(report A +0.027, report B +0.006) no aparece en el LB. Otra vez report A sobrevalora un cambio de pesos ajustado
sobre él. La línea "combinación / pesos de la fórmula" queda cerrada.
