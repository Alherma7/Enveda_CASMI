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
