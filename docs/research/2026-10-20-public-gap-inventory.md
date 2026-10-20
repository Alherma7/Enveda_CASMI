# Inventario: piezas del pipeline público de 0,456 frente a las nuestras (2026-10-20)

Pedido por el usuario tras cerrar hoy la popularidad en el canal PubChem (P1 0,014) y la premisa de cobertura
(np-examples 99,6 % en COCONUT). Solo lectura: escalera pública
(`discussion/SOLUTIONS/2026-10-20/casmi26-13-steps-to-0-456-what-each-one-added.ipynb`) cruzada con
`docs/decision-log.md`. Nota: el decision-log, puntos 19–20 (2026-10-13), ya hizo este balance; esto lo actualiza
con lo medido del 14 al 20.

| Pieza pública | Escalera (LB) | Nuestro estado | Fuente |
|---|---|---|---|
| Motor 1: pool COCONUT + train, red de huellas, ranker LightGBM | 0,354 | **Tenemos** (ranker sin compuerta v35, sin `class1_tims` v42) | decision-log 18 |
| Generación moderada de candidatos | +0,004 | Cerrada: sin evidencia; FRIGID 0/97 | decision-log 19d; hoja FRIGID 10-16 |
| Canal solo-PubChem con compuerta | (en v3) | **Tenemos** (v29) | decision-log 4d |
| ICEBERG | +0,004 | Aparcado: +0,008 en moléculas de verdad no vistas | decision-log 12 |
| GLACIER (+ solo `[M+H]+`, + N1A) | +0,011 / +0,000 | Aparcado: +0,003 [−0,015, +0,021] en no vistas | decision-log 10, 12 |
| Segundo banco de huellas | +0,003 | **Equivalente** (vistas R1+R2 promediadas) | decision-log 1 |
| Popularidad en el pool | (en +0,056) | **Tenemos** (v43, +0,006) | hoja 10-17 |
| Popularidad en el canal PubChem | +0,004 | Cerrada hoy (P1 0,014 < 0,024) | hoja 10-20 |
| Limpieza por identidad de la métrica / cola segura | (en +0,056) | **Tenemos** (`METRIC_DEDUP`, ~+0,001) | progreso 10-18 |
| MetFrag-lite donde no hay simulador | +0,001 | Parecido probado: ranker de fragmentación +0,012 local, parado por regla | decision-log tabla 09-30 |
| ChEBI / LIPID MAPS / PubChemLite como candidatos | +0,005 / +0,004 | Cerrada: verdades tipo test fuera de COCONUT 0,4 % | hojas 10-02 y 10-20 |
| **Segundo motor independiente + fusión por puestos + E2R2** | dentro de +0,056, sin desglose; E2R2 +0,005 | **Lo único no probado de verdad.** Nuestro "segundo motor" sin librería fusionado dio nulo porque no era independiente; uno independiente necesita otro codificador y otra evidencia | decision-log 4, 17a, 17f |

## Lectura

- Todo lo barato está probado. Lo que queda abierto es un segundo motor de verdad independiente: otra red de huellas
  o codificador entrenado por nosotros, sus propias variables y la fusión con el nuestro. Es la pieza más grande de
  la escalera, pero su parte exacta dentro del +0,056 no se conoce (paso sin ablación) y construirla son días de
  trabajo y horas de GPU.
- La estimación del 13-10 para "pipeline propio, pieza a pieza" era acabar en 0,37–0,38; estamos en 0,369.
- Decisión del usuario pendiente: consolidar v43, o apostar por el segundo motor independiente.
