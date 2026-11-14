# Por qué reentrenar con PubChemLite salió peor que no reentrenar (diagnóstico, 2026-11-14)

Diagnóstico independiente del "Resultado del paso 1" de `2026-11-13-pubchemlite-pool-sheet.md`. Solo medidas: no se
tocó código, tablas ni modelos del repositorio. Los scripts y salidas están en la carpeta temporal indicada al final.

## En simple

**No es un fallo de programación. El reentrenamiento no arregla nada y, además, cambia sin querer el reparto entre
los dos tipos de molécula.**

El ranker se entrena con dos tipos de casos mezclados:

- **clase 1**: la respuesta ya tiene un espectro en nuestra biblioteca (caso fácil, MRR ~0.90);
- **clase 2**: no lo tiene (caso difícil, MRR ~0.60).

Lo que le conviene a un tipo perjudica al otro. Hay dos mandos que mueven ese equilibrio: el peso de la clase 1
(`--c1-share 0.615`) y **cuántas rondas se entrena** (más rondas = mejor clase 2, peor clase 1).

Al añadir PubChemLite pasan tres cosas:

1. **El coste en clase 2 es real y reentrenar no lo recupera.** Las moléculas nuevas son señuelos que el ranker no
   sabe distinguir de la respuesta. A igual número de rondas, la clase 2 pierde ~0.04 con el ranker reentrenado, en
   todas las longitudes de entrenamiento probadas.
2. **Con el mismo `--c1-share`, el ranker reentrenado queda más inclinado hacia la clase 1.** Las filas de
   PubChemLite nunca tienen espectro en la biblioteca, así que en clase 1 son señuelos "regalados" que refuerzan la
   regla "si hay coincidencia de biblioteca, es la respuesta". Esa regla es la que daña a la clase 2. Por eso A1
   sube (+0.004) y A2/B2 bajan más que sin reentrenar.
3. **La parada temprana añadió ruido.** Se decide con una curva casi plana, y un pliegue paró a las 66–78 rondas.
   Efecto pequeño (~0.004 en clase 2).

Si se compensa el punto 2 (peso de clase 1 de 0.615 a 0.52), el ranker reentrenado queda **igual** que el ranker sin
reentrenar. Es decir: reentrenar ni ayuda ni perjudica de verdad; solo se había movido el equilibrio.

**Recomendación: aceptar el fallo 1 de 2.** Ninguna variante medida se acerca al umbral de B2 (−0.010).

## Qué se midió

Todas las cifras son MRR **solo del ranker** (sin popularidad ni ISDB), fuera de pliegue, con los mismos pliegues y
2 semillas, sobre las tablas completas (clase 2: 1.911 moléculas; no solo report A/B). No son directamente
comparables con la tabla de la hoja, que usa el orden v43 completo.

### 1. Comprobaciones de fallo (todas negativas)

| Hipótesis | Medida | Resultado |
|---|---|---|
| Comando distinto al de NOTIMS | `docs/handoff-claude-memory.md:31` y los dos `run.json` | Mismas opciones, mismas 38 variables, mismo `c1_share`, mismas semillas |
| Pliegues distintos | `folds.json` de ambos | Idénticos (2.573 moléculas) |
| Grupos distintos | claves (molécula, sorteo, régimen, cohorte) | 17.836 grupos, mismos y en el mismo orden; mismos pesos por régimen |
| Grupos sin respuesta o con varias | suma de etiquetas por grupo | Exactamente 1 respuesta en cada grupo, en ambas tablas |
| Etiqueta en filas nuevas | filas de PubChemLite con etiqueta 1 | 0 |
| Filas del pool perdidas o cambiadas | cruce de las 1.521.278 filas del pool entre tablas | Todas presentes; etiquetas idénticas; variables no relativas difieren en ≤ 1.6 % de las filas (diferencia Windows/Mac ya conocida) |
| Filas nuevas gemelas de la respuesta | filas nuevas con `fp_raw`, fragmentación y análogo idénticos a la respuesta | 139 filas en 9 grupos de 17.836: despreciable |
| Variable mal calculada en filas nuevas | medias y medianas de las 38 variables, filas nuevas frente a señuelos antiguos | Parecidas. Única diferencia sistemática: las 7 variables de biblioteca valen siempre 0 (correcto: no tienen espectro) |
| Reproducción | reentreno propio con la misma receta | Mismas iteraciones y mismos MRR que `results_pcl` |

No se comprobó: la popularidad (no es una variable del ranker, así que no puede explicar la caída fuera de pliegue
de 0.630 a 0.587) ni el cálculo interno de las huellas de PubChemLite (la hoja ya lo validó con 200 filas).

### 2. El ranker reentrenado es otro punto del equilibrio clase 1 / clase 2

Los modelos reentrenados puntúan peor la clase 2 y mejor la clase 1 **también en las tablas antiguas**, sin ninguna
fila de PubChemLite. El cambio está en lo que aprendió el modelo, no en las filas que puntúa.

| Tablas | Modelos | clase 1 | A1 | clase 2 | A2 | B2 |
|---|---|---|---|---|---|---|
| pool actual | NOTIMS | 0.898 | 0.849 | 0.630 | 0.637 | 0.501 |
| pool actual | reentrenados | 0.902 | 0.868 | 0.612 | 0.606 | 0.482 |
| pool ampliado | NOTIMS (paso 0) | 0.891 | 0.837 | 0.601 | 0.605 | 0.466 |
| pool ampliado | reentrenados (paso 1) | 0.897 | 0.861 | 0.587 | 0.582 | 0.457 |

Referencia: en el barrido del 2026-10-13 con el pool actual, subir el peso de clase 1 de 0.615 a 0.8 daba clase 2
0.630 → 0.598 y A1 0.849 → 0.890. El ranker reentrenado se comporta como uno entrenado con un peso de ~0.70.

Por pliegue (pool ampliado, reentrenado menos NOTIMS): la clase 2 baja en los 5 pliegues (−0.005 a −0.031) y la
clase 1 sube en los 5 (+0.003 a +0.016). No es un accidente de un pliegue.

### 3. Compensando el peso, reentrenar da lo mismo que no reentrenar

Reentrenos sobre las tablas del pool ampliado, cambiando solo una cosa cada vez:

| Variante | clase 1 | A1 | clase 2 | A2 | B2 |
|---|---|---|---|---|---|
| Sin reentrenar (paso 0) | 0.891 | 0.837 | 0.601 | 0.605 | 0.466 |
| Reentrenado, peso 0.615 (paso 1) | 0.897 | 0.861 | 0.587 | 0.582 | 0.457 |
| Reentrenado, peso 0.52 | 0.892 | 0.839 | 0.598 | 0.611 | 0.463 |
| Reentrenado, peso 0.45 | 0.885 | 0.824 | 0.602 | 0.615 | 0.468 |
| Peso 0.615, sin filas nuevas en clase 1 al entrenar | 0.893 | 0.848 | 0.594 | 0.597 | 0.464 |
| Peso 0.615, sin filas nuevas en clase 2 al entrenar | 0.893 | 0.858 | 0.591 | 0.591 | 0.464 |
| Peso 0.615, sin ninguna fila nueva al entrenar | 0.888 | 0.840 | 0.601 | 0.608 | 0.465 |

- **Peso 0.52 ≈ sin reentrenar** en las cinco columnas (diferencias de ±0.006).
- Entrenar sin ver las filas nuevas (última fila) también da lo mismo que no reentrenar. Las filas nuevas, como
  ejemplos de entrenamiento, no enseñan al ranker a rechazarlas; solo inclinan el equilibrio.
- Quitar las filas nuevas solo de una clase revierte parte del desplazamiento: contribuyen las dos.
- **B2 se queda en 0.457–0.468 en todas las variantes, frente a 0.501 con el pool actual.** Ninguna se acerca al
  umbral.

### 4. La parada temprana es ruidosa y también mueve el equilibrio

Se entrenaron los 10 modelos de pliegue a 500 rondas fijas, leyendo el resultado a distintas longitudes (media de
los 10 modelos, uno a uno, por eso las cifras son algo menores que las de arriba):

| Rondas | clase 2, pool actual | clase 2, pool ampliado | diferencia | clase 1, pool ampliado | validación combinada, pool ampliado |
|---|---|---|---|---|---|
| 50 | 0.594 | 0.558 | −0.036 | 0.902 | 0.8176 |
| 100 | 0.605 | 0.568 | −0.037 | 0.902 | 0.8210 |
| 200 | 0.628 | 0.588 | −0.040 | 0.898 | 0.8237 |
| 300 | 0.636 | 0.595 | −0.040 | 0.891 | 0.8231 |
| 500 | 0.639 | 0.601 | −0.038 | 0.886 | 0.8205 |

- La clase 2 mejora con más rondas y la clase 1 empeora, en los dos pools.
- La medida con la que se decide parar (la validación combinada, dominada por la clase 1) es casi plana entre 150 y
  300 rondas: 0.8233 a 0.8237. El punto de parada es prácticamente arbitrario. De ahí las iteraciones 66 a 349.
- El pliegue que paró a 66/78 rondas es el de mayor caída en clase 2 (−0.031). Con 200 rondas fijas la clase 2 da
  0.588 en vez de 0.585: el ruido de la parada vale ~0.004, y las 180 rondas del bag final frente a 207, ~0.002.
- **La diferencia entre pools es de ~0.04 a cualquier longitud.** Ese es el coste real de los señuelos, y no depende
  de la parada.

## Hipótesis, por orden de evidencia

1. **Desplazamiento del equilibrio hacia la clase 1 con el peso fijo en 0.615** — causa principal de "peor que sin
   reentrenar". Evidencia: secciones 2 y 3. Confianza alta.
2. **El reentrenamiento no aprende a rechazar los señuelos nuevos** — por eso no hay ganancia que compense.
   Evidencia: sección 3 (peso 0.52 y "sin ninguna fila nueva" igualan al paso 0) y sección 4 (−0.04 constante).
   Confianza alta. Contradice la expectativa de la hoja, basada en el brazo "anclado" del paso 0.
3. **Ruido de la parada temprana** — contribución menor (~0.004–0.006 en clase 2). Confianza alta en que existe,
   media en su tamaño.
4. **Fallo de código, etiquetas, grupos, pliegues o variables** — descartado por las comprobaciones de la sección 1.

Mecanismo propuesto para la hipótesis 1 (coherente con los datos, no demostrado por separado): en clase 2 la
respuesta nunca tiene coincidencia de biblioteca y antes el 27.5 % de los señuelos sí la tenía; en clase 1 es al
revés. Las filas de PubChemLite nunca la tienen: diluyen la regla útil para la clase 2 y refuerzan la útil para la
clase 1.

## Límites de este diagnóstico

- Cifras solo del ranker, no del orden v43. No se repitió el lector `pcl_pool_step0.py` (sobrescribiría
  `step1.csv`).
- Sin intervalos de confianza para las variantes de la sección 3: una sola ejecución de 2 semillas cada una. El
  ruido entre semillas no se midió; diferencias por debajo de ~0.005 no deben leerse.
- El pool actual se leyó de las tablas construidas en Windows (`ranker_gfi`), porque las del Mac solo tienen
  report A/B. Diferencia conocida de ~1 % de los grupos.
- No se cargó `train.parquet` ni se reconstruyó ninguna tabla.

## Recomendación

1. **Aceptar el fallo 1 de 2 tal como está anotado.** No hay fallo que corregir, y repetir el paso 1 con otro peso
   no pasaría el veto: en el mejor caso iguala al paso 0, que ya estaba vetado (A1 −0.006, B2 −0.024).
2. **Corregir la lectura en la hoja:** sustituir "causa sin diagnosticar" por "el reentrenamiento desplaza el
   equilibrio hacia la clase 1 y no aprende a rechazar los señuelos; a equilibrio igualado equivale a no
   reentrenar".
3. **Si se gasta el intento 2, no debe ser "reentrenar otra vez".** El coste viene de que el ranker no distingue los
   señuelos de PubChemLite, así que el segundo intento tendría que reducir cuántos entran (un subconjunto de
   PubChemLite) o darles una variable que los separe, y pasar por su propia hoja.
4. **Para cualquier reentrenamiento futuro que cambie el pool:** comparar a clase 1 igualada (o con un barrido corto
   de `--c1-share`) y con rondas fijas, no con parada temprana. Con el peso fijo y la parada actual, dos rankers
   pueden diferir en 0.015–0.03 de clase 2 solo por el punto de equilibrio.
5. Opcional y barato (~5 min, sin GPU), solo si se quiere la cifra en el orden v43: guardar los modelos de pliegue
   con peso 0.52 en un directorio aparte y pasar el lector con una salida distinta. Previsión: A2 ≈ −0.014,
   B2 ≈ −0.024, como el paso 0; veto igual.

## Ficheros

Carpeta temporal: `/private/tmp/claude-501/-Users-gustavohernandezbecerra-Projects-Enveda-CASMI/430c8703-c3d0-4ad8-bd83-685b0081e59b/scratchpad`

- `common.py`: carga de tablas y lectura fuera de pliegue, reutilizando `train_ranker_gatefree.py`.
- `s1.py`: cruce 2 × 2 de tablas y modelos (sección 2).
- `s3.py`: etiquetas, alineación de filas y distribución de variables (sección 1).
- `s4.py`: diferencias por pliegue.
- `s2.py`, `curves_pcl.csv`, `curves_base.csv`: curvas a 500 rondas fijas (sección 4).
- `s5.py`, `s5.log`: variantes de peso y de filas nuevas (sección 3).
