# Hoja de experimento: simulador de espectros ICEBERG sobre todos los candidatos (2026-10-05)

Pendiente de decisión del usuario. Regla de proceso (decision log, sección 1, "Rumbo desde 2026-10-04"): hoja →
script que guarda tablas → notebook que ejecuta el usuario → decisión. Nada de GPU ni de envíos sin visto bueno.

## Por qué ahora

Los notebooks 09–12 concluyen lo mismo por cuatro caminos: nos falta una **señal de ordenación nueva**. Cuando la
respuesta correcta no queda primera, FPNet solo la prefería en el 25 % de los fallos de report A y el 6 % de
report B (notebook 11); traer más candidatos vale milésimas porque no sabemos ordenarlos (notebook 12).

Un **simulador de espectros** toma la estructura de un candidato y predice el espectro que daría en el aparato. Si
el espectro medido se parece al simulado, ese candidato sube. Es evidencia que depende de **cómo están conectados
los átomos**, que es justo lo que distingue a candidatos del mismo peso.

Ya usamos una versión antigua de esta idea (ISDB, simulado con el programa CFM-ID), con dos límites:

- **Cobertura:** solo el 36 % (report A) y el 33 % (report B) de los candidatos tienen espectro simulado. La
  respuesta correcta lo tiene en el 81 % de report A y en el 43 % de report B (notebook 10).
- **Calidad:** CFM-ID es un simulador de 2021; ICEBERG 2 (2025) es de otra generación.

Con esas limitaciones ISDB ya aporta 0.043 a la Clase 2 en report A y 0.008 en report B (notebook 11, apartado 1).

## Base (qué evidencia hay y de quién)

Detalle y fuentes en `RESOURCES.md`, "Literature review before choosing the next line".

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| ICEBERG 2 acierta el 1.º entre miles de candidatos de PubChem | artículo (bioRxiv 2025) | 25 % → 40 % | medido en datos NIST; cifras de autor |
| ICEBERG como puntuador, evaluación corregida | auditoría (arXiv 2606.19624, leída en el original) | 36 % al 1.º, 61 % entre 5, 79 % entre 20 | con la fórmula conocida; otro tipo de moléculas |
| Entrenar la red de huellas con espectros de ICEBERG | misma auditoría | 54 % al 1.º, 65 % entre 5 | la comparación con "sin simulados" (9.6 %) no es limpia: es otra versión de la red |
| Simulador como señal en esta competición | notebooks públicos | +0.007 al doblar su peso; +0.012 junto con PubChem | por debajo del ruido de un envío (0.013) |
| Fragmentación como señal en esta competición | foro ("Lessons from ~30 submissions") | ganancias reales, pero las menores de 0.03 no se ven en el LB | — |
| Nuestro ISDB | medida propia | +0.021 report A, +0.0065 report B, +0.010 LB | dentro del ruido del LB |
| FPNet entrenada con ISDB | medida propia (notebook 10) | +0.0004 | simulador peor y mezcla opuesta: 6 % simulado frente al 92 % de la auditoría |

**Lectura honesta:** como señal de puntuación, lo documentado en esta competición no llega a +0.02. Lo que podría
superarlo es (a) pasar de cubrir un tercio de los candidatos a cubrirlos todos con un simulador mejor, y (b) usar
esos mismos espectros para entrenar FPNet. Ninguna de las dos está medida aquí. Por eso el primer paso es una
comprobación barata y no una construcción.

## Licencia y viabilidad

- Código `coleygroup/ms-pred`, licencia MIT. Pesos de ICEBERG entrenados con **MassSpecGym** (datos abiertos):
  públicos y **ya aprobados por el organizador** (hilos del 27 y 30 de septiembre). Los entrenados con NIST
  supondrían descalificación: no se tocan.
- Necesita la librería DGL, que no pudimos instalar en Windows (30 de septiembre). Un kernel de Kaggle es Linux.
- En el kernel de envío no hace falta ejecutar el simulador: los espectros se simulan antes y se suben como dataset,
  igual que ISDB. El código de comparación (`src/simlib.py`) ya existe.

## Paso 1 — Premisa barata (lo único que se pide aprobar ahora)

**Pregunta:** con espectros de ICEBERG para **todos** los candidatos de report A y report B, ¿ordena mejor que con
ISDB?

**Qué se hace:**

1. Kernel de Kaggle con GPU: instalar `ms-pred`, cargar los pesos de MassSpecGym, simular los candidatos de las dos
   cohortes (unas 60,000 estructuras distintas como máximo: 250 moléculas × ~86 candidatos y 483 × ~79) en modo
   positivo y negativo y a 3 energías de colisión. Antes, una prueba de 1,000 estructuras para medir la velocidad
   real en la GPU de Kaggle.
2. Descargar los espectros y construir con ellos una librería simulada con el mismo formato que ISDB.
3. Script local que guarda tablas, con las redes R1+R2 antiguas (las nuevas ya han visto las cohortes) y **el mismo
   peso que ISDB (u = 8), sin afinar nada**. Tres configuraciones: referencia (con ISDB), ICEBERG en lugar de ISDB,
   e ISDB + ICEBERG.
4. Notebook 13, que ejecutas tú, con esas tablas.

**Qué se mide:**

- Delta frente a la referencia en report A (mezcla, Clase 2, Clase 1) y report B, con IC.
- **La prueba de que es información nueva:** en los fallos de Clase 2, en qué porcentaje ICEBERG por sí solo pone a
  la correcta por delante del candidato ganador. FPNet lo hace en el 25 % (A) y el 6 % (B).
- Posición de la correcta usando solo ICEBERG, para comparar con las cifras de la auditoría.
- **Control de fuga:** ICEBERG se entrenó con MassSpecGym, que reúne librerías públicas. Las moléculas de report B
  vienen de librerías públicas, así que el simulador puede haber visto el espectro real de algunas; en el test eso
  no ocurre con las de Clase 2. Se cruzan las moléculas de las dos cohortes con la lista de MassSpecGym y se informa
  de todo **por separado para las que el simulador vio y las que no**. Solo cuentan las que no vio.

**Reglas fijadas antes de ver nada:**

1. La premisa pasa si, en las moléculas que el simulador no vio, alguna de las dos configuraciones con ICEBERG da
   report A mezcla ≥ +0.02 con IC > 0 **y** report B > 0 con IC > 0, con u = 8 y sin afinar. Es el mismo listón que
   se aplicó a ISDB.
2. Además la Clase 1 de report A no puede bajar más de 0.005.
3. Si quedan menos de 100 moléculas no vistas en una cohorte, esa cohorte no decide y se dice.
4. Si no pasa, la línea se anota como fallo 1 de 2 y **no** se pasa al paso 2a. El 2b (entrenar FPNet con los
   espectros simulados) es otra pregunta y se decidiría aparte, con su propia hoja.
5. No se prueba ningún otro peso antes de decidir. Si después se quiere explorar, queda marcado como exploratorio.

**Enmienda del 2026-10-05, antes de simular nada (decidida por el usuario):**

Al cruzar las cohortes con MassSpecGym (`data/processed/iceberg/massspecgym_folds.csv`): de las 250 moléculas de
report A, el simulador entrenó con el espectro real de 214 (quedan 36 no vistas: 15 ausentes, 11 de validación y
10 de test de MassSpecGym); de las 500 de report B entrenó con 209 (quedan 291; al medir resultaron 274 evaluables,
ver "Resultado del paso 1"). Por la regla 3, report A no decide.
Como report B decide en solitario, se sube su listón:

- **La premisa pasa si, en las moléculas no vistas de report B, alguna de las dos configuraciones con ICEBERG da
  ≥ +0.02 con IC > 0** (u = 8, sin afinar). Report A queda como información: sus 36 no vistas y la comprobación de
  la Clase 1 (regla 2), que sigue valiendo con todas sus moléculas porque en el test una molécula de Clase 1 también
  tiene espectro público.
- **Envío de sondeo aunque no pase:** el usuario considera que, con un termómetro local tan limitado, merece la pena
  gastar un envío para ver el efecto en el LB aunque el delta local no llegue al listón. Condiciones: (a) que no dañe
  en local (delta ≥ 0 en report B no vistas y Clase 1 ≥ −0.005); (b) que simular todo el pool quepa en la cuota de
  GPU (se decide con la cifra de velocidad); (c) listón de adopción en el LB el de siempre: ≥ referencia (0.336).
  Un envío así es informativo; por sí solo no reabre la línea si queda dentro del ruido.

**Coste del paso 1:**

- GPU de Kaggle: entre 2 y 7 horas (60,000 estructuras × 2 modos × 3 energías ≈ 360,000 espectros; ICEBERG da
  46 espectros por segundo en una GPU mayor que la de Kaggle; la prueba de 1,000 estructuras afina la cifra antes de
  lanzar el resto). De las 30 horas semanales.
- Trabajo: 4–6 horas (kernel, librería, script, notebook). Envíos: 0.
- Riesgo principal: que `ms-pred` no instale en el kernel. Se ve en los primeros 15 minutos; alternativa: FIORA
  (licencia MIT, sin DGL), que habría que consultar antes al organizador.

## Resultado del paso 1 (2026-10-05)

Notebook `notebooks/13_iceberg_premise.ipynb`, ejecutado por el usuario. Tablas:
`data/processed/iceberg/report_rows_{A,B}.parquet`.

- **Simulación:** 327,372 espectros (99.6 %; el resto, moléculas con carga), 1.5 horas de reloj en T4 × 2
  (60.5 espectros por segundo). Candidatos con espectro simulado: ISDB 33–36 %, ICEBERG 98–99 %.
- **Corrección de recuento:** las no vistas de report B son **274**, no 291: 17 de las 500 moléculas de la cohorte
  no tienen filas en el informe (report B evalúa 483). La regla no cambia.
- **Report B no vistas (decide):** ICEBERG +0.005 [−0.005, +0.014]; ISDB + ICEBERG +0.010 [−0.001, +0.022].
  **No llega a +0.02 con IC > 0 → la premisa no pasa. Fallo 1 de 2.**
- **Report B vistas (informativo):** +0.019 [+0.011, +0.028] y +0.020 [+0.012, +0.029]. La ventaja de haber visto
  el espectro real es de verdad y explica la mitad del delta del total de report B (+0.011 y +0.014).
- **Report A:** Clase 1 (todas) −0.004 y −0.003, cumple la regla 2. Mezcla en las 36 no vistas (no decide):
  −0.033 [−0.076, +0.001] y −0.003 [−0.025, +0.016]. Mezcla en todas: −0.0001 y +0.008, IC con el 0.
- **Por qué tan poco:** ICEBERG solo ordena como dice la literatura (correcta 1.ª 29.7 %, entre 5 58.9 %, entre 20
  80.3 % en report B no vistas; auditoría 36/61/79), pero en los casos en que la referencia falla prefiere la
  correcta al ganador el 52 % de las veces (azar = 50 %). Las cifras de FPNet, análogos e ISDB de esa tabla no son
  comparables: son las señales que eligieron al ganador equivocado.
- **Envío de sondeo:** la condición (a) se cumple en las dos configuraciones. Condición (b): todo el pool son unos
  4.4 millones de espectros, unas 20 horas de GPU de las 30 semanales. **Decisión del usuario (2026-10-05): no se
  envía.** El mejor caso local es +0.010 y no compensa dos tercios de la cuota semanal.
- **Paso 2a:** no se abre por esta vía. **Paso 2b** (FPNet entrenada con simulados): no decidido por este resultado;
  necesita hoja propia.

## Paso 2 — Solo si el paso 1 pasa (hoja propia; aquí solo el esbozo)

- **2a. Señal para el envío:** simular todo el pool (~740,000 estructuras; unos 4 millones de espectros). Con
  ICEBERG son demasiadas horas para la cuota; haría falta GLACIER (8 veces más rápido, mismo repositorio; falta
  confirmar que sus pesos de MassSpecGym son públicos) o repartirlo en dos semanas. Envío con el listón de siempre:
  se adopta si LB ≥ la referencia (0.336).
- **2b. FPNet entrenada con espectros simulados**, con mayoría de simulados como en la auditoría. Unas 5.5 horas de
  GPU por entrenamiento de R1 + R2. Se mide en local con las dos cohortes antes de enviar.

## Qué necesito de ti

- Visto bueno para el paso 1 y sus horas de GPU.
- Los pesos de ICEBERG están en un enlace de Dropbox del repositorio. Los subiré como dataset privado de Kaggle
  desde tu cuenta (te pediré permiso y te daré el enlace). Si la descarga automática falla, te pediré que los bajes
  tú a mano; te indicaré el enlace exacto.

## Recomendación

Hacer el paso 1 tal cual. Es barato, no gasta envíos, tiene regla fijada y responde a la pregunta que importa:
si un simulador moderno acierta donde nuestras señales fallan. Si no pasa, sabremos que la vía del simulador como
señal está agotada con un coste de pocas horas, y quedará por decidir si 2b merece una prueba por separado.
