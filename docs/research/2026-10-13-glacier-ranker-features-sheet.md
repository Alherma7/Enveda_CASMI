# Hoja de experimento: GLACIER como variables del ranker (2026-10-13)

Segundo paso de la línea de simuladores reabierta el 2026-10-12 y primer paso de "mejorar el ranker", la dirección
que pidió el usuario el 2026-10-13. Contador de la línea: 0 de 2. Regla de proceso: hoja → script que guarda tablas →
notebook que ejecuta el usuario → decisión. **Estado: NO EJECUTADA. Retirada el mismo día tras la revisión
independiente que pidió el usuario (sección final): la premisa de la que parte no se sostiene. No se ha gastado GPU
ni se ha programado nada. El texto de abajo se conserva como se escribió.**

## La pregunta

Hoy GLACIER se midió sumado por fuera: orden = referencia + 0,5 · z(GLACIER), el mismo peso para todas las
moléculas. Dio +0,019 en report B no vistas, zona gris (hoja `2026-10-13-glacier-premise-sheet.md`). **¿Lo aprovecha
mejor el ranker si lo recibe como variables propias y puede aprender cuándo fiarse de él?**

Qué podría aprender que la suma por fuera no sabe:

- Fiarse más cuando no hay coincidencia de librería ni buenos análogos, y menos cuando las hay.
- Fiarse según lo destacado que quede el mejor candidato (un simulador que separa mucho al primero del segundo es
  más creíble que uno que da a todos lo mismo).
- Usar el espectro simulado a la **misma energía** que el medido, en lugar de la mezcla de tres energías.

## En qué se apoya (etiquetado)

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| GLACIER por fuera | medida propia de hoy (notebook 23) | +0,019 [+0,003, +0,035] en B2 no vistas, +0,011 en A1, sin daño en ningún corte | zona gris; report B no es del aparato del test |
| Al ranker le falta información nueva, no más ajuste | medida propia (mapa del 10-08, auditoría de 28 experimentos) | el 73 % de la subida del LB vino de señales nuevas | — |
| ISDB dentro del ranker | medida propia en el LB (10-07) | 0,353 frente a 0,359 por fuera | es el antecedente en contra. Su defecto era la cobertura (un tercio de los candidatos); GLACIER cubre el 99,6 % |
| Simuladores dentro o fuera del ranker | notebooks públicos | todos los suman por fuera | nadie publica haberlo probado dentro |
| Hay sitio para reordenar | medida propia en el LB (10-12) | 20–35 moléculas de 130 con la correcta en la lista pero no la primera: techo de +0,10 a +0,15 | es un techo |

Ningún artículo respalda una cifra para esto. Es una apuesta apoyada solo en medidas propias.

Comprobado hoy para esta hoja:

- **Unidades de la energía:** el código de `ms-pred` trata la energía como eV absolutos salvo que se le pida lo
  contrario. Lo que hicimos esta mañana era correcto; esa duda queda cerrada.
- **Energías de los espectros medidos (`[M+H]+`):** en `enveda-180` (el origen del test) son siempre 20, 40 o 60 eV,
  o las tres juntas (27 %). En report A no: también hay 35, 50 y 80. En las librerías públicas (report B, tuning)
  hay de todo y falta en el 40 % de tuning.
- **Cuántas moléculas de entrenamiento vio el simulador:** en las tablas de Clase 2, el 61 % (904 de 1.485); quedan
  581 no vistas. En la Clase 1 del aparato del test (`class1_tims`), solo 24 de 2.258.

## El riesgo principal y cómo se evita

El simulador se entrenó con espectros reales de buena parte de las moléculas públicas. Con una molécula que vio,
reproduce su espectro de memoria y la similitud de la correcta sale inflada. Si el ranker se entrena con eso,
aprende a fiarse del simulador más de lo debido, y en el test, donde las moléculas de Clase 2 no las ha visto
nadie, esa confianza falla. Es el mismo tipo de fuga que ya nos costó días con la red de huellas en septiembre.

**Regla de construcción:** en los grupos de entrenamiento de **Clase 2** cuya molécula correcta vio el simulador,
las variables de GLACIER se dejan vacías (el ranker las trata como "sin información"). En los grupos de **Clase 1**
se dejan tal cual: en el test, una molécula de Clase 1 tiene espectros públicos y el simulador pudo verla, así que
ahí la ventaja es real. Una molécula sin espectro `[M+H]+` también queda vacía, en entrenamiento y en el test.

## Qué se hace

1. **Simular en Kaggle** los candidatos de las tablas de entrenamiento del ranker que faltan: 230.183 estructuras
   (los 54.793 de report A y B ya están), solo `[M+H]+`, a 20, 40 y 60 eV. Mismo kernel de esta mañana con otra
   lista de candidatos, que va en un dataset privado nuevo.
2. **Variables** (8 por candidato), calculadas por la misma función en las tablas y en el envío:

   | Variable | Qué es |
   |---|---|
   | `gl_sim` | parecido del espectro medido con el simulado (mezcla de las tres energías) |
   | `gl_z`, `gl_rank`, `gl_gap` | ese parecido en escala común dentro de la molécula, su puesto y la distancia al mejor |
   | `glm_sim` | parecido con el simulado a la energía más cercana a la del espectro medido |
   | `glm_z`, `glm_rank` | lo mismo que arriba para `glm_sim` |
   | `gl_has_query` | si la molécula tiene algún espectro `[M+H]+` |

3. **Entrenar** el ranker con la receta de siempre (la del kernel v35) más esas variables, y medir fuera de
   pliegue: `scripts/train_ranker_gatefree.py` con una opción nueva.
4. **Notebook 24**, que ejecuta el usuario.

## Qué se compara

Pareado por molécula. Report A se lee fuera de pliegue; report B no entra en el entrenamiento.

| Brazo | Orden |
|---|---|
| Control | ranker de siempre sobre las mismas tablas. Debe reproducir A2 +0,088 y A1 −0,002 frente a la fórmula (±0,002); si no, se para |
| Referencia local | control + 0,25 · z(ISDB), la forma local del kernel v35 |
| GLACIER por fuera | referencia + 0,5 · z(GLACIER), el brazo de esta mañana |
| **GLACIER dentro (decide)** | ranker con las 8 variables + 0,25 · z(ISDB) por fuera, como la referencia |

Cortes: A1, A2 y B2, cada uno en vistas y no vistas. Deciden las no vistas de report B (246).

## Lectura fijada antes de medir

Decide "GLACIER dentro" menos la referencia local.

| Resultado | Condición | Consecuencia |
|---|---|---|
| **Pasa** | B2 no vistas ≥ +0,030 con el intervalo por encima de 0, **y** A1 (las 250) ≥ −0,005, **y** ningún corte no visto de report A con todo el intervalo por debajo de 0 | se construye la etapa de inferencia (kernel de envío con GPU) y se pregunta al LB con un envío |
| **Zona gris** | 0 < B2 no vistas < +0,030, sin daño | no mejora lo bastante a la suma por fuera; no se construye; no cuenta como fallo |
| **Falla** | B2 no vistas ≤ 0, o A1 < −0,005, o algún corte no visto de report A con todo el intervalo por debajo de 0 | fallo 1 de 2 de la línea |

De dónde sale el +0,030: con el factor 0,3–0,4 fijado esta mañana, son unos +0,010 a +0,012 en el LB, cerca del
ruido (0,013), que es lo mínimo para que un envío pueda decir algo. Y queda claramente por encima de lo que ya da
la suma por fuera (+0,019), que es lo que hay que superar para que meterlo dentro tenga sentido.

Se informa también, sin decidir: "dentro" menos "por fuera"; cuánto pesan las variables en el modelo; y el
resultado en las moléculas vistas, que debe ser menor que por fuera si la regla de construcción funciona.

**Predicción (antes de ejecutar).** B2 no vistas entre +0,015 y +0,035; A1 entre −0,005 y +0,010. Doy a "pasa"
en torno a una posibilidad entre tres. Lo que más me hace dudar: solo hay 581 moléculas de Clase 2 no vistas para
que el ranker aprenda a usar la señal, y el antecedente de ISDB dentro del ranker fue un empate o algo peor.

## Coste

| Concepto | Estimación |
|---|---|
| GPU de Kaggle | **~1 h** de las 30 semanales (690.549 espectros a los 193 por segundo medidos esta mañana; el kernel se corta solo a las 3 h) |
| CPU local | ~30 min (similitudes de 3 millones de filas y dos entrenamientos de ~4 min) |
| Envíos | 0 en este paso; 1 si pasa |
| Trabajo | exportar candidatos, variables con sus tests, opción de entrenamiento, script de comparación y notebook: unas 4–6 h mías. Si pasa, la etapa de inferencia son otras 10–15 h; el entorno sin internet ya está probado |
| Tu parte | crear el dataset privado (una orden), lanzar el kernel (una orden), ejecutar el notebook 24 |

## Qué no se hace en este paso

- No se afina el peso ni se prueban otras energías: test y `enveda-180` usan 20, 40 y 60.
- No se añade ICEBERG: los dos juntos salieron peor esta mañana.
- No se toca la red de huellas ni el resto de variables del ranker.

## Revisión independiente antes de ejecutar (2026-10-13)

A petición del usuario, dos revisiones de solo lectura sin acceso al razonamiento de esta hoja (una del diseño, otra
de la ejecución), más una lectura de los notebooks públicos que usan simuladores. Sus hallazgos principales se
comprobaron contra el código y las tablas antes de anotarlos.

### 1. La premisa no se sostiene: la ganancia de GLACIER venía de moléculas que el simulador sí conocía

Desde el 10-05 se llamaba "no vista" a toda molécula fuera de la parte de **entrenamiento** de MassSpecGym. Pero
MassSpecGym tiene además partes de validación y de prueba, y esas moléculas se contaban como no vistas. Separando
las 426 moléculas de report B (comprobado sobre `data/processed/glacier/ranker_posthoc/groups.parquet`):

| Moléculas de report B | n | GLACIER − referencia | ICEBERG − referencia |
|---|---|---|---|
| En el entrenamiento de MassSpecGym | 180 | +0,047 [+0,027, +0,067] | +0,055 |
| En su validación o prueba (contadas como "no vistas") | 82 | +0,049 [+0,023, +0,080] | +0,036 |
| **Fuera de MassSpecGym** | 164 | **+0,003 [−0,015, +0,021]** | +0,008 |

- Las de validación y prueba se comportan como las vistas. El +0,019 de "report B no vistas" (246 = 82 + 164) era
  casi todo de esas 82.
- El test se parece al tercer grupo: ninguna molécula de `enveda-180` está en MassSpecGym, y una molécula de Clase 2
  del test no tiene espectros públicos por definición.
- Explicación probable, no comprobada: los pesos públicos proceden de un flujo llamado `msg_all`, que sugiere un
  entrenamiento con todo MassSpecGym; y la parte de validación decide en todo caso cuándo se para el entrenamiento.
- Cautelas: es un corte hecho después de ver los datos y está mezclado con otra diferencia (las 82 tienen 11
  candidatos de mediana frente a 40). En las de fuera de MassSpecGym con 15 candidatos o menos sale +0,019 ± 0,016,
  y con más de 15, −0,004 ± 0,012. Solo el 66 % de las 164 tiene algún espectro `[M+H]+`.
- **Lectura corregida de hoy:** en moléculas como las del test, GLACIER sumado por fuera da en torno a +0,003, que
  es indistinguible de cero y cuadra con lo público (+0,004 a +0,007 y un nulo). Lo mismo vale para las cifras de
  ICEBERG del 10-05 y del 10-08, que usaban la misma definición.

### 2. La regla de esta hoja no podía contestar su propia pregunta

- **Contraste equivocado.** La pregunta es "dentro frente a por fuera", pero decidía "dentro menos la referencia",
  que se apunta gratis lo que ya da la suma por fuera.
- **Sin potencia.** El error típico en las 246 moléculas es 0,008. Si "dentro" fuera igual de bueno que "por
  fuera", la probabilidad de ver +0,030 era del 9–16 %, no una entre tres. Para detectar la diferencia real entre
  los dos habría que distinguir +0,011 con ese mismo error: imposible.
- **Un "pasa" no llevaba a nada.** +0,030 local son +0,009 a +0,012 en el LB, por debajo de la vara de 0,013: se
  habrían invertido 10–15 h en un envío cuya lectura esperable era "no se sabe".
- **Techo.** Eligiendo en cada molécula lo mejor entre la referencia y la suma por fuera (un "saber cuándo fiarse"
  perfecto) sale +0,033 en ese corte.

### 3. Errores de hecho de esta hoja

- **"Report B no entra en el entrenamiento" es falso.** Entra como Clase 2 y se lee fuera de pliegue
  (`scripts/train_ranker_gatefree.py`, línea 164). Las cuentas 904 / 1.485 / 581 lo excluían sin decirlo.
- **El ranker habría aprendido GLACIER casi solo de la Clase 1.** La receta del kernel v35 da a la Clase 1 el 80 %
  del peso; los grupos de Clase 2 no vistos y con espectro `[M+H]+` se quedan en torno al 6 %. Las moléculas útiles
  eran 415, no 581, y ninguna del aparato del test.
- **La regla anti-fuga tenía un defecto:** vaciar las variables solo en grupos de Clase 2 crea una combinación que
  en el test no existe y que el ranker puede usar como chivato de "esto es Clase 2". Y dejar las variables infladas
  en la Clase 1 era la dirección arriesgada: el ranker puede aprender a desconfiar de una coincidencia de librería
  que el simulador no confirma.
- **No decía si en el envío se simulan todos los candidatos o los 40 primeros.** Tenían que ser todos.

### 4. Energía emparejada y receta pública (medido hoy, exploratorio)

Los notebooks públicos emparejan la energía, solo reordenan candidatos de la misma fórmula y apagan el simulador
con coincidencia fuerte de librería; ninguno lo mete dentro del ranker. Con nuestros espectros ya simulados, cada
una de esas restricciones **empeora** frente a la variante de esta mañana (report B "no vistas": mezcla de energías
+0,019; emparejada +0,010; misma fórmula +0,010; las dos +0,004). Las tres variables `glm_*` se quedan sin apoyo.
Cautela: en report A y B muchos espectros no están a 20, 40 o 60 eV.

### 5. Decisión

**No se ejecuta.** No hay señal que meter en el ranker: en las moléculas que se parecen al test el simulador no
aporta nada medible, ni por fuera ni, previsiblemente, por dentro. La línea de simuladores queda aparcada sin
construir nada, con el contador en 0 de 2 (no se llegó a medir un fallo por regla; lo que falló fue la premisa).
A partir de ahora "no vista" significa fuera de MassSpecGym en cualquiera de sus partes.

## Resultado

No ejecutada.
