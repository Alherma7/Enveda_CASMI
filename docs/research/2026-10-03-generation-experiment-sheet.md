# Hoja de experimento: candidatos generados para moléculas nuevas (Clase 3) (2026-10-03)

Pendiente de revisión del usuario. Regla de proceso (decision log 1b-C): hoja antes de cualquier cosa de más de 1 h,
cómputo solo en cambios que sabemos medir, máximo 2 fallos por línea. **No está decidido construir esto**; la hoja
aporta la prueba para decidir. La premisa barata ya está ejecutada (ver "Premisa barata comprobada").

## Por qué ahora

- Se estima que el 30-40 % de las moléculas del test oculto son de **Clase 3**: productos naturales nuevos que no
  están en ninguna base de datos (ni COCONUT ni PubChem). Nuestro sistema solo puede proponer estructuras de una lista
  fija (`pool.parquet`, 726,800 estructuras), así que en todas ellas puntuamos **cero**, hagamos lo que hagamos con el
  orden.
- Las líneas que mejoran el orden están agotadas o cerradas (FPNet v2, forma de combinar, rankers). Queda preguntarse
  si se puede **ampliar el alcance**: proponer estructuras que no están en la lista.
- Los mejores pipelines públicos (motor v4 de Özer, 0.353-0.373 en LB) llevan activada la "generación"
  (`EngineCfg(generate=True)`).

## Palanca

**Generar candidatos por derivación de análogos.** Un "análogo" es una molécula conocida cuyo espectro se parece al
de la incógnita; la idea es que la incógnita sea una variante cercana de ese análogo. Se toma el análogo y se le
aplica una "edición" química pequeña (añadir o quitar un grupo de átomos: un metilo = CH2, un hidroxilo = un oxígeno,
un azúcar, un doble enlace...) de forma que la masa resultante coincida con la masa medida de la incógnita. Cada
producto es un candidato nuevo que no estaba en la lista.

### Qué hacen exactamente los pipelines públicos (leído, no copiado)

Fuentes: `data/external/ozer_v2/derive.py` y `engine.py` (local), y los ficheros de código del dataset público
`ahmedberatozer/casmi26-v4b-models` (`code/casmi/derive.py`, idéntico al v2; `code/fe_v4/derive6.py`;
`code/fe_v4/fams/derivation.py`), descargados solo para leerlos.

1. **Qué análogos**: los 6 mejores análogos espectrales con similitud ≥ 0.3 (`engine.py` L42-47 y L173-208).
2. **Qué ediciones**: una tabla de ~50 ediciones (v2) / 71 (v6.3) escritas como reglas de reacción de RDKit
   (`derive.py` L16-65): añadir/quitar hidroxilo, metilo (en O, N o C aromático), metoxilo, acetilo, malonilo, azúcares
   (hexosa, pentosa, desoxihexosa, ácido glucurónico), sulfato, prenilo, ácidos aromáticos (cumaroílo, feruloílo,
   cafeoílo, galoílo, benzoílo), ±H2 (doble enlace), oxidaciones, carboxilo, cloro, amina. Se calcula la diferencia de
   masa incógnita − análogo y solo se prueban las ediciones (solas o **encadenadas de dos en dos**) cuya masa cuadra
   (±0.004 Da); se aplican en todas las posiciones posibles. Si el análogo ya tiene la misma masa, se prueban pares
   "quitar + poner" (mover un grupo de sitio).
3. **Cuántos**: máximo 60 productos por análogo y 150 en total por molécula (`engine.py` L45-46); se descartan los que
   ya están en la lista.
4. **Cómo se ordenan**: **no tienen puestos reservados**. Entran en la misma lista que los candidatos de base de datos
   y los ordena el ranker LightGBM de 160 variables, que sabe que son generados (`is_gen`, similitud del análogo padre,
   `engine.py` L457-462) y usa además "priors de derivación" (`derivation.py`): con qué frecuencia cada edición y cada
   posición producen una molécula que existe de verdad, cuántos análogos distintos llevan al mismo producto, y el
   puesto del producto entre sus "hermanos" (misma edición en otra posición). Los puestos fijos (2, 4, 6... o
   4, 8, 12...) de los notebooks públicos son para los candidatos de **PubChem**, no para los generados.

## Ganancia esperada (con prueba) — débil

A favor:

- El techo teórico es grande: hoy 0 en ~30-40 % del test.
- Notas internas de Özer (cabecera de `derivation.py`): en su validación, la familia de variables de derivación da
  +0.07 a +0.10 en su grupo "tipo Clase 3" y +0.008 en el total. Pero su grupo Clase 3 es una **simulación** (borrar
  la verdad de la lista), justo lo que el foro dice que infla.
- El notebook de 0.373 (Gluzdov) incluye generación, pero junto con otras muchas piezas (ICEBERG/GLACIER, canal de
  PubChem, 160 variables); no hay ninguna medida pública de cuánto aporta la generación sola en el LB.

En contra:

- Foro, "Lessons from ~30 submissions": borrar la estructura verdadera de la base y preguntar si el generador la
  recupera **sobrestimó el alcance unas 3 veces** frente a moléculas realmente ausentes; y "añadir candidatos generados
  a la lista final todavía no ha dado resultado en el leaderboard, ni siquiera insertándolos solo en moléculas
  predichas como nuevas".
- Foro, "Six variants, one plateau": variante E (candidatos derivados: ±O, ±CH2, ±hexosa, +acetilo, ±2H sobre análogos
  fuertes) → LB 0.335 frente a 0.337 sin ellos. La generación "se disparó en el test oculto y aun así no ayudó".
- Notebook flexonafft (0.409): "las estructuras nuevas rara vez son alcanzadas por el generador de candidatos".
- Nuestra propia medida (abajo): con análogos de **otra** fuente, el generador acierta la estructura exacta en el
  6-11 % de los casos **como techo** (análogos elegidos mirando la respuesta).

Estimación honesta de ganancia en LB: (cuota de Clase 3 ≈ 0.35) × (alcance real, por debajo de 0.06-0.11) × (valor
del puesto en que entra, 0.1-0.3) ≈ **+0.001 a +0.005**, por debajo del ruido de un envío (~0.013), menos lo que se
pierda al desplazar candidatos correctos de base de datos.

## Premisa barata comprobada

**Pregunta:** para una molécula que de verdad no está en nuestra lista, ¿con qué frecuencia un generador sencillo
produce la estructura exacta?

**Diseño ejecutado** (`scripts/generation_premise_check.py`, 269 s, semilla fija; resultados en
`data/processed/generation/`):

- **Moléculas de prueba** (1,000 en total):
  - *ausentes*: 500 estructuras de train que no están ni en COCONUT ni en PubChem (lo más parecido que tenemos a
    Clase 3), excluyendo las que solo aparecen en las librerías de fármacos sintéticos. Hay 11,734 elegibles; el 80 %
    vienen de GNPS.
  - *ausentes sintéticas*: 200 que solo aparecen en enveda-180 / drug_plus (contraste).
  - *borradas*: 300 estructuras de COCONUT, tratadas como si no estuvieran (la simulación que critica el foro).
- **Análogos**: los 10 o 50 vecinos **estructurales** más parecidos a la verdad (similitud de Tanimoto = fracción de
  rasgos estructurales compartidos, de 0 a 1) dentro de ±200 Da, sin la verdad. Esto es un **techo optimista**: el
  sistema real busca análogos por parecido de espectros, sin conocer la respuesta, y encuentra peores. Tres universos
  de análogos: toda la lista; solo estructuras con espectro en train ("librería"); solo COCONUT.
- **Generador**: 61 ediciones propias (escritas por nosotros, misma idea química que las públicas), solas o
  encadenadas de dos en dos, en todas las posiciones; solo productos con la masa de la verdad (10 ppm).
- **Acierto**: el producto tiene el mismo primer bloque de InChIKey (identificador de la estructura) que la verdad.

**Resultado principal** (k = 10 análogos, hasta 2 ediciones; entre corchetes IC 95 %):

| Moléculas de prueba | Análogos permitidos | n | Alcance | Candidatos nuevos por molécula (mediana / media) |
|---|---|---|---|---|
| ausentes | toda la lista | 500 | 53.0 % [48.6, 57.3] | 22 / 72 |
| ausentes | librería (train) | 500 | 53.4 % [49.0, 57.7] | 22 / 72 |
| **ausentes** | **solo COCONUT** | 500 | **6.2 % [4.4, 8.7]** | 0 / 28 |
| borradas (COCONUT) | solo COCONUT | 300 | 55.3 % [49.7, 60.9] | 34 / 123 |
| **borradas (COCONUT)** | **librería (train)** | 300 | **11.0 % [7.9, 15.0]** | 2 / 58 |
| ausentes sintéticas | toda la lista | 200 | 14.0 % [9.9, 19.5] | 3 / 12 |
| ausentes sintéticas | solo COCONUT | 200 | 0.0 % [0.0, 1.9] | 0 / 2 |

Otras cifras:

- Con k = 50: 65.4 % / 7.2 % / 59.3 % / 12.7 % (mismas cuatro primeras filas). Con una sola edición (k = 10):
  36.0 % / 2.4 % / 44.0 % / 8.0 %. Con solo 6 análogos (el presupuesto de Özer): 44 % / 5.4 % / 52 % / 11 %.
- Según el parecido del mejor análogo (k = 10, 2 ediciones): ausentes con análogos de COCONUT, Tanimoto ≥ 0.7 →
  12.6 % (n = 119); < 0.7 → 4.2 % (n = 381). Borradas con análogos de librería: ≥ 0.7 → 36.7 % (n = 60); < 0.7 →
  4.6 % (n = 240). Ausentes con toda la lista: ≥ 0.7 → 62.0 % (n = 379); < 0.7 → 24.8 % (n = 121).
- Solo el 24 % de las ausentes tiene un vecino de COCONUT con Tanimoto ≥ 0.7 (76 % si se admiten vecinos de train).
- Cuando el generador acierta, la verdad viene mezclada con una mediana de ~70 candidatos generados (casos de fuente
  cruzada), casi todos "hermanos" (la misma edición en otra posición). En menos del 3 % de las moléculas la verdad
  está generada **y** hay menos de 25 candidatos generados.
- Ediciones que más aciertan en las ausentes: acortar o alargar una cadena en un CH2, quitar/poner un hidroxilo,
  poner/quitar un doble enlace.

**Lectura.** El alcance depende casi por completo de que la molécula tenga "hermanas" en la **misma** fuente:

- Las ausentes de GNPS llegan al 60 % porque GNPS contiene series enteras de compuestos casi idénticos medidos por el
  mismo laboratorio (también ausentes de las bases); con esas hermanas como análogo, una edición basta.
- En cuanto el análogo tiene que venir de otra fuente, el alcance cae a 6-11 %: una caída de 5 a 9 veces. Reproduce
  con nuestros datos el aviso del foro (ellos midieron ~3 veces).
- Una molécula nueva de Enveda en el test **no tiene a sus hermanas en train** (por definición no están publicadas).
  El caso que le corresponde es el de fuente cruzada: **6-11 %, y como techo**.

**Lo que la prueba no puede decir:**

- No usa espectros. Los análogos reales (por espectro) son peores que los vecinos estructurales; el alcance real
  queda por debajo del 6-11 %, no sabemos cuánto.
- No mide el orden: acertar entre ~70 candidatos generados no da puntos si la verdad no entra en los 25 puestos, y
  distinguir "la misma edición en otra posición" es justo el problema de isómeros donde FPNet ya falla.
- Las "ausentes" no son productos naturales de Enveda medidos en timsTOF; son sobre todo GNPS. Las 250 moléculas de
  `enveda-np-examples` están todas en COCONUT o PubChem: **no tenemos ni un solo ejemplo real de Clase 3**.
- El emparejamiento usa el InChIKey normal, no el canónico de tautómeros de la métrica (ligeramente conservador).
- Los topes de enumeración (300 productos por análogo) pueden perder algún acierto.

## Diseño si la premisa aguanta (no recomendado ahora; se deja escrito)

1. **Cuándo se activa**: solo cuando la librería no reconoce la molécula (misma compuerta que ya usamos: mejor
   coincidencia de librería < 0.8) y hay un análogo espectral fuerte.
2. **Generación**: nuestras 61 ediciones sobre los 6 mejores análogos espectrales, 1-2 ediciones, masa a 10 ppm,
   descartando lo que ya esté en la lista; tope de ~150 candidatos.
3. **Orden**: calcular la huella de cada generado y puntuarlo con FPNet igual que a los demás (`pool.fp_dot`); entre
   generados, ordenar por puntuación FPNet + similitud espectral del análogo padre + número de análogos distintos que
   llevan al mismo producto.
4. **Inserción**: como no tenemos ranker (línea cerrada), puestos fijos: como mucho 3-5 generados en puestos de cola
   (por ejemplo 6, 10, 14, 18, 22), de modo que un candidato de base de datos correcto no baje más de un puesto en
   los cinco primeros.
5. **Validación previa obligatoria**: panel de fuente cruzada (verdad de una fuente, análogos de las demás) con
   análogos **espectrales**; regla pre-registrada: alcance ≥ 15 % y verdad dentro de los puestos insertados en ≥ 5 %
   de las moléculas del panel. Si no, no se envía.

## Coste

- Premisa (hecha): ~2 h de trabajo, 0 GPU, 0 envíos.
- Paso siguiente opcional (análogos espectrales en el panel de fuente cruzada): 2-3 h, CPU local, 0 GPU, 0 envíos.
- Construcción completa (generación en el kernel de Kaggle con RDKit, huellas FPNet de los generados, inserción,
  pruebas): 8-12 h de trabajo, 0 GPU de entrenamiento, +tiempo de ejecución del kernel, 1-2 envíos.

## Recomendación

**No construir (no-go).** Motivos:

1. Con análogos elegidos mirando la respuesta, el generador solo alcanza el 6-11 % de las moléculas cuando el análogo
   viene de otra fuente, que es la situación del test. Con análogos reales será menos.
2. Aun alcanzándola, la verdad llega entre ~70 candidatos casi idénticos y no tenemos una señal que los distinga.
3. Ganancia esperada +0.001 a +0.005, por debajo del ruido del LB (~0.013); no podríamos ni comprobar que funciona.
4. Dos equipos públicos independientes informan de lo mismo en el LB (0.337 → 0.335; "todavía no ha dado resultado").

**Qué cambiaría la decisión:**

- Que el paso opcional con análogos espectrales diera ≥ 15 % de alcance en fuente cruzada (poco probable, porque el
  techo estructural ya es 6-11 %).
- Que el anfitrión publicara ejemplos reales de Clase 3, o que un equipo mostrara en el LB una ganancia medida
  atribuible solo a la generación.
- Que apareciera una señal capaz de ordenar isómeros de posición (por ejemplo, un simulador de fragmentación tipo
  ICEBERG); esa señal ayudaría antes a la Clase 2, así que iría primero de todos modos.

Mientras tanto, la Clase 3 se trata como puntos no alcanzables y el esfuerzo sigue en la Clase 2.
