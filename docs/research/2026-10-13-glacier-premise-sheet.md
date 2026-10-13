# Hoja de experimento: GLACIER sobre la referencia, medida local (2026-10-13)

Primer paso de la línea de simuladores reabierta por el usuario el 2026-10-12 (plan `2026-10-12-status-and-plan.md`,
sección 11.5). Contador de la línea: 0 de 2. Regla de proceso: hoja → script que guarda tablas → notebook que
ejecuta el usuario → decisión. **Estado: escrita antes de medir; pendiente de que el usuario lance el kernel.**

## Qué es y por qué ahora

Un **simulador de espectros** toma la estructura de un candidato y predice el espectro que daría en el aparato. Si
el espectro medido se parece al simulado, ese candidato sube en la lista. Ya usamos uno antiguo (ISDB) y medimos
otro moderno (ICEBERG) el 10-08. **GLACIER** es el sucesor de ICEBERG, del mismo grupo y en el mismo repositorio
(`coleygroup/ms-pred`, licencia MIT); el organizador lo ha permitido por nombre.

Los cuatro envíos de diagnóstico del 10-12 reparten nuestro 0,359 así: primer puesto 0,299, segundo 0,043, puestos
3–4 0,010, puestos 5–25 0,007. Es decir, hay unas 11 moléculas de 130 con la respuesta correcta en el segundo puesto
y unas 10–25 más abajo en la lista. Un simulador sirve justo para eso: reordenar candidatos que ya están en la lista
y que se parecen mucho entre sí. No sirve para las moléculas cuya respuesta no está en la lista (entre el 40 y el
55 %).

## En qué se apoya (etiquetado)

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| GLACIER mejor que ICEBERG ordenando candidatos | artículo (arXiv 2606.29161, leído por resumen, no línea a línea) | acierto a la primera 49,9 % frente a 44,4 % con candidatos de la misma fórmula | una auditoría (arXiv 2606.19624) rebaja mucho las cifras de ese banco de pruebas; ICEBERG corregido queda en 36 % |
| GLACIER en esta competición | notebooks públicos | +0,004 a +0,007 en dos líneas independientes y un resultado nulo; GLACIER solo (0,417) mejor que GLACIER + ICEBERG (0,402) | todo por debajo del ruido del LB (0,013); son notebooks, no ciencia |
| Restringirlo a espectros `[M+H]+` | notebooks públicos | +0,006 | menos de una molécula |
| ICEBERG sobre nuestra referencia | medida propia (10-08, notebook 17) | +0,011 [−0,007, +0,029] en report B no vistas; negativo en las 34–36 no vistas de report A | pasó su regla por dos diezmilésimas |
| Reparto de la nota por puestos | medida propia en el LB (10-12) | reordenar perfecto lo que ya está en la lista vale del orden de +0,10 a +0,15 | es un techo, no una expectativa |

Comprobado hoy en el código y en los pesos (no en un resumen):

- GLACIER está en el mismo commit de `ms-pred` (708148c) que ya empaquetamos y probamos sin internet para ICEBERG.
- Sus pesos públicos son los entrenados con MassSpecGym (182 MB, enlace del README; sha256 `5a47cecc…`). Los
  entrenados con NIST no se ofrecen y no se tocan.
- Necesita la misma librería (DGL) que no se instala en este Windows: **la simulación corre en Kaggle; la medida, en
  local.**
- MassSpecGym solo tiene modo positivo. En el test visible, el 91,5 % de las moléculas tiene al menos un espectro
  `[M+H]+`.

## Qué se hace

1. **Simular en Kaggle** (kernel nuevo `kaggle/glacier_simulate`, con GPU e internet, no es un envío): los 54.793
   candidatos de report A y B, los mismos que se simularon con ICEBERG, solo `[M+H]+`, a 20, 40 y 60 eV, 100 picos.
   Usa el dataset privado que ya existe (`casmi2026-iceberg-inputs`); los pesos los descarga el propio kernel y
   comprueba su huella. Para con error si los espectros salen vacíos (el fallo silencioso de los notebooks
   públicos).
2. **Construir la librería** en local: `scripts/build_iceberg_library.py --simulator glacier`.
3. **Medir** en local, sin GPU: `scripts/glacier_ranker_posthoc.py`. Mismas tablas, mismos sorteos y mismas
   puntuaciones del ranker que el 10-08; el script exige reproducir exactamente la cifra de ICEBERG de aquel día
   antes de dar ninguna nueva.
4. **Notebook 23**, que ejecuta el usuario.

## Qué se compara

Pareado por molécula (media de sus 5 sorteos), contra la referencia local z(ranker) + 0,25 · z(ISDB), que es la
forma local del kernel v35.

| Brazo | Orden |
|---|---|
| **GLACIER, ventana de 40, a = 0,5 (decide)** | dentro de los 40 primeros de la referencia: referencia + 0,5 · z(GLACIER); el resto no se mueve |
| a = 0,25 y a = 1,0 | igual, solo para ver la forma |
| GLACIER sobre todos los candidatos | sin ventana; informativo |
| ICEBERG, ventana de 40, a = 0,5 | el mismo protocolo con ICEBERG: comparación directa |
| Los dos | referencia + 0,5 · z(GLACIER) + 0,5 · z(ICEBERG), con ventana; informativo |

- **Por qué ventana de 40:** en la inferencia solo se podrían simular los primeros candidatos de cada molécula; se
  mide lo que se construiría. 40 es el valor de la receta pública.
- **Por qué solo `[M+H]+`:** es lo que conocen los pesos y lo que usan todos los notebooks. Una molécula sin
  espectro `[M+H]+` conserva el orden de la referencia.
- **Por qué a = 0,5:** el valor inicial público y el mismo con el que se midieron ISDB e ICEBERG. No se elige el
  mejor peso.
- "z" pone cada señal en la misma escala dentro de la ventana; un candidato sin espectro simulado recibe 0.

**Cortes:** report A como Clase 2 (A2) y como Clase 1 (A1), report B (B2); cada uno separado en moléculas que el
simulador **vio** al entrenarse y **no vio**. Cuentan las no vistas: en el test, de las moléculas de Clase 2 nadie
ha publicado espectros, así que el simulador tampoco las vio. Se supone que GLACIER usó la misma partición de
MassSpecGym que ICEBERG (no está comprobado).

## Lectura fijada antes de medir

Decide el brazo de ventana 40 y a = 0,5, GLACIER menos la referencia.

| Resultado | Condición | Consecuencia |
|---|---|---|
| **Pasa** | B2 no vistas ≥ +0,020 **y** A1 (las 250) ≥ −0,005 **y** ninguno de los dos cortes no vistos de report A (A1, A2) con todo el intervalo por debajo de 0 | GLACIER queda como pieza con mecanismo comprobado. Recomendación: construir la etapa de inferencia y enviarla en paquete |
| **Zona gris** | 0 < B2 no vistas < +0,020, sin daño | "No se sabe". No se construye solo. No cuenta como fallo |
| **Falla** | B2 no vistas ≤ 0, o A1 < −0,005, o algún corte no visto de report A con todo el intervalo por debajo de 0 | Fallo 1 de 2 de la línea reabierta |

De dónde sale el +0,020: es el listón que ya tenía la premisa de ICEBERG del 10-05, fijado antes de conocer ninguna
cifra de GLACIER. No es la cifra observada de nadie.

**Qué significaría en el LB, dicho antes de medir.** La mejora local se mide sobre moléculas de Clase 2 con la
respuesta en la lista. En el LB esas son entre 40 y 55 de 130 (los envíos de diagnóstico menos la Clase 1), así que
una mejora local X se queda en torno a 0,3–0,4 · X. Un +0,020 local son unos +0,007 en el LB, **por debajo del
ruido (0,013)**. Para verse solo en el LB haría falta +0,035 o más en local. Por eso "pasa" significa "pieza de
paquete", no "mejora demostrada".

**Predicción (antes de ejecutar).** B2 no vistas entre +0,005 y +0,020; A1 entre −0,005 y +0,003. Lo más probable
es la zona gris; doy a "pasa" en torno a una posibilidad entre cuatro.

## Medida adicional, sin listón: dónde está la correcta, en local y en el LB

El mismo script guarda, para la referencia, en qué puesto queda la respuesta correcta en cada cohorte local
(1.º, 2.º, 3.º–4.º, 5.º–25.º, más allá del 25, fuera de los candidatos) y cuánta nota aporta cada tramo. Se compara
con el reparto real del LB que dieron los cuatro envíos de diagnóstico. Sirve para saber cuánto se parecen nuestras
validaciones al test en lo que un simulador puede arreglar. No decide nada.

## Coste

| Concepto | Estimación |
|---|---|
| GPU de Kaggle | **como mucho 3 h** de las 30 semanales (el kernel se corta solo a las 3 h y deja escrito lo que lleve). Sin medida previa de velocidad: el artículo da 1,3 ms por espectro en GPU, pero lo lento es preparar cada molécula en CPU; un notebook público habla de ~9 por segundo. Son 164.000 espectros de 54.800 estructuras |
| CPU local | ~15 min (librería y medida) |
| Envíos | 0 |
| Trabajo | kernel, script y test escritos hoy; notebook tras la medida |

Riesgo del kernel: no se ha podido probar en local (no hay DGL en Windows). Reutiliza el entorno que ya funcionó
dos veces en Kaggle y las funciones de predicción del propio repositorio; si falla al arrancar, falla en los
primeros 5 minutos.

## Qué tiene que hacer el usuario

En Git Bash, de una en una, desde la carpeta del proyecto:

```bash
/c/Users/alher/anaconda3/Scripts/kaggle.exe kernels push -p kaggle/glacier_simulate
```

```bash
/c/Users/alher/anaconda3/Scripts/kaggle.exe kernels status alherma7/casmi2026-glacier-simulate
```

Seguimiento en la web: https://www.kaggle.com/code/alherma7/casmi2026-glacier-simulate

Cuando esté `COMPLETE`, en el mismo Git Bash (Claude también puede hacer estos tres pasos, son de solo lectura y
menos de un minuto de CPU):

```bash
/c/Users/alher/anaconda3/Scripts/kaggle.exe kernels output alherma7/casmi2026-glacier-simulate -p data/processed/glacier/kaggle_out
```

```bash
/c/Users/alher/anaconda3/envs/casmi2026/python.exe scripts/build_iceberg_library.py --simulator glacier --spectra data/processed/glacier/kaggle_out
```

```bash
/c/Users/alher/anaconda3/envs/casmi2026/python.exe scripts/glacier_ranker_posthoc.py
```

## Medidas del 2026-10-13, antes de tener los espectros de GLACIER

El script de medida ya se ha ejecutado con datos reales (39 s), con los brazos de GLACIER saltados porque su
librería aún no existe. La regla y los listones de arriba estaban escritos antes de esta ejecución.

**1. Comprobación.** El brazo que decidió el 10-08 (ICEBERG, todos los candidatos, espectros de las dos
polaridades) sale idéntico a la tabla guardada en los 15 cortes (diferencia máxima 8e-17). Las tablas, los sorteos y
las puntuaciones son los mismos.

**2. ICEBERG con el protocolo nuevo (exploratorio, no decide nada).** Con las dos restricciones de los notebooks
públicos (ventana de 40 y solo espectros `[M+H]+`), a = 0,5, ICEBERG menos la referencia:

| Corte | Protocolo del 10-08 | Protocolo nuevo |
|---|---|---|
| B2 no vistas (246) | +0,011 [−0,007, +0,029] | **+0,017 [+0,002, +0,034]** |
| A1, las 250 | −0,005 [−0,015, +0,005] | +0,001 [−0,008, +0,010] |
| A1 no vistas (36) | −0,024 [−0,048, −0,003] | −0,006 [−0,019, 0,000] |
| A2 no vistas (34) | −0,025 [−0,097, +0,038] | +0,012 [−0,023, +0,051] |

Las restricciones públicas mejoran a ICEBERG en los cuatro cortes y quitan el daño en las moléculas no vistas de
report A. Cautelas: es una segunda mirada a los mismos datos, cambian dos cosas a la vez y no se ha separado cuál
de las dos ayuda; no estaba prerregistrado. Sirve como vara para GLACIER (la comparación directa del notebook 23),
no como decisión sobre ICEBERG. Si GLACIER no supera a ICEBERG con este protocolo, lo sensato sería usar ICEBERG,
cuyo entorno sin internet ya está probado.

Un dato que afecta a la traducción al LB: en local solo el 73–77 % de las moléculas tiene algún espectro `[M+H]+`;
en el test visible es el 91,5 %. Las moléculas sin él no cambian, así que el efecto local está algo diluido.

**3. Dónde está la respuesta correcta: local frente al LB** (referencia; el LB sale de los envíos recortados a 1,
2 y 4 candidatos del 10-12).

| Puesto de la correcta | A2 (250) | A1 (250) | B2 (500) | LB (~130) |
|---|---|---|---|---|
| 1.º | 50 % | 78 % | 30,5 % | 30 % |
| 2.º | 19 % | 10 % | 11 % | ~9 % |
| 3.º–4.º | 10 % | 5 % | 12 % | ~3–4 % |
| 5.º–25.º | 14 % | 6 % | 21 % | ~6 % (entre 4 y 15) |
| Más allá del 25 o fuera de los candidatos | 7 % | 1 % | 25 % | ~50 % (entre 40 y 55) |
| Nota (MRR@25) | 0,643 | 0,851 | 0,422 | 0,359 |

Lectura:

- **El LB se parece a report B arriba y no se parece en nada en medio.** Primeros y segundos puestos casi iguales
  (30 % y 9–11 %). Pero entre el 3.º y el 25.º el LB tiene en torno al 9 % de las moléculas y report B el 33 %.
- **En el test la correcta o está arriba o no está.** Si el problema del test fuera sobre todo de orden, habría un
  tramo medio grueso como en report B. No lo hay: la mitad de las moléculas no tiene la correcta en la lista, y eso
  apunta a que no está entre nuestros candidatos, no a que esté mal ordenada. No se puede comprobar desde el LB si
  está "más allá del 25" o "fuera del pool".
- **Para un simulador:** las moléculas que puede mejorar (correcta entre el 2.º y el 25.º) son el 15–27 % del LB
  frente al 43–44 % en A2 y B2. Nuestras validaciones exageran en torno al doble lo que un reordenador puede dar
  en el test, lo que cuadra con el factor 0,3–0,4 anotado arriba antes de medir.
- **Para el proyecto:** el techo de reordenar (unas 20–35 moléculas, con el grueso en el segundo puesto) es real
  pero limitado; la bolsa mayor sigue siendo la mitad del test cuya respuesta no está en la lista, y ahí la sonda
  de PubChem del 10-12 dio 0,011. Es la pregunta abierta más importante y esta hoja no la contesta.

## Tercer juez local: cohorte E (fase 2.2 del plan)

Los dos usos previstos en el plan para esta cohorte ya no existen (la popularidad sigue sin respuesta del
organizador; ordenar candidatos de PubChem se cerró con la sonda 1.2). Se construye porque sirve para lo que esta
hoja necesita: juzgar un simulador en moléculas parecidas al test.

- **Qué es:** 500 estructuras, sorteadas con semilla fija, de las 8.964 que cumplen tres cosas: solo tienen
  espectros en `enveda-180` (el aparato y el origen del test), nuestra red de huellas no entrenó con ellas, y
  ninguna está en MassSpecGym (comprobado: 0 de 8.964), así que ningún simulador las vio.
- **Por qué es mejor juez para esto que lo que tenemos:** el 91,4 % tiene algún espectro `[M+H]+`, igual que el
  test (91,5 %; report A y B, 73–77 %); y son 500 no vistas del aparato del test frente a las 34–36 de report A.
- **Cómo se trata:** como Clase 2. Se esconden sus espectros y la estructura se queda como candidata, como si
  estuviera en una base de estructuras sin espectro. El ranker que la puntúa es el de la referencia (kernel v35),
  que no entrenó con ninguna de ellas.
- **Límites:** son moléculas sintéticas, no productos naturales; casi ninguna tiene espectro de ISDB; la red de
  huellas las usó para elegir en qué época parar (optimismo leve, el mismo que tiene `internal_val_np`). En una
  prueba con datos reducidos la referencia las acertaba casi siempre a la primera: si con los datos completos
  también es así, tendrá poco margen y servirá de poco. Eso se ve al construirla.
- **Validación antes de usarla:** debe repetir el signo de algo que el LB ya midió: ranker mejor que la fórmula
  (LB +0,016). Si no lo repite, no se usa como juez.
- **No entra en la regla de arriba**, que ya estaba fijada. Uso previsto: si GLACIER (o ICEBERG) queda en "pasa" o
  en "zona gris", antes de construir nada se simulan los candidatos de E (segunda ejecución de GPU, de tamaño
  parecido a la primera) y se mide el mismo brazo. Listón para E, fijado ahora: ≥ +0,020 con el intervalo por
  encima de 0 para seguir adelante; ≤ 0 lo para.
- **Coste:** unos 30–60 min de CPU en tu terminal (es reanudable). Orden, en Git Bash, desde la carpeta del
  proyecto:

```bash
/c/Users/alher/anaconda3/envs/casmi2026/python.exe scripts/build_ranker_dataset.py --libagg --evidence --isdb --e180
```

Escribe `data/processed/ranker_gfi_e180/`. Después, `scripts/glacier_ranker_posthoc.py` la recoge sola como corte
"E2".

## Resultado

_(pendiente)_
