# Investigación externa sobre los cuatro huecos (2026-11-14)

Trabajo de solo lectura: no se ha tocado código, datos, modelos ni Kaggle (solo listados y descargas de lectura).
Cada afirmación lleva su fuente. Distingo siempre **"medido por otros"**, **"medido hoy por mí"** (dos recuentos
baratos sobre ficheros públicos y `pool.parquet`) y **"deducción mía"**.

Límite importante: la herramienta de Kaggle devuelve los **comentarios** de los hilos del foro pero no el texto
inicial de cada hilo, y el navegador no estaba disponible. De varios hilos nuevos solo tengo el título. Los
notebooks públicos sí se han leído con su código (carpeta de trabajo al final).

## 0. Lo esencial en un minuto

- **El LB ha subido:** 1.º 0,549, 2.º 0,540, y los 20 primeros están en ≥ 0,500 (`kaggle competitions leaderboard`,
  hoy). El mejor notebook público comprobado es 0,488–0,489; el "0.500+" del título de Özer es un objetivo, su base
  verificada es 0,487 (su propia cabecera).
- **Alcance por catálogos nuevos: no hay ninguno con evidencia.** Las bases de productos naturales que no usamos
  (LOTUS 2026 + NPAtlas) solo aportan 2.849 estructuras que no estén ya en el pool COCONUT + train (1,9 %), medido
  por Dmitrii Gluzdov. Los notebooks de 0,487–0,489 **no tienen catálogos que no conozcamos**: usan el mismo pool,
  el tramo de PubChem, PubChemLite, un relleno con LOTUS para huecos vacíos y la librería externa de espectros.
- **Lo que sí es nuevo en los públicos desde el 24-10** es evidencia para ordenar, no alcance: un puntuador
  neuronal espectro→estructura entrenado con los datos de la competición (fusionado solo en los puestos 2–25), una
  comprobación de fragmentos sin entrenar para isómeros de la misma fórmula, y la promoción al puesto 1 de una
  coincidencia con una librería externa. Cada pieza vale +0,001 a +0,006.
- **Sobre el aparato (timsTOF):** el "prior de masa timsTOF" público no movió el LB (0,481 con y sin él). No he
  encontrado ninguna pieza específica de timsTOF con ganancia demostrada.
- **Medir el alcance sin gastar:** no existe forma de ver el test oculto (ni siquiera sus masas) fuera del LB. Lo
  que sí existe es usar el LB como **contador exacto**: el LB público es determinista y con listas recortadas da
  números enteros de moléculas. Es barato (kernels de CPU, 0 h de GPU) y la cuota de 5 envíos/día sobra.

## 1. Hueco 1 — Alcance (la respuesta no está en nuestra lista)

### 1.1 Qué usan los mejores públicos como fuentes de candidatos (leído hoy en el código)

Notebooks: `ozertuu/0-500-casmi26-dual-neural-physical-isomer`, `alexchilton/casmi26-lb-0-488-peaks-to-structures-network`,
`heliosli/casmi26-0-489`, `prvsiyan/what-the-library-has-not-heard` (todos del 13/14-11). Los cuatro montan los
mismos datos: `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (pool COCONUT + train, tramo de PubChem,
dos motores, GLACIER/ICEBERG), `casmi26-pubchem-popularity-prior`, `casmi26-natural-product-knowledge-table`
(LOTUS + NPAtlas), `takumuhata/casmi26-extlib` y `samartalwar/...massbankharmonized` (librerías de espectros).

| Fuente | Qué es | Medido por otros | Historia nuestra |
|---|---|---|---|
| LOTUS (versión 2026-04-13) + NPAtlas | 153.964 productos naturales documentados | Solo 2.849 no están en el pool público (README y `SUMMARY.json` del dataset de Gluzdov). En el notebook se usan para **rellenar puestos vacíos**, no para competir | No probado. No lo propongo: 1,9 % de estructuras nuevas |
| Librería externa de espectros (GNPS + MassBank + MoNA recientes) | Espectros medidos; si uno coincide (coseno ≥ 0,80, ≥ 4 picos, 10 ppm) su molécula sube al puesto 1 | 0,478 → 0,484 al bajar el umbral de 0,85 a 0,80; 0,75, ≥ 3 picos o 0,90 en el otro umbral: sin cambio (tabla de alex chilton, medido en su cuenta). Sophie: 0,360 → 0,361 | Ya está en el paquete acordado el 13-11 (dirección 3 de la revisión estratégica) |
| PubChemLite, tramo de PubChem con compuerta | — | Quitar la compuerta de PubChem: 0,479 → 0,466 (notebook de bgunshui, citado por alex chilton) | PubChemLite F5 ya en el paquete; "join" de PubChem cerrado de nuevo hoy |
| ChEBI / LIPID MAPS | Solo dentro del segundo motor público | Senanur −0,005 | No se propone (acordado) |

**Medido hoy por mí** (comprobación barata que pedía la revisión del 13-11 para la librería externa): el fichero
`ext_meta.parquet` de `takumuhata/casmi26-extlib` tiene 200.724 espectros de 151.338 estructuras; **143.797 no
están en nuestro pool** (cruce por `inchikey14` con `data/processed/pool/pool.parquet`). Pero el 98 % son espectros
Orbitrap en positivo de una colección de síntesis combinatoria (ésteres y amidas de ácidos biliares, N-acil
aminoácidos; lo he visto en una muestra de 25): no son productos naturales de plantas. Además, Gluzdov midió que
`train.parquet` ya contiene el 99,4 % de los registros públicos elegibles de MassBank, MoNA, GNPS y MSnLib, y que lo
realmente nuevo son 1.384 espectros de 782 estructuras, 110 sin ningún espectro en train. Ojo: la clave del fichero
externo puede no estar canonicalizada como la nuestra, así que 143.797 es una cota superior.

**Deducción mía:** la librería externa no es una fuente de alcance apreciable para un test de productos naturales;
su ganancia pública (+0,006) equivale a menos de una molécula y salió de afinar el umbral sobre el propio LB.
Sirve como pieza de paquete porque casi no añade señuelos (solo entra con coincidencia alta), no como palanca.

### 1.2 Sub-caso (a): la respuesta está en alguna base que no usamos

Lo que dicen las fuentes oficiales, que acota el problema:

- La descripción oficial del test (`data/dataset.txt`, línea 3): "confirmed natural products, hypothesised natural
  products, natural product analogs, and synthetic molecules that might plausibly occur in nature".
- El organizador no publicará las clases ni las fechas de las bases, y permite "more recent updates of the data
  sources used in train.parquet" (Marie Killian, hilo 750684, 27-10). EnvedaDark no está publicado (David Healey,
  hilo 754732, 04-11).

Propuestas, por valor esperado entre esfuerzo:

**(a1) Versión reciente de COCONUT frente a la nuestra — comprobación de una hora, probablemente nula.**
- Qué es: COCONUT publica versiones mensuales. Comparar las claves de la última con las 477.252 de nuestro pool.
- Evidencia: ninguna de LB. A favor: los ejemplos del organizador están en COCONUT al 99,6 % (hoja del 20-10) y
  la Clase 2 se define como "PubChem o COCONUT". En contra: LOTUS 2026 solo añadió 1,9 %.
- Historia: no probado (no encuentro en el repositorio qué versión de COCONUT usa el pool). Es nuevo pero pequeño.
- Reglas: permitido (COCONUT es fuente nombrada; versiones nuevas admitidas).
- Coste: una descarga (~cientos de MB), minutos de CPU. 0 h de GPU.
- Prueba que la mata: si la versión nueva añade menos de ~5.000 estructuras en 150–1.250 Da, se cierra sin más.
- Tamaño esperado: 0 a +0,004. Solo tiene sentido dentro del paquete.

**(a2) Subconjunto de PubChem por "quién lo depositó" (proveedores de compuestos) — idea nueva, la dejo como
segunda fila y NO la recomiendo construir todavía.**
- Qué es: el filtro de hoy (anotaciones y recuentos) deja fuera las moléculas tipo `enveda-180` porque casi no
  tienen documentación (hoja `2026-11-14-pubchem-join-f5-screening.md`: 3 % con algún artículo). PubChem guarda
  qué proveedor depositó cada sustancia. Se puede aprender de `enveda-180` (97 % en PubChem) qué proveedores la
  cubren y usar ese subconjunto como catálogo para la parte "sintética" del test.
- Evidencia: ninguna pública. **En contra, y pesa:** nuestra red lee muy bien esa química en timsTOF (cohorte E:
  primera en el 89 %) y aun así la lista solo-PubChem dio 0,011–0,014 en el LB; Bull: "casi no hay moléculas del
  test solo en PubChem". Si hubiera muchas sintéticas tipo `enveda-180` en PubChem, esa sonda las habría visto.
- Historia: el filtro por depositante no se ha probado (no aparece en `docs/`), pero pertenece a la línea "join de
  PubChem", cerrada dos veces. No pido reabrirla: solo se justificaría si el censo del hueco 4 (propuesta 4.1)
  dijera que hay ≥ 8–10 % del test en PubChem fuera del pool.
- Reglas: subconjuntos de PubChem permitidos.
- Coste si se llegara a hacer: 1–2 días, descarga de varios GB (tabla sustancia–depositante), 0 h de GPU.

**Conclusión de (a), deducción mía:** no queda ningún catálogo de estructuras con evidencia de aportar alcance.
Las bases de productos naturales están cubiertas por COCONUT; lo que queda fuera es PubChem (ya medido, poco) o
no está en ninguna base.

### 1.3 Sub-caso (b): Clase 3 (en ninguna base)

Evidencia nueva desde nuestra última lectura, toda en la misma dirección:

- Hilo "Negative result: rule-based biotransformation of spectral analogs recovers few Class 3 molecules" (753400,
  28-10; solo tengo el título).
- Hilo "Has anyone managed to improve their Class 3 score?" (751300): Tra Crew declara una palanca de Clase 3 de
  "+.003-.004" tras semanas; Mansur y Bull: lo local se mueve, el LB no; Bull: "my local validation problems are
  not accurately representative of the Class 3 problems on LB".
- Yohann Roux (hilo 756504, 12-11): en COCONUT la similitud mediana al vecino más cercano es ~0,81, por eso los
  proxies locales de Clase 3 son demasiado fáciles; hay que quitar también los vecinos.
- Literatura: los modelos generativos nuevos (GLMR, AAAI 2026, arXiv 2511.06259; ajuste en tiempo de test de IBM,
  arXiv 2510.23746) informan sobre MassSpecGym, no sobre productos naturales nuevos en timsTOF. No he encontrado
  código con entrenamiento reproducible y resultados en nuestro dominio.

No propongo ninguna línea de Clase 3. Lo único barato que queda sin hacer de las seis comprobaciones de
`reports/Cómo abordar la clase 3.md` es la n.º 1 (cobertura de la biblioteca generada Tay-67M sobre moléculas
recientes): horas de CPU y una descarga de varios GB. Mi probabilidad de que pase es baja y, aun pasando, faltaría
ordenar ~90 veces más isómeros. Solo la haría si el censo (4.1) confirma que la Clase 3 es más del 40 % del test
y sobra calendario.

## 2. Hueco 2 — Ordenar dentro de la lista (hace falta una señal nueva)

Lo que el LB público ha medido desde el 24-10 (tablas de alex chilton y heliosli/busyaprime, un cambio por fila):

| Pieza | LB medido por otros | ¿La tenemos? |
|---|---|---|
| Puntuador neuronal espectro→estructura (kit público de Saner Turhaner, entrenado con `train.parquet`, 2–6 h de T4), fusionado por puestos | peso 0,25 en todos los puestos: 0,465 → 0,466; solo en puestos 2–25 con peso 0,50: 0,468; con 0,75: 0,472. Con peso 0,50 en el puesto 1: 0,448; con 1,00: 0,359 | No. Es lo más parecido al "segundo motor" que nunca construimos |
| Segundo puntuador del mismo tipo promediado con el primero | 0,479 → 0,480; **sustituir** uno por otro: 0,460 | No |
| Comprobación de fragmentos sin entrenar entre isómeros de la misma fórmula (Spectral Parallax) | 0,468 → 0,472; combinada bien con lo anterior: 0,477 | En parte: el ranker ya tiene variables de fragmentos (`frag_gap_to_max`) |
| Reordenador de isómeros **aprendido** | 0,481 → 0,460 / 0,461 | Misma familia que nuestros dos fallos |
| Reentrenar la red de huellas para que acierte más bits | 7 intercambios, todos pierden (0,418–0,443 frente a 0,456) pese a +26,5 % de Tanimoto local | — |
| Red entre espectros del test | 0,487 → 0,488; con más peso 0,484 | Nuestra sonda: 0,366 frente a 0,369 (aparcada) |

**(2a) Puntuador contrastivo propio como segunda opinión, usado solo del puesto 2 hacia abajo. Recomendado.**
- Qué es, en llano: nuestra red actual aprende a "describir" la molécula (predice su huella) y después se compara
  con los candidatos. Un puntuador contrastivo aprende directamente a "elegir entre candidatos de la misma masa".
  Son dos preguntas distintas y dan errores distintos.
- Evidencia de artículo, en nuestro propio dominio: "Small molecule retrieval from tandem mass spectrometry: what
  are we optimizing for?" (arXiv 2602.16507, código `github.com/gdewael/ms-mole`). En **Enveda-180**, con
  candidatos de la misma masa y un transformer: pérdida de huella (BCE) acierto en el primero 53,0 %, en los 20
  primeros 79,3 %; contrastiva 63,1 % y 90–93 %. Y lo contrario en Tanimoto: la contrastiva describe peor la
  huella (4,6 frente a 32,5). El artículo lo formula como un compromiso: optimizar la huella no optimiza la
  elección. Coincide con la tabla pública de arriba (mejor Tanimoto, peor LB). Aviso: leí la tabla en la versión
  HTML y la alineación de columnas es ambigua; hay que verificarla en el PDF antes de escribir la hoja.
- Evidencia de LB: +0,001 a +0,007 acumulado en la cadena pública (0,465 → 0,472), siempre **sin tocar el
  puesto 1**.
- Historia: nuestra FPNet ya lleva un término contrastivo por ventana de masa (`contrastive_k` en
  `src/fpnet_train.py`, las redes `ctr_aug`), pero sobre los bits de la huella y mezclado con la pérdida de
  huella. Lo nuevo: (i) un modelo aparte con espacio de representación propio, (ii) usado como segunda opinión
  fusionada por puestos y no como sustituto, (iii) protegiendo el puesto 1. La revisión del 13-10 (punto 17f) ya
  decía que un segundo motor solo aporta si es independiente; el artículo da ahora una receta concreta. No es
  "recombinar las mismas señales": es una señal entrenada con otro objetivo. Sí toca la línea "mejorar el ranker"
  (2 fallos de 2) si se mete como variable; por eso propongo fusión posterior, como ISDB, que fue lo que funcionó.
- Reglas: se entrena desde cero con `train.parquet` y código propio; sin pesos de terceros.
- Coste: 3–4 días de trabajo; entrenamiento 2–6 h de T4 por modelo (dato del kernel público `scorer-train-v80`),
  más la inferencia sobre los ~40 primeros candidatos (minutos). Total ~6–10 h de GPU, en una sola sesión cada vez.
- Prueba que la mata (antes de construir el kernel): entrenar una versión corta dejando fuera las moléculas de
  B2 y de la cohorte E, y medir dos cosas en B2/A2 **no vistas**: (1) fusión por puestos con peso 0,5 sobre los
  puestos 2–25 de la referencia: si no da ≥ +0,008 en B2 con A1 sin daño, fuera; (2) que sus errores no sean los
  mismos que los de FPNet (si en los casos en que FPNet falla este acierta menos del ~25 %, no hay señal nueva).
- Tamaño esperado en el LB: 0 a +0,008. Pieza de paquete.

**(2b) Comprobación de fragmentos para el relevo del puesto 1 entre isómeros, con compuertas estrictas.**
- Qué es: cuando el primero no tiene buena coincidencia de librería (< 0,87) y hay ≥ 3 espectros, un candidato de
  los puestos 2–6 con la misma fórmula puede subir al primero si explica claramente más intensidad de fragmentos
  y además lo apoya otra señal. Sin entrenamiento.
- Evidencia: 0,468 → 0,472 (Spectral Parallax) y 0,477 bien combinada (busyaprime/heliosli). Roux: "the errors I
  measured are almost all same-formula isomers".
- Historia: tenemos variables de fragmentos dentro del ranker; lo que no hemos probado es la **regla posterior
  con compuertas**. Es recombinar una señal que ya tenemos, así que mi expectativa es baja.
- Coste: 1 día, CPU. Prueba que la mata: en A2/B2, contar cuántas veces dispara y cuántas acierta; si acierta
  menos de 2 de cada 3 disparos, fuera.
- Tamaño esperado: 0 a +0,004.

**(2c) Lo que NO propongo:** modelos de terceros nuevos. SpecBridge (arXiv 2601.17204) está **retirado por sus
autores** ("problem in the preprocessing/evaluation pipeline"). GLACIER con ajuste contrastivo (70 % de acierto
en MassSpecGym según el buscador; no lo he verificado en el artículo) ya lo medimos: ~0 en moléculas no vistas.

## 3. Hueco 3 — Cambio de aparato (timsTOF)

- **Prior de masa timsTOF (público):** popwenman V22 con y sin él: 0,481 = 0,481 (tabla de alex chilton). La
  "corrección de deriva de −1,5 ppm" de Özer es una nota de cabecera sin envío que la aísle. Nuestra hoja de la
  masa del electrón (16-10) y la ventana de 2 ppm ya cubren esto. **No hacer.**
- **Literatura:** "Contrastive Domain Generalization for Cross-Instrument Molecular Identification" (arXiv
  2602.00547) informa 42,2 % de acierto en recuperación de 256 candidatos, pero el resumen no dice qué aparatos
  ni publica código. No utilizable.
- **Checkpoints oficiales de DreaMS:** permitidos (David Healey, hilo 754610, 05-11). Nuestra hoja de DreaMS es
  del 02-10; no hay evidencia nueva de que lea timsTOF mejor que MIST.

**(3a) Comprobar si el fallo de los simuladores es el aparato o la molécula — una medida, ~1 h de GPU.**
- Qué es: con el kernel `kaggle/glacier_simulate` que ya existe, simular moléculas de `enveda-180` que GLACIER no
  vio y comparar el parecido simulado–medido en timsTOF con el de moléculas no vistas medidas en otros aparatos.
- Para qué: si el parecido en timsTOF es claramente peor, reentrenar un simulador con los 1,15 M de espectros
  timsTOF de `enveda-180` (código de entrenamiento público, ms-pred) sería una señal nueva de verdad; si es
  igual, el problema es la molécula y la línea de simuladores no tiene más recorrido que el paquete.
- Evidencia: Aryan Awasthi (foro, memoria del 16-10): fragmentación in silico 0,502 → 0,627 en su partición de
  `enveda-180` sin espectros públicos, "+0,03 a +0,04 en el LB". Es de un solo competidor.
- Historia: nuevo como medida. Entrenar FPNet con simulados está cerrado (09-10) y no se reabre; reentrenar el
  simulador en nuestro aparato no se ha planteado.
- Coste del reentrenamiento si la medida lo apoya: desconocido, probablemente decenas de horas de GPU; no cabe
  con holgura en el mes junto al paquete. Por eso solo propongo la medida.
- Tamaño esperado si todo saliera bien: +0,005 a +0,015. Probabilidad baja.

## 4. Hueco 4 — Medir el alcance sin poder ver el test

Hecho de partida: el test oculto solo existe dentro del kernel al puntuar; ni sus masas ni ningún recuento salen.
La literatura sobre "qué fracción de lo desconocido está en las bases" es un debate sin cifra aplicable (p. ej.
la discusión de 2024–2025 sobre la "materia oscura" del metaboloma, donde un análisis atribuye más del 70 % de
los picos a fragmentación en la fuente y otros lo discuten). No hay método publicado que sustituya a las etiquetas.

**(4.1) Usar el LB como contador exacto ("censo"). Recomendado, primero de todo.**
- Idea, en llano: el LB público no es ruidoso como medida de **esas** ~125–130 moléculas; es una cuenta exacta. El
  0,013 es el error al generalizar, no al contar. Un envío con un solo candidato por molécula puntúa
  (aciertos)/N: un número entero. Ya lo usamos el 12/13-10 para la lista principal (60–75 de 130 con respuesta).
- Lo nuevo: aplicarlo a listas hechas **solo con candidatos de fuera del pool**, que no pueden puntuar por otra vía:
  1. *PubChemLite-F5 fuera del pool, lista exhaustiva.* F5 añade pocos candidatos por ventana (la mediana pasa
     de 57 a 59). Si se listan **todos** los candidatos nuevos de la ventana (casi siempre ≤ 25), acertar equivale
     a "la respuesta está en F5 y no en el pool", sin depender de lo bien que ordenemos. Eso es justo lo que la
     sonda solo-PubChem del 12-10 no pudo separar. Tres envíos (recortes a 1, 5 y 25) acotan el recuento.
  2. *PubChem fuera del pool, recortes a 1, 5 y 25* con el mejor orden disponible: da aciertos por tramo de
     puestos en vez de un único 0,011–0,014. Dividido por el acierto en 25 medido en la cohorte E y en report B
     fuera de COCONUT, da una horquilla de la fracción del test que está en PubChem y no en el pool.
  3. *Gratis, sin envíos:* fijar N con las notas que ya tenemos (0,299, 0,342, 0,352, 0,359 y las sondas) buscando
     el N para el que todas son fracciones con numerador coherente. El foro trabaja con ~125 (hilos 753511 y 753525).
- Qué decide: si (1)+(2) dicen que menos del ~5 % del test está en PubChem fuera del pool, el sub-caso (a) queda
  cerrado con números y la mitad que falta es Clase 3; si dicen ≥ 10 %, se justifica reabrir el join con filtro
  (a2) y sabemos cuánto vale como máximo.
- Historia: los recortes de la lista principal y la sonda solo-PubChem ya se hicieron; el censo exhaustivo por
  catálogo pequeño y los recortes de la lista de fuera del pool, no.
- Reglas: son envíos normales; no se extrae información del test por canales laterales. **No propongo** codificar
  estadísticas del test en errores o tiempos de ejecución: está fuera del espíritu de las reglas.
- Coste: 1 día de código, kernels de CPU (sin GPU), 5–7 envíos repartidos en dos días.
- Límite honrado: aun con recuento exacto, pasar de 125 moléculas al test privado tiene un error de ±3–4 puntos
  porcentuales. Sirve para distinguir 3 % de 15 %, no 8 % de 10 %.

**(4.2) Cohorte de "repetición externa": moléculas con espectro medido que no están en train.**
- Qué es: prvsiyan ("What the Library Has Not Heard", 14-11) rehace su pipeline entero sobre 190 moléculas de
  MassBank ausentes de `train.parquet`, y solo acepta la cohorte como juez si reproduce el **orden** de las
  mejoras ya conocidas en el LB y si un reordenador que falló en el LB también falla ahí.
- Para nosotros: las 782 estructuras nuevas de Gluzdov (110 sin espectro en train) más las de MassBank dan una
  cohorte pequeña cuya pertenencia a COCONUT / PubChemLite / PubChem es la real, no la fabricada quitando filas.
  Lo valioso es la **regla de validación del juez** (reproducir pasos conocidos del LB antes de fiarse), que
  aplica nuestra lección "validar la vara antes de decidir".
- Límites (los dice el propio autor): otros aparatos, mezcla de química distinta, y los simuladores pueden haber
  visto esas moléculas. No estima la fracción del test en cada catálogo; solo mejora el juez de beneficio.
- Historia: nuestras cohortes (report A/B, E, beneficio de PubChemLite) salen todas de train; esta sería la
  primera externa. CASMI 2017 ya se miró (90,5 % en train).
- Coste: 1–2 días, CPU. Prueba que la mata: si quedan menos de ~100 moléculas tras quitar las que están en train,
  o si la cohorte no ordena bien ranker (+0,016) e ISDB (+0,014), no se usa.

**(4.3) Triangulación con lo ya sabido (sin coste).** Deducción mía: tenemos la respuesta en la lista en el
46–58 % del test; el ajuste de Bull da Clases 1 + 2 = 48 %; MarvinTMB daba un techo de 0,76 (Clase 3 ~24 %) y el
09-11 reconoce que el líder va camino de desmentir su "máximo realista" de 0,55. Las dos lecturas (falta casi
todo por Clase 3, o falta un 20–30 % que sí está en bases) no se pueden separar sin 4.1.

## 5. Recomendación para el mes que queda

1. **Censo por LB (4.1), esta semana.** Es lo único que convierte la mayor incógnita en un número, cuesta 0 h de
   GPU y decide si el resto del mes va a alcance o a orden. Mi apuesta (confianza media): saldrá que PubChem
   fuera del pool es ≤ 5–8 % del test.
2. **Terminar y enviar el paquete ya acordado** (PubChemLite F5 + GLACIER + librería externa con umbral estricto
   y brazo de "verdad ausente"), sin añadirle catálogos. De esta investigación solo cambia una cosa: la librería
   externa vale como mucho una molécula; que no retrase el paquete.
3. **Puntuador contrastivo propio como segunda opinión en los puestos 2–25 (2a)**, con su prueba previa. Es la
   única señal nueva para ordenar que tiene a la vez artículo en nuestro dominio y pasos de LB públicos.

Lo que **no** haría:
- Más catálogos de estructuras (LOTUS, NPAtlas, ChEBI, LIPID MAPS, PubChem entero, catálogos de proveedores)
  antes de tener el censo.
- Generación para la Clase 3: seis intentos sin LB contando los del foro, y los proxies locales están
  desacreditados por sus propios autores.
- Reordenadores aprendidos de isómeros, reentrenar FPNet para mejorar Tanimoto, priors de masa timsTOF, red entre
  espectros del test: todos con resultado público nulo o negativo en el LB.
- Perseguir el 0,487: es una cadena de un solo pipeline con cientos de versiones ajustadas sobre ~125 moléculas;
  alex chilton mide ±0,002 entre ejecuciones del mismo código y hasta −0,010 al repetir notebooks ajenos.

Expectativa honrada: con 1–3 bien ejecutados, 0,38–0,40 en el LB público, igual que estimó la revisión del 13-11.
Nada de lo encontrado hoy cambia ese techo; sí reduce el riesgo de gastar el mes en alcance que no existe.

## 6. Fuentes

- LB y foro (lectura con la CLI de Kaggle, hoy): hilos 750684, 754732, 754610, 751300, 756504, 746302, 753400,
  753511, 753525 de `enveda-CASMI26-molecule-id-mass-spectra`.
- Notebooks: https://www.kaggle.com/code/ozertuu/0-500-casmi26-dual-neural-physical-isomer ·
  https://www.kaggle.com/code/alexchilton/casmi26-lb-0-488-peaks-to-structures-network ·
  https://www.kaggle.com/code/heliosli/casmi26-0-489 · https://www.kaggle.com/code/prvsiyan/what-the-library-has-not-heard ·
  https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80
- Datasets: https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table ·
  https://www.kaggle.com/datasets/takumuhata/casmi26-extlib · https://www.kaggle.com/datasets/sanpier/casmi-spectrum-model-v1
- Artículos: https://arxiv.org/abs/2602.16507 (código https://github.com/gdewael/ms-mole) ·
  https://arxiv.org/abs/2601.17204 (retirado) · https://arxiv.org/abs/2602.00547 · https://arxiv.org/abs/2511.06259 ·
  https://arxiv.org/abs/2510.23746 · COCONUT 2.0 https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11701633/
- Material descargado (no ejecutado):
  `/private/tmp/claude-501/-Users-gustavohernandezbecerra-Projects-Enveda-CASMI/430c8703-c3d0-4ad8-bd83-685b0081e59b/scratchpad/gap_research/`
