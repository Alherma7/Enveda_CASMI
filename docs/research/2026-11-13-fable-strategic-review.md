# Revisión estratégica independiente (2026-11-13)

Revisión de solo lectura: no se ha entrenado nada, no se ha tocado Kaggle ni ningún fichero existente. Todo lo que
se cita se ha leído hoy en el repositorio o en la memoria del proyecto; donde algo es una deducción mía y no una
medida, lo digo. Límite importante: los notebooks públicos de 0,478–0,487 **no están en disco** (lo último
descargado es del 24-10, frontera 0,465); de ellos solo tengo la nota de memoria del 10-11.

Vocabulario mínimo: un **candidato** es una molécula que proponemos como respuesta; el **pool** es nuestro catálogo
de candidatos (COCONUT, una base de productos naturales, más las moléculas de `train`); un **isómero** es otra
molécula con los mismos átomos enlazados de otra forma (pesa lo mismo, así que la masa no los separa); un
**simulador** predice qué espectro daría una molécula, para compararlo con el medido.

## 1. Diagnóstico: de qué está hecha la diferencia entre 0,369 y 0,487

### 1.1 El hecho que más pesa: en la mitad del test no tenemos la respuesta en la lista

Los envíos recortados del 12/13-10 (`docs/decision-log.md`, punto 7) repartieron el 0,359 de entonces así: primer
puesto 0,299, segundo 0,043, puestos 3–4 0,010, puestos 5–25 0,007. La respuesta correcta está en nuestra lista en
unas 60–75 de las ~130 moléculas públicas. **Entre el 42 % y el 54 % del test nos puntúa cero** porque la respuesta
no está entre nuestros candidatos (punto 19 del mismo documento).

Cuenta mía con esos números: 0,487 × 132 moléculas ≈ 64 "aciertos equivalentes". Si los públicos tuvieran la
respuesta en la lista en las mismas 60–75 moléculas que nosotros, tendrían que ponerla primera casi siempre
(acierto medio 0,86–1,0 dentro de la lista; nosotros sacamos 0,64–0,80). No es imposible, pero es poco creíble.
**Lo más probable es que una parte apreciable de su ventaja sean moléculas que ellos tienen en la lista y nosotros
no.** Esto contradice la conclusión 19(e) del registro ("no hay una palanca grande escondida en ninguna de las dos
mitades") y el consenso del foro "es ordenar, no el pool": ese consenso sale de validaciones donde la respuesta
está en COCONUT por construcción (el "17:1" de `discussion/SOLUTIONS/Six variants, one plateau...txt`), que es el
mismo punto ciego que nuestro report A.

### 1.2 La escalera pública, pieza a pieza, frente a lo nuestro

Fuente: `discussion/SOLUTIONS/2026-10-12/casmi26-public-lineage-0-34-to-0-44.ipynb`,
`2026-10-20/casmi26-13-steps-to-0-456-what-each-one-added.ipynb`,
`2026-10-06/casmi26-v4n-fusion-pubchem-on-public-0-421.ipynb`. Casi todas las cifras son "declaradas por el autor",
de un solo envío.

| Pieza pública | Paso en el LB público | ¿La tenemos? |
|---|---|---|
| Motor propio de Özer: red de huellas + ranker + PubChem en puestos fijos + un simulador | 0,366 | **Sí, equivalente: v43 = 0,369** |
| Segundo motor independiente fusionado (con su propio pool, que incluye ChEBI / LIPID MAPS) | +0,016 y +0,015 en dos bases | No. Nunca probado de verdad (`2026-10-20-audit-of-closed-lines.md`) |
| Simuladores GLACIER / ICEBERG sobre los 40 primeros | +0,004 a +0,011 | No (usamos ISDB, espectros simulados con CFM-ID). **Nunca enviado al LB** |
| Popularidad en el pool | +0,010 | Sí (v43, +0,006) |
| "PubChem join": los candidatos de PubChem compiten con el motor principal y pueden quedar primeros | +0,011 | No (línea cerrada el 08/12-10) |
| De 0,420 a 0,440: promoción de PubChem al primer puesto, GLACIER solo `[M+H]+`, limpieza por identidad | ~+0,02, sin desglose | Solo la limpieza |
| Catálogos nuevos (ChEBI/LIPID MAPS +0,005, PubChemLite +0,004), segundo motor en puesto 2 (+0,005), umbral de promoción (+0,003 a +0,006 en 4 bases) | hasta 0,456 | No |
| De 0,456 a 0,487: retoques de pesos y librería externa de espectros medidos (0,478 → 0,484 al ajustar su umbral) | +0,03 | No |

Mi lectura del reparto de los ~0,12 que nos faltan (estimación, no medida):

- **Alcance** (respuestas que no están en nuestra lista: PubChem con derecho a los primeros puestos, catálogos,
  el pool del segundo motor, librería externa): **~0,04–0,05**.
- **Evidencia nueva para ordenar** (segundo motor, simuladores): **~0,03–0,04**.
- **Retoques y selección sobre el propio LB**: **~0,02–0,03**. La cadena pública son 481 versiones puntuadas sobre
  132 moléculas, el 95 % de los pasos es menor que un error típico y el mismo código repetido difiere hasta 0,006
  (`2026-10-24/dariushafshar-casmi26-the-public-chain-version-by-version.ipynb`). Parte del 0,487 no se repetirá
  en el LB privado.
- **Clase 3** (moléculas que no están en ninguna base): **cero para todos**. Cuatro intentos de generar moléculas
  sin ganancia en el LB: Özer c3r3, b431 (0,419), Toshiko Miyake (hilo guardado hoy) y nuestro FRIGID (0,367).

### 1.3 Dónde creo que nuestro registro se equivoca o se apoya en una vara débil

1. **"La línea de alcance por PubChem se cierra del todo" (12-10).** Se cerró con una sola sonda (lista
   solo-PubChem: 0,011; después 0,014) cuyo error típico es ~0,008–0,010, y la propia hoja reconoce que "no separa
   'hay pocas respuestas en PubChem' de 'no sabemos ordenarlas'" (`2026-10-08-pubchem-join-premise-sheet.md`). La
   lista equivalente pública dio 0,037. La "f efectiva ≈ 5 %" divide por un acierto (0,23) medido simulando con
   moléculas de COCONUT, y el foro avisa de que esas simulaciones exageran hasta ×3: la fracción real puede ser
   ~15 %. Además, la comprobación 4 de la auditoría del 20-10 (ventana de 10 ppm, primera pasada de 5.000,
   duplicados por la clave de la métrica) no se hizo: `src/pubchem_channel.py` sigue con 8,5 ppm y 2.000.
2. **PubChemLite en el pool (02-10) se aparcó con la vara ciega.** La regla fijada antes de medir decía "seguir"
   (neto +0,079 en la población pre-registrada); se rebajó después con report A, que no puede ver el beneficio
   porque sus respuestas están en COCONUT al 99,6 % (decision-log, 5b). El usuario decidió probarlo en el LB y
   **nunca se construyó**. Desde entonces hay prueba en el LB con un pipeline parecido al nuestro (un motor,
   train + COCONUT): 0,258 → 0,267, y 0,273 reentrenando el ranker con el pool nuevo; su validación local también
   predijo daño y se equivocó (`2026-10-24/senanuretin-casmi26-a-bigger-candidate-pool-lowered-my-score.ipynb`).
3. **Los simuladores se aparcaron sin preguntar al LB.** El local dice ~0 en moléculas que el simulador no vio
   (+0,003 [−0,015, +0,021]); el público dice entre +0,004 y +0,011. La hoja de GLACIER termina con la decisión
   pendiente "construir y preguntar al LB (un envío)", y la regla del propio usuario ("comprobar en el LB cuando la
   vara local dice no") no se aplicó aquí.
4. **La vara de adopción hace imposible ganar.** Cada pieza real vale +0,004 a +0,016 y el ruido del LB es
   ~0,013–0,02. Con piezas juzgadas de una en una, ninguna puede "demostrarse". La regla "los cambios pequeños se
   juzgan en paquete" existe desde el 12-10, pero en la práctica todo se ha seguido enviando suelto (v42, v43,
   FRIGID, propagación, class1x).
5. **Un mes ordenando lo que ya tenemos.** Desde el 13-10 casi todo el trabajo (confianza en la librería, detector
   de clase, 23 variables nuevas, class1x) reordena candidatos con las mismas señales, y el punto 14 del registro
   ya concluía que "recombinar las señales actuales no da más". Lo confirma también un reordenador público que
   perdió −0,020 (memoria del 10-11).

## 2. Direcciones propuestas, por orden

### Dirección 1 — Alcance: más respuestas en la lista (PubChemLite en el pool y, después, PubChem con derecho al puesto 1–2)

- **Qué es.** (a) Añadir a nuestro catálogo las ~383.000 moléculas de PubChemLite (una selección pequeña y curada
  de PubChem) y reentrenar el ranker con ese catálogo. (b) Si (a) funciona: dejar que la mejor propuesta de
  PubChem suba al puesto 1 o 2 cuando su encaje sea excepcional y la molécula esté bien documentada, en vez de
  tenerla siempre del puesto 5 hacia abajo (donde como mucho vale 0,2).
- **Evidencia.** LB ajeno en pipeline parecido: +0,009 / +0,015 (senanuretin); escalera pública +0,004
  (PubChemLite), +0,011 ("join"), +0,003 a +0,006 en cuatro bases (umbral de promoción); hilo de hoy: forzar los
  candidatos de PubChem a puestos fijos costó −0,022 a Sophie (ella misma lo llama ruido, ±0,02). Medida propia: la
  mitad del test sin respuesta en la lista. **En contra:** nuestras sondas 0,011 / 0,014; Bull (puestos fijos
  0,295 → 0,288); las reglas de promoción aisladas dieron −0,002 a +0,004 en la lectura del 12-10; ChEBI + LIPID
  MAPS y "top-250k por artículos" restan (−0,005, −0,021): cada catálogo añade señuelos.
- **Ganancia esperada en el LB:** (a) −0,005 a +0,015; (b) 0 a +0,015 más. Central conjunta ~+0,01.
- **Coste (estimación mía).** (a) 1–2 días: huellas de las moléculas nuevas (~30 min de CPU según la hoja del
  02-10), reconstruir las tablas del ranker con el pool ampliado (la reconstrucción anterior tardó ~4 h de CPU, en
  la terminal del usuario) y reentrenar; 0 h de GPU; 1–2 envíos. (b) medio día de código, 0 h de GPU, 1 envío.
- **Primera comprobación barata que puede matarla.** Antes de construir nada: con `src/pubchemlite.py` y las
  tablas guardadas, contar cuántos candidatos añade PubChemLite por ventana de masa en moléculas tipo test y
  repetir el coste local con el ranker actual (no la fórmula del 02-10). Si el coste en la Clase 2 dentro del pool
  es peor que −0,03, no se sigue. Para (b): frecuencia con la que la regla se dispara en report A/B y cohorte E,
  donde la respuesta sí está en el pool (es el control de "verdad presente": cada disparo ahí es un daño); si se
  dispara en más del ~3 % de esas moléculas, no se envía.
- **En qué se diferencia de lo cerrado.** PubChemLite no está cerrado: quedó "aparcado como envío futuro" (5b) y
  la línea de catálogos está "abierta, sin evidencia" tras la corrección del 20-10. Lo nuevo es la prueba de LB de
  un tercero y el reentrenamiento del ranker con el pool. (b) sí pertenece a una línea cerrada (alcance por
  PubChem; popularidad en el canal lleva 1 fallo de 2): sería el **segundo y último intento**, solo si (a) da
  señal, y lo nuevo es el dato de Sophie y que la sonda que cerró la línea no distinguía las dos explicaciones.
  No se propone ChEBI / LIPID MAPS ni PubChem entero.
- **Vara.** No hay vara local validada para el beneficio (ninguna de nuestras cohortes tiene la respuesta fuera
  del pool). Lo local solo puede vetar; decide el LB, dentro de un paquete (ver "Cómo juzgar").

### Dirección 2 — Simulador GLACIER en el envío, como pieza de paquete

- **Qué es.** Para los ~40 mejores candidatos de cada molécula, un modelo predice su espectro y se compara con el
  medido; ayuda a separar isómeros. Hoy solo tenemos espectros simulados precalculados (ISDB) para una parte del pool.
- **Evidencia.** Artículo y código (ms-pred); público: +0,004 a +0,011; propia: `[M+H]+`, ventana 40: +0,003
  [−0,015, +0,021] en moléculas no vistas, A1 +0,0105, sin daño en ningún corte; con peso 1,0, A2 +0,047
  (`2026-10-13-glacier-premise-sheet.md`, auditoría del 20-10). **En contra:** Bull ve ~0 en moléculas fuera de
  MassSpecGym; Sophie, al doblar el peso del simulador, 0,367 → 0,360.
- **Ganancia esperada:** 0 a +0,010. Sola es invisible; solo tiene sentido dentro del paquete.
- **Coste.** 1–2 días para la etapa de inferencia (la instalación sin internet ya pasó el 09-10; el kernel
  `kaggle/glacier_simulate` existe; 193 espectros por segundo medidos) y ~1–2 h de GPU por envío puntuado: unas
  4–6 h de GPU en total.
- **Comprobación barata.** Prueba en seco de tiempo y memoria en el kernel con 12 moléculas; y repetir la medida
  local con el pico del precursor quitado y peso 1,0 (punto 6 de la auditoría). Si A1 o A2 dan daño, fuera.
- **Diferencia con lo cerrado.** La línea está aparcada con 0 fallos de 2, no cerrada. No se propone entrenar la
  red de huellas con simulados (cerrado el 09-10) ni meterlo como variables del ranker (descartado el 13-10).
  Lo nuevo es únicamente hacer la pregunta al LB que la hoja dejó pendiente.

### Dirección 3 — Librerías externas de espectros medidos, con control de "verdad ausente"

- **Qué es.** Añadir como referencias las versiones recientes de GNPS, MassBank y MoNA (permitidas por el
  organizador). Si una molécula del test tiene ahí un espectro medido, pasa de "sin referencia" a "con referencia".
- **Evidencia.** Público: 0,478 → 0,484 al ajustar el umbral (memoria del 10-11; notebook no disponible en disco).
  Sophie (hilo de hoy): +0,09 a +0,11 en local cuando la respuesta está en la librería, −0,07 a −0,30 cuando se
  quita, y **neto en el LB 0,360 → 0,361**.
- **Ganancia esperada:** 0 a +0,006.
- **Coste.** 1 día; 0 h de GPU.
- **Comprobación que puede matarla (1 h de CPU tras la descarga).** Contar cuántas moléculas **nuevas** (que no
  estén ya en `train.parquet`, que incluye copias de esas mismas librerías) aportan en el rango de masas del test.
  Si son pocos miles, se cierra sin construir. Si se sigue: brazo con la verdad presente y brazo con la verdad
  quitada, obligatorios.
- **Diferencia con lo cerrado.** Línea nueva (propuesta el 10-11, sin hoja). Va tercera porque el único dato de LB
  limpio es un empate.

### Lo que no propongo ahora: el segundo motor independiente

Es la pieza pública más grande sin probar (+0,015), pero exige otra red, otro pool y otra fusión: una o dos
semanas y GPU, y la evidencia pública está repartida (+0,016 en la cadena principal; +0,001 a Aryan con su motor
propio; −0,012 a starkhushi). Solo lo abriría si las direcciones 1 y 2 dan señal y queda calendario.

### Cómo juzgar (cambio de proceso, sin romper las reglas del usuario)

Construir las piezas 1(a), 2 y, si sobrevive, 3; enviarlas **juntas** contra v43 y, el mismo día, el paquete sin
cada pieza. La suma esperada (+0,01 a +0,03) es lo único que el LB puede ver. Cada pieza conserva su hoja, su
veto local y su contador de fallos. Para la selección final: v43 como envío seguro y el mejor paquete como segundo.

## 3. Una cosa que dejaría de hacer

**Dejar de reordenar los candidatos que ya tenemos con las señales que ya tenemos** (pesos entre clases, confianza
en la librería, variables nuevas del ranker derivadas de las mismas fuentes), y dejar de cerrar líneas de alcance
con report A: sus respuestas están todas en nuestro pool, así que por construcción solo ve el coste y nunca el
beneficio. Cinco semanas de ese trabajo han dado +0,010 en total, todo dentro del ruido.

## 4. Respuesta honrada a "¿se puede cerrar la diferencia?"

Con pipeline propio y un mes (cierre el 14-12): **no hasta 0,487**. Lo realista, si dos de las tres direcciones
salen bien, es **0,38–0,40** en el LB público. Para acercarse a 0,45 haría falta reconstruir casi toda la pila
pública (segundo motor, simuladores, PubChem compitiendo, catálogos), que son semanas y choca con la decisión del
13-10 de no usar piezas públicas hechas. Dos matices: parte del 0,487 es ajuste al LB público y no se repetirá en
el privado; y la Clase 3, que puede ser entre un cuarto y la mitad del test, vale cero para todos, así que la
distancia real en el privado será menor que la que hoy se ve.
