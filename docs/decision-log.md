# CASMI 2026 — estado, decisiones y opciones (a 2026-10-13)

Documento vivo para no perder nada entre sesiones. Detalle numérico completo en `README.md` (sección "Next steps"),
specs y planes en `docs/superpowers/`, estudios en `docs/research/`. Cada entrada dice **qué se probó, qué salió y qué
se decidió**; las cifras de LB son del leaderboard público.

## 0. Resumen vigente (2026-10-12)

Este bloque manda sobre lo que sigue cuando haya contradicción; las secciones de abajo conservan el historial tal
como se escribió. El estado y el plan completos están en `docs/research/2026-10-12-status-and-plan.md`.

- **Referencia: kernel v35, LB 0,359** (ranker sin compuerta con la Clase 1 al 80 %, red de huellas entrenada con
  todo `train`, ISDB sumado a la salida del ranker con peso 0,25, PubChem en los puestos 5, 10, 15, 20 y 25). Puesto
  1.320 de 3.111 el 2026-10-12; 1.º 0,491; mejor notebook público 0,438 declarado (su base, 0,433–0,435 comprobado).
  Alternativas guardadas para la selección final: v34 (0,354) y v29 (fórmula, 0,336). La competición cierra el
  2026-12-14.
- **Anticuado más abajo:** el primer punto de la sección 1 (0,336 como configuración adoptada), "En curso (Kaggle
  GPU…)", "todo integrado en `master`… no queda ninguna rama abierta" (hoy todo está en `reach-channels`, sin fusionar
  y sin copia remota), el kernel "en v20 con `bag4`" (secciones 1 y 6), la última fila de la cronología y el punto 7
  de la sección 5 sobre la fecha límite. Las prerregistraciones ya no van al `README.md` (congelado el 09-30) sino a
  las hojas de `docs/research/`.
- **Vara de ruido única (aprobada el 2026-10-12): 0,013.** Una diferencia de LB menor es "no se sabe": ni mejora ni
  fallo. Los cambios pequeños se juzgan en paquete. Un paquete se adopta solo si supera a la referencia en ≥ 0,013.
  Sustituye a las cifras 0,006, 0,013, 0,014 y "≥ 0,03" que conviven más abajo. Con esta vara, de los pasos desde
  0,317 solo el ranker en igualdad de condiciones (+0,016) e ISDB sobre el ranker (+0,014) cuentan como
  demostrados; ISDB dentro del ranker (−0,006) pasa de "daño" a "no se sabe".
- **Métrica v14 (recálculo del LB del 2026-10-09):** quita la estereoquímica antes de canonicalizar tautómeros.
  Nuestras notas no cambiaron. `src/evaluate.py` la reproduce desde el 2026-10-12; las tablas locales guardadas
  llevan la clave anterior (difiere en ~0,3 % de las estructuras).
- **Resultados posteriores al 2026-10-08:**
  1. **2026-10-09, red de huellas entrenada con espectros simulados por ICEBERG (brazo T): NO pasa.** B2 no vistas
     −0,007 [−0,019, +0,004] (listón ≥ +0,02 con IC > 0); A1 +0,002. Solo gana en moléculas que el simulador vio al
     entrenar (B2 vistas +0,011). Hoja `2026-10-05-fpnet-simulated-training-sheet.md` cerrada; notebook 21. Por la
     regla aprobada el 10-06 era el fallo 2 de 2 de la línea de simuladores.
  2. **2026-10-09, instalación de ICEBERG sin internet: pasa** (32,7 espectros por segundo en una T4).
  3. **2026-10-12, quitar duplicados de la lista enviada por la clave de la métrica:** implementado y apagado
     (`METRIC_DEDUP`); en la última salida real, 8 de 400 listas con repetidos, ninguno por encima del puesto 5.
     Ganancia esperada ~0.
  4. **2026-10-12, fusión por posiciones de la fórmula y el ranker: NO pasa.** B2 −0,003 [−0,008, +0,002] (listón
     ≥ +0,005), A1 −0,008 [−0,017, −0,001] (listón ≥ −0,005); empeora de forma monótona con el peso. Reproducido por
     una revisión independiente. La fórmula casi no sabe nada que el ranker no sepa. Notebook 22.
  5. **2026-10-12, línea de simuladores reabierta por el usuario**, condicionada: primero los envíos de diagnóstico;
     después, si procede, una medida barata de GLACIER en local. Contador a cero. No incluye entrenar la red con
     simulados.
  6. **2026-10-12, cuatro envíos de diagnóstico** (no candidatos): la referencia recortada a 1, 2 y 4 candidatos y
     la lista "solo PubChem". Predicciones y notas en la sección 11.5 del plan.
  7. **2026-10-12/13, reparto de la nota por puestos (envíos recortados a 1, 2 y 4 candidatos):** 0,299 / 0,342 /
     0,352 de 0,359. Primer puesto 0,299, segundo 0,043, puestos 3–4 0,010, puestos 5–25 0,007. La correcta está en
     la lista en unas 60–75 de 130 moléculas. Comparado con las validaciones locales (hoja del 10-13): el LB se
     parece a report B en los dos primeros puestos y tiene un tramo medio (3.º–25.º) tres o cuatro veces más fino;
     en el test la correcta o está arriba o no está.
  8. **2026-10-13, hoja de GLACIER** (`2026-10-13-glacier-premise-sheet.md`): regla fijada antes de medir (pasa si
     B2 no vistas ≥ +0,020 sin daño en report A; zona gris entre 0 y +0,020; falla si ≤ 0 o hay daño). Kernel de
     simulación escrito (`kaggle/glacier_simulate`), pendiente de que lo lance el usuario. Medida exploratoria del
     mismo día: ICEBERG con ventana de 40 y solo `[M+H]+` da B2 no vistas +0,017 [+0,002, +0,034] frente a +0,011
     con el protocolo del 10-08; no decide nada.
  9. **2026-10-13, tercer juez local (cohorte E):** 500 de las 8.964 estructuras que solo están en `enveda-180`,
     fuera del entrenamiento de la red de huellas y fuera de MassSpecGym. Código y test escritos
     (`build_ranker_dataset.py --e180`); pendiente de que el usuario construya la tabla. Sus dos usos originales
     (popularidad, PubChem) ya no existen; se usa para juzgar simuladores.
  10. **2026-10-13, GLACIER medido: zona gris.** Ventana de 40, a = 0,5, solo `[M+H]+`: B2 no vistas +0,0186
      [+0,003, +0,035] (listón +0,020), A1 +0,0105, sin daño en ningún corte. Empata con ICEBERG en B2 no vistas y lo
      mejora en la Clase 1; los dos juntos, peor. Simulación: 17 min de GPU, 193 espectros por segundo. No se
      construye solo; siguiente paso, la misma medida en la cohorte E. No cuenta como fallo (contador 0 de 2).
  11. **2026-10-13, cohorte E construida: no sirve como juez.** La referencia la acierta casi siempre a la primera
      (MRR 0,938; primera en el 89 %); margen máximo +0,062. La red de huellas sola pone la correcta primera en el
      78 %: `enveda-180` es demasiado homogénea. No se simulan sus candidatos. Fase 2.2 del plan cerrada. GLACIER se
      queda en zona gris, pendiente de que el usuario decida si se aparca o se pregunta al LB.
  12. **2026-10-13, revisión independiente de la hoja "GLACIER como variables del ranker": NO se ejecuta.** "No
      vista" estaba mal definido desde el 10-05 (fuera del entrenamiento de MassSpecGym, pero sus partes de
      validación y prueba se comportan como vistas). En las 164 moléculas de report B de verdad fuera de MassSpecGym,
      GLACIER da +0,003 [−0,015, +0,021] e ICEBERG +0,008: el +0,019 venía de 82 moléculas de validación y prueba.
      Sin señal en moléculas como las del test, no hay nada que meter en el ranker. Línea de simuladores aparcada
      sin construir nada (0 de 2). **Regla nueva: "no vista" = fuera de MassSpecGym en cualquiera de sus partes.**
      Las cifras de ICEBERG del 10-05 y el 10-08 quedan igualmente rebajadas. Además: emparejar la energía y
      restringir a la misma fórmula (receta pública) empeoran en nuestros datos.
  13. **2026-10-13, diagnóstico de dónde pierde el ranker** (`scripts/ranker_loss_anatomy.py`, notebook 24, pendiente
      de que lo ejecute el usuario; solo tablas guardadas). (a) Cuando la correcta queda segunda, casi la mitad son
      casi empates (margen < 0,25 desviaciones). (b) Con las contribuciones del propio modelo: en la Clase 2 toda la
      ventaja del ganador la pone la **librería** (A2 116 %, B2 111 % de la ventaja); en la Clase 1 es al revés, la
      librería empuja a la correcta y la **red de huellas** al ganador. Es una sola decisión mal tomada en los dos
      sentidos: fiarse o no de una coincidencia de librería. (c) Saber la clase valdría **+0,051 [+0,044, +0,058]**
      en la Clase 2 (1.911 moléculas) y +0,080 en A2, con los dos rankers ya entrenados (peso de Clase 1 0,26 y
      0,9). (d) Una regla por umbral de la mejor coincidencia de librería no sirve en report A (ningún umbral mejora
      las dos clases). Siguiente paso a acordar: un detector de clase aprendido que elija entre los dos rankers.
  14. **2026-10-13, detector de clase para elegir entre dos rankers: parado por su corte previo, sin construir nada**
      (`2026-10-13-class-gate-sheet.md`). El detector acierta la clase (0,92) pero recoge +0,001 de un premio de
      +0,054: el premio está en moléculas de Clase 2 con una coincidencia de librería alta con otra molécula, que
      es justo donde la clase no se distingue. No mejora lo que da bajar el peso global, que el LB ya descartó.
      Matices al punto 13: "toda la ventaja la pone la librería" vale solo cuando la correcta queda segunda (73 % /
      50 % del 3.º al 5.º; ~30 % más abajo) y es en parte mecánico (la correcta tiene coincidencia 0 por
      construcción). **Conclusión de la línea de orden: hace falta información nueva sobre si una coincidencia de
      librería es de la misma molécula o de una parecida; recombinar las señales actuales no da más.** Pendiente
      de saber: si la Clase 1 del test se comporta como `class1_tims` (insensible) o como report A (muy sensible);
      decide el signo de cualquier cambio entre clases.
  15. **2026-10-13, comparador aprendido preentrenado (MS2DeepScore) para la confusión con la librería: PASA tras
      corregir un error de preparación** (`2026-10-13-learned-comparator-premise-sheet.md`, notebook 25). La primera
      ejecución pasó los espectros sin limpiar y dio "no pasa" (report A +0,015, aparato del test +0,030); se anotó
      como cerrado y era incorrecto. Una auditoría independiente pedida por el usuario lo encontró. Con la limpieza
      que exige la documentación del modelo: report A **+0,071 [+0,027, +0,116]**, aparato del test **+0,056
      [+0,035, +0,076]**; listón +0,03 en los dos. En orden es pequeño: +0,011 en A1 y +0,010 en A2 sobre lo que ya
      dan las variables actuales (techo +0,079 / +0,069); en el LB, del orden de +0,005. El juez del aparato del test
      está mezclado con el aparato de la referencia y no decide solo. Pendiente: preguntar por MSnLib y decidir si se
      lleva al ranker. **Lección: antes de dar por negativa una prueba con un modelo ajeno, comprobar que se le
      pasan los datos como su documentación indica.**
  16. **2026-10-13, auditoría de la línea de orden: matices al punto 13.** "Toda la ventaja la pone la librería" es
      la media de una mezcla: cuando la correcta queda segunda, el ganador tiene coincidencia de librería en el 63 %
      de los casos de A2 y en el 34 % de los de B2; ahí la librería pone toda la ventaja, y en el resto la ponen la
      red de huellas, los análogos y la fórmula. La confusión con la librería es la causa dominante de la mitad a
      dos tercios de los segundos puestos de A2 y de un tercio de los de B2, no de todos. El premio de saber la clase
      (+0,051) es el 8 % de la pérdida de orden de la Clase 2 en report B y el 21 % en A2. La tabla de la regla por
      umbral del cuaderno 24 usaba el ranker de 0,9 como opción por defecto en vez de la referencia; con la
      referencia la conclusión (ningún umbral mejora las dos clases) se mantiene. El corte que paró el detector de
      clase (+0,001 frente a +0,015) está bien.
  17. **2026-10-13, segunda revisión independiente ("¿está agotada la línea de orden?"): casi, con una excepción sin
      examinar.** (a) Volvió a probar la recombinación de seis formas (objetivo, hiperparámetros, parada temprana,
      escalado antes de ISDB, 24 variables de contexto, un segundo motor propio sin librería fusionado por puestos):
      todo nulo o un movimiento a lo largo del mismo equilibrio entre clases. (b) **Excepción: `class1_tims` lleva
      el 48 % del peso de entrenamiento del ranker y no se parece a nada del test**: la red de huellas entrenó con
      esos mismos espectros (un ranker solo con red de huellas y fragmentos saca 0,941 ahí y 0,513 en A1). Quitarla,
      en una prueba ligera de la revisión (exploratoria, 2 semillas): Clase 2 +0,005 a +0,010, A2 +0,006 a +0,018, A1
      +0,007 a +0,024, ningún corte honrado peor que −0,001. En el LB serían +0,003 a +0,006. Sin repetir con la
      configuración completa. (c) La insensibilidad de `class1_tims` al peso de clase es por esa fuga, no por el
      aparato: la Clase 1 del test se parecerá a report A (estimación de la revisión: 85–90 %). (d) En report B, la
      mitad de la pérdida de orden está en moléculas sin dilema de librería: es señal base débil, que ningún cambio
      del ranker arregla. (e) Los sorteos de espectros usan 3,0 por molécula (test visible); `enveda-np-examples`
      tiene 4,7: la Clase 1 local puede ser pesimista. (f) La fusión pública de dos motores es independiente porque
      el segundo tiene otros codificadores y otros candidatos; no hay análogo barato con nuestras tablas.
  18. **2026-10-13, ranker entrenado sin `class1_tims`: PASA** (`2026-10-13-ranker-without-tims-sheet.md`, notebook
      26). Con la configuración completa y peso de Clase 1 0,615 (misma proporción que hoy entre la Clase 1 fiable y
      la Clase 2): Clase 2 de entrenamiento **+0,0089 [+0,003, +0,015]**, `class1_np` −0,001, A1 +0,014, A2 +0,009,
      B2 +0,007 (los tres últimos con el 0 dentro del intervalo). Mejora las dos clases a la vez, cosa que mover el
      peso no consigue. En el LB, del orden de +0,003: pieza de paquete. Riesgo sin medir: era el único grupo donde
      el ranker veía a la red de huellas conociendo la molécula. Falta entrenar la bolsa final para poder enviarlo.
      **MSnLib, la fuente del comparador que faltaba por aclarar, es `pluskal_ms2`: ya está en `train.parquet`
      (descripción oficial de los datos) y es CC BY 4.0.** Las cuatro fuentes del comparador quedan así dentro de
      los datos de la competición o permitidas por nombre; la pregunta al organizador pasa a ser una confirmación.
  19. **2026-10-13, diagnóstico de la mitad del test cuya respuesta no está en nuestra lista** (solo datos en disco,
      documentos y envíos ya hechos; sin experimento). (a) **No es un fallo de nuestro pipeline.** En el aparato del
      test la correcta entra entre los candidatos el 97–100 % de las veces (report A 97 %, `class1_tims` y cohorte E
      100 %); los 7 fallos de report A son espectros con la masa mal anotada (>1.000 ppm). El 21 % que falla en
      report B es error de calibración de las librerías públicas (10–15 ppm frente a 2 ppm en timsTOF) y no se
      traslada al test. (b) **Tampoco es que esté más allá del puesto 25:** eso pasa en el 4 % de A2 y el 10 % de B2.
      Juntando (a) y (b), solo entre el 2 % y el 7 % del test está en nuestro pool y fuera de la lista. (c) **El resto,
      entre el 36 % y el 50 % del test, tiene la respuesta fuera de nuestro pool** (COCONUT + train). Se reparte entre
      moléculas que no están en ninguna base (Clase 3: el foro estima 39 %; el techo de 0,76 del 2.º del LB apunta a
      ~24 %) y moléculas que están solo en PubChem (entre 0 y 26 % según cuál de las dos cifras valga). Desde local no
      se puede saber: nuestras validaciones tienen la correcta en el pool por construcción. (d) **Lo único medido en
      el LB sobre esa bolsa:** nuestra lista solo-PubChem dio 0,011 y la equivalente pública 0,037; integrada en la
      lista final, a los públicos les dio +0,011 en un notebook y +0,001 en otro, y la popularidad dentro de esa
      lista, +0,004. Generar moléculas nuevas no tiene evidencia de ganancia. (e) **Conclusión: no hay una palanca
      grande escondida en ninguna de las dos mitades.** Los 0,44 públicos son una pila de unas ocho piezas de +0,004
      a +0,016 (fusión con un segundo motor, popularidad, simuladores, PubChem integrado, limpieza de duplicados);
      nuestras medidas de estos días confirman ese tamaño pieza a pieza. La decisión abierta desde el 10-12
      (pipeline propio o piezas públicas) es la que determina hasta dónde se puede llegar.
  20. **2026-10-13, decisión del usuario sobre el objetivo (abierta desde el 10-12): pipeline propio, pieza a pieza**
      ("seguir pieza a pieza"). No se usan piezas públicas ya hechas. Estimación realista anotada antes de decidir:
      acabar en torno a 0,37–0,38. Piezas con evidencia propia a día de hoy: ranker sin `class1_tims`, comparador
      como variables del ranker y, con menos apoyo local, GLACIER. Se envían en paquete (regla del 10-12).
  21. **2026-10-13, etapa de "confianza en la librería" con el comparador: no se construye, y el "pasa" del punto 15
      queda rebajado a no demostrado** (`2026-10-13-library-trust-stage-sheet.md`). La revisión independiente previa
      encontró, y se comprobó después: (a) la ganancia del comparador en report A es el recuento de referencias (sus
      puntuaciones son un máximo sobre las referencias del candidato): con el recuento en la base aporta +0,002
      [−0,013, +0,015], no +0,071; (b) las cifras de "actuar" no cobraban nada por bajar a la correcta; (c) el
      diseño, ejecutado por la revisión, falla su regla: `class1_tims` −0,058, cohorte E −0,014, A1 +0,0005. No se
      pregunta al organizador por el modelo. Fallo 1 de 2 de la línea "mejorar el ranker". **De las piezas del
      punto 20 queda en pie una: el ranker sin `class1_tims`.** Lección: una variable que es un máximo (o una suma)
      sobre un número variable de elementos lleva dentro ese número; hay que controlarlo antes de creerla.
   22. **2026-11-15, censo por LB de lo que está fuera del pool** (`2026-11-15-lb-census-sheet.md`, 3 envíos de
       diagnóstico de CPU): solo-F5 hasta 25 → 0,007; recortado a 1 → 0,007 (1 molécula del LB, primera); solo
       PubChemLite completo → 0,003 (los señuelos empujan esa misma respuesta hacia abajo). F5 vale ~1 molécula y se
       queda en el paquete; no se buscan más porciones de PubChemLite. N ∈ {134, 137, 144, 147}.
- **Reglas del foro nuevas (2026-10-12):** permitidos por nombre GNPS-NIST14-MATCHES, versiones nuevas de GNPS,
  MassBank y MoNA, Enveda-180 de Zenodo, GLACIER, DreaMS, ChEBI y LIPID MAPS. Sin respuesta: los recuentos de
  artículos de PubChem ("popularidad") como variable. Hilos en `discussion/CLARIFICATIONS/`.
- **Pendiente del usuario:** el objetivo (pipeline propio o piezas públicas), ejecutar los notebooks 20, 21 y 22, la
  columna "origen" de la tabla de descartes del notebook 12, y una copia remota del repositorio (aplazada).

## 1. Dónde estamos

- **Configuración adoptada desde 2026-10-03: LB 0.336** = la de 0.330 con FPNet R1+R2 reentrenadas con todo train (`RUN = "r1r2_full"`, kernel v27; pesos `fpnet_{s,m}_ctr_aug_full.pt`; ver 4d y la hoja 2026-10-03). Ojo: con estos pesos report A/B están dentro del entrenamiento; las medidas locales siguen haciéndose con R1+R2 antiguos. v23 (0.330) queda como alternativa para los envíos finales.
- **Canal PubChem encima (kernel v29, `PUBCHEM_SLOTS = (5, 10, 15, 20, 25)`, dataset `casmi2026-pubchem`): LB 0.336**, empate con v27 → adoptado por el listón pre-registrado (≥ 0.336), sin ganancia demostrada (esperado +0.001 a +0.006, invisible a tres decimales). v27 queda como alternativa equivalente. Detalle en la hoja 2026-10-03, "Envíos".
- **Rumbo desde 2026-10-04 (acordado con el usuario): parar experimentos y envíos hasta recuperar el suelo.**
  Diagnóstico: desde el 2026-10-01 todo se midió con scripts y hojas, sin notebooks (el 09 quedó como esqueleto; ya
  relleno) y sin literatura (`RESOURCES.md` no se actualiza desde el 09-26); las decisiones recientes se apoyan en
  notebooks públicos, medidas propias y envíos de prueba, y cada mejora adoptada desde 0.317 (+0.010, +0.003, +0.006,
  +0.000) cabe dentro del ruido de un envío (~0.013). El objetivo es mejorar el score **sin perder el aprendizaje**.
  Plan, en este orden:
  1. **Notebooks de recuperación**, solo lectura de tablas ya guardadas, formato de cuatro partes, los ejecuta el
     usuario: `10_isdb_fpnet` (escalera del LB, ISDB, FPNet, predicción local frente a LB), `11` (combinación de
     señales), `12` (PubChem, generación y síntesis). El 12 cierra con la **tabla de descartes**: qué evidencia cerró
     cada línea, si supera el ruido y si es nuestra o del foro. Descartes a revisar ahí: el ranker (falló en nuestras
     cuatro variantes pero el público de Özer da 0.354 con uno; al nuestro le faltaba señal nueva) y el simulador
     ICEBERG (apartado por instalación en Windows, no por evidencia).
     **Hecho el 2026-10-05:** notebooks 09, 10, 11 (`11_combination`) y 12 (`12_reach_and_discards`) ejecutados por
     el usuario y con hallazgos rellenos. Las tablas del 11 y del 12 salen de `scripts/combination_rules.py --save`
     y `scripts/pubchem_channel_report.py --analyze --save`. Síntesis (notebook 12, apartado 5): de 0.336, 0.317
     está demostrado y los últimos 0.019 son probables; falta una **señal de ordenación nueva** (no candidatos, ni
     pesos, ni otra forma de combinar, ni más red del mismo tipo); las ideas públicas reimplementadas suman 0.172 de
     LB y las propias 0.013; la hipótesis "FPNet v2 es mejor red y la frena la fórmula" baja a no demostrada
     (+0.007 ± 0.008 con FPNet sola). La columna "origen" de la tabla de descartes está pendiente de revisión por
     el usuario.
  2. **Revisión de literatura antes de elegir la siguiente línea**, anotada en `RESOURCES.md`, con los mismos
     criterios para todas (ganancia documentada y en qué condiciones, licencia, si cabe en el kernel):
     (a) simuladores de espectros que puntúen todos los candidatos; (b) modelos que generan la molécula desde cero
     para la Clase 3 (MS2Mol, DiffMS…), que apenas hemos tocado: solo la premisa de derivación de análogos del
     2026-10-03; (c) qué hicieron los ganadores de CASMI 2017 y 2022 y qué de eso es legal y viable aquí
     (SIRIUS/CSI:FingerID: comprobar licencia y dependencia de NIST).
  3. **Regla fija desde ahora:** hoja de experimento → script que guarda tablas → notebook que ejecuta el usuario →
     decisión. Cada línea declara su base: artículo, notebook público/foro o solo medida propia. Solo apuestas que
     añadan información nueva con efecto documentado ≥ 0.02; nada de retoques por debajo del ruido.
  4. **Hecho el 2026-10-05: revisión de literatura (`RESOURCES.md`) y primera línea elegida, simulador ICEBERG
     sobre todos los candidatos** (hoja `docs/research/2026-10-05-iceberg-experiment-sheet.md`, notebook
     `13_iceberg_premise`). **La premisa no pasa: fallo 1 de 2.** En las 274 moléculas de report B que el simulador
     no vio al entrenar, ICEBERG +0.005 [−0.005, +0.014] e ISDB + ICEBERG +0.010 [−0.001, +0.022] (listón: ≥ +0.02
     con IC > 0); en las que sí vio, +0.019 y +0.020 con IC > 0. Clase 1 sin daño. ICEBERG ordena como en la
     literatura (correcta 1.ª 30 %) pero en nuestros fallos prefiere la correcta el 52 % de las veces (azar 50 %).
     Lección: cualquier modelo preentrenado con librerías públicas se cruza con report A/B antes de medirlo; report A
     solo tiene 36 moléculas limpias para modelos entrenados con MassSpecGym. Envío de sondeo: cumple la condición
     local, pero el usuario decide **no enviarlo** (~20 horas de GPU para simular todo el pool, mejor caso local
     +0.010). FPNet entrenada con espectros simulados (paso 2b) no queda decidida por este resultado; su hoja es
     `docs/research/2026-10-05-fpnet-simulated-training-sheet.md`, pendiente de aprobar.
  5. **2026-10-06: segundo modelo (ranker sin compuerta, receta pública), sonda al LB = 0.333** (kernel v30; hoja
     `docs/research/2026-10-06-second-engine-inventory-sheet.md`, notebook `14_second_engine_stage1`). Ranker de 38
     variables con la Clase 1 al 80 % del peso, entrenado con todos los grupos (report A incluido), sobre FPNet
     `r1r2`, sin ISDB, sin FPNet entrenada con todo y sin PubChem. La fórmula en esas mismas condiciones dio 0.317:
     **+0.016, por encima del ruido (0.006)**, y a 0.003 de la referencia completa (0.336) sin sus tres últimas
     piezas. Primer ranker que gana a la fórmula en el LB; lo que cambió respecto a los cinco anteriores es el peso
     de la Clase 1 (antes la estropeaban). Según la lectura fijada antes del envío, la etapa 2 sigue. No se adopta
     como referencia (0.333 < 0.336). La predicción de Claude (0.30–0.32) falló: la ganancia local en grupos con
     coincidencia de librería sí llegó al LB esta vez.
  6. **2026-10-06: NUEVA REFERENCIA = kernel v31, LB 0.340**: el ranker del punto 5 con la FPNet entrenada con todo
     (`RUN = "r1r2_full"`) y el canal de PubChem (5, 10, 15, 20, 25), sin ISDB. Adoptada por el listón fijado antes
     (≥ 0.336); +0.004 sobre el v29 está dentro del ruido. El v29 (fórmula, 0.336) queda como alternativa para la
     selección final. Pruebas de peso de la Clase 1 a propuesta del usuario, misma configuración que el v30: 90 % →
     0.332 (v32), empate con el 80 %; 65 % → 0.326 (v33), pierde (−0.007); el peso se queda en 80 %. Siguiente candidato: ISDB como variable del ranker.
  7. **2026-10-06: NUEVA REFERENCIA = kernel v34, LB 0.354**: el v31 más ISDB sumado a la salida del ranker, sin
     reentrenar: orden = z(puntuación del ranker) + 0.5 · z(similitud ISDB) (`Channel2Params.ranker_u`,
     `ISDB_RANKER_U = 0.5` en el kernel; hoja del segundo modelo, sección "ISDB con el ranker"; notebook
     `15_isdb_with_ranker`). **+0.014 sobre el v31, mejora demostrada** (listón fijado antes: ≥ 0.346). Local, report
     A: Clase 2 +0.048 [+0.026, +0.071], Clase 1 +0.009. Apoyo: medición propia (ISDB dio +0.013 a la fórmula) y la
     receta de un notebook público; ningún artículo. Salvedad: la ganancia depende de que la molécula correcta
     tenga espectro simulado (78 % en report A, 42 % en report B). El v31 (0.340) y el v29 (fórmula, 0.336) quedan
     como alternativas para la selección final. Pendiente de acordar: ISDB como variables del ranker (paso 2).
  8. **2026-10-07: NUEVA REFERENCIA = kernel v35, LB 0.359**: el v34 con ISDB a la mitad de peso
     (`ISDB_RANKER_U = 0.25`). Adoptada por el listón fijado antes del envío (≥ 0.354, igualar la referencia);
     **+0.005 sobre el v34 está dentro del ruido (0.006): no es mejora demostrada** (listón ≥ 0.360). Local
     (notebook 15): Clase 2 +0.044, Clase 1 +0.018 sobre el ranker solo; castiga menos a las correctas sin espectro
     simulado (−0.031 / −0.033 frente a −0.072 / −0.048 con 0.5). El v34 (0.354) queda como alternativa para la
     selección final. En curso: ISDB como variables del ranker (paso 2; hoja del segundo modelo).
  9. **2026-10-07: ISDB como variables del ranker (paso 2) → LB 0.353 (kernel v37), NO se adopta; fallo 1 de 2**
     de la sublínea ISDB-con-ranker. Ranker reentrenado con 6 variables ISDB (incluida la de cobertura), sin
     término por fuera. Local frente a la referencia: Clase 2 +0.014 [−0.002, +0.029], Clase 1 +0.004 (sin veto);
     LB −0.006 respecto al v35, daño por el listón fijado antes (≤ 0.353). No corrige la pérdida de las correctas
     sin espectro simulado (Clase 1 −0.071 frente a −0.031 por fuera); sin error de código (variables
     recalculadas), es un límite de la señal. Apoyo: solo medición propia; la receta pública deja los simuladores
     fuera del ranker. Notebook `16_isdb_as_ranker_features`. La referencia sigue siendo el v35 (0.359).
- **Configuración anterior (2026-10-02): LB 0.330** = la de 0.317 + término ISDB positivo y negativo (u = 8,
  `ISDB_FILES` = positivo + negativo, kernel v23; ver 4b). v22 (solo positivo) 0.327. Antes: **0.317** — Canal 1 (búsqueda en librería, entropía) + Canal 2 (candidatos del pool
  COCONUT + train, propagación por análogos) + FPNet R1+R2 (vistas simple y fusionada promediadas), fórmula
  `lib + 16·análogos + 4·z_FPNet`, compuerta de librería 0.8. Kernel `alherma7/casmi2026-fpnet-submission`
  (`RUN = "r1r2"`, `RANKER = None`, `MIST = False`, `GATE_PROBE = None`), en CPU (~20 min).
- **Referencias externas:** pipeline público de Özer 0.354 (motor + ranker LightGBM) a 0.366 (+ PubChem + ICEBERG);
  top del LB ~0.417 (puede incluir soluciones con NIST, prohibido y no verificable en equipos sin premio).
- **Ramas:** todo integrado en `master` el 2026-10-01: `fpnet-seeds` (semillas + ISDB, cerrado) por fast-forward y
  `ranker-evidence` (ranker de evidencia parado, G1 0.316) con merge; 329 tests en verde. No queda ninguna rama abierta.
- **En curso (Kaggle GPU, ~10 h de 30 h/semana):** R1 semilla 1 (hecho, hardneg 0.657 vs 0.659 semilla original) →
  R2 semilla 1 (control, hecho, 3.4 h, hardneg 0.669 vs 0.668) → R2 semilla 1 + ISDB (experimento, kernel v1 lanzado
  2026-09-30, ~3.6 h estimadas). Pesos en `models/fpnet/{s,m}_ctr_aug_seed1/`.
- **Ruido de semilla en report A** (`scripts/compare_fpnet_report_a.py`, v=4, 250 moléculas × 5 sorteos; control:
  "enviado" = notebook 07 exacto): R1+R2 semilla 1 − enviado = A2 +0.009 [−0.003, +0.021], A1 +0.000
  [−0.008, +0.009], mezcla 83/17 +0.007 [−0.003, +0.018]. Solo cambiar la semilla mueve report A hasta ~0.01:
  un efecto de ISDB de ese tamaño no se distingue de la semilla.
- **Bolsa de semillas `bag4`** (R1+R2 semilla original + R1+R2 semilla 1, 4 vistas promediadas) − enviado, report A:
  A2 +0.009 [+0.001, +0.019], A1 +0.002 [−0.005, +0.008], mezcla +0.008 [+0.001, +0.016] → pasa el filtro.
  **Pre-registrado antes del LB:** esperado ~0.325 (dentro del ruido del LB, SE ~0.013); se adopta si LB ≥ 0.317,
  si no el kernel vuelve a `RUN = "r1r2"`. Kernel `RUN = "bag4"`; dataset `casmi2026-fpnet` con los dos `*_seed1_best.pt`. Después: tarea 5 del plan `2026-09-30-fpnet-isdb` (comparar en report A, pre-registrar, enviar).
  **Resultado (2026-10-01): LB 0.310** (kernel v20, ref 56747395) < 0.317, así que **no se adopta** y el kernel vuelve
  a `RUN = "r1r2"` en el fichero. El kernel de Kaggle sigue en v20 con `bag4`: hay que hacer push antes del próximo
  envío. La diferencia de −0.007 cae dentro del ruido de un envío (SE ~0.013), igual que el +0.008 de report A.
  Promediar semillas no da una ganancia que se pueda ver en el LB.
- **R2-ISDB descargado (2026-10-01)** a `models/fpnet/m_ctr_aug_isdb_seed1/` (`best.pt` = paso 26,000). Entrenó con
  2,458,411 espectros frente a 2,310,532 del control R2 semilla 1 (+147,879 de ISDB ≈ los 148,019 del build); la
  validación interna es la misma (5,210 espectros, 2,000 moléculas). Validación interna (ya vista antes de este
  pre-registro): hardneg top-1 0.661 frente a 0.669 del control, window MRR 0.743 frente a 0.748. Es −0.008, dentro
  del ruido (SE ≈ 0.011 con n = 2,000), y esa validación es de train, no de productos naturales tipo test.
- **Pre-registro de la tarea 5 (2026-10-01, antes de ejecutar la comparación):**
  - Comando: `python scripts/compare_fpnet_report_a.py
    seed1=models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_seed1/best.pt:merged
    isdb=models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_isdb_seed1/best.pt:merged`
    (v=4, 250 moléculas × 5 sorteos; solo cambia R2, así que la diferencia es ISDB + la trayectoria aleatoria).
  - Expectativa: mezcla 83/17 en [−0.01, +0.01], central ~0. La validación interna no anticipa ganancia, y el ruido
    de semilla medido es ~0.01.
  - **Enviar al LB** (regla del plan): solo si delta de la mezcla > 0 **y** IC 95 % > 0. Variante enviada:
    `RUN = "r1s1_r2isdb"` (R1 s1 + R2-ISDB). Se adopta si LB ≥ 0.317 **y** además gana a `bag4` si `bag4` ya se adoptó.
  - **Atribuir el efecto a ISDB** (y abrir las opciones 3 y 4 de la sección 5: ISDB negativo, Wikidata, reentrenar R1):
    solo si la mezcla da ≥ +0.02 con IC > 0. Entre 0 y +0.02, aunque el IC sea > 0, no se distingue de la semilla:
    como mucho entra como vista extra de una bolsa, sin seguir invirtiendo en ISDB.
  - Si la mezcla da ≤ 0 o el IC incluye 0: ISDB-en-entrenamiento queda descartado (se reabre solo con un R1 + ISDB
    o con más datos simulados) y la tarea 5 se cierra sin envío.
- **Resultado de la tarea 5 (2026-10-01)** (`data/processed/bench/compare_seed1_vs_isdb.csv`, ~4 min en CPU):
  isdb − seed1: A2 −0.0013 [−0.0107, +0.0073], A1 +0.0085 [+0.0016, +0.0167], **mezcla +0.0004 [−0.0078, +0.0079]**
  (medias A2 0.5156 → 0.5143, A1 0.8332 → 0.8417). Cae dentro de lo esperado (~0). **Decisión según la regla: no se
  envía; ISDB-en-entrenamiento queda descartado; la tarea 5 se cierra.** El A1 > 0 es una de tres lecturas y no era
  criterio. Además, A1 es la condición de Clase 1, donde FPNet pesa poco: no justifica un envío.

## 1b. Diagnóstico 2026-10-01 (tras 9 envíos sin mejora desde el 0.317 del 27-09)

- **Plazo:** la competición cierra el 2026-12-14 (74 días). El límite no es el tiempo, es la información por experimento.
- **Margen medido** (tablas `ranker_gf*`, fórmula enviada): en Clase 2 la verdad es candidata en el 79-97 % de las
  cohortes NP y está en los puestos 2-5 en el 30-43 % de los grupos → ordenar mejor los isómeros sí vale ~+0.1 de LB.
- **Causa raíz de los rankers fallidos:** en report A A2, la ganancia del ranker sin compuerta es +0.34 en grupos cuyo
  top-1 de la fórmula tiene coincidencia en librería y solo +0.03 en el resto. Casi toda la "mejora" es la regla
  "coincidencia de librería por debajo de la compuerta = falso", que en el test hunde Clase 1. Todas las variantes
  (0.247-0.316 en LB) mueven ese mismo intercambio Clase 1 / Clase 2; la discriminación real de isómeros es ~+0.03.
- **Ranker sin compuerta (spec 2026-10-01):** CV Clase 2 +0.139, Clase 1 np −0.101, A1 −0.400; sin class1_tims A1
  −0.332. class1_tims tenía fuga: FPNet se entrenó con sus espectros de consulta (top-1 de FPNet 92 % vs 33 % en A1).
  Parado por la regla del spec, sin envío.
- **Lo único con evidencia de transferir al LB:** cambios del motor (canales, calidad y peso de FPNet). Report A
  predice bien la dirección de los cambios de FPNet y mal la de cualquier modelo aprendido.
- **Decisiones propuestas:** (A) cerrar el ranker basado en librería (reabrir solo con una feature sin librería que gane
  en grupos sin coincidencia); (B) volver a la calidad de FPNet, empezando por una sesión de análisis barato;
  (C) reglas: hoja de experimento antes de >1 h (palanca, ganancia esperada con prueba, premisas comprobadas, coste),
  cómputo solo en cambios que la validación local sabe medir, máximo 2 fallos por línea, revisión semanal;
  (D) no reaccionar a diferencias de LB < ~0.013.

## 1c. Análisis de FPNet (2026-10-01, sin GPU)

- Clase 2 (tablas `ranker_gf`, FPNet fuera de muestra): ordenar solo por FPNet ≈ la fórmula (internal_val 0.580 vs
  0.587, report_b 0.442 vs 0.462, report_a 0.494 vs 0.540); los análogos suman +0.01-0.05. FPNet top-1 38 %, puestos
  2-5 35 %; acierto top-1 63 % con ≤ 10 candidatos y 25 % con > 120; masa y nº de espectros no importan.
- Report A reconstruido (scratch `fpnet_failure_anatomy.py`, 249 moléculas, 3 espectros, R1+R2): huella idéntica a la
  verdad en 0.4 % de las moléculas; en los fallos, Tanimoto (bits FPNet) verdad-ganadora mediana 0.48, 52 % < 0.5 →
  el límite es el modelo, no la resolución de la huella.
- Diferencias con la FPNet de Özer v2: 8 capas (6), 160 picos (128), intensidad [√I, I], energía de colisión
  embebida + indicador, nº de espectros fusionados, cabeza auxiliar de elementos; nosotros añadimos instrumento.
- Propuesta (pendiente de OK): un reentrenamiento de R2 con esas diferencias juntas vs R2 semilla 1; ~5 h GPU;
  enviar si report A mezcla ≥ +0.02 con IC > 0; máximo 2 intentos en la línea "arquitectura".
- **Intento 1, pre-registrado 2026-10-02 (OK del usuario):** `FPNet(version=2)` (commit 6690e34): 8 capas, 160 picos,
  intensidad [√I, I], energía embebida + indicador, nº de espectros fusionados; **sin** cabeza de elementos (los
  isómeros de una ventana comparten fórmula y el peso de su pérdida no está en el código público). Kernel
  `alherma7/casmi2026-fpnet-train-m-ctr-aug-v2` = R2 semilla 1 con esos cambios (mismos datos, receta y semilla).
  Añadido antes de lanzar (código de entrenamiento de Özer, `traindata.py`): medio lote uniforme por (molécula,
  polaridad), fusión solo dentro de la misma polaridad (antes podíamos mezclar + y −), energía media conocida en
  las entradas fusionadas, 10 % de energías ocultas al entrenar.
  Coste medido: 1.6× por paso → ~5.5-5.8 h GPU. Juicio: `compare_fpnet_report_a.py` R1 s1 + R2-v2 frente a R1 s1 +
  R2 s1; **se envía solo si mezcla ≥ +0.02 con IC > 0**; si no, cuenta como fallo 1 de 2 de la línea.
  **Cambio de inferencia (2026-10-02, antes de ver resultados, tras la revisión de código):** la vista fusionada de
  la v2 hace una entrada por (molécula, polaridad) y promedia logits (el entrenamiento ya no mezcla + y −; 24 % de
  las moléculas del test de muestra tienen ambas), y `n_merged` se limita a 4 (máximo visto al entrenar). Solo v2;
  R1/R2 sin cambios. La comparación de report A usa este mismo `molecule_logits`.
  **Resultado intento 1 (2026-10-02): NO pasa → no se envía; fallo 1 de 2 de la línea "arquitectura".**
  Validación interna (hardneg top-1): v2 0.675 (paso 24k) vs control 0.669; window MRR 0.749 vs 0.748 → empate.
  Report A (v=4, 250 × 5 sorteos), v2 − semilla 1: A2 (clase 2) −0.0079 [−0.0193, 0.0027]; A1 (clase 1) −0.0005
  [−0.0060, 0.0050]; **mezcla 0.83/0.17 −0.0066 [−0.0164, 0.0025]**. Pesos en `models/fpnet/m_ctr_aug_v2_seed1/`.
  **Sonda de LB pre-registrada (2026-10-02, decisión del usuario tras el fallo, antes de enviar):** se envía igualmente
  por el coste ya pagado (6 h GPU) y porque report A ya falló una vez con FPNet frente al LB (0.245 → 0.269).
  Kernel `RUN = "r1s1_r2v2"`, resto igual que v23 (ISDB pos+neg, u = 8). Ojo: cambia también R1 (semilla 1 en vez de
  la semilla por defecto), así que frente a v23 no aísla solo la v2. Esperado: ~0.32-0.33 (report A −0.007).
  Mismo listón que v22/v23 (no empeorar): **se adopta si LB ≥ 0.330**; si no, kernel de vuelta a `r1r2`.
  **Diagnóstico (revisión Opus, 2026-10-02, logs verificados):** sin bug. Val interna con la función de inferencia de
  report A: v2 hardneg 0.685 / MRR 0.756 vs control 0.667 / 0.746. FPNet sola en las 250 moléculas de report A
  (5 sorteos, sin fórmula): R1+R2v2 MRR 0.513 vs R1+R2 0.501, gana en los 5 sorteos. La pérdida aparece solo dentro
  de la fórmula (v = 4 y `fp_max_lib` ajustados con R1+R2, o exclusiones de A2); sin separar todavía.
  **Barrido de v (report A, mismos sorteos; script en scratchpad):** ningún v hace ganar a la v2 frente a lo enviado
  (control a v = 4): mejor v2 = v 2, −0.003 [−0.015, +0.008]. v2 − control al mismo v oscila de signo (v 2 +0.003,
  v 4 −0.007, v 8 +0.002, v 1000 +0.007), todo dentro del ruido. Con FPNet casi sola (v 1000) la v2 gana +0.007 con
  exclusiones A2, coherente con Opus. Lectura: la v2 mejora la red ~+0.01, la fórmula lo diluye a ruido; no es un
  problema de calibración de v. v = 4 sigue siendo el óptimo del control.
  **Resultado LB: 0.315** (kernel v24) < 0.330 → **no se adopta**; kernel de vuelta a `r1r2`. −0.015 frente a v23,
  dentro del ruido del LB (~0.014) pero en la dirección de report A. Nota: los dos envíos con pesos de semilla 1
  (bag4 0.310, este 0.315) han quedado por debajo de su referencia; no aísla v2 de la semilla de R1.
  **Línea "arquitectura": fallo 1 de 2.**

## 2. Cómo decidimos (reglas vigentes, aprendidas a golpes)

1. **El LB público tiene ~133 moléculas**: el error típico de la diferencia entre dos envíos es ~0.011-0.029
   (mediana 0.014). Solo diferencias ≥ ~0.03 son claras. Decisiones pasadas tomadas con ±0.014 (R1+R2 vs R1, v=4 vs
   v=2) nunca fueron significativas.
2. **Report A (250 moléculas np-examples, timsTOF)** acierta la dirección de los cambios de FPNet (4 de 4 pares
   claros) pero **sobrevalora sistemáticamente los modelos entrenados** (rankers, MIST). Se usa como juez solo para
   FPNet; para modelos entrenados, solo como filtro de cosas rotas.
3. **Pre-registrar antes de enviar**: predicción y regla de adopción escritas en el README antes de subir; no cambiar
   la regla después de ver los datos.
4. **Aprender de los notebooks públicos, nunca copiarlos** ni enviarlos como propios.
5. **Elegibilidad**: nada entrenado con NIST (descalifica); CFM-ID 4 aprobado por el host; MassSpecGym y modelos
   entrenados con él, sí; ISDB (CFM-ID 4, CC BY 4.0) por la misma lógica, no nombrado explícitamente.
6. **Kaggle**: los envíos y subidas los lanza el usuario; cuota 5 envíos/día y 30 h GPU/semana; trabajos largos en la
   terminal del usuario o en Kaggle, nunca en segundo plano de Claude.

## 3. Cronología de lo probado

| Fecha | Qué | Resultado | Decisión |
|---|---|---|---|
| 09-22 | Canal 1: búsqueda en librería, entropía vs coseno | entropía gana (+0.022 local) | adoptado |
| 09-23 | Envío solo Canal 1 | **LB 0.151** | base |
| 09-23 | Canal 2: análogos + pool COCONUT/train | **LB 0.245** | adoptado |
| 09-24 | Ajuste de Clase 1 con referencias deduplicadas | proxy no fiable | descartado, compuerta 0.8 |
| 09-25 | FPNet propio (`all`), v=1 | **LB 0.269** (falló el filtro local) | adoptado; el arnés local no sirve para FPNet |
| 09-26 | Pesos públicos FPNet s2, curva de v 0/0.5/1/2/4/8 | 0.245/0.276/0.284/0.298/**0.303**/0.299 | v=4 |
| 09-27 | Receta pública con nuestros datos: R1 / R1+R2 (v=4) | 0.303 / **0.317** | **R1+R2 v=4 enviado** |
| 09-27 | R1+R2 v=2; s2+m1 públicos v=4 | 0.303; 0.307 | v se queda en 4 |
| 09-28 | Ranker LightGBM (sub-proyecto C) con lib / sin lib | 0.247 / 0.297 | descartado |
| 09-28 | Variantes locales: mezcla C1+C2, monotonía, 2.º umbral, estilo público | todas dañan la Clase 1 | cerrado (negativo) |
| 09-29 | Vista MIST promediada con FPNet | **LB 0.279** | descartado |
| 09-29 | Ranker c1w (Clase 1 reponderada a timsTOF) | LB 0.313 | descartado |
| 09-30 | Sondas G1 (compuerta 0.7), V8, P4 (fp_max_lib) | G1 **0.316**; V8/P4 no enviadas | G1 no concluyente; sin cambios |
| 09-30 | Banco de isómeros (paneles por fuente, backtest con el LB) | no pasa (1 de 5 pares claros con la regla) | report A solo juzga FPNet |
| 09-30 | 3 explicaciones de por qué fallan los rankers: familiaridad, nº de espectros, bug kernel/local | las tres refutadas | problema = moléculas del test |
| 09-30 | Estudio Opus del ranker de Özer | nuestro ranker solo aprende "acierto de librería bajo la compuerta = incorrecto" | orienta el paso siguiente |
| 09-30 | Ranker de evidencia (fragmentación con parsimonia + vistas FPNet, librería fijada) | +0.012 local, solo 2 de 5 fuentes | parado por regla pre-registrada |
| 09-30 | FPNet: semillas + ISDB (148k espectros sintéticos de productos naturales) | en curso | — |

## 4. Descartado (y cuándo reabrirlo)

| Idea | Por qué se descartó | Reabrir si… |
|---|---|---|
| Rankers entrenados sobre la fórmula (con/sin lib, c1w, mezcla, monotonía, 2.º umbral) | LB peor o igual; aprenden una regla que falla en el test | hay evidencia nueva de isómeros que el ranker pueda usar (ver ranker de evidencia) |
| Ranker de evidencia, paso 1 | +0.012 local, 2 de 5 fuentes; invisible en el LB | FPNet mejora y hace falta más señal; o como parte del paso 2 |
| MIST (FRIGID, MassSpecGym) | LB 0.279; memoriza report A | **2026-10-21:** como codificador para generar la Clase 3, MIST lee productos naturales timsTOF que no vio (Tanimoto 0,70 frente a 0,20 del ciego, n = 20; hoja `2026-10-21-mist-np-unseen-premise-sheet.md`): la premisa del 0/97 de FRIGID se midió en la población equivocada; siguiente = FRIGID sobre productos naturales. **2026-10-22: FRIGID pasa** (5 de 20 no vistos con la estructura exacta en el top-25, 4 en top-1; controles 7/10; regla ≥ 3; hoja `2026-10-21-frigid-np-sheet.md`). Sesgo: 3 de los 5 aciertos son fármacos famosos; 334 s por espectro. Viabilidad en el envío, paso 0 (2026-10-22, hoja `2026-10-22-frigid-submission-feasibility-sheet.md`): fórmula 74 % en las moléculas difíciles, [M+H]+ 84 %, selector 78 % de fallos; pero insertar una propuesta errónea cuesta (rango 2 −0,046 por molécula) → caso central +0,0022 en rango 3, justo en el corte (+0,002). Paso 1 (v3, 59 min): configuración 10/150 adoptada (3 de 4 top-1 no vistos, 5 de 6 controles, 63 % más rápida, 125 s/espectro) → N 187, caso central +0,0042 en rango 3 ≥ +0,003 (condición del usuario) → siguiente = paso 2, construir el kernel de envío con GPU. **Paso 3 (2026-10-23):** B (imagen GPU, sin FRIGID) 0,369 = v43; F con reloj 7 h 30 (envío 57558500) **0,367**: termina en plazo, −0,002 (ruido) → ni nueva referencia ni fallo → candidata a la 2.ª selección final (decide el usuario). **2026-10-24, codificadores nuevos (hoja `2026-10-24-frigid-new-encoder-sheet.md`): LÍNEA CERRADA, fallo 2 de 2.** Los autores avisaron de que el MIST viejo usó información del test de MassSpecGym; los 5 aciertos del 22-10 eran moléculas de val/test de MassSpecGym. En 60 moléculas apartadas del generador y no vistas por el codificador: canopus_noaug +0,10 sobre el ciego (barra +0,20); msg_noaug publicado colapsado (salida constante); el viejo en moléculas de ninguna parte 0,335. Auditoría independiente: entradas correctas. v43 + FRIGID ya no justifica la 2.ª selección final |
| Sondas de parámetros de la fórmula (v=8, fp_max_lib, compuerta 0.7) | dentro del ruido / curva plana | cambia FPNet (re-ajustar v tras un FPNet nuevo) |
| Ampliar el pool (NPAtlas, LOTUS, bases curadas) | casi no añade estructuras (foro) | — |
| PubChem completo en el pool | foro: 0.335 → 0.205 sin un ranker que separe isómeros | tengamos ese ranker; PubChemLite (CC0, +386k) sería la versión acotada |
| "Prior" de pertenencia a bases curadas | ganaba en local y perdía en el LB (3.º del foro) | — |
| Generar candidatos nuevos (Clase 3) | foro: sobreestima el alcance ×3, no paga en el LB | queda tiempo al final |
| Pérdidas neutras, isótopo M+1 | inertes o +0.011 (foro) | — |
| ICEBERG local (simulador de espectros) | necesita DGL + torch 2.4 + Python 3.10; no viable en Windows | ISDB funciona y queremos más energías/negativo |
| Paneles de isómeros como métrica principal | en report A son casi la lista completa | — |
| Bolsa de semillas FPNet `bag4` (4 vistas) | report A mezcla +0.008 [+0.001, +0.016], LB 0.310 < 0.317 (2026-10-01) | muchas más semillas/vistas a la vez (ganancia esperada mayor que el ruido del LB) |
| Rankers basados en librería (C, c1w, evidencia, sin compuerta) — **línea cerrada 2026-10-01** | toda su ganancia es la regla de librería (+0.34 grupos con coincidencia vs +0.03 resto); LB 0.247-0.316; sin compuerta A1 −0.40 | **reabierta 2026-10-06**: el ranker sin compuerta con la Clase 1 al 80 % del peso dio LB 0.333 frente a 0.317 de la fórmula en igualdad de condiciones (sección 1, punto 5) |
| Red de huellas entrenada con espectros simulados por ICEBERG de los candidatos (brazo T) — **cerrada 2026-10-09** | B2 no vistas −0,007 [−0,019, +0,004] frente a un listón de +0,02; solo gana en moléculas vistas por el simulador; segundo intento nulo con simulados | un simulador que no haya visto las librerías públicas, o una fracción de simulados mucho mayor (~20 h de GPU) |
| Fusión por posiciones de la fórmula y el ranker — **cerrada 2026-10-12** | B2 −0,003, A1 −0,008, monótona a peor con el peso; no son motores independientes | exista un segundo motor con candidatos o evidencia que el ranker no use |
| ISDB (CFM-ID) como datos extra de entrenamiento de FPNet (R2) | report A mezcla +0.0004 [−0.008, +0.008] vs R2 s1 (2026-10-01) | otro simulador mucho mejor que CFM-ID, o un FPNet cuyo cuello sea la cobertura de estructuras |
| Candidatos de PubChem compitiendo por puntuación con el ranker ("PubChem join") — **línea cerrada 2026-10-08** | con 50 de solo-PubChem como candidatos normales (solo si la mejor coincidencia de librería < 0.7) la Clase 2 dentro del pool pierde −0.145 (A) y −0.173 (B) y la Clase 1 de report A −0.019; el beneficio simulado (0.26 por molécula que solo está en PubChem, frente a 0.04–0.06 con puestos fijos) solo compensa si más del 27 % (A) / 37 % (B) del test está fuera del pool; hoja `2026-10-08-pubchem-join-premise-sheet.md`, notebook 19 | **hipótesis abierta (diagnóstico del mismo día, exploratorio, notebook 20):** casi todo el coste venía de recalcular las variables relativas de los candidatos del pool; con el pool "anclado" (conserva su puntuación de hoy) y una rebaja de 0.5–1.5 a las de PubChem, neto frente a puestos fijos +0.005 a +0.011 con f = 10 % en A y B. Reabrir con hoja nueva y sonda de LB si se decide; o con un ranker entrenado con señuelos de PubChem |
| Bloque EV2 de 23 variables del ranker (subfórmula, FPNet softmax/umbral, agregados de análogos incl. solo NP, prioridades, interacciones) — **2026-10-21, fallo 1 de 2 de la línea** | B2 +0,003 [−0,008, +0,013], A2 −0,003 [−0,015, +0,008] (listones +0,005 / +0,010 con IC > 0); otra semilla igual; información ya presente por análogos/FPNet/fragmentos; hoja `2026-10-20-ranker-feature-families-sheet.md` | una variable con información nueva de verdad (p. ej. la cabeza de elementos de FPNet, que no se hizo) |
| Propagación entre moléculas del test (vecinos espectrales del propio test como anclas; permitido por el host el 2026-10-26) — **2026-10-28, aparcada sin fallo** | Paso 0a: en report A el 10,3 % de las moléculas tiene un pariente en su conjunto, pero solo 1 de cada 5 vecinos espectrales es pariente; techo con anclas perfectas ~0 en pseudo-tests por pliegue (~1 % de parientes). Sondas de LB: forma M (nuestra) **0,366** y forma N (NAP Consensus) **0,366** frente a v43 0,369: ni adopción (≥ 0,369) ni fallo (< 0,361). Hoja `2026-10-28-test-propagation-sheet.md` | anclas de librería tratadas aparte (modo Fusion de NAP), umbral de similitud más estricto medido antes, o hermanos del test como anclas para generar candidatos de Clase 3 |

## 5. Pendiente y opciones por delante (priorizado)

1. **[Cerrado 2026-10-01, negativo] FPNet + ISDB**: mezcla +0.0004 [−0.0078, +0.0079] frente a R2 semilla 1, sin envío
   (sección 1). Las opciones 3 (más ISDB en el entrenamiento) quedan sin base. La 4 (ISDB como librería simulada, sin
   entrenar) es una pregunta distinta y sigue abierta como prueba barata secundaria.
2. **[Cerrado 2026-10-01, negativo] Semillas de FPNet**: `bag4` LB 0.310 < 0.317, no adoptado (sección 1).
3. **Si ISDB ayuda**: añadir ISDB negativo (`isdb_lotus_neg_energySum.mgf`), el fichero Wikidata por energías (~1 M
   estructuras, 15.9 GB), y reentrenar R1 con ISDB; re-ajustar v con el nuevo FPNet.
4. **ISDB como librería de espectros simulados** (sin entrenar): similitud consulta ↔ espectro CFM-ID del candidato
   como señal extra (cubre ~20 % del pool). Foro: señal parecida (ICEBERG) aportó poco; prueba barata secundaria.
   **Pre-registro (2026-10-02, antes de ver datos):** script `scripts/isdb_library_report_a.py`. ISDB completo
   (MGF, sin quitar estructuras de evaluación: es un simulador, disponible igual en el test). Término por candidato
   = similitud de entropía máx. (espectros de consulta positivos vs espectro CFM-ID) **centrada en la media de los
   candidatos con espectro de esa ventana**; sin espectro = 0 (así "estar en LOTUS" no suma). Puntuación enviada
   (R1+R2, v=4) + u·término para no compuertados, u ∈ {0.5, 1, 2, 4, 8}. Se reporta la cobertura (verdad y
   candidatos con espectro). **Pasa** solo si algún u da mezcla ≥ +0.02 con IC > 0 **y** los u vecinos van en la
   misma dirección (no un punto suelto); entonces se confirma en la cohorte `tuning` antes de cualquier envío.
   Si no, se cierra la línea ISDB.
   **Resultado report A (2026-10-02):** cobertura: verdad con espectro 68 %, candidatos 35 %. Mezcla u=0.5/1/2/4/8:
   +0.002/+0.006/+0.006/+0.008/**+0.021 [+0.009, +0.033]**, monótona, A1 ≈ 0 → **pasa** con u = 8. (u = 16/32
   añadidos tras la prueba de humo, solo exploración: +0.028/+0.032.) **Confirmación (cambio frente al
   pre-registro, escrito antes de ejecutar):** no hay sorteos guardados de `tuning`; se usa report B (B2, 500
   estructuras poco estudiadas, librerías riken/massbank/msdial/mona, fuera del entrenamiento de FPNet). Confirma
   si u = 8 da delta > 0 con IC > 0 en B2.
   **Resultado B2 (2026-10-02): confirma.** u = 8: +0.0065 [+0.0017, +0.0122] (n = 483); u = 0.5-4: +0.002-0.003.
   Efecto menor que en A, coherente con menos cobertura (verdad con espectro 42 % vs 68 %): ISDB es LOTUS
   (productos naturales), report A es productos naturales timsTOF como el test. Siguiente: integrarlo en el
   envío (dataset con el ISDB completo) y pre-registrar el envío con u = 8.
   **Integrado (2026-10-02):** `src/simlib.py`, `Channel2Params.u` (0 = enviado), `submission.build_channel2_submission
   (simlib_path=...)`; el script de report A usa el mismo código y reproduce los mismos números. Kernel:
   `ISDB_U = 8.0` con `RUN = "r1r2"`; dataset `casmi2026-isdb` + `isdb_library.parquet` (149,176 estructuras).
   **Pre-registro del envío:** esperado ~0.325-0.335 (report A +0.021 sobre 0.317; el LB tiene menos cobertura
   ISDB por la Clase 3); se adopta si LB ≥ 0.317; una diferencia < 0.013 es ruido. Se envía por separado de la
   FPNet v2 para poder atribuir cada efecto.
   **Resultado (2026-10-02): LB 0.327** (kernel v22) ≥ 0.317 → **adoptado**; nueva configuración de referencia
   (r1r2 + ISDB positivo u = 8). +0.010 está dentro del ruido de un envío (~0.013), pero va en la dirección de
   report A (+0.021) y report B (+0.0065) y dentro del rango previsto (0.325-0.335).
4c. **[2026-10-03] Combinación de señales de la fórmula** (`docs/research/2026-10-02-combination-experiment-sheet.md`, sección Resultado; `scripts/dump_combination_components.py`, `scripts/combination_rules.py`): techo con oráculo +0.082 → diagnóstico hecho. Reglas de combinación (peso de FPNet por confianza, análogos estandarizados, fusión por puestos): ninguna pasa en A y B → **cerrado**; cuando la verdad pierde, FPNet prefiere a la verdad solo en el 25 % (A) / 6 % (B) de los casos (el límite son las señales). Único resultado sostenido: más peso a ISDB; v=4, w=24, u=16 da A mezcla +0.027 [+0.016, +0.039], B +0.006 [+0.000, +0.012] (45 combinaciones miradas). **Sonda de LB (v25, w=24, u=16): 0.327 < 0.330 → no adoptada**, kernel de vuelta a w=16, u=8; línea cerrada.
4d. **[2026-10-03] Alcance: moléculas fuera del pool** (`docs/research/2026-10-03-reach-experiment-sheet.md`). (1) Canal PubChem con puestos fijos (`src/pubchem_channel.py`, tabla de 90.6 M estructuras fuera del pool, `scripts/pubchem_channel_report.py`): seguro en forma conservadora (equilibrio 5–7 % en A y B) pero neto esperado +0.001 a +0.006 (FPNet pone la verdad 1.ª entre las de solo-PubChem el 15–24 % de las veces); puestos agresivos solo si > 18–30 % del test está fuera del pool y en PubChem. Listo en el kernel (`PUBCHEM_SLOTS`), sin subir. (2) FPNet con todo train: `--full-train`, kernels `fpnet_train_{s,m}_ctr_aug_full`, ~5.5 h GPU, `RUN = "r1r2_full"`; sin lanzar. (3) Candidatos generados: premisa medida, alcance 6–11 % con análogos de otra fuente → no construir (`2026-10-03-generation-experiment-sheet.md`). Corrige el diagnóstico de la mañana: recuperar moléculas fuera del pool vale poco con lo que tenemos; la ventaja pública está en ordenar (simuladores, red con todo train, fusión).
5. **Ranker de evidencia, paso 2** (quitar la compuerta, grupos de Clase 1 realistas timsTOF, agregados de librería
   entre espectros al estilo Özer): solo si reaparece señal suficiente (paso 1 dio +0.012).
4b. **[2026-10-02] Ampliar ISDB** (`docs/research/2026-10-02-isdb-coverage.md`, `simlib.MultiLibrary`; regla
   pre-registrada: report A mezcla ≥ +0.01 con IC > 0 **y** report B > 0 con IC > 0, frente a ISDB positivo u=8):
   - **Negativo LOTUS** (148,908 estructuras): A **+0.015 [+0.009, +0.022]** (A2 +0.017, A1 +0.005), B +0.0015
     [−0.0015, +0.0055] → **no pasa**. B apenas lo ve: su cobertura de la verdad sube 42.2 → 42.7 % (A: 67.9 → 81.5 %;
     34 verdades de A solo tienen espectro negativo). Candidato a sonda de LB.
     **Sonda de LB pre-registrada (2026-10-02, antes de enviar):** kernel `ISDB_FILES = [positivo, negativo]`, resto
     igual que v22 (r1r2, u = 8). Esperado: v22 + ~0.01 (report A +0.015). Se adopta solo si supera a v22 en ≥ 0.013;
     si no, se vuelve a solo positivo.
     **Resultado: LB 0.330** (v23) < 0.340 → **no se adopta**; kernel de vuelta a solo positivo. +0.003 sobre v22 es
     ruido.
     **Corrección posterior (2026-10-02, decisión del usuario, tras ver el LB):** se adopta v23 como referencia. El
     listón +0.013 era asimétrico: a v22 se le pidió "no empeorar" (≥ 0.317) y con esa misma regla v23 habría sido
     adoptada; y report B no podía ver el efecto (cobertura 42.2 → 42.7 %), así que su fallo no es evidencia en contra.
     Evidencia: report A +0.015 [+0.009, +0.022], LB +0.003 en la misma dirección, coste nulo. Es un cambio hecho
     después de ver el resultado: v22 (solo positivo, 0.327) queda como candidata para los 2 envíos finales.
   - **Wikidata positivo** (+853,698 estructuras; cobertura de la verdad en A 67.9 → 85.2 %): A +0.003 [−0.006,
     +0.012], B +0.002 [−0.003, +0.006] → **no pasa**. Más cobertura no da más señal (hipótesis sin comprobar: los
     señuelos nuevos también puntúan y LOTUS está sesgado hacia productos naturales como las verdades). Cerrado.
5b. **[Aparcado como envío futuro, 2026-10-02] PubChemLite en el pool** (`docs/research/2026-10-02-pubchem-reopen.md`,
   `src/pubchemlite.py`; PubChemLite exposomics 2026-09-25, Zenodo 22953038, **CC BY 4.0**, 469,602 estructuras).
   Coste en report A: mezcla −0.018 [−0.025, −0.011] (fórmula) / −0.017 [−0.025, −0.010] (+ ISDB u=8); ISDB no lo
   compensa. Beneficio = moléculas del test fuera de nuestro pool pero en PubChemLite: población pre-registrada
   (una sola librería) 21.9 % → neto +0.079 (la regla dice GO), pero la tiran los químicos ambientales de massbank
   (44.8 %); las poblaciones parecidas al test dan neto negativo (report A 0.4 % → −0.016; CASMI 2017 0 % → −0.017).
   Punto de equilibrio: ~4 % de la Clase 2 del test recuperada. Decisión del usuario: probarlo en el LB (sobran
   envíos). **Pre-registro:** envío = configuración adoptada en ese momento + pool ampliado con PubChemLite; esperado
   −0.02 a +0.01 frente a esa configuración (incierto); se adopta solo si el LB sube ≥ 0.013 (más que el ruido).
   Falta construir: dataset con ~383 k estructuras + huellas Morgan/FPNet (~30 min RDKit) y añadirlas al pool en el
   kernel.
6. **Deduplicar por la clave tautomérica de la métrica** (y reetiquetar las tablas locales): +0.001 hoy; necesario
   si entra PubChem. Las tablas locales son algo pesimistas por esto (15 de 250 moléculas).
6b. **DreaMS (embeddings de espectros) como feature de librería** (foro, hengck23, 2026-10-01: demo de recuperación
   por vecinos en MassSpecGym): ataca la Clase 1, que ya resolvemos (~0.93 np-examples); el foro lo vio inerte como
   re-ordenador. Reabrir solo si la fila `class1_tims` del ranker sin compuerta sigue perdiendo; revisar antes la
   licencia de los pesos.
7. **Sin decidir / sin datos**: fecha límite de la competición (no registrada aquí — comprobar); proporción real de
   Clases 1/2/3 del test (el 39 % de Clase 3 del estudio de Opus no está verificado).

## 6. Mantenimiento pendiente

- ~~Integrar o archivar ramas~~ hecho el 2026-10-01 (ver sección 1).
- Kernel de envío en Kaggle: sigue en v20 con `bag4`; hacer push (el fichero tiene `RUN = "r1r2"`) antes del próximo envío.
- Carpetas de trabajo `.superpowers/sdd/*` de planes cerrados (se pueden borrar; lo importante está en git).
- Carpetas `src_stage/`, `isdb_stage/`, `data/processed/ranker_ev_smoke/` (temporales, no versionadas).
- Mejoras menores aplazadas de FPNet (del ledger de 09-26): el top-1 con negativos duros cuenta empates como fallo;
  el validador de la vista fusionada no usa exactamente la misma entrada que la inferencia; el presupuesto de tiempo
  no descuenta la validación; `filter_fpnet_on_report_a.py` asume CUDA; los kernels de entrenamiento duplican código.
- Mejoras menores aplazadas del Canal 2 (09-23): ver `project_casmi2026_progress` (análogos solo exactos en la
  ventana de recogida, relleno por masa con argsort completo, etc.).
