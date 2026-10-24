# Hoja de experimento: ¿lee mejor el codificador nuevo de FRIGID las moléculas que nadie vio? (2026-10-24)

Opción 1 de la conversación del 2026-10-24, aprobada por el usuario ("sí, empieza por la 1"; "sí" al diseño; "revisa
con un agente fresco para que no hagamos pasos en falso"). Regla de proceso: umbrales fijados antes de ver datos;
revisión de un agente fresco antes de ejecutar; máximo 2 fallos por línea. **La línea FRIGID lleva 1 fallo** (0/97 en
enveda-180, 2026-10-17). La sonda F con reloj (LB 0,367, 2026-10-23) no contó como fallo.

**Versión 3** (tras dos pasadas de revisión independiente; lo que cambió está en "Enmiendas" al final).

## Qué es, en llano

FRIGID tiene dos piezas: un **codificador** (MIST) que lee el espectro y adivina qué trozos tiene la molécula (una
"huella" de 4.096 bits), y un **generador** que construye moléculas con esa huella y la fórmula. Hasta hoy usamos el
codificador de la primera publicación (`mist_msg.pt`, Zenodo 19685145).

El 2026-10-21 los autores publicaron codificadores nuevos y avisaron de que el viejo **se entrenó con información del
examen de su benchmark**: espectros sintéticos de moléculas de PubChem elegidas por parecerse a las fórmulas del test de
MassSpecGym (sin las estructuras exactas). Con los codificadores nuevos sus cifras bajan a la mitad (FRIGID-base top-1:
MassSpecGym 16 % → 8 %; NPLIB1 20 % → 13 %).

**Por qué nos importa:** de nuestras 20 moléculas "no vistas" del 2026-10-22, 8 están en el test de MassSpecGym y 8 en
su validación (justo donde el codificador viejo tenía esa ventaja); los 5 aciertos caen ahí (4 de ellos además en
NPLIB1). En las 4 de "ninguna parte", 0 aciertos. La *h* (tasa de acierto en Clase 3) con la que se justificó el envío
puede estar inflada.

**La trampa que hay que evitar (de la revisión):** el generador se preentrenó con hasta 230 M estructuras, **pero los
autores apartaron de ese entrenamiento las moléculas de val/test de MassSpecGym** (`exclude_inchikeys.csv`, 16 de
nuestras 20). Una molécula que no está en MassSpecGym en absoluto **no** se apartó: el generador puede haberla
memorizado. La Clase 3 real (fuera de PubChem) tampoco la ha visto el generador. Por eso la medida que decide se hace
en moléculas **apartadas del generador y no vistas por el codificador**, no en moléculas "de ninguna parte".

Pregunta de esta hoja: **con un codificador limpio, en moléculas que ni el codificador ni el generador vieron, ¿acierta
FRIGID lo bastante para que la línea siga?**

## Codificadores (todos oficiales)

| Nombre | Fichero | Entrenado con | Papel |
|---|---|---|---|
| viejo | `mist_msg.pt` (Zenodo 19685145) | MassSpecGym train + sintéticos elegidos con info del test | solo paso 1: equivalencia e información (contaminado en H) |
| msg_noaug | `mist_msg_noaug.ckpt` (Zenodo 23303289, MIT) | MassSpecGym train (real) | **decide** |
| canopus_noaug | `mist_canopus_noaug.ckpt` | NPLIB1 train (productos naturales, GNPS) | **decide** |
| msg_aug | `mist_msg_aug.ckpt` | MassSpecGym train + GLACIER de las 4 M moléculas oficiales de MassSpecGym | solo información |
| canopus_aug | `mist_canopus_aug.ckpt` | NPLIB1 train + GLACIER de 2 M moléculas al azar (sin val/test de NPLIB1) | solo información |

Los `aug` no deciden: sus sintéticos son moléculas de PubChem (las 4 M de MassSpecGym incluyen sus moléculas de test) y
pueden contener las de H; la Clase 3 está fuera de PubChem, así que una ventaja suya por haber visto la molécula no se
trasladaría al test. Código de entrenamiento de los codificadores nuevos: `coleygroup/MIST` (`48e339b`), cumple la
regla de reproducibilidad del anfitrión. Generador para los nuevos: `DLM.ckpt` de Zenodo 23543494 (Apache 2.0) con
FRIGID `5adba44`.

## Moléculas

"Visto por el codificador" = estructura en la partición train de MassSpecGym (msg_noaug) o en la de NPLIB1 usada por
el checkpoint (`data/compact/canopus/train` de MIST, 6.092 estructuras; canopus_noaug). "Apartado del generador" = en
`data/external/frigid_dl/exclude_inchikeys.csv`. Todas las claves (MassSpecGym, NPLIB1, exclusión, candidatas) pasan
por la misma clave de la métrica (`evaluate.canonicalize_to_inchikey14`: sin estereo, tautómero canónico), para que un
gemelo tautómero no cuele como "no visto".

- **H (decide), 60 moléculas, apartadas del generador y no vistas por ninguno de los dos `noaug`:**
  - **H_A (aparato del test, timsTOF): 9** de report A (de las 16 en val/test de MassSpecGym, quitadas las 7 que están
    en NPLIB1 train). Con [M+H]+. 5 de las 9 están en MassSpecGym **val**, que msg_noaug usó solo para elegir el
    checkpoint (sin gradientes): influencia débil que se acepta para no quedarnos con 4 moléculas timsTOF; se informa
    también la lectura con las 4 de test.
  - **H_L (bibliotecas públicas): 51** de `train.parquet`, sin enveda-180 ni enveda-np-examples; [M+H]+; ≥ 10 picos;
    precursor 150–1.200; en COCONUT (pool `source == 'coconut'`); en la partición **test** de MassSpecGym (el
    codificador no la usó ni para validar); en la lista de exclusión del generador (filtro explícito: 2 de 642 no lo
    están); no en NPLIB1 train ni val; aparato con "tof" en el nombre (sin distinguir
    mayúsculas). Disponibles 418 con InChIKey14 crudo (12 en NPLIB1 val, que se quitan); se recuenta tras pasar a la clave de la
    métrica y **después** se eligen 51 al azar (semilla 0).
  - Un espectro por molécula: el de **más picos anotados por fórmula** (`mist_view.annotate`); empate → menor índice.
- **Lecturas secundarias (no deciden):** las 16 de report A en val/test con msg_noaug; L = productos naturales "de
  ninguna parte" (no en MassSpecGym ni NPLIB1; puede haberlos memorizado el generador → cota optimista); las 4 de R0
  con [M+H]+ (0/4 con el viejo el 2026-10-22). Se registra para cada molécula el Tanimoto a la estructura más cercana
  del train de cada codificador; lectura aparte en < 0,8.
- **Controles de la tubería:** C_msg = las 10 de report A en MassSpecGym train del 2026-10-22 (msg_*, viejo); C_np =
  10 de report A en NPLIB1 train (MIST compact) con [M+H]+, semilla 0 (canopus_*).

## Paso 1: solo el codificador (CPU local, sin GPU)

Para cada uno de los 5 codificadores: Tanimoto entre la huella predicha y la verdadera, por molécula, en H, en las
lecturas secundarias y en sus controles. **Umbral principal 0,187** (el que usa el generador: `fingerprint.threshold`
en las dos configuraciones de FRIGID; `benchmark_spec2mol.py` binariza ahí antes de condicionar). También se informa a
0,5. Suelo: huella ciega (la más frecuente del conjunto) al mismo umbral.

- **Preprocesado como en FRIGID `5adba44`:** los 10 fragmentos más intensos para las dos familias (`max_peaks: 10`; la
  `d242a2c` usaba todos), sin fusionar energías de colisión (FRIGID lee el JSON tal cual). canopus_* se entrenó con
  espectros fusionados; los de H casi no traen energía y se usa un espectro por molécula, así que el efecto debería ser
  pequeño (se anota).
- **Equivalencia antes de leer nada:**
  1. el viejo, con el preprocesado de `d242a2c` y umbral 0,5, reproduce el 0,70 de media de las 20 del 2026-10-21
     (± 0,01);
  2. msg_noaug en ~100 espectros del test de MassSpecGym y canopus_noaug en ~100 del test de NPLIB1 (`canopus_compact`):
     nuestro Tanimoto queda a ± 0,03 del de `mist-evaluate` del repositorio MIST **en los mismos espectros y al mismo
     umbral fijo**. Si no, se para y se busca el fallo.
- **Parada de tubería** (no cuenta como fallo): un codificador con media < 0,5 en sus propios controles se descarta
  como mal cargado y se investiga.
- **Regla del paso 1:** si **ninguno de los dos `noaug`** supera la huella ciega en **≥ +0,20** de media en H (umbral
  0,187), la línea se cierra sin gastar GPU (**fallo 2 de 2**). Base: la huella ciega a 0,187 en moléculas tipo H da 0,198
  (revisor), así que la barra es **≈ 0,40 absoluto a 0,187**; el viejo da 0,715 a 0,187 en las 20 del 22-10
  (contaminado) y 0,702 a 0,5; la barra cae dentro del rango predicho, puede salir en cualquier sentido.
- **Lectura secundaria registrada (no decide):** fracción de moléculas con Tanimoto ≥ 0,65 por codificador (todos los
  aciertos no vistos del 2026-10-22 tenían ≥ 0,66; ninguna por debajo acertó).
- **Predicción:** ventaja sobre el ciego en H: msg_noaug +0,15 a +0,35, canopus_noaug +0,15 a +0,40; el viejo más alto
  en H (contaminado); canopus_* por encima de msg_* en H_L.

## Paso 2: generación (GPU de Kaggle)

- **Brazos:** msg_noaug y canopus_noaug (los dos que pasen la parada de tubería y la regla), cada uno en una GPU con
  `CUDA_VISIBLE_DEVICES=0` / `=1` (el fallo de `--n-gpus` sigue en `5adba44`). Si solo pasa uno, un brazo. **Sin brazo
  viejo:** en H está contaminado y no hay moléculas donde se le pueda medir limpio; si la línea sigue, el envío pasaría
  al codificador limpio (además con licencia MIT y código de entrenamiento publicado).
- **Moléculas:** las 60 de H + los controles de cada brazo + L (lectura secundaria, si el tiempo da: va al final).
- **Configuración:** la del envío (10 propuestas, 150 intentos, modelo de longitudes, fórmula verdadera, sin ICEBERG),
  con la configuración de `5adba44`.
- **Antes de la GPU:** ensayo en CPU con 2 espectros de control por brazo (dos instalaciones de FRIGID no, solo
  `5adba44`, pero es código nuevo) y md5 del `DLM.ckpt` nuevo frente al viejo (informativo).
- **Coste:** ~70 espectros por brazo; L de bibliotecas son más pequeñas (mediana 381 Da frente a 501); a ~125 s →
  ~2,5 h por brazo, en paralelo → **~3 h de cuota** (de 30), algo más si la CPU compartida frena. Se procesa en bloques
  de 20 con resultados acumulados guardados tras cada bloque y sin empezar bloque nuevo pasadas 8 h.
- **Medida:** estructura exacta (clave de la métrica) en **top-1** (es lo que se inserta en el envío y lo que usa la
  cuenta de viabilidad como *h*) y top-10 (informativo); Tanimoto de la mejor propuesta; tiempo por espectro.
- **Parada de tubería:** < 4 de 10 controles en el top-10 → la medida no vale (no cuenta como fallo).
- **Regla del paso 2** (sobre las 60 de H, por brazo):
  - **Sigue** si algún brazo tiene **≥ 4 de 60 en top-1** **y** la cuenta de viabilidad rehecha
    (`scripts/frigid_feasibility_step1_recount.py`, con *h* = aciertos/60, rango 3, p3 0,5, **profundidad del selector
    47 %** como el 22-10) llega a un caso central **≥ +0,003** (la condición del usuario). Con esa cuenta (revisor):
    3/60 → +0,0019, 4/60 → +0,0034, 5/60 → +0,0049. Siguiente: proponer al usuario la sonda en el LB con ese
    codificador.
  - **Cualquier otro resultado = fallo 2 de 2** (línea FRIGID cerrada); no hay zona gris.
  - Referencia binomial con n = 60: P(≥ 4) por brazo 0,03 con h = 0,02, 0,35 con 0,05, 0,67 con 0,075, 0,86 con 0,10;
    con el mejor de dos brazos (si fueran independientes; en realidad están correlacionados) 0,06 con h = 0,02 y 0,89
    con 0,075. Con h = 0,075 (lo que hace falta) hay ~1 de 3 por brazo de cerrar la línea por azar: se acepta y se
    anota.
- **Predicción:** top-1 1–4 de 60 por brazo; top-10 2–7.

**Sesgos conocidos:** 3 de las 9 de H_A fueron aciertos del 22-10 con el viejo (np_004, np_016, np_018): H_A está
enriquecido en moléculas fáciles. Los controles C_msg no están apartados del generador (0/10): valen para comprobar la
tubería, no como medida limpia. H_L viene de bibliotecas públicas (sobre todo Q-TOF) y H_A solo tiene 9 moléculas timsTOF; las
moléculas de H son del test de MassSpecGym, elegidas por sus autores por ser distintas de su train, pero siguen siendo
de PubChem; la Clase 3 real está fuera de PubChem. Un pase dice "un codificador limpio con el generador funciona en
moléculas que ninguno vio", no cuánto dará en el LB.

## Coste

- Descargas locales: 2 checkpoints `noaug` + 2 `aug` de MIST (4 × 289 MB); el viejo ya está; disco libre ~10 GB.
- Paso 1: CPU local, ~1 h de cómputo + medio día de código.
- Paso 2: ~3 h de cuota de GPU de Kaggle; el `DLM.ckpt` nuevo (archivo de 2,6 GB) se baja dentro del kernel, nunca en
  local.

## Enmiendas tras la revisión independiente (2026-10-24, antes de ejecutar nada)

Cambios respecto a la v1 (que decidía en "productos naturales de ninguna parte" con ≥ 3/60 en top-10 y comparaba con el
brazo viejo):

- **Bloqueante, arreglado:** la huella se medía con umbral 0,5 y el generador la recibe con 0,187 → umbral principal
  0,187; la regla se expresa como ventaja sobre el ciego al mismo umbral.
- **Bloqueante, arreglado:** las moléculas "de ninguna parte" no se apartaron del preentrenamiento del generador (sí las
  de val/test de MassSpecGym: 16/16 de las del 22-10) → un pase podía venir de la memoria del generador. Ahora decide H
  (apartadas del generador y no vistas por los `noaug`); "de ninguna parte" queda como lectura secundaria.
- **Bloqueante, arreglado:** la regla era top-10 ≥ 3/60, pero la cuenta de viabilidad usa *h* como top-1 (se inserta
  una sola propuesta) y 5 % es más o menos el punto de equilibrio → regla en top-1, con la condición de +0,003 del
  usuario en la cuenta rehecha.
- **Arreglado:** preprocesado (`max_peaks: 10` en las dos familias en `5adba44`; sin fusión de energías en inferencia);
  comprobación contra `mist-evaluate` también para canopus, mismos espectros y umbral; recuentos (R0: 9 de 13 tienen
  espectro positivo; el "~6.900" era un conteo excluyendo solo MassSpecGym train); lista de aparatos por expresión
  "tof"; espectro por más picos anotados (no por más picos crudos: GNPS llega a 31.420); claves con tautómero
  canónico; C_np de la partición de MIST; bloques de 20 para la guarda de tiempo; ensayo en CPU antes de la GPU.
- **Quitado:** el brazo viejo del paso 2 (contaminado en H; no medible limpio en ningún conjunto) y la comprobación de
  solapamiento con sintéticos (los `aug` ya no deciden).
- **Segunda pasada (v3):** sin bloqueantes. Arreglado: zona gris de 3/60 eliminada (todo lo que no sigue es fallo) y
  profundidad de la cuenta fijada (47 %); base de la barra del paso 1 reescrita (≈ 0,40 absoluto a 0,187; ciego 0,198);
  H_A con 5 moléculas de val, aceptado y dicho; NPLIB1 val fuera de H_L; filtro explícito de exclusión del generador;
  recuento tras la clave canónica; probabilidades con dos brazos. Nota para el código: `data.load_rows_by_position`
  devuelve las filas en el orden del fichero, no en el pedido (hay que ordenar por `row`).
- **Anotado, no resuelto:** no está comprobado que el `DLM.ckpt` nuevo sea igual al viejo (los tamaños sugieren que sí);
  sin brazo viejo no confunde la regla.

## Resultado del paso 1 (2026-10-24): no pasa → línea FRIGID cerrada (fallo 2 de 2)

`scripts/frigid_new_encoder_step1.py` (commit 6bf968c); salida en `data/processed/frigid_new_encoder/`
(`check.json`, `cohort.parquet`, `results.parquet`, `report.json`). Coste: ~5 min de CPU local, sin GPU.

- **Equivalencias:** el viejo reproduce 0,702 en las 20 del 22-10 (exacto). Nuestra lectura de espectros = las cachés
  de MIST en 100 espectros de test de MassSpecGym y 100 de NPLIB1 (diferencia ≤ 0,001).
- **Conjuntos:** H_A 9, H_L 51 (402 disponibles tras la clave de la métrica), A16 16, R0 10, L56 56, C_msg 10, C_np 10.
- **Huella, Tanimoto medio a 0,187:**

| Conjunto | n | ciego | viejo | msg_noaug | canopus_noaug | msg_aug | canopus_aug |
|---|---|---|---|---|---|---|---|
| **H (decide)** | 60 | 0,183 | 0,648 | 0,192 | **0,284** | 0,494 | 0,355 |
| H_A (timsTOF) | 9 | 0,146 | 0,769 | 0,192 | 0,348 | 0,660 | 0,452 |
| H_L | 51 | 0,189 | 0,627 | 0,192 | 0,273 | 0,464 | 0,338 |
| L56 (de ninguna parte) | 56 | 0,183 | 0,335 | 0,195 | 0,316 | 0,444 | 0,343 |
| A16 | 16 | 0,173 | 0,768 | 0,188 | 0,592 | 0,696 | 0,669 |
| C_msg / C_np | 10/10 | — | 0,735 / 0,854 | 0,215 / 0,205 | 0,627 / 0,775 | 0,836 / 0,963 | 0,673 / 0,833 |

- **msg_noaug: parada de tubería, investigada.** El checkpoint publicado está colapsado: da la misma salida para
  cualquier espectro, también en su propia caché de entrenamiento (variación por bit 0,0000, siempre 36 bits). Con el
  propio código de evaluación de MIST en su validación: 0,179. El sha256 coincide con el catálogo de MIST
  (`artifacts.json`): es la versión oficial, no un fallo nuestro. No es medible.
- **Regla:** canopus_noaug +0,101 sobre el ciego (barra +0,20) → **no pasa → línea FRIGID cerrada, fallo 2 de 2.**
  Fracción ≥ 0,65 (secundaria): ver `report.json`.
- **Auditoría independiente del negativo** (regla del proyecto antes de cerrar una línea): entradas correctas (20 ppm,
  fusión, raíz, 10 fragmentos, sin instrumento, iones como MIST); fusionar todos los espectros de la molécula como en el
  entrenamiento de CANOPUS no mejora (0,276; fusionando solo misma biblioteca y precursor 0,289); umbral calibrado de
  MIST (0,110): 0,280; sin errores de alineación ni de huella verdadera. Por qué cuesta: H está lejos del train de
  NPLIB1 (vecino más cercano mediana 0,39 frente a 0,68 de su propio test); en su propio test, por tramos de similitud,
  canopus_noaug da lo mismo que en H (por debajo de 0,4: 0,21 frente a 0,19); reponderado a la mezcla de H espera
  ~0,33 (+0,15): tampoco llegaría. Scripts en el scratchpad de la sesión (`audit/`).
- **Lectura para el envío:** el viejo, en moléculas que no están en ninguna parte de MassSpecGym (L56), lee 0,335
  (+0,15), cuando todos los aciertos de FRIGID del 22-10 tenían huella ≥ 0,66: la *h* de la hoja de viabilidad venía
  de la contaminación val/test del codificador viejo. **v43 + FRIGID (LB 0,367) deja de estar justificado como segunda
  selección final.** msg_aug lee 0,49 en H, pero sus sintéticos incluyen moléculas de PubChem como las de H y la Clase 3
  está fuera de PubChem: no decide (pre-registrado).
- **Reabrir solo si:** se publica un msg_noaug que funcione (o un codificador limpio equivalente) y supera +0,20 en H.
