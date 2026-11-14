# Hoja: PubChemLite filtrado (F5) en el pool — intento 2 de 2 (2026-11-14)

Estado: **v2, revisada (Fable, 2026-11-14: sin bloqueos; mejoras aplicadas).** Línea: PubChemLite en el pool (hoja
`2026-11-13-pubchemlite-pool-sheet.md`), **fallo 1 de 2 ya gastado** el 11-14. Este es el último intento: si salta
el veto, la línea se cierra.

## En simple

Añadir PubChemLite entero al catálogo trae respuestas que hoy no podemos acertar, pero también 382.000 señuelos que
nos cuestan ~−0,02 en clase 2. Reentrenar no lo arregla (diagnóstico `2026-11-14-pcl-step1-retrain-diagnosis.md`).

El cribado del 11-14 (`2026-11-14-pcl-subset-screening.md`) encontró un filtro con la propia ficha de PubChemLite:
quedarse solo con las moléculas que tienen alguna anotación de uso biológico o humano (fármaco, enfermedad, alimento,
ruta biológica, farmacología o uso conocido). Deja 78.000 de 382.000 estructuras, quita ~85 % de los señuelos que
caen en nuestras ventanas, conserva ~73 % de las moléculas de beneficio, y su coste local medido es ~0.

Esta hoja convierte ese cribado en una medida real (tablas reconstruidas con el subconjunto) y fija el veto antes de
medir.

## Historial (qué hay ya y qué es nuevo)

- **Probado, aparcado o cerrado:** PubChem completo en el pool (resultado del foro, 0,335 → 0,205; no medido por
  nosotros); PubChemLite entero (2026-10-02: aparcado, nunca enviado; pasos 0 y 1 del 2026-11-13/14: vetado, fallo 1
  de 2); popularidad como señal (en v43); `no_pop_new` (medido en los pasos 0 y 1); PubChem join y
  canal de puestos fijos (cerrados 08/12-10); prior de pertenencia a listas curadas (ganó en local, perdió en el LB).
- **Nuevo:** filtrar PubChemLite por sus columnas de anotación antes de meterlo en el pool. Ningún intento anterior
  usó esas columnas.
- **Parecido a vigilar:** Senanur filtró PubChem por número de artículos ("top-250k") y perdió −0,021 en el LB. F5
  usa categorías de anotación, no recuentos, y conserva el 78 % de los productos naturales de COCONUT que están en
  PubChemLite (F1, por artículos, el 39 %). No es garantía.

## La pieza

1. **Regla F5** (`scripts/build_pcl_subset.py`): una estructura nueva de PubChemLite entra si su fila del CSV
   (`FirstBlock` = `pubchem_key`) tiene `DrugMedicInfo`, `DisorderDisease`, `FoodRelated`, `BioPathway`,
   `PharmacoInfo` o `KnownUse` > 0. Gemelas por clave de la métrica: entra si ella o alguna gemela descartada en la
   construcción pasa (43 estructuras entran solo así).
   - Resultado: **78.043** de 382.148 filas; `pcl_keys` 144.230 de 469.589. Salida en
     `data/processed/pubchemlite_pool_f5/` (con `subset_report.json`: md5 de entradas y recuentos).
2. **Ranker actual** (bolsa NOTIMS de v43), **sin reentrenar**: a reparto igualado, reentrenar equivale a no hacerlo
   (diagnóstico del 11-14), y el coste en E del paso 1 venía del ranker reentrenado.
3. **Orden pre-registrado: `no_pop_new`** (popularidad 0 en las filas de PubChemLite). Lo eligió la regla del
   paso 1 y el cribado lo confirma. `v43` se informa, pero no decide.

**Sobre la elección de F5 (dicho claramente):** la regla fijada antes de mirar la mitad de reserva del cribado eligió
F6 (`Patent_Count ≥ 1`); F5 se eligió después, por ser el de menor coste en las dos mitades y conservar más productos
naturales. El usuario lo aceptó el 11-14 sabiéndolo. La protección es que el veto de abajo se fija ahora, antes de
reconstruir.

## Medida (en la terminal del usuario, ~1 h de CPU, reanudable)

Se reconstruyen con `--pool-extra data/processed/pubchemlite_pool_f5 --pool-tag pclf5` las mismas tablas que en el
paso 0: report A y report B de clase 2, report A de clase 1, cohorte e180 y cohorte de beneficio. Brazo de
comparación: el pool actual construido en el Mac (`ranker_gfi_mac`, `ranker_gfi_c1_mac`, `ranker_gfi_e180`), el
mismo de los pasos 0 y 1. Lector: `scripts/pcl_pool_step0.py --step 2`.

```bash
cd ~/Projects/Enveda_CASMI && caffeinate -i bash -c '
set -eo pipefail
P=~/miniforge3/envs/casmi2026/bin/python
X="--pool-extra data/processed/pubchemlite_pool_f5 --pool-tag pclf5 --evidence --libagg --isdb"
L=data/processed/pclf5.log
$P scripts/build_ranker_dataset.py $X --cohorts report_b report_a        2>&1 | tee -a $L
$P scripts/build_ranker_dataset.py $X --condition class1 --cohorts report_a 2>&1 | tee -a $L
$P scripts/build_ranker_dataset.py $X --e180                             2>&1 | tee -a $L
$P scripts/build_ranker_dataset.py $X --pcl-benefit                      2>&1 | tee -a $L
$P scripts/pcl_pool_step0.py --step 2 --tag pclf5 --extra-dir data/processed/pubchemlite_pool_f5 2>&1 | tee -a $L
'
```

Comprobaciones que detienen el lector: mismos grupos (molécula, sorteo) en los dos brazos; filas del pool con las
mismas variables no relativas; las tablas `_pclf5` construidas con este subconjunto (`pool_extra.txt`).

## Veto (fijado antes de medir, orden `no_pop_new`, ranker actual)

La pieza **no** entra en el paquete si:

- mezcla A < **−0,03**;
- A1 < **−0,005**;
- B2 < **−0,010**;
- o E < **−0,010**.

Son los vetos del paso 1, sin cambios. Si salta alguno: **fallo 2 de 2, la línea PubChemLite se cierra**, con la
causa anotada.

**Previsión (cribado, todas las moléculas):** A2 −0,001, A1 +0,001, B2 +0,001 [−0,005, +0,007], E +0,001;
beneficio conservado ~244 de 334, MRR en las conservadas ~0,81 (`no_pop_new`, con la respuesta como fila nueva).
Una diferencia de más de ~0,005 frente a la previsión en A2/A1/B2 indicaría que la reconstrucción no equivale al
cribado y se investiga antes de decidir.

También E: previsión +0,001; una diferencia de más de 0,005 se investiga igual.

**Qué prueba de verdad esta medida.** Con la previsión en ~0 y vetos de −0,005 a −0,03, pasar el veto es casi
seguro (los seis filtros del cribado lo pasaban). La medida es sobre todo una **comprobación de que la reconstrucción
equivale al cribado**. Pasarla aporta poca evidencia sobre la ganancia en el LB; esa solo la da el paquete.

Informativo, no decide: beneficio (MRR, top-1, top-25), candidatos por ventana, proporción de filas nuevas.

**Cohorte de beneficio, distinta del cribado:** con las claves del subconjunto se construye con ~251 estructuras (no
352), 244 medibles; las ~100 que salen dejan sus espectros en la librería de referencia. Su MRR puede diferir algo
del 0,81 del cribado (probablemente hacia arriba). Recuentos distintos de 251 / 244 se investigan.

## Si pasa: kernel y LB (pre-registro)

- **Kernel:** v43 + pool con el subconjunto F5 + popularidad 0 en las filas nuevas + exclusión de toda la ventana del
  pool en el canal PubChem (riesgo 4 de la hoja del 11-13) + prueba de tiempo con 12 moléculas. El subconjunto se sube
  como versión nueva del dataset privado del pool; esperar ~5 min antes del push. Hoja de código propia, con
  revisión.
- **LB:** juicio en paquete (decisión del usuario del 11-13). Previsión suelta: **−0,003 a +0,010** frente a 0,369.
  Fallo de la pieza si el envío suelto baja de **0,361** o si el paquete sin ella puntúa igual o más.
- La ganancia en el LB depende de cuántas respuestas del test están en las 78.000 estructuras; eso no se puede
  medir en local (la cohorte E tiene 0 respuestas en PubChemLite).

## Coste

~1 h de CPU (el paso 0 con PubChemLite entero tardó 35 + 7 + 17 + 7,5 min; el subconjunto es más pequeño), 0 h de
GPU, 0 envíos hasta el paquete.

## Código (2026-11-14)

- `scripts/build_pcl_subset.py` (nuevo) + `tests/test_pcl_subset.py`.
- `scripts/build_ranker_dataset.py`: `--pool-tag` (sufijo del directorio de salida) y un sello `pool_extra.txt` que
  impide reanudar en un directorio cuyos trozos se construyeron con otro pool (también los directorios anteriores
  al sello, por su `build.json`).
- `scripts/pcl_pool_step0.py`: `--step 2`, `--tag`, `--extra-dir`; E y beneficio también con `no_pop_new` (beneficio
  con la respuesta a popularidad 0); decide `no_pop_new` en el paso 2; en el paso 2 exige el sello en las cuatro tablas (E y beneficio no tienen la
  comprobación de emparejamiento).

## Resultado (2026-11-14)

Tablas reconstruidas con el subconjunto (`data/processed/pclf5.log`; pool 804.843 = 726.800 + 78.043). Lector
`pcl_pool_step0.py --step 2` → `data/processed/pubchemlite_pool_f5/step2.csv`. Comprobaciones de emparejamiento y
sellos correctas.

| Corte | `no_pop_new` (decide) | previsión (cribado) | `v43` |
|---|---|---|---|
| A2 | −0.0005 [−0.003, +0.002] | −0.0005 | −0.0012 |
| A1 | +0.0007 [−0.002, +0.003] | +0.0007 | +0.0007 |
| B2 | +0.0012 [−0.005, +0.007] | +0.0012 | −0.0058 |
| mezcla A | −0.0002 [−0.002, +0.002] | −0.0002 | −0.0008 |
| E | +0.0013 [−0.000, +0.003] | +0.0013 | +0.0005 |

**Veto: no salta. La pieza entra en el paquete.** La reconstrucción coincide con el cribado a 4 decimales en todos
los cortes: la medida de equivalencia también pasa.

- Candidatos por ventana: mediana 57 → 59 (A), 31 → 33 (B2); filas nuevas 3,4 % (A) y 4,3 % (B2), frente al 20,7 %
  de PubChemLite entero.
- Beneficio (informativo): 255 estructuras en la cohorte (previsión ~251; la previsión contaba solo las que tenían
  grupos en la tabla completa), **244 medibles, igual que el cribado**. Con `no_pop_new` y la respuesta como fila nueva:
  MRR 0.811, top-1 64 %, top-25 99 % (`v43`: 0.891).
- Como decía la hoja, pasar aporta poca evidencia sobre el LB; la ganancia depende de cuántas respuestas del test
  están en las 78.043 estructuras. Siguiente: hoja de código del kernel (v43 + subconjunto F5 + popularidad 0 en las
  filas nuevas + exclusión de la ventana del pool en el canal PubChem + prueba de tiempo), con revisión.
