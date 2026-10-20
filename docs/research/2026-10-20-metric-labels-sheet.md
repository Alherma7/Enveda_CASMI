# Hoja: etiquetas con la identidad de la métrica (2026-10-20)

**Estado: pre-registro, escrito antes de ejecutar nada. Revisión independiente antes de ejecutar (pedida por el
usuario).** Paso 1 de la auditoría del 20-10 (`2026-10-20-audit-of-closed-lines.md`).

## Qué es, en llano

La métrica da por buena una respuesta si coincide con la correcta **tras quitar estereoquímica y llevar las dos a
la misma forma tautomérica** (`evaluate.canonicalize_to_inchikey14`). Nuestras tablas del ranker marcan "correcta"
solo la estructura con el **mismo InChIKey14 plano**. Si el pool tiene otra estructura que es un tautómero de la
respuesta (un "gemelo"), la métrica la cuenta como acierto y nosotros como fallo. Dos consecuencias:

1. **El juez local mide mal**: un gemelo puesto arriba cuenta 0 en local y acierto en el LB.
2. **El ranker aprende mal**: los gemelos suelen tener coincidencia de librería (son el mismo compuesto con otra
   clave; el test se separó por InChIKey14, así que en el test un gemelo con espectros en train es posible). Con la
   etiqueta plana el ranker aprende "coincidencia de librería con otra clave = error".

La auditoría midió en las tablas actuales: report A 20/243 moléculas con gemelo entre sus candidatos; report B
20/426; un tercio de los candidatos erróneos con lib ≥ 0,95 en tuning e internal_val_np son gemelos.

## Código

- `src/metric_labels.py` (`twin_pairs`, `relabel`) + `tests/test_metric_labels.py`.
- `scripts/build_metric_twins.py`: gemelos (molécula, candidato) de todas las tablas de `ranker_gfi` y
  `ranker_gfi_c1` → `data/processed/ranker_gfi/metric_twins.parquet` + `metric_twins.json`. Solo se canonicalizan
  candidatos con la misma masa neutra que la respuesta (±1e-4 Da): un tautómero tiene la misma fórmula.
- `scripts/train_ranker_gatefree.py --metric-labels <parquet>`: los gemelos cuentan como correctos en **todas** las
  lecturas (OOF por régimen, report A, report B); `--metric-train` además entrena con esas etiquetas.
- `scripts/metric_labels_compare.py A B`: diferencia emparejada por molécula del RR OOF del ranker (B − A) en
  class2 (OOF de entrenamiento), class1_np, A2, A1 y B2.

## Ejecuciones (configuración de la referencia v42/v43: `--isdb-control --with-report-a --c1-share 0.615`, sin
`class1_tims` porque su tabla no está en este Mac, igual que al entrenar v42)

| Brazo | Entrena con | Lee con | `--tag` |
|---|---|---|---|
| R_pp | plana | plana | `_with_ra_notims_0.615_rerun` (debe reproducir `results_with_ra_notims_0.615`) |
| R_pm | plana | métrica | `_mk_read` |
| M_mm | métrica | métrica | `_mk_train` |

## Medidas y reglas (fijadas antes de ejecutar)

- **Control:** R_pp reproduce `report_a.csv`/`regimes.csv` de la carpeta original (diferencia ≤ 0,001 en cada
  fila; si no, se para: el entrenamiento no es determinista o algo cambió).
- **Parada:** si los gemelos afectan a más del 10 % de las moléculas de alguna tabla, se para y se inspeccionan a
  mano 20 pares antes de seguir (sería un error de la función, no un hallazgo).
- **Medida 1, corrección del juez (sin decisión, es una corrección):** R_pm − R_pp por corte. Dice cuánto
  infravaloraban nuestros números locales.
- **Medida 2, entrenar con la métrica (decide):** M_mm − R_pm por corte.
  - **Adoptar** (todo entrenamiento futuro del ranker usa etiquetas de la métrica; entra en el próximo paquete
    para el LB, no se envía sola) si: class2 media ≥ 0 con límite inferior del IC > −0,005, **y** ningún corte de
    class1_np, A1, A2, B2 con media < −0,005.
  - Si no: se queda la etiqueta plana para entrenar; la lectura con la métrica se usa igual en todas las medidas
    futuras (Medida 1 es una corrección, no una opción).
- **Predicción:** Medida 1: A1 +0,005 a +0,020, A2 +0,010 a +0,030, B2 +0,005 a +0,020. Medida 2: class2 +0,000 a
  +0,006, A1 +0,000 a +0,010. En el LB esto vale poco por sí solo (≤ +0,004): por eso no se envía sola.

## Revisión independiente antes de ejecutar (2026-10-20): "ejecutar tras pequeños arreglos"

Sin errores en la detección de gemelos, el reetiquetado ni la separación entrenar/leer. Comprobado por el revisor:
cada grupo tiene exactamente una fila correcta y es la propia molécula; masa del pool = RDKit en 3000/3000; la clave de
la métrica sacada del SMILES del pool coincide con la de `train.parquet` en 2706/2707 (VYMDGNCVAMGZFE es la
excepción, se anota); el filtro por masa pierde 1 gemelo de 217. Censo: 216 pares; moléculas con gemelo 4,7–9,0 %
por tabla (bajo la parada del 10 %). Tarda ~15 min, no "minutos".

**Medida 1 ya calculada por el revisor** (reetiquetando las filas OOF guardadas de la referencia; deja de ser ciega):
A1 0,849 → 0,859 (+0,0102 [+0,002, +0,021]); A2 0,637 → 0,658 (+0,0209 [+0,009, +0,036]); B2 0,501 → 0,516
(+0,0147 [+0,007, +0,024]). Dentro de lo predicho. Se repetirá con R_pm − R_pp.

**Cambios a la regla (antes de ejecutar los entrenamientos):**
- **Control nuevo:** R_pp y R_pm entrenan los mismos modelos, así que sus columnas `score` en
  `oof_rows_report_{a,b}.parquet` deben ser idénticas; si no, se para. Reproducir la carpeta del 13-10 (otra máquina,
  otro LightGBM) pasa a ser informativo.
- **Control de semillas:** brazo R_pm′ = R_pm con `--seed-offset 100`. |R_pm′ − R_pm| por corte es el ruido de
  reentrenar.
- **Regla de la Medida 2, sustituida:** entrenar con las etiquetas de la métrica es correcto por construcción, así
  que se **adopta salvo daño claro**. Daño = en algún corte (class1_np, A1, A2, B2) M_mm − R_pm con el IC entero
  por debajo de 0 **y** más negativo que −|R_pm′ − R_pm| de ese corte. Se elimina "class2 media ≥ 0".
- **Población:** en las tablas de entrenamiento el 53–63 % de los gemelos tienen lib ≥ 0,8; en report A solo el 11 %.
  La comparación se parte en moléculas con y sin gemelo (`--twins`); el corte "sin gemelo" dice si el ranker empeora
  en el resto.

## Coste

`build_metric_twins.py`: minutos de CPU. Tres entrenamientos de ~2–3 min cada uno. Sin GPU ni envíos.

## Resultado (2026-10-20)

Salidas: `data/processed/ranker_gfi/metric_twins.{parquet,json}`, `results_mk_{pp,pm,pm100,mm}/`, y las tres tablas de
comparación en `results_mk_mm/` (`m1_pm_minus_pp.csv`, `seed_pm100_minus_pm.csv`, `m2_mm_minus_pm.csv`).

**Controles:** R_pp y R_pm tienen columnas `score` idénticas en report A y B (pasa). R_pp reproduce exactamente la
carpeta del 13-10 (A2 +0,1082 sobre la fórmula 0,5286, igual). Censo: 216 pares, 1.680 filas reetiquetadas.

**Medida 1, corrección del juez (R_pm − R_pp):** class2 OOF +0,029 [+0,024, +0,035]; class1_np +0,016; A2 +0,021
[+0,009, +0,036]; A1 +0,010 [+0,002, +0,021]; B2 +0,015 [+0,007, +0,024]. Nuestros números locales infravaloraban
la referencia entre 0,01 y 0,03. Desde ahora toda medida local lee con las etiquetas de la métrica (`--metric-labels`).

**Control de semillas (R_pm′ − R_pm):** class2 −0,002; class1_np −0,001; A2 −0,008; A1 +0,001; B2 −0,003.

**Medida 2, entrenar con la métrica (M_mm − R_pm):** class2 −0,006 [−0,010, −0,003]; class1_np +0,001; A2 −0,008
[−0,018, +0,001]; A1 −0,002; **B2 −0,009 [−0,018, −0,001]**. Por grupos: el daño está en las moléculas **sin**
gemelo (class2 sin gemelo −0,006, B2 sin gemelo −0,010); con gemelo, class1_np +0,012, el resto dentro del ruido.

**Veredicto según la regla:** B2 tiene el IC entero bajo 0 y −0,009 es más negativo que el ruido de semilla (0,003)
→ **daño claro → no se adopta.** El ranker sigue entrenando con la etiqueta plana. Predicción de la Medida 2 (class2
+0,000 a +0,006) no se cumplió.

Lectura (no cambia el veredicto): los gemelos reetiquetados son sobre todo candidatos con coincidencia de librería
alta (lib ≥ 0,8 en el 53–63 % en las tablas de entrenamiento). Al contarlos como correctos, el ranker aprende a fiarse
más de la librería en general y paga en las moléculas sin gemelo, donde una coincidencia alta con otra clave sí suele
ser un error. Corregir la lectura sí vale; corregir el entrenamiento así, no.
