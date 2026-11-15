# Hoja: comprobación local de GLACIER como pieza del paquete (2026-11-15)

Origen: dirección 2 de la revisión estratégica del 13-11 (`2026-11-13-fable-strategic-review.md:122-138`) y punto 6
de la auditoría del 20-10 (`2026-10-20-audit-of-closed-lines.md:30`). Decisión del usuario (15-11): comprobar GLACIER
antes de meter F5 en el kernel, y esperar a tener más paquete. Estado: **v1, pendiente de revisión independiente.**

## En simple

GLACIER es un modelo que, dada una molécula candidata, predice qué espectro daría. Si el espectro predicho se parece
al medido, el candidato gana puntos. Para los 40 mejores candidatos de cada molécula se suma esa similitud al orden
actual. Lo medimos el 13-10 con el orden de entonces (v35): en moléculas que GLACIER no había visto, efecto ~0
(+0,003 [−0,015, +0,021]) y sin daño. La auditoría pidió repetirlo con dos cambios que no se probaron, y la revisión
del 13-11 lo dejó como condición para meterlo en el paquete: **si daña A1 o A2, fuera**.

## Historial (qué hay ya y qué es nuevo)

- 13-10: `scripts/glacier_ranker_posthoc.py`, referencia v35 (bolsa `c1_0.8` + 0,25 ISDB), ventana 40, solo `[M+H]+`.
  B2 "no vistas" +0,0186 (definición errónea), A1 +0,0105 [+0,001, +0,021]; con la definición corregida (fuera de
  MassSpecGym en cualquiera de sus partes) B2 +0,003 [−0,015, +0,021]. Peso 1,0: A2 +0,047 frente a +0,037 con 0,5
  (todas las moléculas, vistas incluidas). Cifras 164/82 sin script guardado (auditoría).
- Nuevo hoy: (1) referencia **v43** (bolsa NOTIMS, puntuaciones fuera de pliegue + 0,25 ISDB + 0,15 popularidad,
  funciones de `scripts/pcl_pool_step0.py`); (2) **pico del precursor quitado** en el espectro medido y en el simulado
  antes de comparar; (3) corte **"no vistas" bien definido y guardado en script** (`massspecgym_folds.csv` desde
  `MassSpecGym.tsv`, todas las partes); (4) peso 1,0 como brazo informativo.
- Restaurado en este Mac (el ordenador anterior tenía los ficheros): librería GLACIER desde la salida del kernel
  `casmi2026-glacier-simulate` (54.562 estructuras, 163.686 espectros, igual que el 13-10); librería ICEBERG desde
  `casmi2026-iceberg-simulate` (el script la carga); `MassSpecGym.tsv` público de HuggingFace;
  `data/processed/iceberg/candidates.parquet` regenerado desde el pool (solo se usa para la masa: 54.562 de 54.562).

## Medida

Script nuevo `scripts/glacier_package_check.py` (reutiliza `add_similarities` / consultas de
`glacier_ranker_posthoc.py` y `fold_scores` / `order_scores` / `molecule_rr` de `pcl_pool_step0.py`).

Paso 0, reproducción: sobre la referencia v35, la RR **de cada grupo** de `reference` y de `gl_w40_0.5` debe ser igual
a `data/processed/glacier/ranker_posthoc/groups.parquet` del 13-10 (tolerancia 1e-9), y la media de A2, A1 y B2 igual a
su `summary.csv` a 5e-5. Si un solo grupo difiere, no se imprime ningún resultado (se guarda como `summary_UNREAD.csv`
para el diagnóstico) y se busca la diferencia antes de leer nada.

Brazos sobre la referencia v43, por molécula, emparejados:

| Brazo | Qué | Papel |
|---|---|---|
| `ref` | v43 local | referencia |
| `gl_np_0.5` | ref + 0,5·z(GLACIER) en los 40 primeros, **sin pico del precursor** | **decide** |
| `gl_0.5` | igual con el pico | informativo (efecto de quitarlo) |
| `gl_np_1.0` | peso 1,0 sin pico | informativo (forma pública) |

Quitar el pico del precursor: picos a ±0,02 Da de la m/z del precursor (`[M+H]+`) fuera de los dos espectros antes del
coseno. Una consulta que se queda sin picos se descarta; una molécula sin consultas `[M+H]+` sale sin término de
GLACIER (orden de referencia sin cambios, neutro). Ningún espectro simulado se queda vacío (51.149 de 54.562 tienen el
pico; comprobado por la revisión).

Cortes: A1 (250, Clase 1), A2 (todas), A2 no vistas, B2 no vistas ("no vista" = la clave no está en ninguna parte de
MassSpecGym; B2 164, A2 **14**, A1 15 según la
revisión; A1 está vista casi entera, así que solo sirve como guarda de daño). Sin corte E: sus candidatos no se
simularon.. Intervalos por remuestreo de moléculas
(10.000), como en las hojas anteriores.

## Regla (fijada antes de medir; brazo `gl_np_0.5`)

- **Fuera del paquete** si hay daño: A1 diferencia < −0,005, **o** B2 no vistas diferencia media < −0,010 (mismo
  umbral que el veto de B2 de PubChemLite), **o** el intervalo entero < 0 en A2 (todas), A2 no vistas o B2 no vistas.
  (Con n = 14, el intervalo de A2 no vistas casi nunca queda entero bajo 0; la guarda que cuenta es B2 no vistas.)
- **Entra en el paquete** en otro caso. No se pide ganancia local: la pieza se juzga en el LB, dentro del paquete y con
  su envío sin ella (decisión del 13-11). Predicción: B2 no vistas entre −0,005 y +0,010; A1 entre 0 y +0,015.
- Si entra, siguiente paso (otra hoja): prueba de tiempo y memoria en el kernel con 12 moléculas (~0,5 h de GPU) y
  la etapa de inferencia. Si sale, la línea de simuladores cuenta **fallo 1 de 2**.
- Los brazos informativos no cambian la decisión. Si `gl_np_1.0` saliera claramente mejor que `gl_np_0.5` en todos los
  cortes no vistos, se anota y se puede proponer el peso en la hoja de inferencia, nunca elegir aquí.

## Coste

~2–3 h de trabajo y ~1 h de CPU local; descargas pequeñas (salidas de kernel ~170 MB, `MassSpecGym.tsv`). 0 h de GPU,
0 envíos.

## Revisión independiente (agente Opus nuevo, 2026-11-15): "correr tras arreglos"

Comprobado por la revisión: alineación de filas v35/v43, popularidad igual que el kernel (`RANKER_POP = 0,15`),
agregación igual que el script del 13-10, quitado del pico correcto (precursor simulado = masa + protón), "no vista" con
la clave de 14 de MassSpecGym, y cobertura de la librería reconstruida idéntica a la del 13-10 grupo a grupo.
Aplicado: umbral de media en B2 no vistas (la regla anterior casi no podía saltar); recuentos corregidos (A2 no vistas
14, no 34); paso 0 por grupo y antes de imprimir ningún resultado; `assert` de mismo orden de filas v35/v43; frase de
la similitud para moléculas sin consulta. Notas para leer el resultado: con v43 la popularidad ensancha la referencia,
así que "peso 0,5" no equivale exactamente al del 13-10; el ~27 % de los grupos no tiene consulta `[M+H]+` y ahí
GLACIER no actúa; no se quita el isótopo M+1.

## Código

`scripts/glacier_package_check.py` (nuevo). Entradas restauradas: ver "Historial".

## Resultado

(pendiente)
