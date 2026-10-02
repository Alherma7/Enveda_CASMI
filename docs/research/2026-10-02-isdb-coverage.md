# ISDB como librería simulada: ampliar la cobertura (línea A, 2026-10-02)

## Qué analizamos

El término ISDB (decision log, sección 5, punto 4) compara los espectros de consulta **positivos** de una molécula
con el espectro simulado por CFM-ID 4 ([M+H]+, energySum) de cada candidato que está en ISDB-LOTUS (149,176
estructuras). Dio report A mezcla +0.021 [+0.009, +0.033] (verdad con espectro 68 %) y report B +0.0065
[+0.0017, +0.0122] (verdad con espectro 42 %): el efecto parece crecer con la cobertura. Dos huecos:

1. **Modo negativo.** ~25 % de los espectros son negativos y hoy no reciben término. El registro Zenodo 14887271
   tiene `isdb_lotus_neg_energySum.mgf` ([M-H]-, las mismas estructuras LOTUS).
2. **Más estructuras.** El registro tiene también ficheros Wikidata (casi todo compuesto de Wikidata, no solo los
   que tienen "found in taxon"). Hay versión energySum ya sumada (`isdb_wikidata_pos_energySum.mgf`, 4.4 GB, y
   `..._neg_energySum.mgf`, 3.4 GB), así que no hace falta reconstruir el energySum desde el fichero por energías
   (15.9 GB): es el mismo producto que el energySum de LOTUS ("summed spectrum, 1 spectrum per polarity per
   compound", descripción del registro).

## Qué buscamos (pre-registro, escrito antes de evaluar nada)

Código: `src/simlib.py` (`MultiLibrary`: consultas positivas contra la librería positiva, negativas contra la
negativa; por candidato el máximo sobre las librerías que lo cubren y tienen consultas de su polaridad; centrado
una vez sobre esos candidatos; sin cobertura = 0). `scripts/isdb_library_report_a.py --arm {neg, wiki, wiki_neg}
[--cohort A|B]`.

**Línea base = el estado actual**, no la fórmula sola: fórmula enviada (R1+R2, v = 4) + 8 · término ISDB positivo
LOTUS. Cada brazo usa el mismo u = 8 (fijo, **sin rejilla**) con sus librerías. Comparación pareada por molécula
sobre los mismos sorteos de notebook 05 (report A: A2 Clase 2 y A1 Clase 1, mezcla con el peso de Clase 1 habitual;
report B: B2).

- **Comprobación previa:** el script también reporta "actual − u0"; debe reproducir report A mezcla +0.0212 y
  report B +0.0065 (los números ya registrados). Si no coinciden, se para y se investiga antes de decidir nada.
- **Brazo `neg`:** librerías LOTUS positiva + LOTUS negativa, frente a la actual.
- **Puerta de descarga Wikidata (cobertura, no puntuación):** se miden las inchikey14 del fichero Wikidata positivo
  (leyendo solo las líneas `INCHIKEY=` del flujo, sin guardar el fichero) contra los candidatos de report A/B
  (`--coverage-keys`). Solo se descarga y se evalúa el brazo `wiki` si la cobertura de la verdad en report A (A2,
  pares molécula-sorteo con la verdad entre los candidatos, la misma definición que el 68 %) sube **≥ 5 puntos**.
  Si no llega, el brazo `wiki` no se evalúa. (El Wikidata negativo solo se miraría si `neg` pasa y `wiki` pasa.)
- **Brazo `wiki`** (si pasa la puerta): librería positiva LOTUS + estructuras solo-Wikidata (las filas LOTUS mandan
  en las compartidas), frente a la actual.
- **Brazo `wiki_neg`** (solo si `neg` y `wiki` pasan los dos): la combinación, frente a la actual, con la misma
  regla; es la que se recomendaría integrar.

**Regla (por brazo, fija):** pasa si report A mezcla delta ≥ +0.01 con IC 95 % > 0 **y** report B delta > 0 con
IC 95 % > 0. Se reportan también A2, A1 y la cobertura (verdad con espectro, verdad "usable" = cubierta por una
librería con consultas de su polaridad, fracción de candidatos cubiertos). Ningún cambio de regla tras ver
resultados; cualquier desviación se anota aquí antes de ejecutar.

## Qué encontramos

**Comprobación previa: reproduce.** "Actual − u0": report A mezcla +0.0212 [+0.0091, +0.0333] (A2 +0.0254, A1
+0.0007), report B +0.0065 [+0.0017, +0.0122], idénticos a los registrados.

**Ficheros.** `isdb_lotus_neg_energySum.mgf` (724 MB, tamaño igual al de Zenodo): 148,908 estructuras [M-H]-, 0
registros descartados. De ellas 147,629 están también en la librería positiva y **1,279 solo en la negativa**.
Esas 1,279 incluyen **34 de las 250 verdades de report A** (p. ej. ácido quínico AAWZDTNXLSGCEK y ácido
clorogénico CWVRJTMFETXNAD, ausentes del MGF positivo de LOTUS y también del positivo de Wikidata: CFM-ID no dio
espectro positivo para ellos) y solo 2 de las 500 de report B.

**Brazo `neg`** (`data/processed/bench/isdb_coverage_neg*.csv`):

| | report A (A2) | report B (B2) |
|---|---|---|
| verdad con espectro, actual → brazo | 67.9 % → 81.5 % | 42.2 % → 42.7 % |
| verdad "usable" (librería con consultas de su polaridad) | 58.1 % → 77.8 % | 38.2 % → 41.9 % |
| moléculas cuyo término cambia | 42 % | 10.7 % |

| comparación (u = 8, brazo − actual) | delta | IC 95 % |
|---|---|---|
| report A, A2 | +0.0173 | [+0.0103, +0.0257] |
| report A, A1 | +0.0047 | [+0.0012, +0.0092] |
| **report A, mezcla** | **+0.0152** | **[+0.0092, +0.0224]** |
| **report B, B2** | **+0.0015** | **[−0.0015, +0.0055]** |

**Decisión `neg`: no pasa.** Report A cumple (≥ +0.01, IC > 0) pero report B tiene IC que incluye 0. Por el
pre-registro, `wiki_neg` no se evalúa.

**Puerta Wikidata** (`--coverage-keys`, claves leídas del flujo de `isdb_wikidata_pos_energySum.mgf` sin guardarlo:
1,002,893 registros, todos [M+H]+ energySum, 1,002,874 inchikey14 distintas, que contienen todas las 149,176 de
LOTUS positivo; 853,698 nuevas):

| | verdad, LOTUS → LOTUS + Wikidata | candidatos cubiertos |
|---|---|---|
| report A, A2 | 67.9 % → **85.2 %** (+17.3 puntos) | 34.9 % → 46.2 % |
| report A, A1 | 67.6 % → 84.8 % | 34.7 % → 46.1 % |
| report B, B2 | 42.2 % → 61.2 % (+19.0 puntos) | 32.2 % → 45.2 % |

**Pasa la puerta (≥ 5 puntos)**: se descarga el fichero (4.4 GB, tamaño igual al de Zenodo) y se evalúa `wiki`.
Librería: `data/processed/isdb_ext/isdb_library_pos_wikidata.parquet`, 1,002,874 estructuras (las 149,176 filas de
LOTUS positivo primero, luego las solo-Wikidata), 0 registros descartados.

**Brazo `wiki`** (`data/processed/bench/isdb_coverage_wiki*.csv`):

| | report A (A2) | report B (B2) |
|---|---|---|
| verdad con espectro, actual → brazo | 67.9 % → 85.2 % | 42.2 % → 61.2 % |
| verdad "usable" | 58.1 % → 73.9 % | 38.2 % → 52.3 % |
| candidatos cubiertos | 34.9 % → 46.2 % | 32.2 % → 45.2 % |
| moléculas cuyo término cambia | 78 % | 60 % |

| comparación (u = 8, brazo − actual) | delta | IC 95 % |
|---|---|---|
| report A, A2 | +0.0036 | [−0.0065, +0.0141] |
| report A, A1 | −0.0016 | [−0.0041, +0.0006] |
| **report A, mezcla** | **+0.0027** | **[−0.0058, +0.0115]** |
| **report B, B2** | **+0.0016** | **[−0.0027, +0.0060]** |

**Decisión `wiki`: no pasa** (falla en A y en B). **`wiki_neg`: no se evalúa** (requería que pasaran los dos).

## Qué significa para el proyecto

- **Ninguna ampliación pasa la regla; el estado actual (ISDB LOTUS positivo, u = 8) se queda como está.**
- Wikidata contradice la hipótesis "más cobertura = más ganancia": sube la cobertura de la verdad +17 puntos, pero
  también la de los candidatos (+11 puntos), y el delta es ~0. Hipótesis (no comprobada): el término centrado pierde
  contraste porque los señuelos nuevos también reciben similitud, y parte de la ganancia del ISDB actual viene de
  que LOTUS está sesgado hacia productos naturales (como la verdad), no de la cobertura en sí.
- `neg` es un caso distinto: report A gana +0.015 [+0.009, +0.022] (A1 también > 0), pero el efecto está
  concentrado en 34 verdades de report A que solo tienen espectro negativo (ácidos comunes que CFM-ID no simuló en
  positivo); report B tiene 2 así, así que report B casi no puede ver este efecto (el término cambia en el 11 % de
  sus moléculas). Por la regla no pasa. Reabrirlo exigiría un pre-registro nuevo (p. ej. una comprobación en el
  LB, que no está en esta tarea); no se cambia la regla aquí.
- Código en el repo: `src/simlib.py` (`MultiLibrary`, `query_spectra(polarity)`, columna `polarity`, `simlib.load`),
  `submission.build_channel2_submission(simlib_path=[...])` acepta varias librerías, `scripts/isdb_library_report_a.py
  --arm/--coverage-keys`. Con una sola librería positiva el comportamiento es idéntico (tests y la comprobación
  previa). Ficheros nuevos (no versionados): `data/external/isdb/isdb_lotus_neg_energySum.mgf`,
  `isdb_wikidata_pos_energySum.mgf`; `data/processed/isdb_ext/` (librerías y claves de Wikidata).
