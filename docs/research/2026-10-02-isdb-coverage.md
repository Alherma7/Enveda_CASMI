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

(pendiente)

## Qué significa para el proyecto

(pendiente)
