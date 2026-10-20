# Premisa de cobertura: ¿cuántas verdades tipo test quedan fuera de COCONUT? (2026-10-20)

Paso 2 del orden acordado el 2026-10-20 (revisión independiente tras leer los notebooks públicos). Pregunta: ¿merece
la pena añadir catálogos (PubChemLite, ChEBI, LIPID MAPS) o un segundo motor sobre ellos? Solo si una parte
apreciable de las verdades del test está **fuera** de COCONUT (nuestro pool) y **dentro** de esos catálogos.

## Regla (fijada por la revisión del 2026-10-20, antes de medir)

- Población que decide: las estructuras de `enveda-np-examples` (los ejemplos tipo test del organizador). Se informa
  aparte `enveda-180` como sensibilidad.
- `s` = fracción de la población fuera de COCONUT y dentro de PubChemLite ∪ ChEBI ∪ LMSD.
- Ganancia ≈ 0,43 × s × 0,5 × 0,4. **Seguir** si s ≥ 15 %; **cerrar** si s < 7 %.

Desviación: la medida de COCONUT se hizo antes de escribir esta hoja (la regla ya estaba fijada en la conversación).
No se descargaron los catálogos: con una sola estructura fuera de COCONUT, `s` ≤ 0,4 % sea cual sea el catálogo.

## Resultado

COCONUT = claves del pool con origen `coconut` (477.252; `poolbuild.assemble_pool` mete COCONUT primero, así que una
estructura de train que también está en COCONUT cuenta como COCONUT). PubChem = `pool_popularity.n_cid > 0`.

| Población | estructuras | en COCONUT | fuera de COCONUT | de ellas en PubChem |
|---|---|---|---|---|
| **enveda-np-examples (decide)** | 250 | **99,6 %** | 1 | 1 |
| enveda-180 (sensibilidad) | 182.941 | 0,0 % | 182.890 | 177.938 (97 %) |

**s ≤ 0,4 % < 7 % → la línea se cierra.** Catálogos nuevos en el pool o como segundo motor no se persiguen.

Lectura:
- `enveda-180` es una colección sintética (0 % en COCONUT, ya vista en la hoja de GLACIER del 13-10). Si el test se
  pareciera a ella, la cobertura sería otra historia; pero el organizador presenta el test como productos naturales y
  sus ejemplos (np-examples) están en COCONUT casi enteros.
- Coherente con P1 (0,014): las listas solo-PubChem apenas puntúan, así que hay pocas verdades del test fuera del pool
  y dentro de PubChem, o FPNet no las ordena; en ambos casos más catálogos no son la palanca.
- Coherente con la medida del 2026-10-02 (`2026-10-02-pubchem-reopen.md`: report A 0,4 %, CASMI 2017 0 %).

Siguiente: paso 3, GLACIER [M+H]+ (+ N1A) como evidencia que el ranker no tiene.

## Corrección el mismo día (auditoría independiente pedida por el usuario): el cierre no vale

- **La población que decidía estaba mal elegida.** `data/dataset.txt` describe `enveda-np-examples` como "deliberately
  common and appear in other libraries too": son moléculas escogidas para ser comunes (tipo Clase 1). Que estén en
  COCONUT al 99,6 % no dice nada de las respuestas del test que no están en ninguna librería. La hoja de alcance del
  10-03 ya lo advertía ("Report A no puede ver este problema"). La descripción oficial del test incluye además
  "hypothesised natural products, natural product analogs, and synthetic molecules", justo lo que falta en COCONUT.
- **Non sequitur:** "pocas verdades en PubChem, o FPNet no sabe ordenarlas; en ambos casos los catálogos no son la
  palanca". En el segundo caso un catálogo curado (PubChemLite, ChEBI, LMSD: subconjuntos de PubChem con muchos menos
  señuelos por ventana) es precisamente la palanca, como filtro u orden, no como alcance.
- **Estado:** la línea "catálogos" queda **abierta, sin evidencia en ningún sentido**. El 99,6 % y el 36–50 % del
  punto 19 no se contradicen: miden poblaciones distintas. La fracción del test en PubChem y fuera del pool solo la
  acotan los envíos (P1 0,014, el público 0,037) y está entre ~5 % y ~20 % según lo bien que se ordene.
