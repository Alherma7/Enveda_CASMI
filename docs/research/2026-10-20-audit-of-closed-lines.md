# Auditoría de las líneas cerradas o aparcadas (2026-10-20)

Pedida por el usuario: "hemos repetido experimentos por no saber bien hacia dónde dirigirnos; revisa errores en las
piezas cerradas o aparcadas, también el segundo motor". Cinco revisores independientes, solo lectura, uno por línea;
se les pidió buscar errores de medida, no reabrir el debate de las ideas. Los puntos marcados "comprobado" los he
verificado yo después en código, tablas o documentos.

## Resumen por línea

| Línea | Veredicto de la auditoría | Error principal |
|---|---|---|
| Segundo motor + fusión | **Nunca probado de verdad** | La fusión del 10-12 combinaba el ranker con una de sus propias variables (`formula_score`, comprobado en `src/ranker_features.py:18`). El "segundo motor propio" del punto 17a no tiene código ni resultados. Las fases 2–3 del inventario del 10-06 nunca se hicieron. |
| Clase 3 (MIST, FRIGID, FPNet como codificador) | **Conclusión mal fundada** | Premisa medida en 100 moléculas de `enveda-180` (sintéticas; comprobado en `scripts/frigid_premise_inputs.py`). El notebook 07 muestra señal de MIST en 36 productos naturales del aparato del test no vistos (comprobado). "FPNet no predice bits" es falso: la pérdida principal es BCE (`src/fpnet_train.py:380`, comprobado). |
| Simuladores (ICEBERG, GLACIER) | **El cierre se mantiene, la frase no** | Sin error de preparación. "Sin señal" debe ser "positivo, sin daño, ~+0,004 en LB, bajo el ruido": A1 +0,0105 [+0,001, +0,021]. Las cifras decisivas (164/82, energía emparejada, misma fórmula) no tienen script guardado; la variante "energía emparejada" se probó en report B (otro aparato), no en report A. Con peso 1,0 (el público) A2 +0,047 frente a +0,037 con 0,5 (comprobado en `summary.csv`). |
| Canal PubChem y catálogos | **El cierre de hoy no vale** | np-examples son "deliberately common" (`data/dataset.txt`, comprobado): población equivocada para la cobertura. Corregido en la hoja de cobertura. Diferencias con el canal público: deduplicado por clave plana y no por la de la métrica, ppm 8,5 frente a 10, primera pasada 2000 frente a 5000. "3 veces peor" son ~3 moléculas. |
| Ranker y jueces locales | **Varios errores** | (1) Etiquetas por inchikey14 plano, no por la clave de la métrica: en report A 20/243 moléculas tienen un "gemelo tautomérico" entre sus candidatos, que cuenta como acierto para la métrica y como fallo para nosotros. (2) A1 es un juez de Clase 1 extremo (mediana 168 espectros de referencia por molécula frente a 10 en `class1_tims`). (3) **Nos faltan familias enteras de variables del ranker de Özer** (subformula, verosimilitud/entropía de FPNet, cabeza de elementos, análogos solo-NP, etc.; comprobado en `src/ranker_features.py` y en `2026-09-30-ozer-ranker-study.md:49`). La brecha nunca se midió. (4) ISDB con la extensión de Wikidata (cobertura de verdades 68 → 85 %) solo se juzgó con la fórmula antigua, no con el ranker. (5) La regla "3 de 5 fuentes" del ranker de evidencia tenía poca potencia (aunque esas variables ya están dentro). |

## Comprobaciones baratas propuestas (orden recomendado)

1. **Etiquetas con la clave de la métrica** en jueces y entrenamiento (`evaluate.canonicalize_to_inchikey14`, ~2 min
   + reentreno OOF ~4 min). Va primero: afecta a todas las medidas locales que vengan después.
2. **Variables del ranker que nos faltan**: subformula y vistas de verosimilitud/entropía/top-2 de FPNet sobre las
   tablas existentes (CPU), OOF en A2/B2, y una sonda en el LB. Es la palanca de ordenación sin probar más grande.
3. **Clase 3**: Tanimoto de MIST en las 36 moléculas naturales no vistas de report A (10–20 min CPU; el modelo
   `mist_msg.pt` está en el dataset de Kaggle `alherma7/casmi2026-mist`, no en este Mac). Si sale ≳0,4 y por encima
   del ciego, premisa de FRIGID con productos naturales (~3 h GPU).
4. **Canal PubChem**: deduplicado por clave de la métrica + ppm 10 + primera pasada 5000; un envío "solo PubChem"
   comparable con P1. Y catálogo curado como filtro (ventana restringida a PubChemLite) en simulación local.
5. **ISDB + Wikidata con el ranker** (los datos de Wikidata no están en este Mac).
6. **GLACIER**: restaurar la librería simulada desde Kaggle, repetir con el pico precursor quitado y con peso 1,0;
   reconsiderarlo como pieza de paquete.
7. **Similitud con la librería desplazada por aducto** (evidencia del motor 2 público) como variable del ranker.

Pendiente de que el usuario elija el orden.
