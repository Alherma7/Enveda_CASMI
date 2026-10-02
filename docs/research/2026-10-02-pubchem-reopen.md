# ¿Vuelve PubChem al pool? Línea C, PubChemLite (2026-10-02)

Pregunta: con el término ISDB (decision log, sección 5, punto 4) ¿compensa ya añadir al pool los candidatos de
PubChemLite? Se descartó PubChem completo porque el foro pasó de 0.335 a 0.205: muchos más isómeros señuelo en la
ventana de masa sin nada que los separe. La condición de reapertura era "tener una señal que separe isómeros", y
PubChemLite era la versión acotada.

## Qué se mide (y por qué hacen falta dos lados)

Report A (y B) están construidos para que la verdad **esté** en el pool. Si se añade PubChemLite ahí, solo se ve el
**coste**: más señuelos que pueden adelantar a la verdad. El **beneficio** viene de otras moléculas: las del test
cuya estructura no está en nuestro pool (COCONUT; las de train no pueden ser verdad del test) pero sí en
PubChemLite. Hoy tienen RR 0 y con PubChemLite pasarían a tener alguna posibilidad.

## Pre-registro (escrito antes de calcular el beneficio y antes de medir el coste)

**Datos.** PubChemLite for Exposomics, versión 2026-09-25 (Zenodo 22953038, md5 verificado
`3023e89b20e5b57bd3e2c70dc1366be1`, 469,602 filas). **Desviación respecto al encargo:** la licencia es
**CC BY 4.0, no CC0** (como ISDB: redistribuible con atribución). Se guarda en `data/external/pubchem/`.

**Lado del beneficio.**
- Población "tipo Clase 2" (primaria): estructuras de train medidas por **una sola** librería, que sea riken,
  massbank, msdial o mona (la definición de report B, "poco estudiadas", sin exigir que estén en COCONUT), y que
  estén en PubChem o en COCONUT (definición de Clase 2 del host; PubChem = `pubchem_membership.parquet`).
- Se cuenta: `s2` = fracción que **no** está en COCONUT (claves del pool con origen `coconut`) **y sí** en
  PubChemLite (`FirstBlock`); `t2` = fracción que no está en ninguna de las dos (siguen con RR 0, no cambian).
- Sensibilidad (se reporta, no decide): las 250 de report A (np-examples), todas las estructuras de las 4
  librerías, gnps de una sola librería, soluciones de CASMI 2017; y el techo con PubChem completo en lugar de
  PubChemLite (solo como cota del beneficio: el coste de PubChem completo sería mucho mayor).
- `RR_rec` (RR esperado de una verdad recuperada): RR medio de A2 con el pool ampliado en la misma condición;
  en (b), solo sobre las moléculas cuya verdad no tiene espectro ISDB (las recuperadas de PubChemLite casi nunca
  están en LOTUS, su término ISDB es 0). Sensibilidad: RR medio de A2 ampliado de las verdades que están en
  PubChemLite.

**Lado del coste.**
- Sorteos de report A del notebook 05 (`runs_A2.pkl` condición Clase 2, `runs_A1.pkl` condición Clase 1; 250
  moléculas × 5 sorteos), FPNet enviada R1+R2 (`s_ctr_aug` + `m_ctr_aug`), v = 4, fórmula enviada.
- Pool ampliado = pool actual + estructuras de PubChemLite cuya masa neutra (RDKit, fragmento mayor, como
  `poolbuild.describe_structure`) cae a ±8.5 ppm de alguna masa objetivo de report A, cuya clave plana no está ya
  en el pool, y cuya clave tautomérica de la métrica (`evaluate.canonicalize_to_inchikey14`) no coincide con la
  de una estructura del pool en esas ventanas ni con otra de PubChemLite ya añadida (en la métrica real esas
  copias contarían como la misma estructura; decision log, sección 5, punto 6). Huellas: Morgan-2048 de
  `poolbuild` y bits FPNet con `data/processed/fpnet/bits.npy` (el mismo build que `fp_fpnet.npy`; se comprueba
  recalculando filas del pool). Las exclusiones de A2 no cambian (por clave).
- Condiciones: **(a)** fórmula enviada (u = 0), ampliado − actual; **(b)** fórmula enviada + ISDB u = 8,
  ampliado − actual (las dos con ISDB). Se informa también (b) ampliado − (a) actual, solo como referencia.
- Delta por molécula = media sobre sorteos de RR@25 ampliado − actual; IC 95 % bootstrap pareado
  (`evaluate.paired_bootstrap_ci`, semilla del proyecto).

**Efecto neto (mezcla 83/17 como en report A).** Por molécula de report A:
`neto_i = 0.83 · [(1 − s2 − t2) · ΔA2_i + s2 · RR_rec] + 0.17 · ΔA1_i`
(las de Clase 1 tienen la verdad en el pool y solo pagan el coste; las de Clase 2 fuera de COCONUT y fuera de
PubChemLite siguen en 0). Media e IC 95 % bootstrap sobre moléculas con `s2`, `t2` y `RR_rec` fijados en su
estimación puntual.

**Regla (por condición, no se cambia después de ver resultados):** **go** solo si el neto medio ≥ **+0.01**
**y** el límite inferior de su IC 95 % > 0. Si no, **no-go**. La recomendación final sigue a la condición que
coincida con la configuración enviada en el momento de decidir: (b) si ISDB u = 8 se adopta en el LB, (a) si no.
Cualquier desviación se escribe aquí antes de ejecutar.

## Resultados (2026-10-02)

Scripts: `scripts/pubchem_reopen_benefit.py`, `scripts/pubchem_reopen_build.py`, `scripts/pubchem_reopen_report_a.py`;
código en `src/pubchemlite.py`. Salidas en `data/processed/pubchem_reopen/` (`benefit.csv`, `extra_*`,
`build_report.json`, `report_a_rows.parquet`, `report_a_result.csv`). Sin desviaciones del pre-registro al
ejecutar (el orden fue: beneficio → construcción → coste).

**Construcción.** PubChemLite: 469,602 estructuras (claves únicas), 86,535 ya en nuestro pool. En las 770 masas
objetivo de report A: 6,691 candidatas nuevas por masa de PubChem, todas parseables, clave RDKit = clave PubChem en
todas; 5,566 dentro de 8.5 ppm con masa RDKit; 22 quitadas por duplicado tautomérico (métrica) → **5,544
estructuras añadidas**. Bits FPNet comprobados: 200/200 filas del pool recalculadas idénticas a `fp_fpnet.npy`.
Candidatos por molécula: mediana 58 → 92 (mediana +13 nuevos, máx. +172).

**Control.** Con el pool actual, los RR por (molécula, sorteo, condición) son idénticos (diferencia máx. 0) a los
de `isdb_library_rows.parquet` en u = 0 y u = 8: la base es la misma que la del experimento ISDB.

**Beneficio** (`benefit.csv`; s2 = fuera de COCONUT y en PubChemLite, t2 = fuera de ambos):

| Población | n | en COCONUT | s2 | t2 | techo PubChem completo |
|---|---|---|---|---|---|
| **Primaria: tipo Clase 2 (1 librería de 4)** | 3,743 | 51.2 % | **21.9 %** | 26.9 % | 48.8 % |
| — solo riken | 1,300 | 89.5 % | 1.7 % | 8.9 % | 10.5 % |
| — solo massbank | 1,697 | 38.4 % | 44.8 % | 16.8 % | 61.6 % |
| — solo msdial | 566 | 5.5 % | 1.2 % | 93.3 % | 94.5 % |
| — solo mona | 180 | 38.9 % | 17.8 % | 43.3 % | 61.1 % |
| Report A (np-examples) | 250 | 99.6 % | 0.4 % | 0 % | 0.4 % |
| Todas las de las 4 librerías | 19,546 | 72.8 % | 11.7 % | 15.5 % | 26.9 % |
| gnps de una sola librería | 24,823 | 28.9 % | 10.4 % | 60.6 % | 34.9 % |
| Soluciones CASMI 2017 | 170 | 95.9 % | 0 % | 4.1 % | 4.1 % |

**Coste** (report A, ampliado − actual, 250 moléculas × 5 sorteos, IC 95 % bootstrap pareado):

| Condición | A2 (Clase 2) | A1 (Clase 1) | Mezcla 83/17 |
|---|---|---|---|
| (a) fórmula enviada | −0.0198 [−0.0283, −0.0126] | −0.0081 [−0.0151, −0.0028] | **−0.0179 [−0.0254, −0.0114]** |
| (b) + ISDB u = 8 | −0.0195 [−0.0286, −0.0115] | −0.0058 [−0.0117, −0.0009] | **−0.0171 [−0.0254, −0.0101]** |
| ref.: (b) ampliado − (a) actual | | | +0.0041 [−0.0089, +0.0167] |

Medias A2: (a) 0.5067 → 0.4869; (b) 0.5321 → 0.5127. `RR_rec`: (a) 0.487; (b) 0.499 (verdades sin espectro ISDB;
sensibilidad, verdades en PubChemLite: 0.481 / 0.506). ISDB no protege del coste: el término no cubre las
estructuras nuevas y el daño en A2 es el mismo con y sin ISDB.

**Neto** (`neto_i`, media e IC 95 %):

| Población (s2) | (a) | (b) |
|---|---|---|
| **Primaria (21.9 %)** | **+0.079 [+0.075, +0.082]** | **+0.082 [+0.077, +0.086]** |
| Todas las 4 librerías (11.7 %) | +0.034 | +0.036 |
| gnps una librería (10.4 %) | +0.036 | +0.038 |
| solo mona (17.8 %) | +0.064 | +0.066 |
| solo massbank (44.8 %) | +0.173 | +0.178 |
| solo msdial (1.2 %) | +0.003 | +0.003 |
| solo riken (1.7 %) | −0.009 | −0.008 |
| Report A np-examples (0.4 %) | −0.016 | −0.015 |
| CASMI 2017 (0 %) | −0.017 | −0.017 |

Punto de equilibrio (de la fórmula, con t2 = 0, en (a)): neto = 0 con s2 ≈ **4.2 %**; neto = +0.01 con s2 ≈
**6.6 %** de las moléculas de Clase 2 del test recuperadas.

**Veredicto según la regla pre-registrada: GO en (a) y en (b)** (neto ≥ +0.01 e IC > 0 en la población primaria).

**Lectura (no cambia el veredicto, pero hay que saberlo antes de gastar un envío):**
- El IC solo recoge la incertidumbre del coste; la del beneficio es la que manda. El signo depende por completo
  de qué fracción del test está fuera de COCONUT y dentro de PubChemLite, y esa fracción va de 0 % a 45 % según la
  población: las poblaciones de productos naturales (np-examples, CASMI 2017, riken) dan 0-1.7 % y neto negativo;
  el 21.9 % primario lo empuja sobre todo massbank (44.8 %), cuyas estructuras de una sola librería son en buena
  parte químicos ambientales/de exposoma — justo lo que PubChemLite selecciona. El test es de productos naturales
  timsTOF de Enveda, así que la población primaria probablemente sobrestima s2 para el test.
- `RR_rec` sale de verdades de COCONUT (report A); para una verdad que solo está en PubChemLite (menos análogos
  parecidos en train, sin ISDB) es probablemente menor. No está medido.
- El dato externo que tenemos (foro: PubChem completo 0.335 → 0.205) es otra escala de coste (miles de señuelos por
  ventana frente a +13 de mediana aquí) y no contradice este resultado.
- Lo que decidiría de verdad es el LB: un envío con PubChemLite en el pool (fórmula enviada o + ISDB). Se
  necesitaría un dataset de Kaggle con las ~383k estructuras nuevas, sus Morgan-2048 y sus bits FPNet (RDKit sobre
  ~383k SMILES, ~15-30 min con todos los núcleos según el ritmo de la construcción), y añadir el sufijo al pool en el kernel. Con un neto esperado
  entre −0.017 y +0.08 según la población, el LB (SE ~0.013) sí puede distinguirlo si el efecto real está cerca de
  los extremos.
