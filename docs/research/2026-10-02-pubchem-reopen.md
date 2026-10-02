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

## Resultados

(pendiente)
