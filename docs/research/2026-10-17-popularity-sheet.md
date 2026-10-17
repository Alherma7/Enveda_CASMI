# Hoja de experimento: popularidad de PubChem sobre la salida del ranker (2026-10-17)

Fase 2.3 del plan `2026-10-12-status-and-plan.md` ("popularidad, solo si el organizador dice que sí"). El organizador
lo permitió el 2026-10-14 (hilo "Consolidated open questions before final selection": los recuentos por compuesto
CID-PMID / CID-Patent / CID-SID de PubChem valen como variables de orden). Autorización de sesión del usuario
(2026-10-17): "utiliza todos los tokens para continuar a partir de donde estamos". Regla de proceso: umbral fijado
antes de ver datos, máximo 2 fallos por línea, ningún envío sin el OK del usuario.

## Qué es, en llano

Para cada molécula candidata contamos cuántos registros tiene en PubChem (sustancias depositadas y artículos de
PubMed). Una molécula muy documentada es, a igualdad de lo demás, más probable como respuesta: las muestras
reales contienen sobre todo compuestos conocidos. Se suma como un pequeño empujón a la nota que ya da el ranker.

## Evidencia previa

- **LB público (notebooks de otros, una sola corrida cada uno):** sobre candidatos del pool, peso 0,15 → entre
  +0,002 y +0,010 según el notebook; subir a 0,25 → +0,005 en uno, −0,001 en otro (relectura del plan, sección 9).
  Aryan Awasthi, sobre una base débil: 0,146 → 0,221 (+0,075).
- **Trampa conocida (Aryan, notebook "the popularity-prior trap"):** solo por popularidad, la respuesta queda 1.ª
  en el ~67 % de `enveda-np-examples` (nuestro report A), ~18 % de moléculas de librerías públicas (report B) y
  ~0 % de las de `enveda-180` sin espectros públicos (nuestra cohorte E). **Report A sobreestima; la cohorte E es
  el caso pesimista; el test (extractos biológicos: productos naturales sin espectros públicos) queda en medio.**
- Ninguna medida propia hasta hoy (bloqueada por las reglas).

## Diseño

- **Recuentos:** `scripts/build_pubchem_popularity.py`, ficheros oficiales de PubChem (FTP, dominio público),
  leídos en streaming. Por InChIKey14 del pool: suma sobre sus CID de los registros de CID-SID, CID-PMID y
  CID-Patent.
- **Término:** `pop = log(1 + sustancias) + log(1 + artículos)` (la definición pública), 0 si la estructura no
  está en PubChem. Orden final = orden de la referencia v42, `z(ranker) + 0,25·z(ISDB)`, **+ w · pop**.
- **Peso decisivo: w = 0,15** (fijado en el plan del 10-12, el menor de los públicos). Se miran también 0,05,
  0,10, 0,25 y la variante con patentes, solo como información.
- **Jueces** (puntuaciones fuera de pliegue del ranker de v42, `results_with_ra_notims_0.615`; cohorte E con la
  bolsa final de v42): A2 y A1 (report A, optimista), B2 (report B), E (cohorte E, pesimista). Pareado por
  molécula, IC 95 % por bootstrap.

## Regla (fijada antes de ver datos)

Lo local solo puede **vetar**; el LB decide (los jueces locales están sesgados en sentidos opuestos).

- **Veto** si con w = 0,15: E < −0,010, o A1 < −0,005, o B2 < −0,005. Entonces no se envía; fallo 1 de 2.
- **Sin veto:** se prepara el kernel v43 = v42 + popularidad (w = 0,15) y se pide al usuario el envío.
  Predicción: LB 0,363–0,375. Se adopta si LB ≥ 0,363 (misma vara que v42 frente a v35); solo se llama mejora
  demostrada si ≥ 0,376 (vara de ruido 0,013).
- **Predicción local:** A2 +0,03 a +0,10, A1 ~0, B2 +0,01 a +0,04, E −0,02 a 0.

## Coste

CPU local: ~30–60 min de streaming de PubChem (16 GB comprimidos, sin disco), ~30 min para reconstruir la cohorte
E. Un dataset privado nuevo (recuentos del pool, ~10 MB) y una versión del kernel de envío (CPU). Sin GPU.

## Resultado local (2026-10-17): SIN VETO → v43 al LB

Recuentos: 726,800 estructuras del pool; 687,595 (94,6 %) en PubChem (1,977,016 CID); 18,8 % con al menos un
artículo (el notebook público da 13–22 % según la población: coincide). `data/processed/popularity/`,
`posthoc.csv`. La descarga sobrevivió a 6 cortes de conexión (reanudación por rango de bytes, comprobada contra
una lectura sin cortes).

Cambio de MRR frente a la referencia (pareado por molécula, IC 95 %):

| Juez | w = 0,05 | 0,10 | **0,15** | 0,25 | 0,50 | patentes, 0,15 |
|---|---|---|---|---|---|---|
| A2 (report A, optimista; ref. 0,670) | +0,086 | +0,130 | **+0,160** [+0,133, +0,189] | +0,193 | +0,202 | +0,192 |
| A1 (ref. 0,864) | +0,033 | +0,053 | **+0,070** [+0,054, +0,087] | +0,079 | +0,066 | +0,076 |
| B2 (report B; ref. 0,502) | +0,013 | +0,020 | **+0,020** [+0,006, +0,034] | +0,013 | −0,002 | +0,012 |
| E (cohorte E, pesimista; ref. 0,945) | −0,001 | −0,003 | **−0,005** [−0,009, −0,001] | −0,014 | −0,128 | −0,015 |

Popularidad mediana de la respuesta frente a la del candidato medio: report A 13,2 frente a 2,3; report B 4,7
frente a 2,2; cohorte E 1,4 frente a 1,6. Es la trampa descrita: en report A la respuesta es famosa; en E, algo
menos documentada que sus competidores. Por eso el peso alto hunde E (−0,128 a 0,5) y el peso decisivo debe ser
pequeño. Las patentes no aportan nada nuevo y dañan más E: se quedan fuera.

**Lectura de la regla:** E −0,005 (veto < −0,010), A1 +0,070, B2 +0,020 (veto < −0,005) → **sin veto**. Siguiente
paso: kernel v43 = v42 + `RANKER_POP = 0.15`; adopción si LB ≥ 0,363, mejora demostrada si ≥ 0,376.

## Resultado en el LB (2026-10-17): 0,369 → ADOPTADA, nueva referencia v43

Envío 57312535 (kernel v43, `RANKER_POP = 0.15`): **LB 0,369** frente a 0,363 de v42 (+0,006, dentro de la
predicción 0,363–0,375). Pasa la vara de adopción (≥ 0,363) y no la de mejora demostrada (≥ 0,376): con ~130
moléculas, +0,006 es menos de una molécula. **Nueva referencia: v43, LB 0,369.** El kernel se queda con
`RANKER_POP = 0.15`.
