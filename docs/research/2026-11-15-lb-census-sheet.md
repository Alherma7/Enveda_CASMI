# Hoja: censo por LB de lo que está fuera del pool (2026-11-15)

Origen: investigación de huecos del 14-11 (`2026-11-14-gap-research.md`, propuesta 4.1, prioridad 1 de Fable).
Estado: **v2** tras revisión independiente (Fable, 15-11: "ejecutar tras correcciones"; C3/C4 de la v1 retirados).

## En simple

Queremos saber **cuántas moléculas del test tienen su respuesta fuera de nuestra lista de candidatos (el pool
COCONUT + train) pero dentro de PubChemLite**, el catálogo cuya porción F5 es la primera pieza del paquete. Desde
local no se puede saber: nuestras validaciones tienen la respuesta en el pool por construcción.

El LB público sí lo puede contar. Si un envío solo contiene candidatos que **no** están en el pool, cualquier acierto
es una molécula del test que el pool no tiene y ese catálogo sí.

No son candidatos a mejorar la nota: son envíos de diagnóstico, como los del 12-10. No se marcan como finales.

## Historial (qué hay ya y qué es nuevo)

- 12/13-10: referencia v35 recortada a 1, 2 y 4 candidatos → 0,299 / 0,342 / 0,352 (de 0,359): la respuesta está
  arriba o no está. **Hecho.**
- 08/12-10 y 20-10: lista solo-PubChem de 25 → 0,011 (orden FPNet) y 0,014 (con popularidad). Con el MRR local de
  esa misma lista (0,21 report A, 0,24 report B; `2026-10-08-pubchem-join-premise-sheet.md:192-194`) la presencia
  efectiva de PubChem fuera del pool ya está estimada en **≈ 5 % del test**. Recortes de esa lista (C3/C4 de la v1)
  no pueden mover esa estimación ni ninguna decisión (revisión del 15-11): **retirados**.
- 02-10: PubChemLite en el pool, aparcado como envío futuro (decision-log 5b). 14-11: PubChemLite completo en el
  pool vetado en local (fallo 1/2); F5 (78.043 filas con anotación de uso) pasa el veto y entra al paquete.
  **El peso en el test de PubChemLite y de F5 no se ha medido nunca.** Eso es lo nuevo.
- Gratis, hecho hoy: N a partir de la nota 0,299 (un solo candidato, 3 decimales). Compatibles en 100–150 si el LB
  redondea: 107, 117, 127, 134, 137, 144, 147; si trunca: 107, 117, 127, 137, 147. **Ni 125 ni 130 son
  compatibles.** Un C1 distinto de cero acota más: 1/N se ve como 0,009 (107, 117), 0,008 (127) o 0,007 (137, 147).

## Envíos (3, kernels de CPU, 0 h de GPU)

Todos sobre la configuración v43; solo cambia la lista final (modo `PUBCHEM_ONLY`, ya usado el 12-10 y el 20-10):

| Id | Tier | Lista por molécula | Orden |
|---|---|---|---|
| C2 | F5 (78.043) | todas las de la ventana, hasta 25 | FPNet `f . z` |
| C1 | F5 (78.043) | C2 recortada a 1 (`TOP_K = 1`, prefijo exacto de C2) | igual |
| C2b | PubChemLite completo fuera del pool (382.148) | hasta 25 | igual |

Orden: C2, C1, C2b. Sin popularidad (estos tiers no tienen `tier_pop.npy`).

Exhaustividad (medida por la revisión en 20.000 masas del pool): ventana F5 con mediana 1, p90 6, > 25 en el
0,5–0,7 %. C2 es casi exhaustiva; C2b se mide igual antes de enviar.

Mecánica (sin cambios en `src/`):
- `PUBCHEM_TIER` (nuevo en el kernel, por defecto `None` = tier de PubChem, comportamiento actual): nombre del
  dataset del tier. Se resuelve **por carpeta de dataset**, no con `find_one("pc_mass.npy")`: `find_one` devuelve
  la primera coincidencia en orden alfabético y con dos tiers adjuntos elegiría mal sin avisar. El kernel
  comprueba `len(tier)` contra el tamaño esperado (78.043 / 382.148 / el del tier de PubChem) y lo imprime.
- `TOP_K = 1` (ya existe) para C1.
- Script nuevo `scripts/build_pcl_tier.py`: escribe `pc_mass.npy`, `pc_off.npy` y `pc_smiles.bin` desde
  `extra_pool.parquet` (F5: `data/processed/pubchemlite_pool_f5/`; completo: `data/processed/pubchemlite_pool/`),
  ordenado por `neutral_mass`, sin filtros adicionales (las mismas filas que entran al pool en local, con las 2.989
  `charged` de F5; por eso C2 no es comparable fila a fila con la lista solo-PubChem, que las excluye).
- Datasets Kaggle nuevos y privados: `alherma7/casmi2026-f5-tier` (~10 MB) y `alherma7/casmi2026-pcl-tier`.
- Ventana 8,5 ppm, la misma regla que `pool.window`.
- El kernel imprime cuántas moléculas tienen lista solo-tier no vacía. Las de ventana vacía (~20–30 %) reciben el
  relleno `CCO` (inocuo); las de aducto fuera de `config.ADDUCTS` o sin `z` se saltan. Por ambas cosas el recuento
  es una **cota inferior**.

Comprobaciones antes de enviar:
- Local: cada tier reproduce sus filas (recuento, masas ordenadas, SMILES idénticos al parquet) y su ventana a 8,5 ppm
  devuelve las mismas filas que una búsqueda directa sobre el parquet en 200 masas de prueba.
- Local: F5 y PubChemLite completo fuera del pool también por la clave de la métrica (comprobado por la revisión
  para F5: 0 coincidencias con el pool). Caso límite: el envío usa el SMILES de train, que da otra clave en el 0,7 %
  de las compartidas; se calculan las claves de la métrica de los SMILES de train (solo esa columna) en las masas de
  los tiers y se espera 0 coincidencias.
- Local: tamaño de la ventana de C2b (mediana, p90, % > 25).
- Kaggle: run de commit sin errores, tamaño del tier impreso correcto, `guesses per molecule` ≤ 1 (C1), ≤ 25 (C2, C2b).

## Lectura (fijada antes de enviar)

C2·N es una suma de recíprocos, no un recuento. Lo que se lee es k = moléculas con respuesta en el tier:
- C2 = 0,000 → k = 0. C2 > 0 → k ≥ 1.
- C1·N = aciertos en el 1.º (entero). Los demás aciertos están en los puestos 2–25:
  2·(C2 − C1)·N ≤ k − C1·N ≤ 25·(C2 − C1)·N. Con ventanas de mediana 1, casi todo acierto debería estar en el 1.º–2.º.
- Lo mismo para C2b (sin su C1: se da como cota k ≥ 1 si > 0, y C2b ≥ C2 salvo por orden).

**Predicción F5:** k entre 0 y 4, valor central ~1.
- k = 0: F5 no tiene ninguna respuesta del LB público. La pieza sigue en el paquete (coste local ~0), pero su valor
  esperado en el LB es ~0 y el paquete no se juzga por ella.
- k = 1–2: valor esperado de F5 en el paquete ≈ +0,005 a +0,015. Consistente con el plan; nada cambia.
- k ≥ 3: F5 es la pieza de más peso del paquete.

**Predicción PubChemLite completo:** C2b entre 0,000 y 0,040; k_PCL ≥ k_F5.
- Si C2b ≈ C2 (misma k): el filtro F5 no pierde respuestas del LB; F5 queda como está.
- Si k_PCL − k_F5 ≥ 2: el filtro F5 deja fuera respuestas reales; se justifica buscar otra porción de PubChemLite
  con el criterio del 14-11 (intento con su propio veto local; el fallo 1/2 de PubChemLite completo sigue en pie).
- La rama que de verdad cambia algo es "k ≥ 3" o "k_PCL − k_F5 ≥ 2". La predicción central dice que no pasará;
  se envía igual porque cuesta 3 envíos de CPU y convierte en número el peso de la única pieza nueva de alcance.

Límite honrado: recuento exacto de ~130 moléculas públicas; pasar al privado tiene ±3–4 puntos porcentuales.

Reglas de la competición: envíos normales, PubChemLite es público (CC BY 4.0), sin canales laterales. Datasets nuevos
privados.

## Coste

Medio día de código (script del tier, un parámetro del kernel, tests), dos datasets pequeños, 3 envíos de CPU
(~20–40 min cada uno, uno detrás de otro), dentro del cupo de 5/día. 0 h de GPU.

## Revisión independiente (Fable, 2026-11-15): "ejecutar tras correcciones"

Aplicado en esta v2: selección del tier por carpeta + comprobación de tamaño (bloqueante 1); lectura por k con cotas
en vez de tramos sobre C2·N (bloqueante 2); C3/C4 retirados porque no cambian ninguna decisión y la presencia en
PubChem ya está estimada en ≈ 5 % (bloqueante 3); C2b propuesto por la revisión en su lugar; `PUBCHEM_KEEP` retirado
(sobra `TOP_K`); listas vacías y moléculas saltadas como cota inferior; filas `charged`; caso límite de la clave de
la métrica; N con 147 y redondeo/truncado.

## Código (2026-11-15)

- `scripts/build_pcl_tier.py` (nuevo) + `tests/test_pcl_tier.py` (ida y vuelta de filas, orden por masa, ventana
  igual a una búsqueda directa en 200 masas y a `pool.window`). Tiers en `data/processed/f5_tier/` (78.043 filas,
  7 MB) y `data/processed/pcl_tier/` (382.148, 21 MB), cada una con `tier_info.json`; en `kaggle/f5_tier_dataset/` y
  `kaggle/pcl_tier_dataset/` solo el `dataset-metadata.json` (los binarios no van a git).
- Kernel `kaggle/fpnet_submission/fpnet_submission.py`: `PUBCHEM_TIER` (por defecto `None` = tier de PubChem, sin
  cambio para v43); selección por `tier_info.json` con exactamente una coincidencia; comprobación de filas; línea de
  log con las moléculas con lista no vacía. `kernel-metadata.json`: los dos datasets nuevos.
- Configuración de cada envío (el fichero queda en v43 por defecto; se cambia solo para empujar cada versión):
  C2 `PUBCHEM_ONLY = True, PUBCHEM_TIER = "f5"`; C1 lo mismo + `TOP_K = 1`; C2b `PUBCHEM_ONLY = True,
  PUBCHEM_TIER = "pcl"`. `PUBCHEM_POP = None` en los tres.

Medidas locales previas (hechas):
- Ventana a 8,5 ppm en 20.000 masas del pool: F5 mediana 1, p90 6, > 25 en el 0,7 %, vacía en el 30 %;
  PubChemLite completo mediana 11, p90 35, **> 25 en el 18 %**, vacía en el 14 %. C2b, por tanto, no es exhaustiva:
  en ~1/5 de las ventanas depende del orden FPNet, y su k es una cota inferior también por eso.
- Clave de la métrica con los SMILES de train (26.262 estructuras de train que también están en COCONUT, 26.032
  claves): **F5 0 coincidencias; PubChemLite completo 1** (de 382.148). En C2b, como mucho una molécula podría ser
  del pool; se dice así al leer el resultado.

## Resultado (2026-11-15)

| Id | Kernel | Envío | LB | Lectura |
|---|---|---|---|---|
| C2 | v50 | 12:32 | **0,007** | k ≥ 1 |
| C1 | v51 | 13:32 | **0,007** | 1 acierto en el 1.º; C2 − C1 < 0,001 → como mucho otro en el puesto ≥ 8 |
| C2b | v52 | 14:36 | **0,003** | menos que C2 |

- **F5: k = 1** (dentro de lo predicho, 0–4, central ~1). Rama "k = 1–2": consistente con el plan, la pieza sigue en
  el paquete tal cual; valor esperado en el LB ≈ +1 molécula (~+0,007 si el paquete la deja primera).
- **N:** 1/N se ve como 0,007 → N ∈ {134, 137, 144, 147} (127 y el ~125 del foro, descartados). Junto con 0,299
  todas siguen siendo compatibles.
- **PubChemLite completo: 0,003 < 0,007.** Es un superconjunto de F5, así que la respuesta de F5 sigue en su ventana,
  pero las ~300.000 filas sin anotación la empujan hacia abajo (0,003·N ≈ 0,40–0,51: típicamente el puesto 2, o el 3
  más otro acierto profundo). No hay señal de respuestas extra de PubChemLite fuera de F5 en puestos altos; con
  C2b no exhaustiva (18 % de ventanas > 25) no se puede descartar alguna profunda. **Regla "k_PCL − k_F5 ≥ 2": no se
  cumple** → no se busca otra porción de PubChemLite. Es la misma lección del veto local del 14-11 visto en el LB: lo
  que F5 quita son señuelos, no respuestas.
- **Conclusión:** la pieza de alcance F5 vale ~1 molécula del LB público; ampliar a PubChemLite completo no aporta y
  daña el orden. El hueco de alcance que queda es Clase 3 / fuera de bases (coherente con PubChem ≈ 5 %).
- Kernel devuelto a v43 en el fichero (`PUBCHEM_ONLY = False`, `PUBCHEM_TIER = None`, `TOP_K = None`); en Kaggle la
  última versión (v52) es la de C2b: el próximo push la sobrescribe.

## Revisión del código (agente Opus nuevo, 2026-11-15): "empujar", sin bloqueantes

Comprobado con medidas: un solo `pc_mass.npy` sin `tier_info.json` en las fuentes actuales (v43 intacto); listas
solo del tier, hasta 25, sin relleno; en F5 y PubChemLite completo, 0 filas cuya clave choque con pool o train (los
SMILES escritos son los del tier); el auto-chequeo del commit tiene ventanas no vacías (F5 8 de 12, PCL 12 de 12);
C1 es prefijo de C2 dentro de un run. Aplicado: si un tier aparece montado dos veces se usa la primera ruta (como
`find_one`) en vez de fallar. Notas: la línea de censo del run de commit es sobre el test visible (no es dato del LB);
crear los datasets ~5 min antes del primer push; devolver el fichero a v43 tras los envíos.
