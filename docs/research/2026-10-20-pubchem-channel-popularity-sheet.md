# Hoja de experimento: popularidad dentro del canal solo-PubChem (2026-10-20)

**Estado: pre-registro, escrito antes de construir nada y antes de ver ningún número.**

Origen: relectura de los notebooks públicos del 2026-10-20 (`discussion/SOLUTIONS/2026-10-20/`) y revisión
independiente del plan "catálogos nuevos + segundo motor" ese mismo día. Conclusión de la revisión: los catálogos
nuevos (PubChemLite, ChEBI, LIPID MAPS) ya están dentro de los ~90 M de PubChem que recorre nuestro canal; lo que nos
falta no son candidatos sino **orden**. Aprobado por el usuario el 2026-10-20 como paso 1 del nuevo orden.

## Qué es, en llano

Para las moléculas que no están en nuestro pool, el canal propone estructuras de PubChem en puestos fijos de la lista
(5, 10, 15, 20, 25). Hoy las ordena **solo** por FPNet (`f · z`). La versión pública suma la popularidad
(cuánto aparece la estructura en PubChem y PubMed), igual que hicimos en v43 con la lista principal. Una estructura
muy documentada es, a igualdad de espectro, más probable como respuesta.

## Evidencia previa

| Evidencia | Origen | Qué dice | Límite |
|---|---|---|---|
| Lista solo-PubChem nuestra: LB **0,011** | sonda v39, 2026-10-12 (`2026-10-08-pubchem-join-premise-sheet.md`) | f efectiva ≈ 5 % del test fuera del pool y en PubChem, × lo bien que FPNet ordena | un envío, error ~0,008–0,010 |
| Lista equivalente pública: LB **0,037** | notebook público (misma hoja) | mismo tipo de candidatos, ×3 de nota; la diferencia principal es su orden con popularidad | otra FPNet; un envío |
| Popularidad dentro del canal público: +0,004 integrada | ladder pública (decision-log, punto 19d) | integrada en la lista final el efecto es pequeño | dentro del ruido |
| Popularidad sobre la lista principal (v43): +0,006 | nuestro LB 2026-10-17 | la señal funciona con nuestros datos | otra población (pool) |

**Lectura honesta:** con nuestros puestos actuales (el primero es el 5, RR máx. 0,2) el efecto integrado esperado es
≤ +0,005, invisible en el LB. Lo que esta línea puede demostrar es si el **orden** del canal mejora; solo entonces
tiene sentido darle puestos más altos (2, 4, … como los públicos), que es donde estaría la ganancia.

## Diseño

- **Recuentos por fila del tier** (`scripts/build_tier_popularity.py`, kernel CPU de Kaggle con internet, sin GPU):
  ficheros oficiales de PubChem (FTP, dominio público), en streaming. Fila del tier ← CID por SMILES idéntico
  (`CID-SMILES`) ← clave InChIKey14 (`CID-InChI-Key`) ← todos los CID con esa clave; registros de `CID-SID` y
  `CID-PMID` sumados por fila. **Misma definición que v43** (suma sobre los CID que comparten la clave). Se informa
  la fracción de filas emparejadas; si es < 90 %, se para y se revisa (el SMILES de PubChem pudo cambiar desde
  septiembre).
- **Término:** `pop = log(1 + sustancias) + log(1 + artículos)`.
- **Orden del canal:** `z(f · z) + w · pop` sobre la lista corta de la ventana (z dentro de la molécula), con
  **w = 0,15** (el mismo que v43; el público usa 0,15). Lista corta = los `n_pass1` = 2000 mejores por Morgan
  (como hoy) ∪ las **200** más populares de la ventana (`POP_UNION` público). La compuerta de librería y los puestos
  no cambian. La puntuación guardada para `choose_slots` sigue siendo `f · z` (hoy no se usa: umbral infinito).
- **Validación local:** no hay juez local útil. Report A/B tienen la verdad en el pool por construcción, así que el
  canal solo les cuesta por los puestos, y esos no cambian. El tier además no está en este Mac (98 % de disco). **El
  LB decide.**

## Envíos y regla (fijada antes de ver datos)

**P1, sonda de orden** = v43 con `PUBCHEM_ONLY = True` (cada lista = solo sus 25 de PubChem) + popularidad en el
canal. Compara directamente con la sonda v39 (0,011) con la misma FPNet.
- Predicción: **0,015–0,035**.
- **Sigue** si P1 ≥ **0,024** (0,011 + 0,013, la vara de ruido): el orden mejora de verdad → P2.
- **Cierra** si P1 < 0,024: fallo 1 de 2 de la línea; el canal se queda como está.

**P2 (solo si P1 sigue)** = v43 + popularidad en el canal + puestos públicos: agresivos (2, 4, 6, 8, 10) cuando la
mejor de PubChem supera a la mejor del pool por margen, suaves (5, 10, …) si no. El umbral de margen se fija en una
hoja nueva, antes de enviar, con la distribución de márgenes del commit-run. Se adopta si LB ≥ **0,369** (la misma
vara de adopción que v43 frente a v42); mejora demostrada si ≥ 0,382.

## Coste

- Kernel CPU de Kaggle: ~2–3 h de streaming (CID-SMILES, CID-InChI-Key, CID-SID, CID-PMID). Sin GPU.
- Código: parámetros `pop_weight` / `pop_union` en `src/pubchem_channel.py`, con tests. Una versión del kernel de
  envío (CPU). 1 envío (P1), y 1 más si P1 sigue.

## Resultado (2026-10-20)

- Tier: 90.589.172 / 90.589.239 filas emparejadas por SMILES (100 %); 99,9 % con sustancias, 2,4 % con artículos;
  cuantiles de `pop` 0,5 / 0,9 / 0,99 / 0,999 = 1,10 / 2,20 / 3,81 / 5,64 (kernel `alherma7/casmi2026-tier-popularity` v1).
- **P1** (kernel de envío v44, submission 57433650): LB **0,014** frente a 0,011 de v39. Predicción 0,015–0,035 → no se
  cumplió (por debajo). **< 0,024 → la línea se cierra (fallo 1 de 2)**; P2 no se envía. El canal se queda como en v43.
- Lectura: +0,003 está dentro del ruido (menos de una molécula). Ordenar el canal por popularidad no explica la
  diferencia con la lista pública (0,037): la diferencia tiene que estar en qué candidatos entran (sus catálogos/tier) o
  en cómo los puntúa su motor, no en el orden por popularidad. Esto alimenta el paso 2 (premisa de cobertura).
