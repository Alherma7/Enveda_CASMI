# Hoja de experimento: llegar a las moléculas que no están en nuestro pool (2026-10-03)

Decisión del usuario (2026-10-03): preparar las tres palancas de "alcance" que usan los pipelines públicos y que
nosotros no tenemos. Esta hoja cubre la primera (canal PubChem) y enlaza las otras dos.

## Por qué ahora

- Nuestro 0.330 es la meseta pública de la recuperación sobre el pool (foro: "Six variants, one plateau at
  0.33–0.34"). Los notebooks públicos están en 0.405–0.415 y la cabeza del LB en 0.471.
- Cuenta con nuestros números (estimación, no medida): la Clase 1 (~16 % del test) aporta ~0.14; el 84 % restante
  aporta ~0.19, es decir RR medio ~0.23. En local, cuando la verdad está en el pool, sacamos 0.37 (report B) a 0.55
  (report A). Para que cuadre, entre el 30 % y el 50 % de las moléculas del test tienen que puntuar 0 porque su
  estructura no está en COCONUT + train.
- Evidencia externa: el organizador confirma moléculas que no están en ninguna base; el foro estima ~39 % de Clase 3;
  la lista de solo-PubChem-fuera-del-pool de Özer puntúa 0.037 ella sola en el LB; el autor del notebook público de
  0.409 escribe que su mayor pérdida son las respuestas fuera del pool.
- Report A no puede ver este problema: sus 250 moléculas están en COCONUT al 99.6 %. Con esa vara se aparcó
  PubChemLite el 2026-10-02 (coste −0.018, beneficio invisible por construcción).

## Palanca 1: canal PubChem con inserción en puestos fijos

**Qué cambia frente al intento del 2026-10-02.** Entonces las estructuras nuevas entraban al pool y competían por
puntuación con todas las demás (más señuelos de la misma masa → coste). Ahora:

1. Las estructuras de PubChem que **no** están en el pool forman una lista aparte por molécula, ordenada solo por
   FPNet (`f·z`, la misma puntuación que ya usamos).
2. Esa lista entra en la lista final en **puestos fijos** (por ejemplo 4, 8, 12, 16, 20). La respuesta del pool que
   estaba primera sigue primera; el daño máximo está acotado por los puestos elegidos.
3. Si la librería reconoce la molécula (mejor coincidencia ≥ 0.8, nuestra compuerta), la lista no se toca.

Es la idea del canal "PubChem-only" de los notebooks públicos, reimplementada en nuestro código
(`src/pubchem_channel.py`, `scripts/build_pubchem_tier.py`); no se usa ningún dataset ni modelo ajeno.

**Datos.** PubChem completo (ficheros `CID-Mass`, `CID-InChI-Key`, `CID-SMILES` del FTP de PubChem, dominio
público; el organizador aprobó empaquetar un subconjunto de PubChem). Filtro: masa 80–2000 Da, solo elementos
C, H, N, O, P, S, F, Cl, Br, I, con carbono, sin carga, un solo fragmento; una fila por estructura 2D (primer bloque
del InChIKey); fuera todo lo que ya está en el pool. Resultado: tabla ordenada por masa en
`data/external/pubchem/tier/` (se sube como dataset privado `alherma7/casmi2026-pubchem`).

**Coste de cómputo en el kernel.** Por molécula: ventana de ±8.5 ppm; si tiene más de 2,000 estructuras, primer
pase barato (solo los bits Morgan de radio 2, 0.3 ms por estructura) para quedarse con 2,000; segundo pase con la
huella completa (3 ms por estructura). ~8 s por molécula y núcleo → ~15 min en los 4 núcleos del kernel de CPU.
0 GPU.

## Qué se mide en local y qué no (pre-registrado antes de ver resultados)

Script `scripts/pubchem_channel_report.py`, sobre los sorteos de report A y B con la configuración de referencia
(v23), dos lados:

- **Coste** (la verdad SÍ está en el pool; las cohortes tal cual): cuánto baja el RR al insertar estructuras de
  PubChem en los puestos. Es exacto: solo dependen el puesto base de la verdad, la coincidencia de librería y cuántas
  estructuras hay en la ventana.
- **Beneficio simulado** (la verdad NO está en el pool pero sí en PubChem): se saca la verdad del pool y se mete en
  su ventana de PubChem; se mira en qué posición la deja FPNet entre las de solo-PubChem y, por tanto, qué puesto
  recibe. Aviso: es una simulación con moléculas de COCONUT; las que de verdad solo están en PubChem pueden ser más
  difíciles (el foro avisa de que simular novedad borrando estructuras conocidas exagera ~3×).
- **Lo que no se puede medir en local:** qué fracción del test está fuera del pool y dentro de PubChem. Se informa
  el **punto de equilibrio**: la fracción mínima con la que el canal sale a cuenta, suponiendo un 40 % del test en
  el pool como Clase 2 y un 17 % de Clase 1.

**Reglas (no se cambian después de ver los números):**

1. Diseño de puestos: el de menor punto de equilibrio entre los evaluados, con la compuerta en 0.8; se preferirá el
   más conservador si la diferencia es menor de 1 punto porcentual.
2. Se propone envío solo si el punto de equilibrio del diseño elegido es ≤ 10 % **en report A y en report B**
   (la evidencia pública sitúa esa fracción por encima del 10 %; no la hemos medido).
3. El juez es el LB, con el listón de v22/v23: se adopta si LB ≥ 0.330. Esperado: +0.01 a +0.03. Una diferencia
   menor de 0.013 es ruido de un envío.
4. Si se adopta, segunda sonda: puestos agresivos cuando la mejor de PubChem supera con claridad a la mejor del pool.
5. Máximo 2 envíos fallidos en esta línea.

## Palanca 2: FPNet final entrenada con todo train

Hoy la red no ve las cohortes reservadas para validar (entre ellas las 250 moléculas de np-examples, las más
parecidas al test). Los públicos ganaron +0.013 con una red entrenada con todo. No tiene validación local posible:
se entrena a pasos fijos (los del mejor punto de control de R1 y R2) y se juzga en el LB. Preparación: kernels
`kaggle/fpnet_train_{s,m}_ctr_aug_full/` (ver resultado más abajo). Coste: las horas de GPU de R1 + R2.

## Palanca 3: candidatos generados para moléculas nuevas (Clase 3)

Hoja aparte con la premisa comprobada: `docs/research/2026-10-03-generation-experiment-sheet.md`.

## Sonda menor ya preparada: pesos de ISDB

`W_PROBE = 24.0`, `ISDB_U = 16.0` en el kernel (hoja 2026-10-02, sección Resultado).

## Resultados (2026-10-03)

### Palanca 1: canal PubChem — construido y medido; ganancia esperada pequeña

**Construcción.** `scripts/build_pubchem_tier.py` sobre 124.7 M de CIDs de PubChem: fuera por masa 1.4 M, por
elementos o carga 7.5 M, ya en el pool 1.9 M, varios fragmentos 8.2 M; quedan 105.8 M y, tras dejar una fila por
estructura 2D, **90.6 M de estructuras** (4.7 GB de SMILES + 1.45 GB de índices) en `data/external/pubchem/tier/`.
Código en `src/pubchem_channel.py` (9 tests) e integrado en `submission.build_channel2_submission(pubchem_dir=...)`
(2 tests de punta a punta). Ensayo local del camino del envío con 16 moléculas: las estructuras entran en los puestos
4, 8, 12, 16, 20 y los tres primeros no cambian; ~1.7 s por molécula con 4 procesos → ~12 min para 400.

**Medida** (`scripts/pubchem_channel_report.py`, filas en `data/processed/pubchem_channel/`):

| | report A (250 mol.) | report B (483 mol.) |
|---|---|---|
| Estructuras de PubChem fuera del pool en la ventana (mediana / p90) | 4,428 / 11,863 | 1,640 / 9,119 |
| La verdad, si solo estuviera en PubChem, quedaría 1.ª entre ellas | 14.6 % | 23.5 % |
| … entre las 5 primeras | 34.0 % | 38.9 % |
| … entre las 12 primeras | 46.9 % | 51.0 % |

El primer pase barato (2,000 mejores por los bits Morgan) no pierde nada medible frente a puntuar toda la ventana.

Coste (verdad en el pool), beneficio (RR medio de una verdad que solo está en PubChem) y neto según la fracción del
test que esté fuera del pool y dentro de PubChem (suponiendo 40 % del test en el pool como Clase 2 y 17 % Clase 1;
compuerta 0.8):

| Puestos | coste A2 / A1 | coste B2 | beneficio A / B | equilibrio A / B | neto al 10 % A / B | neto al 20 % A / B |
|---|---|---|---|---|---|---|
| 4, 8, 12, 16, 20 | −0.0055 / −0.0023 | −0.0065 | 0.037 / 0.041 | 6.9 % / 6.3 % | +0.0012 / +0.0015 | +0.0049 / +0.0057 |
| 5, 10, 15, 20, 25 | −0.0032 / −0.0013 | −0.0039 | 0.030 / 0.033 | 5.0 % / 4.8 % | +0.0015 / +0.0017 | +0.0045 / +0.0050 |
| 21–25 (solo la cola) | −0.0006 / −0.0003 | −0.0010 | 0.011 / 0.011 | 2.6 % / 3.6 % | +0.0008 / +0.0007 | +0.0020 / +0.0018 |
| 2, 4, 6, 8, 10 | −0.049 / −0.018 | −0.037 | 0.075 / 0.082 | 30 % / 18 % | −0.015 / −0.007 | −0.008 / +0.002 |
| 4, 8, … y 2, 4, … si PubChem supera al pool por el p90 | −0.010 / −0.005 | −0.009 | 0.042 / 0.056 | 11 % / 6 % | −0.001 / +0.002 | +0.004 / +0.008 |

**Lectura.**

- El canal es seguro en su forma conservadora (equilibrio ~5–7 %, cumple la regla 2 en A y en B), pero **su ganancia
  esperada es de +0.001 a +0.006**, por debajo del ruido de un envío (~0.013). Un envío no puede confirmarlo ni
  desmentirlo.
- La razón: entre miles de estructuras de la misma masa, FPNet solo pone la correcta en primer lugar el 15–24 % de
  las veces, y en un puesto 4 eso vale como mucho 0.25. Los puestos agresivos (2, 4, …) solo salen a cuenta si más
  del 18–30 % del test está fuera del pool y dentro de PubChem.
- La diferencia entre "PubChem supera al pool" cuando la verdad está en PubChem y cuando está en el pool es pequeña
  (medianas +174 vs +115 en A, +197 vs +108 en B): no sirve para decidir cuándo ser agresivo.
- Por la regla 1 (menor punto de equilibrio) el diseño sería "solo la cola"; su neto es casi nulo. Con la fracción
  que sugiere la evidencia pública (≥ 10 %), 5-10-15-20-25 y 4-8-12-16-20 rinden más. **Queda a decisión del
  usuario**; no se cambia la regla por nuestra cuenta.
- **Corrección al diagnóstico de esta mañana:** la cuenta de "30–50 % del test fuera del pool" sigue siendo
  compatible con los datos, pero recuperar esas moléculas con lo que tenemos vale poco: PubChem +0.001–0.006 y
  generación ~+0.001–0.005 (hoja de generación). La ventaja de los pipelines públicos no sale de aquí; sale de
  ordenar mejor dentro de la lista (simuladores de espectros con peso alto, red entrenada con todo, fusión de dos
  motores, ranker).

### Palanca 2: FPNet con todo train — preparada, sin lanzar

`--full-train --stop-step N` en `src/fpnet_train.py` (5 tests nuevos; 44 en verde): entrena con las 275,810
moléculas (2,528,232 espectros, +9.4 %), sin selección de punto de control; para en el paso del mejor punto de
control de la versión enviada, con el mismo calendario de tasa de aprendizaje (27,078 pasos): R1 paso 20,000
(hardneg 0.659), R2 paso 24,000 (0.668), semilla 42. Kernels `kaggle/fpnet_train_{s,m}_ctr_aug_full/`. La selección
de bits no se reajusta (los pesos sirven con el `fp_fpnet.npy` actual). Coste: ~2.2–2.5 h (R1) + ~3.0–3.1 h (R2) de
GPU. Kernel de envío: `RUN = "r1r2_full"`. Evidencia: +0.013 en los públicos; sin validación local posible.

### Palanca 3: candidatos generados — premisa comprobada, **no construir**

`docs/research/2026-10-03-generation-experiment-sheet.md`: con análogos de otra fuente (el caso de una molécula
nueva) un generador de 61 ediciones con análogos ideales alcanza la estructura exacta en el 6–11 % de los casos
(53–55 % solo cuando hay "hermanas" de la misma fuente), enterrada entre ~70 candidatos generados.

### Qué queda listo para enviar (nada se ha subido a Kaggle)

| Sonda | Qué cambia en el kernel | Evidencia local | Coste |
|---|---|---|---|
| Pesos de ISDB | `W_PROBE = 24.0`, `ISDB_U = 16.0` | A +0.027 [+0.016, +0.039], B +0.006 [+0.000, +0.012] | 1 envío |
| FPNet con todo train | `RUN = "r1r2_full"` | ninguna posible; públicos +0.013 | ~5.5 h GPU + 1 envío |
| Canal PubChem | `PUBCHEM_SLOTS = (5, 10, 15, 20, 25)` + dataset `casmi2026-pubchem` (6.2 GB) | neto +0.001 a +0.006 | subir dataset + 1 envío |

### Envíos del 2026-10-03

- **Pesos de ISDB (v25, w = 24, u = 16): LB 0.327** < 0.330 → no adoptado (ver hoja 2026-10-02).
- **FPNet con todo train (v27, `RUN = "r1r2_full"`, resto igual que v23): LB 0.336** ≥ 0.330 → **adoptado, nueva
  referencia**. Entrenamientos verificados en sus logs: 275,810 moléculas, 2,528,232 espectros, paradas en los pasos
  20,000 (R1) y 24,000 (R2); misma selección de bits. +0.006 sobre v23 está dentro del ruido de un envío (~0.013),
  pero va en la dirección del +0.013 público. Coste: no queda cohorte reservada sin ver por la red, así que report A
  y B ya no sirven para juzgar cambios con estos pesos (para medir en local hay que usar R1+R2 antiguos).
  v23 (0.330) queda como candidata alternativa para los 2 envíos finales.
- **Canal PubChem (v29 = v27 + `PUBCHEM_SLOTS = (5, 10, 15, 20, 25)`): LB 0.336** = v27. Listón pre-registrado
  (≥ 0.336) cumplido por empate → **adoptado, sin ganancia demostrada**. Es lo que predecía la medida local: neto
  esperado +0.001 a +0.006, y el LB solo muestra tres decimales, así que el envío ni confirma ni desmiente el canal;
  solo descarta un daño ≥ 0.001. En el log de la ejecución visible el canal no actúa (`untouched: 400`, todas las
  moléculas visibles tienen acierto de librería) y la autocomprobación pasa (12 de 12 moléculas con lista, 3.2 s por
  molécula); que haya actuado en el test oculto no se puede ver. v27 (sin PubChem) queda como alternativa equivalente
  para los envíos finales. Los puestos agresivos (2, 4, …) siguen sin justificarse: pierden salvo que > 18–30 % del
  test esté fuera del pool y dentro de PubChem, y este envío no aporta evidencia de eso.

### 2026-10-06: "PubChem join" del notebook público de 0.421 — comprobado con las tablas guardadas, no se construye

Idea pública (`discussion/SOLUTIONS/2026-10-06/casmi26-v4n-fusion-pubchem-on-public-0-421.ipynb`, +0.011 en su LB,
un envío): los mejores candidatos de solo-PubChem compiten por puntuación con los del pool, en vez de ir a puestos
fijos, cuando la librería no reconoce la molécula (similitud < 0.7).

Cota con `rows_{A,B}.parquet` (sin ejecutar nada nuevo; cálculo de una línea, no guardado como script): si compiten
solo por FPNet, cuando la verdad está en el pool hay al menos un candidato de solo-PubChem por encima de ella en el
85 % (A2) / 77 % (B2) de los casos, y 12 o más en el 53 % / 49 %. Peor caso del coste: −0.32 (A2) / −0.18 (B2) de
RR; mejor caso del beneficio (verdad solo en PubChem): 0.12 / 0.17. Punto de equilibrio > 40 % del test (B) o
inalcanzable (A). Es una cota: los términos de análogos e ISDB protegerían a parte de las verdades del pool.

Lectura: el +0.011 público depende de su ranker (160 variables por candidato, simuladores encima y un orden que
deja las filas del pool por delante en los empates; sin eso, dicen, un señuelo inyectado encabeza la lista en una
cuarta parte de las moléculas). Con nuestra fórmula, FPNet es casi lo único que puntúa a un candidato de PubChem, y
no basta. Coherente con lo medido el 2026-10-03 (puestos 2, 4, … pierden). Nuestros puestos fijos se quedan.
