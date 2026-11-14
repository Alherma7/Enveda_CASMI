# ¿Un subconjunto de PubChemLite que traiga las respuestas sin tantos señuelos? (cribado, 2026-11-14)

Investigación independiente tras el fallo 1 de 2 de `2026-11-13-pubchemlite-pool-sheet.md`. Solo medidas: no se tocó
código, tablas ni modelos del repositorio, no se reentrenó nada y no se reconstruyó ninguna tabla. Scripts y salidas
en la carpeta temporal indicada al final.

## En simple

PubChemLite añade 382.148 moléculas a nuestra lista de candidatos. Unas pocas pueden ser la respuesta correcta del
test; el resto son señuelos que a veces adelantan a la respuesta. La pregunta era si se puede quedar uno con las
"buenas" y dejar fuera casi todos los señuelos, usando solo la ficha que PubChemLite trae de cada molécula.

**Sí, con matices.** Tres resultados:

1. **Quedarse solo con las moléculas que tienen alguna anotación biológica o de uso** (78.000 de 382.148, el 20 %)
   quita el 83–88 % de los señuelos, conserva el 73 % de las moléculas de beneficio y deja el coste local en
   prácticamente cero (B2 +0,001 [−0,005, +0,007], frente a −0,011 con PubChemLite entero).
2. **Buena parte del coste del paso 1 lo puso el reentrenamiento, no los señuelos.** Con el ranker actual, sin
   reentrenar y sin popularidad en las filas nuevas, PubChemLite entero cuesta B2 −0,011 y E +0,003. El −0,028 de
   la cohorte E del paso 1 aparece solo con el ranker reentrenado (comprobado: −0,028 con ese ranker, +0,001 con el
   actual, sobre las mismas tablas).
3. **El beneficio estaba algo inflado.** El 0,795 de la hoja se midió dejando a la respuesta su popularidad. En el
   test, una respuesta que solo llega por PubChemLite es una fila nueva, y con el orden elegido (`no_pop_new`) no
   tendría popularidad. Medido así, el beneficio es 0,72 con PubChemLite entero y 0,81 en las moléculas que
   conserva el filtro.

**Recomendación: (a) gastar el intento 2 en el filtro "anotación biológica o de uso", sin reentrenar el ranker.**
Regla exacta, plan y límites al final. Lo que este cribado no puede decir es cuántas respuestas del test están en
ese subconjunto: eso solo lo ve el LB, y la ganancia esperada es pequeña (por debajo de la vara de ruido si va
sola).

## Comprobación del historial (obligatoria)

Leído entero: `docs/decision-log.md`, `2026-10-02-pubchem-reopen.md`, `2026-10-08-pubchem-join-premise-sheet.md`
(entrada del registro), `2026-10-17-popularity-sheet.md`, `2026-10-20-coverage-premise-sheet.md`,
`2026-10-20-pubchem-channel-popularity-sheet.md`, `2026-10-20-audit-of-closed-lines.md` y las dos hojas de
PubChemLite del 11-13 y 11-14.

| Idea ya probada o cerrada | Resultado | Relación con lo que se propone aquí |
|---|---|---|
| PubChem completo en el pool (foro) | LB 0,335 → 0,205. Cerrado | Es el extremo contrario: millones de señuelos |
| PubChemLite entero en el pool, con la fórmula (10-02) | Coste A −0,018; regla GO, aparcado, nunca enviado | Mismo catálogo, entero y con otro pipeline |
| PubChemLite entero, ranker actual (paso 0, 11-13) | P0 vetado: A1 −0,006, B2 −0,024; con `no_pop_new` B2 −0,011 | Este cribado reproduce esas cifras exactamente y parte de ahí |
| PubChemLite entero, ranker reentrenado (paso 1, 11-14) | Veto: B2 −0,021, E −0,028. **Fallo 1 de 2** | Aquí no se reentrena |
| Popularidad como señal de orden (v43, 10-17) | LB +0,006, adoptada | Ya está dentro; no se propone de nuevo |
| Patentes como señal de orden (10-17) | No aportan y dañan E; fuera | El filtro por patentes (F6) también sale el más flojo aquí |
| Sin popularidad en filas nuevas (`no_pop_new`, 11-13) | Mitad del coste en B2; orden elegido por regla | Se usa tal cual; no es nuevo |
| "Prior" de pertenencia a bases curadas (foro, 3.º) | Ganaba en local y perdía en el LB. Cerrado | **Parecido conceptual, ver abajo** |
| PubChem top-250k por artículos (Senanur, LB ajeno) | −0,021 | **Parecido a F1/F2, ver abajo** |
| ChEBI + LIPID MAPS (Senanur, LB ajeno) | −0,005 | Otros catálogos; no se proponen |
| Candidatos de PubChem compitiendo con el ranker ("join", 10-08) | A −0,145, B −0,173. Cerrado; hipótesis abierta de "pool anclado + rebaja" | No se propone; aquí no hay rebaja de puntuación |
| Canal PubChem de puestos fijos (v29) y su popularidad (P1, 10-20) | 0,336 sin ganancia demostrada; P1 0,014 < 0,024, fallo 1 de 2 | Otra pieza; no se toca |
| Premisa de cobertura (10-20) | Cerrada y reabierta el mismo día: "abierta, sin evidencia" | Sigue sin evidencia; este cribado tampoco la da |
| Wikidata para ISDB (más cobertura) | No pasa. Cerrado | Sin relación |
| "Catálogo curado como filtro" del canal PubChem (auditoría 10-20, punto 4) | Propuesto, nunca medido | Distinto: allí PubChemLite filtraba el canal; aquí se filtra PubChemLite |

**Qué es nuevo:**

- Filtrar PubChemLite por sus propias columnas de anotación antes de meterlo en el pool. No aparece en ningún
  documento.
- Medir el coste de un pool intermedio sin reconstruir tablas, con las variables relativas recalculadas (no
  rancias).
- Separar el coste de E entre "señuelos" y "reentrenamiento".
- Medir el beneficio con la respuesta tratada como fila nueva.

**Dos parecidos que hay que tener a la vista:**

- **Prior de pertenencia.** Ganó en local y perdió en el LB. Lo de aquí no es una variable del ranker ni un premio
  en la puntuación: las filas del pool actual no cambian y ninguna fila recibe ventaja por su origen. Pero comparte
  el riesgo de fondo: que "estar bien documentada" describa a nuestras cohortes locales mejor que al test.
- **Top-250k por artículos.** Un catálogo elegido por número de artículos perdió −0,021 en el LB de otro
  participante. Los filtros F1 y F2 de aquí (por artículos) son de esa familia. El recomendado (F5) no usa
  recuentos sino categorías de anotación, y es un subconjunto de PubChemLite, que en ese mismo experimento sumó.
  No es una garantía.

## Qué analizamos

- **Señuelos:** las filas de PubChemLite que aparecen en las ventanas de candidatos de report A (clase 2 y clase
  1), report B y cohorte E, en las tablas `_pcl` ya construidas.
- **Beneficio:** las 334 moléculas medibles de `ranker_gfi_pclb/pcl_benefit.parquet`.
- **Ficha de cada molécula:** las columnas de `PubChemLite_exposomics_20260925.csv` (artículos, patentes, número de
  tipos de anotación, 11 categorías) y la fórmula.
- **Modelos:** los actuales, sin reentrenar. Modelos por pliegue de NOTIMS para A2/A1/B2 (fuera de pliegue) y la
  bolsa final de NOTIMS para E y beneficio. Orden v43 completo (ranker + ISDB 0,25 + popularidad 0,15), en dos
  variantes: `v43` y `no_pop_new`.

### Cómo se midió sin reconstruir tablas

Para cada filtro se quitan de las tablas `_pcl` las filas de PubChemLite excluidas y **se recalculan las 19
variables relativas** (`fp_z`, `fp_rank`, `n_candidates`, rangos y distancias al máximo de fragmentos, análogos y
biblioteca, `formula_score`, acuerdos) a partir de las columnas por fila, con las mismas fórmulas de
`ranker_features.py`, `evidence.py` y `library_features.py`.

Calibración en los dos extremos:

| Comprobación | Resultado |
|---|---|
| Recalcular sobre la tabla `_pcl` entera reproduce las columnas guardadas | Sí; difieren ≤ 0,2 % de las filas en 3 variables de rango (empates por redondeo float32) y ~1 % en 2 variables de acuerdo en A1 |
| Quitar **todas** las filas nuevas y recalcular = tabla del pool actual | MRR idéntico a 4 decimales: A2 0,8301, A1 0,9338, B2 0,5225 |
| PubChemLite entero = paso 0 de la hoja | Idéntico: A2 −0,0137, A1 −0,0064, B2 −0,0235 (`v43`); −0,0080, −0,0049, −0,0106 (`no_pop_new`) |
| Si **no** se recalcularan (variables rancias) | Sesgo de −0,004 en los tres cortes (0,8262 / 0,9303 / 0,5187) |

Por tanto las cifras de abajo equivalen a una reconstrucción real, no a una aproximación rancia. Única diferencia
conocida: las 904 gemelas por clave de la métrica que la construcción eliminó podrían reaparecer en un subconjunto
(si se quita la gemela que ganó); son 904 de 382.148 y no se midió.

### Corrección a la cohorte de beneficio

Las respuestas de la cohorte de beneficio no son filas de `extra_pool`: son estructuras de `train` que ya están en
el pool y además en PubChemLite. Por eso `no_pop_new` no les quitaba la popularidad. Aquí, en `no_pop_new`, la
respuesta se trata como lo que sería en el test: una fila nueva sin popularidad. Para el filtro, la respuesta se
conserva solo si su ficha de PubChemLite lo pasa.

## Qué buscamos

1. Señales de la ficha que separen las moléculas de beneficio de los señuelos.
2. Hasta 6 filtros definidos solo con la ficha (disponible para cualquier molécula del test, sin etiquetas).
3. Para cada filtro: moléculas de beneficio conservadas, señuelos quitados y cambio en A2, A1, B2 y E frente al
   pool actual.
4. Protección contra el sobreajuste: mitad de las moléculas para elegir, la otra mitad para comprobar.

**División:** por molécula, con la paridad del md5 de su clave. Mitad S (selección) y mitad H (reserva). La
caracterización y la definición de los filtros se hicieron mirando solo S.

**Regla de selección, fijada antes de mirar H:** en S, con el orden `no_pop_new`, entre los filtros que cumplen
los vetos de la hoja en estimación puntual (B2 ≥ −0,010, A1 ≥ −0,005, E ≥ −0,010, mezcla A ≥ −0,03), se elige el de
mayor beneficio efectivo (MRR medio sobre todas las moléculas de beneficio, contando 0 las que el filtro quita). Si
ninguno cumple, el de menor punto de equilibrio en B2.

## Qué encontramos

### 1. Qué separa a las moléculas de beneficio de los señuelos (mitad S)

| Señal | Beneficio (179) | Señuelos en A2 | Señuelos en B2 | Señuelos en E | Las 382k |
|---|---|---|---|---|---|
| Con algún artículo en PubMed | 70 % | 20 % | 19 % | 17 % | 15 % |
| Con 5 o más artículos | 48 % | 7 % | 6 % | 6 % | 5 % |
| Con alguna patente | 92 % | 53 % | 67 % | 37 % | 53 % |
| 2 o más tipos de anotación | 58 % | 13 % | 19 % | 11 % | 21 % |
| Información de medicamento | 37 % | 2 % | 2 % | 3 % | 2 % |
| Enfermedad asociada | 38 % | 1 % | 1 % | 2 % | 4 % |
| Uso conocido | 33 % | 7 % | 10 % | 7 % | 9 % |
| Información de seguridad | 45 % | 50 % | 64 % | 35 % | 56 % |
| Información de toxicidad | 28 % | 38 % | 23 % | 52 % | 25 % |
| Solo C, H, N, O, S | 57 % | 83 % | 86 % | 75 % | 55 % |
| Con halógeno | 40 % | 14 % | 11 % | 21 % | 35 % |

- **Separan:** artículos, número de tipos de anotación y las categorías biomédicas y de uso.
- **No separan:** seguridad y toxicidad (los señuelos las tienen igual o más) y la composición elemental (va al
  revés: los señuelos se parecen más a un producto natural que las moléculas de beneficio).
- **Aviso sobre la cohorte:** el 40 % de las moléculas de beneficio lleva halógeno y el 37 % es un medicamento. No
  son productos naturales típicos: son patrones comerciales con espectro público. Están más documentadas de lo que
  estará una respuesta del test (sección 4).
- Los señuelos que de verdad adelantan a la respuesta están casi todos en B2: 782 filas en S, frente a 12 en A2 y
  28 en E.

### 2. Los filtros

| Filtro | Regla sobre la ficha de PubChemLite | Estructuras nuevas que deja |
|---|---|---|
| Todo | sin filtro | 382.148 (100 %) |
| F1 | `PubMed_Count ≥ 1` | 58.200 (15 %) |
| F2 | `PubMed_Count ≥ 5` | 18.962 (5 %) |
| F3 | `AnnoTypeCount ≥ 2` | 79.287 (21 %) |
| F4 | `PubMed_Count ≥ 1` o `AnnoTypeCount ≥ 2` | 118.127 (31 %) |
| **F5** | alguna de `DrugMedicInfo`, `DisorderDisease`, `FoodRelated`, `BioPathway`, `PharmacoInfo`, `KnownUse` > 0 | **78.000 (20 %)** |
| F6 | `Patent_Count ≥ 1` | 203.776 (53 %) |

### 3. Resultado con todas las moléculas (orden `no_pop_new`, ranker actual sin reentrenar)

Cambio de MRR frente al pool actual, pareado por molécula, IC 95 % por bootstrap. n: A2 243, A1 250, B2 426, E 497.

| Filtro | A2 | A1 | B2 | E | mezcla A |
|---|---|---|---|---|---|
| Todo | −0,008 [−0,018, +0,001] | −0,005 [−0,012, +0,001] | −0,011 [−0,018, −0,004] | +0,003 [−0,001, +0,006] | −0,007 |
| F1 | −0,001 [−0,007, +0,003] | −0,001 [−0,003, +0,002] | −0,003 [−0,007, +0,001] | +0,001 | −0,001 |
| F2 | −0,003 [−0,010, +0,002] | +0,000 [−0,002, +0,002] | −0,003 [−0,008, +0,001] | +0,001 | −0,003 |
| F3 | −0,002 [−0,004, +0,000] | −0,000 [−0,002, +0,001] | −0,002 [−0,006, +0,002] | +0,001 | −0,002 |
| F4 | −0,002 [−0,008, +0,004] | +0,001 [−0,001, +0,003] | −0,005 [−0,011, −0,000] | +0,001 | −0,001 |
| **F5** | **−0,001 [−0,003, +0,002]** | **+0,001 [−0,002, +0,003]** | **+0,001 [−0,005, +0,007]** | **+0,001 [−0,000, +0,003]** | **−0,000 [−0,002, +0,002]** |
| F6 | −0,005 [−0,013, +0,003] | −0,000 [−0,005, +0,003] | −0,007 [−0,014, +0,001] | +0,002 | −0,004 |

| Filtro | Señuelos quitados (A2 / B2 / E) | Candidatos por ventana, mediana (A2 / B2; hoy 57 / 31) | Beneficio conservado | MRR en las conservadas | Beneficio efectivo | Punto de equilibrio (B2) |
|---|---|---|---|---|---|---|
| Todo | 0 % | 92 / 49 | 334 (100 %) | 0,719 | 0,719 [0,680, 0,756] | 1,5 % |
| F1 | 81 / 81 / 83 % | 61 / 35 | 245 (73 %) | 0,787 | 0,578 | 0,6 % |
| F2 | 94 / 94 / 94 % | 59 / 32 | 166 (50 %) | 0,821 | 0,408 | 0,8 % |
| F3 | 87 / 80 / 89 % | 59 / 34 | 212 (63 %) | 0,772 | 0,490 | 0,3 % |
| F4 | 73 / 69 / 76 % | 62 / 37 | 276 (83 %) | 0,772 | 0,638 | 0,8 % |
| **F5** | **87 / 83 / 88 %** | **59 / 33** | **244 (73 %)** | **0,810** | **0,592 [0,543, 0,638]** | **≈ 0 %** |
| F6 | 48 / 34 / 63 % | 75 / 45 | 313 (94 %) | 0,732 | 0,686 | 1,0 % |

En las 244 conservadas por F5: respuesta en el puesto 1 el 64 %, entre las 25 primeras el 99 %.

Con el orden `v43` (popularidad también en las filas nuevas) todos los filtros cuestan más en B2: Todo −0,024, F1
−0,010, F3 −0,010, F4 −0,016, F5 −0,006 [−0,013, +0,001], F6 −0,018. `no_pop_new` sigue siendo el orden correcto.

**Todos los filtros cumplen los cuatro vetos de la hoja con `no_pop_new`.** PubChemLite entero queda en el borde
(B2 −0,0106 frente a −0,010; A1 −0,0049 frente a −0,005).

### 4. Mitad de selección y mitad de reserva

Mitad S (n: A2 125, A1 129, B2 194, E 243, beneficio 179), `no_pop_new`:

| Filtro | A2 | A1 | B2 | E | Beneficio efectivo |
|---|---|---|---|---|---|
| Todo | −0,019 | −0,001 | −0,014 | +0,001 | 0,721 |
| F1 | −0,005 | +0,000 | −0,007 | +0,001 | 0,548 |
| F2 | −0,008 | +0,000 | −0,008 | +0,001 | 0,391 |
| F3 | −0,004 | −0,001 | −0,002 | +0,002 | 0,443 |
| F4 | −0,007 | +0,002 | −0,009 | +0,002 | 0,639 |
| F5 | −0,003 | +0,001 | +0,003 | +0,002 | 0,586 |
| F6 | −0,012 | +0,003 | −0,006 | +0,004 | 0,673 |

**Aplicación de la regla:** "Todo" no cumple (B2 −0,014). Los seis filtros cumplen. El de mayor beneficio efectivo
es **F6 (patentes ≥ 1)**. Ese es el elegido por la regla.

Mitad H, de reserva (n: A2 118, A1 121, B2 232, E 254, beneficio 155):

| Filtro | A2 | A1 | B2 | E | Beneficio efectivo | Equilibrio (B2) |
|---|---|---|---|---|---|---|
| Todo | +0,004 | −0,009 | −0,008 [−0,016, +0,000] | +0,004 | 0,717 | 1,0 % |
| F1 | +0,003 | −0,001 | −0,000 | +0,001 | 0,612 | 0,1 % |
| F2 | +0,002 | +0,000 | +0,000 | +0,000 | 0,428 | 0 % |
| F3 | +0,000 | +0,000 | −0,001 | −0,001 | 0,545 | 0,3 % |
| F4 | +0,004 | −0,001 | −0,002 | +0,000 | 0,636 | 0,3 % |
| F5 | +0,002 | +0,000 | −0,000 [−0,007, +0,006] | +0,001 | 0,598 | 0 % |
| **F6 (elegido por la regla)** | +0,003 | −0,004 | **−0,007 [−0,016, −0,000]** | +0,000 | 0,701 | 1,0 % |

- **F6 aguanta los vetos en la reserva** en estimación puntual (B2 −0,007, A1 −0,004), pero apenas mejora a
  PubChemLite entero en esa mitad (B2 −0,007 frente a −0,008; mismo punto de equilibrio, 1,0 %). Quita pocos
  señuelos (34 % en B2).
- **F5 es el de menor coste en las dos mitades** (B2 +0,003 en S y −0,000 en H).
- Las mitades son ruidosas: A2 de "Todo" sale −0,019 en S y +0,004 en H. Cada mitad tiene una resolución de ~±0,01.
  La división sirve para ver que el orden entre filtros no se invierte, no para afinar cifras.

### 5. ¿Vale el filtro para un producto natural, o solo para medicamentos famosos?

Fracción que pasa cada filtro, entre las moléculas de cada población que están en PubChemLite:

| Población | n | en PubChemLite | F1 | F2 | F3 | F4 | F5 | F6 |
|---|---|---|---|---|---|---|---|---|
| Moléculas de beneficio | 334 | 334 | 73 % | 50 % | 63 % | 83 % | 73 % | 94 % |
| Respuestas de report A | 243 | 234 | 98 % | 97 % | 94 % | 99 % | 92 % | 97 % |
| Respuestas de report B | 426 | 182 | 80 % | 63 % | 78 % | 90 % | 82 % | 94 % |
| Respuestas de la cohorte E | 497 | 0 | — | — | — | — | — | — |
| **COCONUT (productos naturales)** | 477.252 | 75.989 | **39 %** | 24 % | 64 % | 76 % | **78 %** | **53 %** |
| Estructuras de train fuera de COCONUT | 249.548 | 10.546 | 64 % | 45 % | 52 % | 73 % | 61 % | 87 % |
| Filas nuevas de PubChemLite | 382.148 | 382.148 | 15 % | 5 % | 21 % | 31 % | 20 % | 53 % |

- **F5 conserva el 78 % de los productos naturales de PubChemLite** y solo el 20 % de las filas nuevas. Es estable
  entre poblaciones (73–92 %). En COCONUT lo sostienen `PharmacoInfo` (68 %) y `BioPathway` (38 %).
- **F1 y F6 dependen de la fama:** un producto natural medio pasa F1 el 39 % de las veces y F6 el 53 % (igual que
  una fila cualquiera). Son los filtros de la familia "top por artículos" que perdió en el LB ajeno.
- La cohorte E no tiene ninguna respuesta en PubChemLite: si el test se pareciera a ella, PubChemLite no aportaría
  nada, con filtro o sin él.

### 6. Punto de equilibrio

Fórmula de la hoja: coste por molécula / (beneficio + coste), donde la fracción es "moléculas de clase 2 del test
cuya respuesta solo está en PubChemLite entero" (el beneficio efectivo ya descuenta las que el filtro quita).

| Configuración | Coste (B2) | Beneficio | Equilibrio |
|---|---|---|---|
| Hoja, paso 1 (reentrenado, `no_pop_new`) | 0,021 | 0,795 | 2,6 % |
| Lo mismo con el beneficio corregido | 0,021 | 0,72 | 2,8 % |
| PubChemLite entero, sin reentrenar | 0,011 | 0,719 | 1,5 % |
| F5, estimación puntual | ≤ 0 | 0,592 | ≈ 0 % |
| F5, caso pesimista (límite inferior del IC de B2) | 0,005 | 0,592 | 0,8 % |
| F5, pesimista y con la retención de COCONUT (0,78 × 0,81 = 0,63) | 0,005 | 0,63 | 0,8 % |

El subconjunto hace el equilibrio bastante más plausible: de ~2,6 % a menos del 1 % en el caso pesimista. La
fracción real sigue sin poder medirse en local.

## Qué significa para el proyecto

### Recomendación: (a) gastar el intento 2 en F5, sin reentrenar

**Regla exacta.** De las 382.148 estructuras de `data/processed/pubchemlite_pool/extra_pool.parquet`, se conservan
las que en `PubChemLite_exposomics_20260925.csv` (cruce `pubchem_key` = `FirstBlock`) cumplen:

```
DrugMedicInfo > 0  o  DisorderDisease > 0  o  FoodRelated > 0  o  BioPathway > 0  o  PharmacoInfo > 0  o  KnownUse > 0
```

Quedan 78.000. Ranker actual (bolsa NOTIMS de v43), sin reentrenar. Orden `no_pop_new`: popularidad 0 en las filas
de PubChemLite.

**Esto se aparta de la regla de selección, y hay que decirlo.** La regla fijada eligió F6. Recomiendo F5 por tres
motivos vistos después: es el de menor coste en las dos mitades, quita 2,5 veces más señuelos en B2 (83 % frente a
34 %) y conserva el 78 % de los productos naturales frente al 53 % de F6. Es una elección posterior a ver la
reserva. Lo que la sostiene: los seis filtros cumplen los vetos con todas las moléculas, así que la conclusión "un
subconjunto documentado pasa" no depende de haber escogido F5; y el veto del intento real se fija antes de medir.
Si el usuario prefiere respetar la regla al pie de la letra, la alternativa es F6 (coste B2 −0,007, beneficio 0,69,
equilibrio 1,0 %).

**Plan del intento 2** (hoja nueva y revisión independiente antes de ejecutar):

1. **Subconjunto del pool extra** en un directorio nuevo: filtrar las filas de `extra_pool.parquet`,
   `extra_morgan.npy`, `extra_fpnet.npy` y la popularidad con la regla. Sin RDKit, minutos. Repetir la
   deduplicación por clave de la métrica sobre el subconjunto.
2. **Veto local**, con el ranker actual y `no_pop_new`. Dos opciones:
   - reconstruir solo las cuatro tablas del paso 0 (`report_a` y `report_b` de clase 2, `report_a` de clase 1,
     `e180`) con `--pool-extra <subconjunto>` y pasar el lector (necesita que `pcl_pool_step0.py` acepte el
     directorio del brazo ampliado; hoy lo tiene fijo);
   - o aceptar este cribado como la medida, dado que reproduce los dos extremos con exactitud.
   Recomiendo la primera: es el camino que irá al kernel.
   - **Vetos, los de la hoja:** mezcla A ≥ −0,03, A1 ≥ −0,005, B2 ≥ −0,010, E ≥ −0,010.
   - **Previsión:** A2 −0,001, A1 +0,001, B2 +0,001 [−0,005, +0,007], E +0,001.
3. **Sin reentrenamiento.** El diagnóstico del 11-14 mostró que, a equilibrio igualado, reentrenar equivale a no
   hacerlo, y este cribado muestra que el coste en E lo introduce el ranker reentrenado.
4. **Kernel:** v43 + pool con el subconjunto + popularidad 0 en las filas nuevas + exclusión de toda la ventana del
   pool en el canal PubChem (riesgo 4 de la hoja) + prueba de tiempo con 12 moléculas.
5. **LB:** dentro del juicio en paquete del 11-13. Previsión suelta: −0,003 a +0,010 frente a 0,369. Fallo de la
   pieza si baja de 0,361 o si el paquete sin ella puntúa igual o más.

**Qué esperar, sin adornos.** El coste local queda en cero, así que el riesgo de bajar es pequeño. La ganancia
depende de una fracción desconocida: con ~0,6 de beneficio por molécula recuperada, hace falta que un 2 % de
**todo** el test tenga su respuesta en esas 78.000 estructuras para ganar +0,012. La evidencia pública de
PubChemLite entero es +0,004 a +0,015. Sola, lo más probable es que quede por debajo de la vara de ruido (0,013);
su sitio es el paquete.

### Efectos sobre lo ya anotado

- **Corregir la lectura del paso 1 en la hoja:** el −0,028 de E es del ranker reentrenado, no de los señuelos. Con
  el ranker actual E no se mueve (+0,001 `v43`, +0,003 `no_pop_new`).
- **Corregir el beneficio:** 0,72 con `no_pop_new` (0,81 con `v43`, bolsa NOTIMS), no 0,795.
- PubChemLite entero, sin reentrenar y con `no_pop_new`, queda en el borde del veto (B2 −0,0106, A1 −0,0049). No
  lo recomiendo: F5 cuesta menos con la mayor parte del beneficio.

## Límites

- **No medible en local:** qué fracción de las respuestas del test está en PubChemLite ni en el subconjunto. La
  cohorte E tiene 0 respuestas en PubChemLite.
- **La cohorte de beneficio está sesgada** hacia patrones comerciales documentados. La retención real del filtro en
  el test puede ser menor que el 73 %; el mejor indicio disponible es el 78 % de COCONUT, que por construcción
  tampoco es la población buscada (respuestas fuera de COCONUT).
- **El 0,81 de MRR en las conservadas** viene de esa misma cohorte; para una respuesta del test menos parecida a
  `train` puede ser menor.
- **Comparaciones múltiples:** se probaron 6 filtros y 2 órdenes. El +0,001 de F5 en B2 no debe leerse como
  "mejora"; lo defendible es "coste entre −0,005 y +0,007".
- **Resolución de la división:** ~±0,01 por mitad. La elección de F5 es posterior a ver la reserva.
- **No se hizo:** reentrenamiento con reparto igualado sobre los subconjuntos; reconstrucción real de ninguna
  tabla; filtros estructurales (parecido a producto natural con RDKit); la variante "rebaja de puntuación a las
  filas nuevas" (hipótesis abierta del 10-08).
- No se cargó `train.parquet`.

## Ficheros

Carpeta temporal:
`/private/tmp/claude-501/-Users-gustavohernandezbecerra-Projects-Enveda-CASMI/430c8703-c3d0-4ad8-bd83-685b0081e59b/scratchpad/pcl_subset`

- `lib.py`: recálculo de las variables relativas y orden v43 (reutiliza `scripts/pcl_pool_step0.py`).
- `v1_validate.py`: calibración en los dos extremos.
- `c1_meta.py`, `meta_all.parquet`: ficha de PubChemLite por estructura.
- `c2_char.py`, `decoys.parquet`, `truth.parquet`: caracterización en la mitad S.
- `c3_retention.py`, `retention.csv`: retención por población.
- `s1_screen.py`, `screen_rr.parquet`, `screen_rows.parquet`: RR por molécula, filtro y orden.
- `s2_summary.py`, `summary_{S,H,ALL}_{no_pop_new,v43}.csv`: tablas de este documento.
