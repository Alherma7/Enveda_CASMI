# Hoja de experimento: simular la Clase 1 entre instrumentos distintos (2026-11-10)

Línea "mejorar el ranker". Sale de leer el pipeline público de Yohann Roux (LB 0,313, github.com/Majyles/kaggle-casmi-2026,
`casmi/validation.py`, condición `class1x`). Aprobada por el usuario ("vale, intenta optimizarlo todo para que dure lo
menos posible y a poder ser tener algún envío para corroborar este error"). **Estado: escrita antes de medir.**

## La pregunta

En el test, la Clase 1 siempre compara un espectro timsTOF de Enveda con referencias públicas de **otros**
instrumentos: ninguna biblioteca pública tiene timsTOF de productos naturales. Nuestra simulación de la Clase 1
(`class1_assignment`) oculta solo la biblioteca de la consulta y deja visibles las otras bibliotecas, también las del
mismo instrumento. **¿Aprende el ranker a desconfiar de las coincidencias buenas del test porque en su entrenamiento
de Clase 1 la respuesta correcta casi siempre coincide a ~1,0?** Si es así, entrenarlo con una Clase 1 entre
instrumentos distintos debería ordenar mejor la Clase 1 del informe A.

## En qué se apoya (etiquetado)

- *Medida propia (hoy, tablas `ranker_gfi_c1`):* similitud de biblioteca de la respuesta correcta en Clase 1:
  tuning mediana **1,00** (p25 0,95), internal_val **0,99** (p25 0,86), informe A **0,84** (p25 0,72, máx. 0,968).
- *Medida propia (13-10, cuaderno 24):* en Clase 1 el ranker falla una sola decisión, fiarse o no de la coincidencia de
  biblioteca; la Clase 1 solo se arregló subiendo su peso (0,8 / 0,615), y eso cuesta Clase 2 (enrutado oráculo +0,05).
- *Notebook/repo público:* Roux describe exactamente ese síntoma (0,99 entre bibliotecas públicas frente a 0,90
  timsTOF frente a otros) y lo arregla con esta condición; su ranker supera a su fórmula. No publica un número aislado del
  cambio.
- Ningún artículo.

## Qué cambia

`--condition class1x` en `scripts/build_ranker_dataset.py` (`ranker_data.class1x_assignment`): además de la biblioteca de
la consulta, se ocultan los espectros de la molécula hechos con las mismas familias de instrumento que sus espectros de
consulta (familias: tims, orbitrap/FT, qtof, qqq, trampa iónica; los de instrumento desconocido se quedan). Las moléculas
sin ninguna referencia restante salen (tuning 700 → 300, internal_val 668 → 438). El informe A ya es así (sus 250 se
quedan; ninguna tiene otro espectro timsTOF), así que su parte se copia de `ranker_gfi_c1` sin recalcular.

## Qué se compara (todo con `--with-report-a --isdb-control`, sin `class1_tims`)

- **Control:** `ranker_gfi/results_with_ra_notims_0.615` (la receta superviviente del 13-10; bolsa guardada).
- **Brazo que decide:** igual, con `--data-c1 ranker_gfi_c1x`, peso de Clase 1 0,615.
- Brazo exploratorio, no decide: el mismo con peso 0,45 (hipótesis: con una Clase 1 realista hace falta menos peso y
  se recupera Clase 2).
- Lectura: informe A (A1, A2) con el orden de la referencia, z(ranker) + 0,25 z(ISDB); Clase 2 de entrenamiento con el
  ranker solo; emparejado por molécula. `class1_np` no se compara: sus tablas cambian con la condición.

## Regla fijada antes de medir (brazo 0,615)

- **PASA** (error confirmado en local): A1 ≥ +0,005 con IC inferior > 0, y sin daño: Clase 2 ≥ −0,005 y A2 ≥ −0,005.
- **FALLA:** A1 < 0, o cualquier daño. Cuenta como fallo 2 de 2 de "mejorar el ranker" (el comparador fue el 1).
- Si no: **zona gris**.
- Predicción: A1 +0,005 a +0,020; Clase 2 ≈ 0; LB +0,000 a +0,010.

## Envío al LB (a petición del usuario, se hace con cualquier resultado local salvo un fallo de fontanería)

Mismo kernel que la referencia v35 (ISDB_RANKER_U 0,25), cambiando solo la bolsa del ranker; dos envíos el mismo día:
(a) bolsa sin `class1_tims` ya guardada (`ranker_gf_ra_notims_0.615`), (b) bolsa `class1x` final. Lectura, sabiendo que
1 molécula ≈ 0,008 y el ruido es ~0,013: **(b) − (a) ≥ +0,013 = el LB corrobora**; entre −0,013 y +0,013 = el LB no
distingue (no corrobora ni desmiente); ≤ −0,013 = el LB lo contradice y no se adopta. Nueva referencia: la mejor de las
dos si ≥ 0,359.

## Resultado

**Local (2026-11-10): FALLA por la regla fijada.** Tabla `ranker_gfi_c1x` (26 min; tuning 300, internal_val 438, informe
A 250 copiado). La simulación ya se parece al test: similitud de biblioteca de la respuesta, mediana tuning 1,00 → **0,69**,
internal_val 0,98 → **0,74** (informe A 0,84; ahora algo más dura que el test). `scripts/ranker_c1x_compare.py`, frente a
`results_with_ra_notims_0.615`, emparejado por molécula:

| peso C1 | Clase 2 (1.911) | A2 (243) | A1 (250) | B2 (426) |
|---|---|---|---|---|
| **0,615 (decide)** | −0,008 [−0,014, −0,002] | **−0,028** [−0,044, −0,012] | +0,014 [−0,003, +0,030] | −0,002 |
| 0,45 | +0,008 [+0,001, +0,014] | −0,003 | −0,011 [−0,027, +0,005] | +0,014 [−0,000, +0,027] |

Lectura: el error de concepto era real (la tabla lo muestra), pero corregirlo **no da una mejora gratis**: con el mismo
peso, el ranker se fía más de las coincidencias de biblioteca de ~0,7–0,85, lo que ayuda a la Clase 1 y perjudica a la
Clase 2 (donde esas coincidencias suelen ser de una molécula parecida); con menos peso se invierte. Es otra vez el
reparto entre clases, la misma pared del 13-10. Fallo 2 de 2 de la línea "mejorar el ranker" con su configuración actual.
Posible matiz no medido: la nueva simulación es más dura que el test (0,69–0,74 frente a 0,84).

**Comprobación (a petición del usuario: ¿es la misma conclusión del 13-10?). Sí.** Primer puesto en el informe A,
emparejado por (molécula, tirada), orden de la referencia: Clase 2 acierto 52,9 % → 49,4 % (77 perdidos, 34 ganados);
en los perdidos el nuevo elegido coincide con la biblioteca a mediana 0,66 (51 % ≥ 0,65) y la respuesta no tiene
referencia. Clase 1 79,4 % → 81,9 % (37 / 68); en los ganados la respuesta coincide a 0,74 y antes perdía contra un
candidato sin coincidencia. Coincidencia media del elegido: Clase 2 0,17 → 0,21, Clase 1 0,72 → 0,75. La corrección
solo mueve el dial "fiarse de la biblioteca"; la zona 0,65–0,85 sigue sin distinguir misma molécula de molécula
parecida (registro de decisiones, puntos 13-14). Novedad: la simulación ingenua no era la causa del estancamiento.

**Revisión del trabajo del día (a petición del usuario).**
- Tests completos: verdes. Clasificación de instrumentos comprobada sobre todos los nombres frecuentes del train (sin
  errores; "desconocido" = 1,4 % de los espectros, sobre todo riken/msdial).
- Reutilizar la parte del informe A: inocuo (276 de 106.981 filas podrían cambiar de evidencia de biblioteca, ninguna
  es la respuesta, mediana de coincidencia 0,30).
- **Defecto encontrado:** la corrección se quedó a medias. El 21 % de los grupos de entrenamiento (tuning e internal_val)
  sigue con la respuesta a ≥ 0,95 (16 % ≥ 0,97), frente al 1,8 % / 0 % del informe A. Causa: el MISMO espectro copiado
  en varias bibliotecas (riken → msdial, mona → riken/msdial; MS-DIAL y MoNA redistribuyen RIKEN), a menudo sin
  instrumento anotado o anotado distinto; ocultar por familia de instrumento no lo ve (ocultando también los
  desconocidos quedaría un 17 %). La condición de Roux tiene el mismo punto ciego.
- Comprobación de que no cambia la conclusión: quitando esos grupos (`ranker_gfi_c1x_nodup`, respuesta < 0,95; tuning
  1.406 → 1.093 grupos, internal_val 1.983 → 1.529), `ranker_c1x_compare.py --nodup`:

| peso C1 | Clase 2 | A2 | A1 | B2 |
|---|---|---|---|---|
| 0,615 | −0,008 | **−0,052** [−0,070, −0,036] | +0,001 | −0,004 |
| 0,45 | +0,020 [+0,013, +0,027] | −0,017 | **−0,026** [−0,046, −0,006] | +0,018 [+0,004, +0,033] |

  Cuanto más se parece la Clase 1 de entrenamiento al test, más se fía el ranker de coincidencias de 0,65–0,85 y más
  pierde la Clase 2 del informe A; bajar el peso lo invierte. Misma conclusión, más marcada.

**LB:** (a) bolsa sin `class1_tims` = kernel v48, enviado; (b) bolsa `class1x` 0,615 (`models/ranker/ranker_gf_ra_c1x_0.615_s*`)
= kernel v49. Notas: (a) v48 **0,363** (= v42, la bolsa se reproduce); (b) v49 **0,357**. (b) − (a) = **−0,006**, dentro de ±0,013: el LB no distingue (no corrobora ni desmiente), aunque va en la dirección del negativo local. No se adopta; la referencia sigue siendo v43 (0,369). Recordatorio: la referencia real es v43 (0,369), no v35; ninguna de las dos sondas lleva la popularidad PubChem.

**Auditoría independiente (2026-11-10, agente nuevo, a petición del usuario): el negativo se confirma, pero los deltas
locales de arriba están inflados ~2×.**
- Sin defectos de implementación (tests verdes; `class1x_assignment` y el constructor correctos; re-ejecutado: 294/424
  moléculas, coincide con 300/438). El repo de Roux aplica el mismo concepto y **no publica ninguna ganancia aislada**
  de `class1x` (su v3 junta ranker + class1x + guarda de identidad ≥ 0,97: 0,305 → 0,313, "dentro del ruido").
- **Factor de confusión:** quitar moléculas de la Clase 1 cambia el reparto de pliegues (`ranker_eval.assign_folds`
  permuta la lista ordenada de todas las moléculas; acuerdo de pliegues con el control 0,19 = azar) y concentra el peso
  fijo de la Clase 1 en menos grupos (~2× por grupo). Control con la Clase 1 **ingenua restringida a las mismas
  moléculas** (sin `class1x`), frente a `results_with_ra_notims_0.615`: Clase 2 −0,0035, **A2 −0,013** [−0,027, −0,001],
  A1 +0,011 [−0,002, +0,023]; control de semilla (`--seed-offset 100`): todo ≤ 0,002. Es decir, ~la mitad del efecto
  medido viene solo de quitar moléculas.
- Efecto propio de `class1x` (brazo − control restringido, aproximado): Clase 2 −0,005, A2 −0,015, A1 +0,004 →
  **sigue FALLANDO** la regla (A2 < −0,005; A1 < +0,005). La lectura "misma pared que el 13-10" se mantiene en
  dirección, con la mitad de magnitud. Lo mismo aplica a la variante `nodup`.
- Diferencias con Roux no probadas (solo si se reabre): él elige consultas QTOF (más parecidas al timsTOF; las nuestras
  son a menudo Orbitrap, de ahí 0,69–0,74 frente a 0,84), usa una cuota de Clase 1 de ~0,26 y una guarda de identidad.
- Comprobación exacta pendiente (~5 min, en el ordenador que tiene `ranker_gfi_c1x`): control `c1sub` = `ranker_gfi_c1`
  filtrado a las moléculas de `ranker_gfi_c1x`, `train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615
  --data-c1 <c1sub> --tag _with_ra_c1sub_0.615 --no-save`, y `ranker_c1x_compare.py` contra ese control.
