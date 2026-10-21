# Hoja de experimento: ¿lee MIST los productos naturales que nunca vio? (2026-10-21)

Punto 3 de la auditoría (`2026-10-20-audit-of-closed-lines.md`), elegido por el usuario ("sigue con el punto 3").
Regla de proceso: umbral fijado antes de ver datos; revisión independiente antes de ejecutar; máximo 2 fallos por
línea.

## Qué es, en llano

La Clase 3 son moléculas que no están en ninguna base: para acertarlas hay que **inventar** la estructura a partir
del espectro. FRIGID lo hace en dos pasos: MIST lee el espectro y predice una huella (qué trozos tiene la molécula) y
un generador construye estructuras con esa huella. El 17-10 FRIGID dio 0/97 y el motivo fue el primer paso: en
espectros timsTOF de moléculas no vistas, la huella de MIST se parecía a la verdadera lo mismo que una huella fija
sin mirar el espectro (Tanimoto 0,25 frente a 0,246).

La auditoría encontró un fallo en esa premisa: se midió en enveda-180, **química sintética** tipo fármaco, y la
Clase 3 del test son **productos naturales**. En el notebook 07, sobre las 36 moléculas de `enveda-np-examples`
(report A, el aparato del test) que MIST no vio, MIST ordenó candidatos casi como FPNet (RR 0,429 frente a 0,428).
Ordenar candidatos no es lo mismo que predecir una huella buena para generar, así que medimos eso directamente.

## Pregunta

En las moléculas de report A que no están en el `fold == "train"` de MassSpecGym (con el que se entrenó
`mist_msg.pt`), **¿se parece la huella que predice MIST a la verdadera claramente más que una huella fija?**

## Diseño

- **Moléculas:** report A (`data/processed/fpnet/cohorts.json`, 250) menos las del fold `train` de MassSpecGym
  (`MassSpecGym.tsv` de Hugging Face, `roman-bushuiev/MassSpecGym`, columna `inchikey`). Se esperan 36 (notebook 07).
  Las demás (vistas por MIST) sirven de **control de la tubería**: MIST debería dar ahí bastante más (en el test de
  MassSpecGym dio 0,527).
- **Espectros:** los de `enveda-np-examples` en `train.parquet`. Dos vistas: (a) **como FRIGID**: un espectro
  [M+H]+, el que tiene más picos; (b) la media de las probabilidades sobre todos los espectros utilizables de la
  molécula (como `mist_view.molecule_predictions`). Fórmula verdadera (caso optimista, como el 17-10).
- **Huella:** 4096 bits Morgan radio 2 (la que lee FRIGID, `mist_view.formula_and_morgan`); predicción = bits con
  probabilidad ≥ 0,5; también "los k más probables con k = número real de bits" (solo como dato).
- **Ciego:** huella fija que no mira el espectro, con los bits presentes en al menos una fracción t de las **otras**
  moléculas (dejando fuera la propia), el mejor t de {0,1, …, 0,5}. Se calcula sobre las 250 de report A (más estable
  que sobre 36) y sobre las 36.
- **Referencia:** FPNet de validación (`models/fpnet/s_ctr_aug/best.pt`, vista individual), que no entrenó con
  report A, en el bloque Morgan de su huella, igual que en `scripts/fpnet_frigid_encoder_check.py`.
- **Medida:** Tanimoto medio, mediana y máximo; diferencia emparejada MIST − ciego con IC por bootstrap.

## Regla (fijada antes de medir)

Sobre las moléculas no vistas por MIST, vista (a) como FRIGID:

- **Pasa** si el Tanimoto medio es ≥ 0,40 **y** supera al ciego (el mejor de los dos) en ≥ 0,10 con IC > 0.
  Siguiente paso: hoja de FRIGID sobre estas moléculas (GPU, del orden de 1–3 h; se pide al usuario).
- **Zona gris** si queda entre 0,33 y 0,40 con IC de MIST − ciego > 0: se anota y se decide con el usuario.
- **Falla** en otro caso. La línea "generar la Clase 3 con FRIGID/MIST" se cierra: fallo 2 de 2.
- **Parada de tubería:** si en las moléculas **vistas** MIST no supera al ciego en ≥ 0,10, la medida no vale (algo
  falla en la anotación o la carga) y se para antes de leer las no vistas.
- **Predicción:** 0,28–0,38 en las no vistas (por encima del 0,25 de enveda-180 porque los productos naturales se
  parecen más a lo que MIST vio; por debajo de 0,527 por el instrumento). Lo más probable: zona gris o falla.

Aviso que va con el resultado: aunque pase, la tabla 9 del artículo de FRIGID da 4,9 % de aciertos en el top-10
para huellas con Tanimoto entre 0,25 y 0,5; con ~36 moléculas eso es 1–2 aciertos esperados.

## Enmiendas tras la revisión independiente (2026-10-21, antes de ejecutar)

Revisor sin contexto: sin errores en la medida (cohorte, alineación, fórmula, huella, ciego y FPNet comprobados;
FPNet no vio report A). Cambios:

- **Tamaño real:** de las 36 no vistas solo **20** tienen espectro [M+H]+; la vista (a) decide con n ≈ 20. Con ese
  tamaño una diferencia de 0,10 se detecta, pero 0,33 frente a 0,40 cae casi dentro del ruido. **Lectura conjunta
  fijada:** la vista (b) (todos los espectros, n ≈ 36) debe apuntar igual; si (a) pasa y (b) no supera al ciego con
  IC > 0, el resultado es zona gris, no pasa.
- **Hueco de la regla cerrado:** media ≥ 0,40 con diferencia frente al ciego < 0,10 (IC > 0) = zona gris. "El mejor
  ciego" = el mejor entre los dos grupos (250 y 36) y los cinco umbrales; el script lo imprime como `DECIDING`.
- **Parada de tubería en el código:** el bloque de las no vistas solo se imprime si en las vistas MIST supera al
  ciego en ≥ 0,10 con IC > 0.
- **Contaminación por NPLIB1:** el MIST de MassSpecGym se entrena con el fold `train` (el codificador de NPLIB1 es
  otro checkpoint), pero NPLIB1 es justo una biblioteca de productos naturales. Se descargó la lista de exclusión de
  FRIGID (`data/external/frigid_dl/exclude_inchikeys.csv`, MassSpecGym + NPLIB1) y se añade la lectura sin
  ninguna molécula de NPLIB1 (solo como aviso, no decide).
- **Avisos para el resultado:** FPNet usa todos los espectros y aductos (no es igual a la vista (a)). Las 36 tienen
  espectros en otras bibliotecas del train, así que son compuestos comunes, no Clase 3 verdadera; las 21 que están
  en val/test de MassSpecGym se separaron por distancia estructural (MCES) de su train, lo que es bueno para esta
  pregunta. Si se llega a FRIGID, su generador pudo ver estos compuestos comunes al preentrenar.

## Coste

CPU, ~10–20 min. Descargas ya hechas (fuera de git): `data/external/mist_dl/mist_msg.pt` (dataset privado
`alherma7/casmi2026-mist`) y `data/external/msg_dl/MassSpecGym.tsv` (262 MB). Sin GPU ni envíos.

## Resultado (2026-10-21): PASA — MIST sí lee los productos naturales que no vio

`scripts/mist_np_unseen_check.py`, salida en `data/processed/mist_np/` (`results.csv`, `run.log`). 250 moléculas,
1.184 espectros timsTOF; 36 no vistas por MIST, 20 con [M+H]+.

| Grupo | n | MIST, 1 [M+H]+ | MIST, todos | mejor ciego | MIST(1) − ciego | FPNet (referencia) |
|---|---|---|---|---|---|---|
| Vistas por MIST (control) | 190 / 203 | 0,798 | 0,755 | 0,213 | +0,585 [+0,549, +0,621] | 0,235 |
| **No vistas** | **20** / 29 | **0,702** (mediana 0,77; 75 % ≥ 0,5) | 0,533 | 0,205 | **+0,501 [+0,376, +0,614]** | 0,175 |
| No vistas sin NPLIB1 | 20 / 27 | 0,702 | 0,557 | 0,208 | +0,501 [+0,376, +0,614] | 0,176 |

Vista (b): +0,333 [+0,227, +0,441], apunta igual. **Por la regla: pasa** (≥ 0,40 y ≥ +0,10 con IC > 0, las dos
vistas). Predicción (0,28–0,38) fallada por mucho.

**Comprobaciones posteriores (no previstas en la hoja, por lo sospechoso del 0,70 frente al 0,527 publicado en el
test de MassSpecGym):**

- **¿Duplicados con otro InChIKey (tautómeros, cargas)?** No: la molécula más parecida del train de MassSpecGym
  llega como mucho a Tanimoto 0,93 y no hay ninguna ≥ 0,95. MIST da 1,0 en moléculas cuyo vecino más cercano en su
  train se parece 0,38. Correlación entre ese parecido y el acierto de MIST: 0,32 (`unseen_nearest.csv`).
- **¿Lo explica la fórmula (MIST la recibe, el ciego no)?** No: una huella que conoce la fórmula sin mirar el espectro
  (bits presentes en las moléculas del train de MassSpecGym con la misma fórmula) da 0,19 en las no vistas;
  MIST − ese ciego +0,470 [+0,320, +0,593] (7 moléculas con alguna de la misma fórmula). Las 13 sin ninguna molécula
  de su fórmula en el train dan MIST 0,727 (`formula_prior.csv`).
- **¿El aparato?** `enveda-np-examples` y `enveda-180` son timsTOF los dos. El 0,25 de enveda-180 no era el
  instrumento sino la química (sintética tipo fármaco frente a productos naturales).
- **FPNet** en el bloque Morgan da 0,175–0,235, por debajo del ciego en las no vistas, aunque como recuperador va bien
  (notebook 07). Es referencia, no decide; sin investigar.

**Qué cambia:** la conclusión del informe de Clase 3 ("bloqueada por cambio de dominio: MIST lee timsTOF al azar")
es falsa para productos naturales. El cuello de botella del 0/97 era la población de la prueba. **Avisos:** son 20
moléculas; son compuestos comunes (tienen espectros en otras bibliotecas del train, `dataset.txt`), más fáciles que
la Clase 3 verdadera, y el generador de FRIGID pudo verlos al preentrenar. **Siguiente paso de la regla:** hoja de
FRIGID sobre estas moléculas (GPU; se pide al usuario).
