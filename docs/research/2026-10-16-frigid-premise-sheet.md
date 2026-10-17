# Hoja de experimento: premisa de FRIGID para la Clase 3 (2026-10-16)

Aprobada por el usuario ("adelante con FRIGID") tras ver el coste (~1 h de GPU). Notas previas:
`docs/research/2026-10-16-frigid-notes.md`. Regla de proceso: umbral fijado antes de ver datos; máximo 2 fallos.

## Pregunta

Sin nada nuestro alrededor, **¿propone FRIGID la estructura exacta entre sus 25 primeras para moléculas que nunca
vio, en el instrumento del test?** Si ni con la fórmula verdadera lo consigue, la vía de generar estructuras para la
Clase 3 queda cerrada sin más coste.

## Diseño

- **Moléculas:** 100 estructuras de enveda-180 (timsTOF, el instrumento del test), elegidas al azar con semilla 0
  entre las que cumplen tres condiciones: (a) tienen espectro [M+H]+ (MIST solo admite modo positivo; [M+H]+ es el
  91 % del test); (b) **no** están en `data/exclude_inchikeys.csv` de FRIGID (las ~40,900 de MassSpecGym + NPLIB1),
  así que el codificador MIST no las vio; (c) no tienen espectros en ninguna otra biblioteca del train, como la
  Clase 2/3 (sin espectros públicos).
- **Espectro:** uno por molécula, el [M+H]+ con más picos.
- **Fórmula:** la verdadera (`molecular_formula`). Es el caso optimista; el realista (fórmula deducida) solo se
  mide si esto pasa.
- **Modelo:** FRIGID-base (`frigid_base.ckpt` + `mist_msg.pt`, Zenodo 19685145, CC BY-NC 4.0, permitido por el
  organizador), sin el refinamiento con ICEBERG. Su script `scripts/benchmark_spec2mol.py`, configuración MSG,
  pidiendo al menos 30 moléculas que cuadren con la fórmula por espectro.
- **Medida:** fracción de moléculas con la estructura exacta (InChIKey14, como la métrica) en el top-1, top-10 y
  top-25; RR@25 medio. También la similitud de Tanimoto de la mejor propuesta, solo como dato.
- **Dónde:** kernel GPU de Kaggle con internet, para instalar FRIGID y descargar los checkpoints. Las entradas
  (100 espectros anotados) van en un dataset **privado** propio, `alherma7/casmi2026-frigid-premise`. Primero una
  prueba con 3 moléculas; después la corrida completa.

## Sesgo conocido (va a favor de FRIGID)

El decodificador se preentrenó con hasta 230 M estructuras sin etiquetar, excluyendo solo la lista de los
benchmarks. Las estructuras de enveda-180 (compuestos de cribado comerciales) **probablemente estaban** en ese
preentrenamiento, y las de la Clase 3 del test, por definición fuera de PubChem, probablemente no. Además, enveda-180
es química sintética tipo fármaco, no productos naturales. Este experimento **sobreestima** lo que daría en la
Clase 3, por eso solo sirve para descartar, no para estimar la ganancia.

## Regla (fijada antes de ver datos)

- **Pasa** si ≥ 5 de las 100 tienen la estructura exacta en el top-25. Siguiente paso: hoja completa (fórmula
  deducida, moléculas de producto natural, cómo fusionarlo con nuestra lista, coste en el kernel de envío).
- **Falla** si < 5. Se cierra la línea de FRIGID (fallo 1 de 2; no hay segundo intento sin una idea nueva).
- **Predicción:** top-25 entre el 5 y el 20 % (MassSpecGym publica 18 % en el top-10 con fórmula conocida;
  timsTOF y moléculas no vistas lo bajan; el sesgo del preentrenamiento lo sube).

## Coste

~1 h de GPU (prueba de 3 + corrida de 100) de la cuota semanal de 30 h. Sin envíos a la competición.

## Resultado (2026-10-17): FALLA — línea de FRIGID cerrada (fallo 1 de 2)

Kernel `alherma7/casmi2026-frigid-run` v4 (GPU), completo. 97 de 100 moléculas evaluadas (3 se quedaron fuera del
reparto en bloques; no cambia la conclusión).

| Medida | Resultado | Predicción |
|---|---|---|
| Exacta en top-1 / top-10 / top-25 | **0/97 / 0/97 / 0/97** | 5-20 % en top-25 |
| RR@25 medio | 0.000 | — |
| Tanimoto de la mejor propuesta (media; máx.) | 0.17 (0.43) | — |
| Tanimoto de la mejor del top-10 (media; máx.) | 0.21 (0.55); ninguna ≥ 0.6 | — |
| Tanimoto huella predicha por MIST vs verdad | 0.25 (máx. 0.41) | — |

Las propuestas sí cuadran con la fórmula (30 por espectro) y conservan grupos evidentes (p. ej. el CF3), pero el
esqueleto no se parece. **El cuello de botella es el codificador MIST**: la huella que predice sobre espectros
timsTOF de moléculas no vistas solo comparte un 25 % con la verdadera, y el decodificador no puede reconstruir la
estructura desde ahí. Las entradas no son la causa probable: la anotación de subfórmulas es la misma que pasó la
prueba de equivalencia contra los JSON de MassSpecGym (Task 3 de la línea MIST, 2026-09-29).

**Coste real: ~8.6 h de GPU** (≈ 5 min por espectro), frente a ~1 h estimada. El tiempo por espectro no se conocía
antes de lanzar; el estimado se basó en el artículo.

**Reabrir solo si:** aparece un codificador espectro→huella que en nuestras moléculas no vistas (timsTOF) llegue a
Tanimoto ≳ 0.5, o una idea nueva que no dependa de la huella de MIST.

### Revisión independiente del fallo (2026-10-17, a petición del usuario)

Dos revisores sin contexto previo (entradas/codificador; decodificador/configuración/puntuación) y una prueba de
control final hecha por Claude. **No hay error de nuestra parte.**

- Checkpoints: `DLM.ckpt` es el único decodificador del paquete de Zenodo (= `frigid_base`, compartido NPLIB1/MSG);
  `mist_msg.pt` carga 59/59 claves en modo estricto; el decodificador carga todos sus parámetros (solo faltan dos
  buffers que se recalculan). El aviso del tokenizador es inofensivo (cae al mismo `datamol-io/safe-gpt`; 99,5 % de
  SMILES válidos). Configuración idéntica a `configs/spec2mol_benchmark_msg.yaml` salvo rutas.
- Puntuación recalculada por separado con RDKit: 0/97.
- Formato de entradas: claves JSON, intensidades, aductos y fórmulas correctos; el 0,25 de MIST se reproduce en CPU
  con el propio código de FRIGID, espectro a espectro.
- **Control decisivo:** 300 espectros [M+H]+ del test de MassSpecGym (una por molécula, semilla 0): MIST da Tanimoto
  medio **0,527** con los JSON de MassSpecGym y **0,527** con nuestra anotación (diferencia máxima 0,0). En nuestros
  espectros timsTOF de enveda-180: 0,248, igual que una huella fija sin mirar el espectro (0,246; correlación 0,005).
  La tabla 9 del artículo da 0,3 % / 4,9 % de top-10 para huellas en [0; 0,25) / [0,25; 0,5) → 0-2 aciertos
  esperados en 97. El fallo es de dominio (instrumento + moléculas no vistas), no de código.
- Desviación real, menor: faltaba el modelo de longitudes (`len.pk` / NGBoost, no incluido en el repositorio); se
  generó con longitudes uniformes 20-99 → solo el 7 % de lo generado cuadraba con la fórmula y ~300 s por espectro
  frente a ~7 s del artículo. Explica el coste de GPU, no el 0/97.
- Limpieza de picos (≥ 1 % de intensidad o top-20) sube MIST a ~0,29: insuficiente.

### ¿Sirve nuestro FPNet como codificador en lugar de MIST? (2026-10-17, a petición del usuario) — NO

FRIGID lee una huella Morgan de 4096 bits, radio 2, y FPNet predice ese mismo bloque (con su mismo generador) como
parte de su huella. Script `scripts/fpnet_frigid_encoder_check.py`; checkpoints de validación
`fpnet_s_ctr_aug_best.pt` (vista individual) y `fpnet_m_ctr_aug_best.pt` (vista fusionada) del dataset
`alherma7/casmi2026-fpnet`; cohortes `cohorts.json` de `alherma7/casmi2026-fpnet-inputs`.

- **Cohorte:** la misma selección que arriba (enveda-180, [M+H]+, sin espectros en otras bibliotecas), pero solo con
  estructuras que FPNet **no** vio al entrenar: 96 de las 100 moléculas de FRIGID estaban en su `train`, así que no
  servían. 100 al azar (semilla 0) de 8,195; todas caen en `internal_val` (se usó para elegir el punto de parada:
  sesgo leve a favor de FPNet).
- **Regla fijada antes de medir:** Tanimoto medio ≥ 0.5 → hoja de FRIGID con FPNet; 0.4-0.5 zona gris; < 0.4 → esta
  vía no sirve.

| Huella sobre los 4096 bits Morgan | Tanimoto medio (máx.) |
|---|---|
| Huella fija sin mirar el espectro (mejor umbral) | 0.249 |
| FPNet, 1 espectro (como la entrada de FRIGID), umbral 0.5 | **0.271** (0.44) |
| FPNet, todos los espectros de la molécula (mediana 6) | 0.29-0.30 (0.42) |
| FPNet, vista fusionada | 0.28 (0.43) |
| (MIST en estas mismas condiciones, arriba) | 0.25 |

Los umbrales 0.3 y "top-k con k = número real de bits" dan lo mismo. Ninguna molécula llega a 0.5.
**Resultado: < 0.4 → FPNet no sirve como codificador de FRIGID.**

**Controles (para descartar errores nuestros):**
- Con moléculas que FPNet **sí** vio en el entrenamiento sale lo mismo (0.27 / 0.29): no es un problema de
  moléculas no vistas.
- Correspondencia de bits verificada: los `bits` del checkpoint son idénticos a `bits.npy` del dataset de entradas;
  solo 1,463 de los 4,096 bits Morgan están entre los que predice FPNet (los demás son bits raros, a 0).
- Sobre su propia huella completa (6,929 bits), en 150 moléculas de cualquier biblioteca: 0.35 vistas en el
  entrenamiento / 0.32 no vistas.

**Qué significa.** FPNet está entrenado para **ordenar** candidatos (pérdida contrastiva con negativos difíciles),
no para acertar bit a bit: su puntuación relativa entre moléculas de la misma masa funciona (78 % de primeros
puestos en la cohorte E), pero la huella absoluta que predice queda cerca de una huella fija. Un decodificador
de novo necesita lo segundo. No tenemos ningún codificador que pase de ~0.3 en timsTOF; reentrenar MIST con
nuestros datos es la única vía que queda abierta, con poca base (ni FPNet llega a 0.35 con moléculas que vio en el
entrenamiento). La línea de FRIGID sigue cerrada.
