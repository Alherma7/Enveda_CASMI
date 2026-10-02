# Hoja de experimento: DreaMS como codificador de FPNet (2026-10-02)

Pendiente de decisión del usuario. Regla de proceso (decision log, sección 1b-C): hoja antes de cualquier cosa de
más de 1 h, cómputo solo en cambios que report A sabe medir, máximo 2 fallos por línea.

## Palanca

FPNet decide la Clase 2 (decision log 1c): en los fallos la huella predicha está lejos de la verdad (Tanimoto
mediana 0.48), así que el límite es el modelo que lee el espectro. DreaMS es un transformer **preentrenado sin
etiquetas** sobre millones de espectros públicos de GNPS/MassIVE (GeMS). La idea es sustituir el codificador de
FPNet (entrenado desde cero con nuestros 2.3 M espectros) por el de DreaMS y ajustarlo con nuestra receta (cabeza
de 6,929 bits + pérdida contrastiva de ventana), de modo que llegue "sabiendo" más espectros de los que tenemos.

## Premisas comprobadas (código del repo `pluskal-lab/DreaMS`, clonado 2026-10-02)

| Premisa | Estado | Evidencia |
|---|---|---|
| Licencia del código | OK | MIT (`LICENSE`) |
| Licencia de los pesos | OK | Zenodo 10997887, CC BY 4.0 (redistribuible con atribución) |
| `ssl_model.ckpt` (1.4 GB) libre de NIST | OK | `pre_train.sh`: solo `GeMS_A10.hdf5`, autosupervisado (picos enmascarados + orden de retención) |
| `embedding_model.ckpt` (1.2 GB) libre de NIST | **NO — descalifica** | `train.py`: datos contrastivos `nist20_clean_MoNA_contrastive...`; no se puede usar |
| Arquitectura | conocida | 7 capas, 8 cabezas, d = 1024 (980 Fourier + 44 pico), ~116 M parámetros (~5x FPNet) |
| Entrada | límite | 60 picos en el preentreno (100 en sus ajustes finos); `DataFormatA`: **solo carga +1, precursor ≤ 1000 m/z** |
| Cobertura de nuestros datos | parcial | store de train: 25.2 % de espectros en negativo (timsTOF: 23.1 %); precursor > 1000: 0.9 % (timsTOF: 0.0 %) |
| Dependencias | fricción | `torch==2.2.1`, `pytorch-lightning==2.0.8`, `numpy==1.25`, Python 3.11; habría que vendorizar el modelo (MIT) como hicimos con MIST |

## Ganancia esperada (con prueba) — débil

- Artículo DreaMS (Nat. Biotechnol. 2025): ajustado para huellas Morgan, **"rinde a la par" de MIST** en
  recuperación sobre el benchmark de MIST. No lo supera.
- Nuestra experiencia: MIST (pesos publicados, no entrenados con nuestros datos) dio LB 0.279 frente a 0.317.
  No es una comparación justa (sin ajuste a nuestros datos), pero no hay ningún dato que diga que la familia
  MIST/DreaMS gana a nuestra FPNet en productos naturales timsTOF.
- A favor: el preentreno ve muchos más espectros (y de más instrumentos) que nuestro train; es la única vía que
  usa datos sin estructura. En contra: GeMS no está centrado en productos naturales ni en timsTOF (no verificado
  qué proporción de instrumentos tiene), y el preentreno ignora el modo negativo (un cuarto de nuestros datos).
- Estimación honesta: entre 0 y +0.03 en report A, con mucha incertidumbre. No hay base para esperar ≥ +0.02.

## Diseño propuesto si se aprueba (2 pasos, el primero sin cuota de Kaggle)

1. **Piloto local (GPU del portátil, 0 h de Kaggle, ~1 día de trabajo + una noche de cómputo):** vendorizar el
   codificador DreaMS, cargar `ssl_model.ckpt` con carga segura (solo pesos), cabeza de 6,929 bits + pérdida
   contrastiva. Entrenar **DreaMS-ajustado vs FPNet desde cero con el mismo subconjunto** (p. ej. 300 k espectros
   positivos, mismo número de pasos), y comparar en report A (solo moléculas positivas, vista simple).
   Regla pre-registrada: pasa al paso 2 solo si DreaMS ≥ FPNet + 0.02 en report A con IC > 0.
2. **Entrenamiento completo en Kaggle (~10-17 h GPU estimadas, más de media cuota semanal):** solo con positivo;
   el negativo sigue con FPNet. Juicio igual que v2: report A mezcla ≥ +0.02 con IC > 0 antes de enviar.

## Coste

- Trabajo: ~1 día (vendorizar + carga + adaptar entrenamiento e inferencia) antes del primer número.
- GPU: piloto local gratis; completo en Kaggle 10-17 h (estimado: ~5x parámetros de FPNet a 100 picos; sin medir).
- Envío: 116 M parámetros por espectro; el kernel de envío (hoy en CPU, ~20 min) probablemente necesitaría GPU.

## Recomendación

No es la siguiente prioridad. La evidencia de ganancia es débil (empata con MIST en su propio artículo), el
coste es alto y deja fuera un cuarto de los datos. Orden sugerido: esperar al resultado de FPNet v2 (hoy).
- Si v2 gana con claridad: la línea "arquitectura/receta" tiene recorrido y DreaMS es un candidato razonable
  para después, empezando por el piloto local.
- Si v2 no gana: las diferencias de Özer en FPNet no explican su ventaja; la distancia está en otra parte
  (ranker con 160 features + PubChem), y DreaMS tampoco atacaría eso.
