# Hoja de experimento: FRIGID sobre productos naturales que MIST no vio (2026-10-21)

Sigue a `2026-10-21-mist-np-unseen-premise-sheet.md` (pasó: huella de MIST 0,70 frente a 0,20 del ciego en 20
productos naturales timsTOF no vistos). Aprobado preparar la hoja por el usuario ("vale"). Regla de proceso: umbral
fijado antes de ver datos; revisión independiente antes de ejecutar; máximo 2 fallos por línea (FRIGID lleva 1: el
0/97 del 17-10 en química sintética).

## Qué es, en llano

MIST ya "dibuja" bien qué piezas tienen estas moléculas. Ahora, la pregunta que importa para la Clase 3: con esa
huella y la fórmula, **¿construye FRIGID la molécula exacta entre sus 25 primeras propuestas?** Si sí, habría una vía
para acertar moléculas que no están en ninguna base. Si no, la línea se cierra.

## Paso A: modelo de longitudes (CPU, sin GPU)

FRIGID necesita un modelo pequeño que, a partir de la fórmula, estime cuántos "tokens" tendrá la molécula. No viene en
el paquete; el 17-10 se usó un reparto uniforme de 20 a 99 y por eso solo el 7 % de lo generado cuadraba con la
fórmula y cada espectro tardaba ~300 s (el artículo: ~7 s). El repositorio trae cómo entrenarlo
(`token_models/`, NGBoost sobre el recuento de elementos).

- **Datos:** las estructuras del fold `train` de MassSpecGym (`MassSpecGym.tsv`); validación en `val`. Ninguna de
  las 20 moléculas de la prueba está en `train` (por construcción de la hoja anterior).
- **Modelo:** el de `token_models/token_utils.py` (SAFE → tokens con el tokenizador de FRIGID; variables = recuento de
  14 elementos), NGBoost con una configuración fija razonable en lugar de las 1.024 pruebas de Optuna.
- **Dónde:** kernel de CPU nuevo `alherma7/casmi2026-frigid-np-setup` (`kaggle/frigid_np_setup/`, con internet), que
  guarda `token_model.joblib` + `token_model_features.json` + `token_model_versions.json`.
- **Control:** error absoluto medio en `val` y fracción de lo generado que cuadra con la fórmula en la prueba de 3
  espectros del paso B (debe subir claramente del 7 %).

## Paso B: generación (GPU)

- **Moléculas:** (1) **decisión:** las 20 de report A no vistas por MIST con espectro [M+H]+, el de más picos, la
  misma entrada que se midió; (2) **control de la tubería:** 10 al azar (semilla 0) de las 190 vistas por MIST con
  [M+H]+ (MIST 0,72 de media; las 20: 0,70).
- **Modelo:** FRIGID-base (`DLM.ckpt` + `mist_msg.pt`), configuración MSG, fórmula verdadera, sin ICEBERG,
  `--formula-matches 30`, `--token-model` del paso A. Kernel de GPU nuevo `alherma7/casmi2026-frigid-np-run`
  (`kaggle/frigid_np/`), dataset privado nuevo `alherma7/casmi2026-frigid-np` (`scripts/frigid_np_inputs.py`).
- **Medida:** estructura exacta por la identidad de la métrica (InChIKey14 sin estereo y tautómero canónico) en
  top-1/10/25, RR@25, Tanimoto de la mejor propuesta; tiempo por espectro.

## Regla (fijada antes de medir)

- **Parada de tubería:** si en los 10 controles (MIST 0,72 de media) hay menos de 2 en el top-25, la medida no vale:
  se para y se investiga antes de leer las 20 (no cuenta como fallo).
- **Pasa** si ≥ 3 de las 20 tienen la estructura exacta en el top-25 (15 %). Siguiente paso: hoja de viabilidad en el
  envío (tiempo por espectro, a qué moléculas del test se aplica —las que no tienen buen candidato en librería ni en
  el pool—, cómo se insertan las propuestas en la lista, sonda del LB).
- **Falla** si < 3. Línea "generar la Clase 3 con FRIGID" cerrada (fallo 2 de 2).
- **Predicción:** 2–6 de 20. Base: el artículo da 18 % de top-10 en MassSpecGym con fórmula conocida y una huella de
  MIST de 0,527 de media; aquí la huella es mejor (0,70) y los compuestos son comunes (a favor), pero es otro aparato
  y son solo 20.

**Sesgo conocido (a favor de FRIGID, se anota con el resultado):** son compuestos comunes con espectros en otras
bibliotecas; el generador se preentrenó con hasta 230 M estructuras y probablemente vio muchos. La Clase 3 del test,
por definición fuera de PubChem, no estará ahí. Un pase dice "la vía funciona en el mejor caso", no cuánto dará.

## Enmiendas tras la revisión independiente (2026-10-21, antes de subir nada)

- **Bloqueante, arreglado:** el modelo de longitudes se habría guardado con numpy 2 y leído con numpy 1.26 (el kernel
  de GPU instala `bionemo-moco`, que exige numpy < 2) → fallo al cargarlo ya con la GPU encendida. Ahora los dos
  kernels usan la misma línea de instalación, imprimen versiones, el de preparación las guarda y el de GPU carga y
  prueba el modelo nada más empezar.
- **Bloqueante, arreglado:** FRIGID fuerza el modo sin conexión de Hugging Face al importarse, así que el kernel de
  preparación no habría podido bajar el tokenizador; se fijan las tres variables a "0" antes.
- **Arreglado:** la ruta sin GPU ya no lee moléculas de decisión; los controles hacen de prueba de humo (se quitó la
  prueba de 3 aparte, que repetía espectros).
- **Anotado:** las 20 se generan en un solo bloque (si la sesión muere no queda nada de ellas; peor caso ~30 × 300 s ≈
  2,5 h, dentro del tope). Con `--formula-matches 30` cada molécula tiene unas 30 propuestas únicas, así que "top-25"
  es casi "la generó". La MAE del modelo de longitudes se mide en el mismo `val` de la parada temprana (algo
  optimista; solo diagnóstico).

## Coste

Paso A: CPU de Kaggle, sin cuota de GPU. Paso B: 30 espectros; con el modelo de longitudes, del orden de minutos por
espectro como mucho → ≤ 1 h de GPU; sin él (si el paso A fallara) ~5 min por espectro → ~2,5 h. Tope: los controles y las 20 van en
dos bloques; las 20 no empiezan pasadas las 3 h. Sin envíos a la competición. El push de cada kernel se pide al usuario con
su URL.
