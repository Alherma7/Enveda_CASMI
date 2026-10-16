# FRIGID para la Clase 3: notas previas a una hoja de experimento (2026-10-16)

No es una hoja: sirve para decidir si merece la pena escribir una. Fuentes: README de github.com/coleygroup/FRIGID,
registro Zenodo 19685145, resumen del artículo (ICML 2026 / PMLR v306, Bohde et al.). Leídos mediante resúmenes de
página; no he descargado ni ejecutado nada.

## Qué es

Genera estructuras nuevas a partir del espectro (de novo). MIST predice un fingerprint a partir del espectro; un
modelo de lenguaje por difusión (secuencias SAFE, preentrenado con cientos de millones de estructuras sin etiquetar)
escribe moléculas condicionado por ese fingerprint y por la **fórmula química**. Opcionalmente, un bucle de
refinamiento usa ICEBERG para simular el espectro de cada candidato, marcar fragmentos que no cuadran y regenerar
esas partes (10 rondas por defecto).

## Cifras publicadas (README; "Acc" sin definir en el README, en el artículo es acierto exacto)

| Modelo | NPLIB1 Top-1 | NPLIB1 Top-10 | MassSpecGym Top-1 | MassSpecGym Top-10 |
|---|---|---|---|---|
| DiffMS | 8.34 % | 15.44 % | 2.30 % | 4.25 % |
| FRIGID-base | 19.80 % | 24.41 % | 16.09 % | 18.19 % |
| FRIGID (con refinamiento) | 25.03 % | 33.37 % | 18.29 % | 22.00 % |

Todo con la **fórmula conocida**. Velocidad: 6.58 s por espectro en una NVIDIA 6000 Ada.

## Por qué podría importar

- Por la definición de la competición, la Clase 3 no está en PubChem, así que hoy puntuamos 0 en ella. Las
  estimaciones del foro la sitúan en el 24-52 % del test.
- Cuenta orientativa, no una predicción: si FRIGID acertara la estructura exacta entre las 25 primeras en el 5 % de
  la Clase 3 y esta fuera el 40 % del test, ganaríamos ~+0.01-0.02. Es más que cualquier pieza de ordenar que
  hayamos medido.

## Por qué las cifras publicadas probablemente sobreestiman nuestro caso

1. **Fórmula conocida.** En el test hay que deducirla del precursor y los fragmentos; un error de fórmula hunde el
   acierto exacto. Habría que medir con fórmula deducida.
2. **Instrumento distinto.** MassSpecGym es casi todo Orbitrap y [M+H]+; nuestro test es timsTOF y tiene 10 aductos.
3. **Moléculas realmente nuevas.** El decodificador aprende la química de las bases de datos públicas, y la Clase 3
   está por definición fuera de PubChem. Es razonable esperar que acierte menos con ella que con un benchmark.
4. **Solapamiento al validar.** MIST/FRIGID vieron MassSpecGym y NPLIB1 (GNPS), que se solapan con train.parquet.
   La validación local tendría que usar moléculas que no estén en MassSpecGym ni en NPLIB1 (enveda-180 sin
   espectros públicos), igual que la regla "unseen" del 2026-10-13.

## Coste y riesgos prácticos

- Checkpoints: un tar.gz de 2.8 GB (CC BY-NC 4.0, permitido por el organizador). El registro de Zenodo no dice con
  qué datos se entrenó cada checkpoint. **Hay que comprobar que el ICEBERG incluido no es la versión NIST** antes de
  usar el refinamiento. FRIGID-base (sin ICEBERG) evita la duda.
- Entorno: Python 3.10 + ms-pred fijado en e446eeb con un parche. Ya montamos ms-pred offline en Kaggle
  (`kaggle/iceberg_env_build`), algo reutilizable.
- Tiempo: 6.6 s por espectro en una GPU potente. En una T4 de Kaggle quizá sea 3-4 veces más lento; con ~400
  moléculas, del orden de 1-3 h de GPU por envío (estimación sin medir).
- Fórmula: hace falta un paso de deducción de fórmula (¿MIST-CF o el nuestro?) que hoy no tenemos como tal.

## Siguiente paso propuesto (si el usuario quiere seguir)

Premisa barata antes de invertir horas de GPU: con FRIGID-base y la fórmula **verdadera** sobre ~100 moléculas de
enveda-180 que no estén en MassSpecGym ni en NPLIB1, ¿qué fracción tiene la estructura exacta en el top-25? Si con
fórmula verdadera ya es ~0 %, la línea muere barata. Si es > 3-5 %, escribir la hoja completa (fórmula deducida,
fusión con nuestra lista, umbral). Coste: ~1 h de GPU en Kaggle + montaje del entorno.
