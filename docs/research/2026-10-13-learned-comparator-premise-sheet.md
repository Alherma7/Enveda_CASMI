# Hoja de experimento: un comparador aprendido para la confusión con la librería (2026-10-13)

Línea "mejorar el ranker" (dirección del usuario, 2026-10-13). Es la vía A del mapa del 10-08, la única de ese mapa
que ataca la pared encontrada hoy y que sigue sin medir. Regla de proceso: hoja → script que guarda tablas →
notebook que ejecuta el usuario → decisión. **Estado: escrita antes de medir; pendiente del visto bueno del usuario
(instala un paquete en un entorno aparte y descarga un modelo de 115 MB).**

## La pregunta

Tres medidas de hoy acaban en el mismo sitio: el orden se pierde cuando el espectro medido se parece mucho al
espectro de librería de **otra** molécula, y ninguna de nuestras señales distingue ese caso de "es la misma
molécula". Recombinar lo que tenemos no da más (ISDB, simuladores, detector de clase).

**¿Aporta información nueva sobre esa coincidencia un modelo entrenado para comparar dos espectros?**

Nuestra comparación actual cuenta picos que coinciden. Un comparador aprendido (MS2DeepScore) recibe los dos
espectros y predice cuánto se parecen las **estructuras** de las dos moléculas. Si dos isómeros dan espectros
parecidos pero el modelo ha aprendido qué diferencias pequeñas delatan una estructura distinta, su predicción
separaría los dos casos.

## En qué se apoya (etiquetado)

| Evidencia | Fuente | Qué dice | Pega |
|---|---|---|---|
| MS2DeepScore | artículo revisado (Huber et al., J. Cheminformatics 2021); versión de dos polaridades, Nature Communications 2026 (leídos por resumen) | predice el parecido estructural mejor que las medidas clásicas; error típico ~0,15 sobre una escala de 0 a 1 | ese error es grande justo donde lo necesitamos: distinguir "idéntica" (1,0) de "muy parecida" (0,7–0,9). Ningún dato publicado sobre isómeros |
| Techo de acertar esta decisión | medida propia (10-08) | +0,079 en la Clase 1 y +0,068 en la Clase 2 de report A | oráculo, y report A exagera |
| Comparación pico a pico hecha a mano | medida propia (10-08, notebook 18) | no añade nada: +0,010 [−0,022, +0,042] de acierto en la zona dudosa | es el antecedente en contra: lo que un modelo vería tendría que ser algo que esas variables no ven |
| DreaMS como señal general | notebook público | un resultado nulo (−0,001) | no era para esta decisión |

Comprobado hoy:

- **El modelo:** `ms2deepscore_model.pt`, 115 MB, Zenodo 10.5281/zenodo.13897744, licencia CC BY 4.0; código
  Apache-2.0. Funciona en CPU y con Python 3.11.
- **Con qué se entrenó:** más de 500.000 espectros de GNPS, MoNA, MassBank y MSnLib. No menciona NIST.
- **Elegibilidad:** GNPS, MoNA y MassBank están permitidos por el organizador. **MSnLib no se le ha preguntado.**
  Solo importaría si esto pasa; para la medida local no hace falta.
- **Ya tenemos el andamiaje:** `scripts/libmatch_premise.py` (10-08) empareja cada espectro medido con los
  espectros de referencia del mejor candidato de librería. Solo hay que añadir la puntuación del modelo.

## La trampa de hoy, tratada antes de empezar

El modelo se entrenó con las librerías públicas, que es de donde salen nuestras moléculas de validación. En report A
como Clase 2 escondemos los espectros públicos de la molécula, pero **el modelo sí los vio**: puede "reconocer" la
molécula medida aunque nosotros la tratemos como nueva. En el test, una molécula de Clase 2 no la ha visto nadie.
Report A puede por tanto salir inflado, como nos pasó con GLACIER.

Por eso hace falta un segundo juez donde eso no ocurra, y existe en disco:

- **Casos "es la misma molécula":** la Clase 1 del aparato del test (`class1_tims`). Sus moléculas tienen espectros
  públicos y el modelo pudo verlos, igual que pasará con la Clase 1 del test.
- **Casos "es una parecida":** la cohorte E construida hoy (497 moléculas que solo existen en `enveda-180`). No
  están en ninguna librería pública, así que el modelo no las vio, igual que la Clase 2 del test.
- Los dos grupos son del mismo aparato y del mismo origen, así que la comparación no mezcla fuentes.

Límite conocido: son moléculas sintéticas, no productos naturales.

## Qué se hace

1. Entorno aparte en la carpeta temporal (no se toca el entorno del proyecto): instalar `ms2deepscore` y descargar
   el modelo.
2. Para cada grupo, puntuar con el modelo cada espectro medido contra los espectros de referencia del candidato con
   mejor coincidencia de librería; quedarse con el máximo y la media.
3. Medir si esa puntuación mejora la decisión "¿el mejor candidato de librería es la molécula correcta?".

## Lectura fijada antes de medir

La medida es el acierto (AUC) de esa decisión en la **zona dudosa** (mejor coincidencia de librería entre 0,5 y
0,8), comparando un clasificador con lo que ya tenemos frente al mismo con las puntuaciones del modelo añadidas.

| Juez | Base | Listón |
|---|---|---|
| Report A (A1 + A2), el mismo de 10-08 | 0,779 con las variables actuales | subir ≥ +0,03 con el intervalo por encima de 0 |
| Aparato del test (`class1_tims` frente a E) | solo la coincidencia de librería (las demás variables difieren ahí por construcción) | subir ≥ +0,03 con el intervalo por encima de 0 |

- **Pasa** solo si pasan los dos. Entonces: hoja para meterlo en el ranker (reconstruir tablas, ~4 h de CPU) y
  pregunta al organizador sobre MSnLib.
- **Si pasa report A y no el aparato del test:** se anota como inflado por lo que el modelo vio; no pasa.
- **Si no pasa:** el comparador preentrenado se cierra. Quedaría sin medir uno entrenado por nosotros, con todavía
  menos base.

El +0,03 es el mismo listón que se fijó el 10-08 para las variables hechas a mano; no se ha movido.

**Qué valdría, dicho antes.** El techo de acertar siempre esta decisión, llevado al LB, es del orden de +0,03
(Clase 1 16 % × 0,079 más Clase 2 en la lista ~35 % × 0,068). Un modelo real recogerá una parte. Como ayer: en el
mejor caso realista, una pieza de paquete.

**Predicción (antes de ejecutar).** Report A entre +0,00 y +0,04; aparato del test entre −0,01 y +0,03. Doy a
"pasa" una posibilidad entre cinco. Mi duda principal: el modelo acierta el parecido estructural con un error de
0,15 y aquí hay que distinguir 1,0 de 0,8.

## Coste

| Concepto | Estimación |
|---|---|
| GPU | 0 |
| Envíos | 0 |
| CPU local | minutos (unos miles de espectros por un modelo pequeño) |
| Instalación | un paquete en un entorno aparte; descarga de 115 MB |
| Trabajo | ampliar el script del 10-08 y notebook 25: unas 2–3 h mías |
| Tu parte | ejecutar el notebook 25 |

## Resultado

_(pendiente)_
