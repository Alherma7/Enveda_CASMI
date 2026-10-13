"""Writes notebooks/24_ranker_loss_anatomy.ipynb. Read-only: it reads data/processed/ranker_gfi/anatomy/ written by
`scripts/ranker_loss_anatomy.py`. Refuses to overwrite a notebook whose findings are already filled in."""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def findings():
    md("**Qué hallazgo hemos encontrado:** _(pendiente de ejecución)_\n\n**Qué significa para el proyecto:** _(pendiente)_")


md("""
# 24 — Dónde pierde el ranker: quién le gana a la respuesta correcta y por qué

La dirección acordada el 2026-10-13 es mejorar el ranker. Antes de proponer ningún experimento, este cuaderno mira
con tablas que ya existen dónde pierde exactamente la referencia (kernel v35, 0,359 en el LB). No entrena nada ni
usa GPU: lee lo que dejó `scripts/ranker_loss_anatomy.py`.

**Vocabulario mínimo:**

- **Referencia**: el orden actual de los candidatos de cada molécula = ranker + ISDB con peso 0,25.
- **La correcta / el ganador**: la estructura verdadera, y el candidato que la referencia pone primero cuando no es
  ella.
- **Familias de señales** que usa el ranker:
  - *librería*: cuánto se parece el espectro medido al espectro publicado de ese candidato;
  - *análogos*: si el espectro se parece al de moléculas conocidas de estructura parecida a ese candidato;
  - *red de huellas*: nuestro modelo que predice rasgos de la estructura a partir del espectro;
  - *fragmentos*: cuánta intensidad del espectro explican los trozos del candidato;
  - *fórmula a mano*: la combinación manual que usábamos antes del ranker.
- **Clase 1 / Clase 2**: la molécula tiene espectros publicados / no los tiene. En local, report A se mide de las dos
  formas (A1 y A2) y report B solo como Clase 2 (B2). En la Clase 2 la correcta nunca tiene coincidencia de librería,
  porque sus espectros están escondidos; en el test real pasa lo mismo.
- **Ventaja del ganador**: cuánto más alta es su puntuación que la de la correcta. Se reparte entre familias con las
  contribuciones del propio modelo (cada molécula la puntúan modelos que no la vieron).
- **Margen**: esa ventaja medida en desviaciones típicas de las puntuaciones de la molécula. Menos de 0,25 es casi
  un empate.

**En qué se apoya:** solo en medida propia. Amplía la anatomía del 2026-10-08
(`docs/research/2026-10-08-improvement-map.md`), que contaba qué señales preferían a la correcta; aquí se mira qué
usó de verdad el modelo.

**Por qué importa el segundo puesto:** los envíos de diagnóstico del 10-12 dicen que en el LB hay unas 11 moléculas
de 130 con la correcta en segundo lugar. Es el tramo más grande que un mejor orden puede arreglar.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
DIR = ROOT / "data" / "processed" / "ranker_gfi" / "anatomy"
pd.set_option("display.width", 220)
tramos, senales, margenes, reparto, regimenes = (pd.read_csv(DIR / f"{n}.csv") for n in
                                                 ("buckets", "signals", "margins", "attribution", "regimes"))
pesos, oraculo, regla, cuantiles = (pd.read_csv(DIR / f"{n}.csv") for n in ("weights", "oracle", "router", "max_lib_quantiles"))
CORTES = ["A2 (class 2)", "A1 (class 1)", "B2 (class 2)"]
""")

md("""
## 1. Dónde está la pérdida

**Qué analizamos:** el acierto fuera de pliegue del ranker y de la fórmula en cada régimen de entrenamiento; y, en
report A y B, qué parte de la pérdida corresponde a cada puesto de la correcta y a cada nivel de la mejor
coincidencia de librería de la molécula.

**Qué hallazgo buscamos:** en qué clase y en qué tipo de molécula se concentra lo que queda por ganar.
""")

code("""
print("Acierto fuera de pliegue por régimen (class1_tims = Clase 1 en el aparato del test):")
print(regimenes.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
for nombre, titulo in (("rank of the truth", "Puesto de la correcta"),
                       ("best library match of the group", "Mejor coincidencia de librería de la molécula")):
    t = tramos[tramos["cut"] == nombre]
    print(f"\\n{titulo}: parte de los grupos / parte de la pérdida")
    tabla = pd.DataFrame({c: t[t["slice"] == c].set_index("bucket").apply(
        lambda r: f"{r['groups']:.0%} / {r['share_of_loss']:.0%}", axis=1) for c in CORTES})
    print(tabla.to_string())
""")

findings()

md("""
## 2. Quién le gana a la correcta, y por cuánto

**Qué analizamos:** en los grupos donde la correcta queda 2.ª, 3.ª–5.ª o 6.ª–25.ª: con qué frecuencia la correcta
supera al ganador en cada señal por separado, con qué frecuencia el ganador tiene una coincidencia de librería
≥ 0,5, y el margen del ganador.

**Qué hallazgo buscamos:** si las derrotas son por poco (casi empates) o por mucho, y si alguna señal ya "sabía" la
respuesta.
""")

code("""
s = senales.set_index(["slice", "rank"])
filas = ["truth beats winner|fingerprint net", "truth beats winner|analogs", "truth beats winner|fragments",
         "truth beats winner|ISDB", "truth is the best in some own signal", "no own signal prefers the truth",
         "winner has a library hit >= 0.5"]
nombres = ["la correcta supera al ganador en la red de huellas", "... en análogos", "... en fragmentos", "... en ISDB",
           "la correcta es la mejor de todos en alguna señal", "ninguna señal prefiere a la correcta",
           "el ganador tiene coincidencia de librería >= 0,5"]
tabla = s[filas].T
tabla.index = nombres
print(tabla.map(lambda v: f"{v:.0%}").to_string())
print("\\nMargen del ganador (desviaciones típicas):")
m = margenes.set_index(["slice", "rank"])[["groups", "q25", "q50", "q75", "below_0.25_sd", "below_0.5_sd"]]
m.columns = ["grupos", "cuartil 25", "mediana", "cuartil 75", "menos de 0,25", "menos de 0,5"]
print(m.to_string(float_format=lambda v: f"{v:.2f}"))
""")

findings()

md("""
## 3. Qué familia de señales le da la ventaja al ganador

**Qué analizamos:** la ventaja media del ganador sobre la correcta, repartida entre familias con las contribuciones
del propio ranker. Un número positivo significa que esa familia empuja al ganador por delante; uno negativo, que
empuja a la correcta.

**Qué hallazgo buscamos:** si el ranker se equivoca siempre por la misma razón o por razones distintas en cada
clase.
""")

code("""
r = reparto.set_index(["slice", "rank"])
r.columns = ["grupos", "ventaja total", "librería", "análogos", "red de huellas", "fragmentos", "fórmula a mano", "masa y contexto"]
print(r.to_string(float_format=lambda v: f"{v:+.2f}"))
print("\\nParte de la ventaja que pone la librería cuando la correcta queda segunda:")
segunda = r.xs("2", level="rank")
print((segunda["librería"] / segunda["ventaja total"]).map(lambda v: f"{v:.0%}").to_string())
""")

findings()

md("""
## 4. Cuánto valdría saber la clase, y si una regla sencilla la adivina

**Qué analizamos:** el mismo ranker se entrenó en su día dando a la Clase 1 distintas partes del peso (0,26, 0,5,
0,65, 0,8 y 0,9; la referencia usa 0,8). Con esas tablas guardadas se mira (a) cómo cambia el acierto de cada clase
con ese peso, (b) cuánto se ganaría si a cada molécula la ordenara el ranker que mejor va a su clase (el de 0,26
para la Clase 2 y el de 0,9 para la Clase 1): un oráculo, porque en el test no sabemos la clase, y (c) si se puede
elegir con una regla simple: "si la mejor coincidencia de librería de la molécula es menor que un umbral, usa el
ranker de Clase 2".

**Qué hallazgo buscamos:** el tamaño del premio (b) y si (c) lo alcanza o hace falta un detector de clase mejor.
""")

code("""
print("Acierto fuera de pliegue según la parte del peso que se da a la Clase 1:")
print(pesos.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\\nOráculo (cada clase con su mejor ranker) menos la receta actual (0,8):")
print(oraculo.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print("\\nRegla por umbral de librería, en report A (menos la receta actual):")
print(regla.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print("\\nMejor coincidencia de librería de la molécula, cuantiles:")
print(cuantiles.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
""")

findings()

md("""
## 5. Qué significa para el proyecto

_(pendiente de ejecución)_
""")

notebook = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks" / "24_ranker_loss_anatomy.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
