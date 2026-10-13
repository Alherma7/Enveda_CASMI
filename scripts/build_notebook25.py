"""Writes notebooks/25_learned_comparator.ipynb (sheet docs/research/2026-10-13-learned-comparator-premise-sheet.md).
Read-only: it reads data/processed/comparator/ written by `scripts/comparator_premise.py`. Refuses to overwrite a
notebook whose findings are already filled in."""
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
# 25 — Un comparador aprendido: ¿distingue "la misma molécula" de "una parecida"?

El diagnóstico del cuaderno 24 dejó una pared: el orden se pierde cuando el espectro medido se parece mucho al
espectro de librería de **otra** molécula, y ninguna de nuestras señales distingue eso de "es la misma molécula".
Este cuaderno prueba la única vía que quedaba sin medir: un modelo ya entrenado para comparar dos espectros
(MS2DeepScore). No calcula nada pesado: lee las tablas que dejó `scripts/comparator_premise.py`.

**Vocabulario mínimo:**

- **Mejor candidato de librería**: de todos los candidatos de una molécula, el que tiene un espectro publicado más
  parecido al medido. La pregunta es siempre la misma: ¿es la molécula correcta, o una parecida?
- **Coincidencia de librería**: nuestro parecido actual entre dos espectros (cuenta picos que coinciden), de 0 a 1.
- **Comparador (MS2DeepScore)**: modelo publicado que recibe dos espectros y predice cuánto se parecen las
  estructuras de las dos moléculas, de 0 a 1. Entrenado con más de 500.000 espectros de librerías públicas.
- **Zona dudosa**: moléculas cuya mejor coincidencia de librería está entre 0,5 y 0,8. Por debajo casi nunca es la
  correcta y por encima casi siempre; aquí es donde hace falta ayuda.
- **Acierto (AUC)**: de 0,5 (tirar una moneda) a 1 (separa perfecto) al distinguir "correcta" de "parecida".
- **Dos jueces.** *Report A*: los productos naturales de siempre, como Clase 1 y como Clase 2; puede salir inflado
  porque el modelo se entrenó con los espectros públicos de esas moléculas. *Aparato del test*: los casos "es la
  misma" salen de la Clase 1 del aparato del test, y los casos "es una parecida" de la cohorte E (497 moléculas que
  no están en ninguna librería pública: el modelo no pudo verlas, como pasa con la Clase 2 del test).

**En qué se apoya:** artículo revisado del modelo (mejor que las medidas clásicas prediciendo parecido estructural,
con un error de ~0,15); medida propia del 10-08 (la comparación pico a pico hecha a mano no añadió nada).

**Aviso sobre cómo se ejecutó.** La primera ejecución pasó los espectros al modelo sin limpiar y dio "no pasa". Una
auditoría independiente encontró que la documentación del modelo exige limpiarlos antes (quitar el ruido por debajo
del 0,1 % y los picos junto al precursor): los espectros de timsTOF tienen cientos de picos de ruido que ahogan al
modelo. Las tablas que lee este cuaderno son las de la ejecución corregida; el resumen de la primera está en
`data/processed/comparator/raw_run/summary.json` y se muestra al lado.

**Aviso posterior (mismo día), que manda sobre lo que muestran las celdas.** Una segunda revisión encontró que la
mejora que se ve aquí en report A se explica casi entera por cuántos espectros de referencia tiene el candidato (la
molécula correcta tiene 146 de mediana; una parecida, 15–29), porque las puntuaciones del comparador son un máximo
sobre esas referencias. Añadiendo ese recuento a la base, el comparador aporta +0,002 [−0,013, +0,015], no +0,071.
Y las cifras de la sección 3 ("cuánto cambia el orden") no cobran nada por bajar a la correcta, así que no son
alcanzables. El comparador queda como **no demostrado** y no se sigue. Detalle en la hoja, sección "Tercera lectura".

**Lectura fijada antes de medir** (hoja): el acierto en la zona dudosa debe subir al menos +0,03, con el intervalo
por encima de 0, **en los dos jueces**. **Predicción:** report A entre 0,00 y +0,04; aparato del test entre −0,01 y
+0,03; una posibilidad entre cinco de pasar.
""")

code("""
import json
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
DIR = ROOT / "data" / "processed" / "comparator"
pd.set_option("display.width", 200)
resumen = json.loads((DIR / "summary.json").read_text())
primera = json.loads((DIR / "raw_run" / "summary.json").read_text())
tabla = pd.read_parquet(DIR / "features.parquet")
zona = tabla[(tabla["lib_max"] >= 0.5) & (tabla["lib_max"] < 0.8)]
NOMBRES = {"A1": "report A, Clase 1", "A2": "report A, Clase 2", "T1": "aparato del test, Clase 1", "E2": "cohorte E (no vistas)"}
""")

md("""
## 1. Qué puntuación da el comparador a cada caso

**Qué analizamos:** en la zona dudosa, la puntuación típica del comparador y la de nuestra coincidencia de librería
cuando el mejor candidato de librería es la molécula correcta y cuando es una parecida.

**Qué hallazgo buscamos:** si el comparador separa los dos casos (puntuación claramente más alta para la correcta)
más de lo que ya separa la coincidencia de librería.
""")

code("""
print("Grupos por corte y parte en la que el mejor candidato de librería es la correcta:")
print(pd.DataFrame(resumen["groups_by_slice"]).T.rename(index=NOMBRES, columns={"size": "grupos", "mean": "es la correcta"})
      .to_string(float_format=lambda v: f"{v:.2f}"))
medianas = zona.groupby(["slice", "y"])[["ms_max", "ms_min_query", "lib_max"]].median()
medianas.index = [f"{NOMBRES[s]}: {'correcta' if y else 'parecida'}" for s, y in medianas.index]
medianas.columns = ["comparador (máximo)", "comparador (peor espectro medido)", "coincidencia de librería"]
print("\\nZona dudosa, medianas:")
print(medianas.to_string(float_format=lambda v: f"{v:.3f}"))
""")

findings()

md("""
## 2. Los dos jueces

**Qué analizamos:** el acierto en la zona dudosa de la decisión "¿es la correcta?", con lo que ya tenemos y
añadiendo las puntuaciones del comparador. En report A la base son todas las variables actuales; en el aparato del
test, solo la coincidencia de librería (las demás difieren ahí por cómo se construyeron los datos). Se muestra
también el acierto de cada puntuación por sí sola.

**Qué hallazgo buscamos:** una subida ≥ +0,03 con el intervalo por encima de 0 en los dos jueces.
""")

code("""
for juez in resumen["judges"]:
    z = juez["zone"]
    print(f"{juez['judge']}: {juez['groups']:,} grupos, {juez['molecules']:,} moléculas")
    print(f"  zona dudosa ({z['n']} grupos, {z['y_rate']:.0%} correctas): base {z['auc_base']:.3f} -> con el comparador "
          f"{z['auc_new']:.3f}; diferencia {z['diff']:+.4f} [{z['ci_low']:+.4f}, {z['ci_high']:+.4f}] -> "
          f"{'PASA' if juez['passes'] else 'NO pasa'}")
    solo = pd.DataFrame(juez["single_feature_auc"]).T.loc[["lib_max", "ms_max", "ms_min_query"], "auc_zone"]
    solo.index = ["coincidencia de librería", "comparador (máximo)", "comparador (peor espectro medido)"]
    print("  acierto de cada puntuación por sí sola en la zona:", solo.round(3).to_dict())
    print("  composición de la zona:", {NOMBRES[k]: (v["size"], round(v["mean"], 2)) for k, v in juez["by_slice_in_zone"].items()},
          "| casos de 'parecida' en la zona:", juez["zone_wrong"], "\\n")
print("Premisa (deben pasar report A y el aparato del test):", "PASA" if resumen["passes"] else "NO PASA")
print("\\nPrimera ejecución, sin limpiar los espectros (errónea):")
for juez in primera["judges"][:2]:
    z = juez["zone"]
    print(f"  {juez['judge']}: {z['auc_base']:.3f} -> {z['auc_new']:.3f}; diferencia {z['diff']:+.4f} [{z['ci_low']:+.4f}, {z['ci_high']:+.4f}]")
""")

findings()

md("""
## 3. Cuánto cambia el orden

**Qué analizamos:** en report A, qué pasa con el acierto final (MRR@25) si se actúa sobre la decisión: poner primero
al mejor candidato de librería cuando el clasificador dice que es el correcto, y bajarlo si dice que no. Con las
variables actuales, con el comparador añadido, y con un oráculo que acierta siempre.

**Qué hallazgo buscamos:** cuánto de la mejora en la decisión llega al orden. Aviso: el clasificador se ajusta y se
mide en el propio report A, así que estas cifras son optimistas.
""")

code("""
actuar = resumen["judges"][0]["acting"]
filas = {}
for corte, a in actuar.items():
    filas[NOMBRES[corte]] = {"acierto de la referencia": f"{a['reference_mrr']:.3f}",
                             "con las variables actuales": f"{a['base']['mean']:+.4f}",
                             "con el comparador": f"{a['new']['mean']:+.4f}",
                             "oráculo": f"{a['oracle']['mean']:+.4f}",
                             "comparador menos actuales": f"{a['new_minus_base']['mean']:+.4f} [{a['new_minus_base']['ci_low']:+.4f}, {a['new_minus_base']['ci_high']:+.4f}]"}
print(pd.DataFrame(filas).T.to_string())
""")

findings()

md("""
## 4. Qué significa para el proyecto

_(pendiente de ejecución)_
""")

notebook = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks" / "25_learned_comparator.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
