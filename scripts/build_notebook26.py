"""Writes notebooks/26_ranker_without_tims.ipynb (sheet docs/research/2026-10-13-ranker-without-tims-sheet.md).
Read-only: it reads data/processed/ranker_gfi/notims/summary.csv (`scripts/ranker_notims_compare.py`) and
data/processed/ranker_gfi/anatomy/weights.csv. Refuses to overwrite a notebook whose findings are already filled in."""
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
# 26 — ¿Ordena mejor el ranker si se entrena sin el grupo que no se parece al test?

El ranker se entrena con cinco grupos de moléculas. Uno de ellos, `class1_tims`, lleva casi la mitad del peso y
tiene un problema: nuestra red de huellas se entrenó con esos mismos espectros, así que ahí acierta casi sola. En el
test eso no puede pasar. Este cuaderno compara el ranker de la referencia con el mismo ranker entrenado sin ese
grupo. No entrena nada: lee las tablas que dejó `scripts/ranker_notims_compare.py`.

**Vocabulario mínimo:**

- **Clase 1 / Clase 2**: la molécula tiene espectros publicados / no los tiene.
- **`class1_tims`**: moléculas de Clase 1 cuyos espectros medidos vienen de `enveda-180`, la colección grande del
  aparato del test. La red de huellas entrenó con ellos (se decidió así en su día, a propósito).
- **`class1_np`**: Clase 1 de productos naturales de librerías públicas. **A1 / A2**: report A como Clase 1 y como
  Clase 2. **B2**: report B como Clase 2. **`class2`**: las 1.911 moléculas de Clase 2 de entrenamiento.
- **Peso de la Clase 1**: qué parte del peso total del entrenamiento se da a los grupos de Clase 1. La referencia usa
  0,8. Bajarlo mejora la Clase 2 y empeora la Clase 1: es un intercambio, no una mejora.
- **0,615 sin `class1_tims`**: el valor que deja entre la Clase 1 fiable y la Clase 2 la misma proporción que tienen
  hoy. Así lo único que cambia es que desaparece el grupo. **Es el que decide.**
- **Diferencia**: acierto (MRR@25) sin el grupo menos el de la referencia, fuera de pliegue, sobre las mismas
  moléculas. Intervalo de confianza al 95 %.

**En qué se apoya:** medida exploratoria de una revisión independiente (configuración ligera) y medidas propias de
los cuadernos 23 y 24. Ningún artículo.

**Lectura fijada antes de medir** (hoja): **pasa** si la Clase 2 de entrenamiento gana ≥ +0,005 con el intervalo por
encima de 0 y ni A1 ni `class1_np` bajan de −0,005. **Predicción:** Clase 2 entre +0,003 y +0,010; A2 entre +0,005 y
+0,020; A1 entre 0 y +0,020.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
BASE = ROOT / "data" / "processed" / "ranker_gfi"
pd.set_option("display.width", 200)
resumen = pd.read_csv(BASE / "notims" / "summary.csv")
pesos = pd.read_csv(BASE / "anatomy" / "weights.csv").set_index("regime")
ORDEN = ["class2", "B2 (class 2)", "A2 (class 2)", "class1_np", "A1 (class 1)"]
""")

md("""
## 1. El resultado que decide

**Qué analizamos:** la diferencia frente a la referencia al quitar el grupo, con peso 0,615, en la Clase 2 de
entrenamiento, en la Clase 1 de productos naturales y en los tres cortes de report A y B.

**Qué hallazgo buscamos:** Clase 2 ≥ +0,005 con el intervalo por encima de 0, sin que A1 ni `class1_np` bajen de
−0,005.
""")

code("""
decide = resumen[resumen["share"] == 0.615].set_index("cut").loc[ORDEN, ["mean", "ci_low", "ci_high", "n", "control_mrr"]]
decide.columns = ["diferencia", "límite inferior", "límite superior", "moléculas", "acierto de la referencia"]
print(decide.to_string(float_format=lambda v: f"{v:+.4f}" if abs(v) < 0.2 else f"{v:.3f}"))
c2, a1, np1 = decide.loc["class2"], decide.loc["A1 (class 1)"], decide.loc["class1_np"]
dano = a1["diferencia"] < -0.005 or np1["diferencia"] < -0.005
lectura = "FALLA" if dano else "PASA" if c2["diferencia"] >= 0.005 and c2["límite inferior"] > 0 else "ZONA GRIS"
print("\\nLectura por la regla:", lectura)
""")

findings()

md("""
## 2. ¿Es una mejora o solo otro punto del mismo intercambio?

**Qué analizamos:** mover el peso entre clases siempre cambia una clase por otra. Se compara lo que da quitar el
grupo (con tres pesos) con lo que da mover el peso **sin** quitarlo (las cifras del cuaderno 24: pesos 0,65 y 0,9
frente a 0,8).

**Qué hallazgo buscamos:** si quitar el grupo con 0,615 mejora la Clase 2 sin pagar en la Clase 1, cosa que mover
el peso no consigue. Si solo cambiara una por otra, no sería una mejora real.
""")

code("""
print("Quitando el grupo, diferencia frente a la referencia:")
forma = resumen.pivot(index="cut", columns="share", values="mean").loc[ORDEN]
forma.columns = [f"sin el grupo, peso {c}" for c in forma.columns]
print(forma.to_string(float_format=lambda v: f"{v:+.4f}"))
print("\\nSin quitarlo, moviendo solo el peso (cuaderno 24), diferencia frente a 0,8:")
mover = pd.DataFrame({f"con el grupo, peso {s}": pesos[f"share {s}"] - pesos["share 0.8"] for s in (0.65, 0.9)})
mover.index = mover.index.map({"class2": "class2", "class2_report_a": "A2 (sin ISDB)", "class1_np": "class1_np",
                               "class1_report_a": "A1 (sin ISDB)", "class1_tims": "class1_tims"})
print(mover.to_string(float_format=lambda v: f"{v:+.4f}"))
""")

findings()

md("""
## 3. Qué significa para el proyecto

_(pendiente de ejecución)_
""")

notebook = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks" / "26_ranker_without_tims.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
