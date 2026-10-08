"""Writes notebooks/18_library_confusion.ipynb (sheet docs/research/2026-10-08-library-confusion-premise-sheet.md).
Read-only: it reads data/processed/libmatch/ written by `scripts/libmatch_premise.py`. Refuses to overwrite a notebook
whose findings are already filled in."""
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
# 18 — Confusión con la librería: ¿se puede saber si la mejor coincidencia es la correcta?

Cuando el espectro medido se parece al de una molécula de la librería hay dos casos: es **la misma molécula** medida
en otro aparato (Clase 1), o es un **isómero** (misma fórmula, otra estructura; Clase 2). Hoy no los separamos bien, y
acertar siempre valdría +0.079 en la Clase 1 y +0.068 en la Clase 2 de report A. Este cuaderno mira si comparar los
espectros pico a pico da información para decidirlo. No calcula nada pesado: lee las tablas que dejó
`scripts/libmatch_premise.py`.

**Vocabulario mínimo:**

- **Mejor candidato de librería**: el candidato cuyo espectro de referencia más se parece al espectro medido.
- **Parecido (`lib`)**: similitud de entropía entre el espectro medido y el de referencia, de 0 a 1. Es la señal
  que usamos hoy.
- **Zona 0.5–0.8**: el tramo de parecido donde los dos casos se solapan. Fuera de él casi no hay duda.
- **AUC**: probabilidad de que una coincidencia correcta reciba más puntuación que una falsa. 0.5 es azar, 1 es
  perfecto.
- **Variables actuales**: lo que el ranker ya sabe de ese candidato (parecido, huella, fragmentación, análogos…).
- **Variables pico a pico**: parte de la intensidad de cada espectro que el otro explica, cuántos de los 5 picos
  mayores coinciden, el mayor pico sin pareja, lo mismo con fragmentos pesados, coseno, energía de colisión.
- **Recuento de material de referencia**: cuántos espectros y cuántas librerías tiene el candidato. No es evidencia
  del espectro: es una pista de lo documentada que está la molécula.
- **Report A**: 250 productos naturales de Enveda medidos en el aparato del test, tratados como Clase 1 y como
  Clase 2; 5 sorteos de espectros.

**En qué se apoya:** solo medida propia (el techo y el solapamiento). Ningún artículo ni notebook público trata
este problema.

**Lectura fijada antes de ejecutar** (hoja): la premisa pasa si el AUC en la zona 0.5–0.8 sube al menos +0.03 con
intervalo por encima de 0 al añadir las variables nuevas. **Predicción:** entre +0.01 y +0.04.
""")

code("""
import json
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
LM = ROOT / "data" / "processed" / "libmatch"
pd.set_option("display.width", 200)
resumen = json.loads((LM / "summary.json").read_text())
grupos = pd.read_parquet(LM / "groups.parquet")
otras = pd.read_csv(LM / "refcount_transfer.csv")
""")

md("""
## 1. El resultado que decide, y de dónde sale

**Qué analizamos:** el AUC en la zona 0.5–0.8 con las variables actuales, y al añadir (a) todas las nuevas, (b) solo
las de comparación pico a pico, (c) solo el recuento de material de referencia.

**Qué hallazgo buscamos:** si la subida supera +0.03 con intervalo por encima de 0, y sobre todo **cuál de los dos
grupos de variables la produce**. La pregunta era si hay información en los espectros; el recuento no lo es.
""")

code("""
z = resumen["zone"]
print(f"Zona 0.5-0.8: {z['n']} grupos; la mejor coincidencia es la correcta en el {z['y_rate']:.0%}")
print(f"AUC solo con el parecido: {z['auc_lib']:.3f}   con las variables actuales: {z['auc_base']:.3f}\\n")
filas = {"todas las nuevas": resumen["zone"], "solo pico a pico": resumen["zone_spectral"], "solo recuento": resumen["zone_counts"]}
tabla = pd.DataFrame({k: {"AUC": v["auc_new"], "diferencia": v["diff"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]} for k, v in filas.items()}).T
print(tabla.round(3).to_string())
print(f"\\nRegla (>= +0.03 con intervalo > 0): todas las nuevas {'PASA' if resumen['passes'] else 'NO PASA'}; "
      f"solo pico a pico {'PASA' if resumen['passes_spectral_only'] else 'NO PASA'}")
""")

findings()

md("""
## 2. Las variables pico a pico, una a una

**Qué analizamos:** el AUC de cada variable nueva por separado, en todos los grupos y en la zona 0.5–0.8.

**Qué hallazgo buscamos:** si alguna comparación de espectros separa mejor que el parecido que ya usamos (0.61 en la
zona). Un AUC por debajo de 0.5 significa que la variable va al revés; lo que importa es lo lejos que queda de 0.5.
""")

code("""
una = pd.DataFrame(resumen["single_feature_auc"]).T.rename(columns={"auc": "AUC todos", "auc_zone": "AUC zona"})
una["lejos de 0.5 (zona)"] = (una["AUC zona"] - 0.5).abs()
print(una.sort_values("lejos de 0.5 (zona)", ascending=False).round(3).to_string())
""")

findings()

md("""
## 3. El recuento de material de referencia: ¿señal o particularidad de report A?

**Qué analizamos:** cuántos espectros y librerías tiene el mejor candidato cuando es el correcto y cuando es falso,
en report A. Y la misma comparación en otras dos cohortes (moléculas de librerías públicas), donde no hace falta
ningún espectro para calcularlo.

**Qué hallazgo buscamos:** si el efecto existe fuera de report A. Las 250 moléculas de report A son productos
naturales muy medidos; si el recuento solo separa ahí, es una propiedad de esas moléculas y no algo que podamos
esperar en el test.
""")

code("""
print("Report A, mediana por caso (y = 1: el mejor candidato de librería es el correcto):")
print(grupos.groupby(["slice", "y"])[["n_ref", "n_ref_libs"]].median().rename(columns={"n_ref": "espectros de referencia", "n_ref_libs": "librerías"}).to_string())
print("\\nEfecto del recuento por cohorte:")
cols = {"cohort": "cohorte", "median_libs_right": "librerías, correcto", "median_libs_wrong": "librerías, falso",
        "auc_n_ref_libs": "AUC recuento", "zone_auc_n_ref_libs": "AUC recuento, zona", "zone_auc_lib": "AUC parecido, zona"}
print(otras[list(cols)].rename(columns=cols).round(3).to_string(index=False))
""")

findings()

md("""
## 4. Cuánto se ganaría actuando con cada decisión

**Qué analizamos:** el acierto de report A si, según cada clasificador, se pone primero al mejor candidato de
librería o se le quita de la lista. `rr` es la referencia actual; `rr_oracle`, decidir siempre bien.

**Qué hallazgo buscamos:** cuánto del techo se alcanza con cada grupo de variables. Es una cifra optimista: los
clasificadores se entrenan y se miden en report A, con mitad de casos de Clase 1 y mitad de Clase 2.
""")

code("""
nombres = {"rr": "referencia", "rr_base": "variables actuales", "rr_spectral": "+ pico a pico", "rr_counts": "+ recuento",
           "rr_new": "+ todas", "rr_oracle": "oráculo"}
print(pd.DataFrame(resumen["acting"]).T[list(nombres)].rename(columns=nombres).round(3).to_string())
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "18_library_confusion.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
