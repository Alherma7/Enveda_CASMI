"""Writes notebooks/19_pubchem_join.ipynb (sheet docs/research/2026-10-08-pubchem-join-premise-sheet.md).
Read-only: it reads data/processed/pubchem_join/posthoc/ written by `scripts/pubchem_join_posthoc.py`. Refuses to
overwrite a notebook whose findings are already filled in."""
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
# 19 — Candidatos de PubChem: ¿puestos fijos o competir por puntuación?

Parte de las moléculas del test no está en nuestra lista de candidatos (el "pool", 727.000 estructuras) pero sí en
PubChem (90 millones). Hoy solo pueden entrar por cinco puestos reservados, así que una molécula recuperada vale como
mucho 1/5. La alternativa es dejar que las mejores de PubChem compitan con las del pool, ordenadas todas por el
ranker. Este cuaderno compara las dos formas. No calcula nada pesado: lee las tablas que dejó
`scripts/pubchem_join_posthoc.py`.

**Vocabulario mínimo:**

- **Pool**: nuestra lista de candidatos (train + COCONUT).
- **Solo-PubChem**: estructuras de PubChem con la masa adecuada que no están en el pool.
- **Red de huellas (FPNet)**: la red que, a partir del espectro, predice rasgos de la estructura. Es la que elige
  qué estructuras de PubChem se ofrecen, porque es lo único que se puede calcular sobre millones de ellas.
- **Ranker**: el modelo que ordena los candidatos con todas las señales. Aquí puntúa cada molécula con las copias
  que no la vieron al entrenar.
- **Referencia**: el orden de hoy sin PubChem, z(ranker) + 0.25 · z(ISDB).
- **Puestos fijos** (`slots`): lo que hace hoy el kernel; las 5 mejores de solo-PubChem ocupan los puestos 5, 10,
  15, 20 y 25.
- **Competir** (`compete`): las 50 mejores de solo-PubChem entran como candidatos normales.
- **Competir con condición** (`compete_0.7`): competir solo si la mejor coincidencia de librería del grupo es menor
  que 0.7; si no, puestos fijos. **Es el diseño que decide.** 0.5 y 0.8 se informan sin decidir.
- **Coste**: la correcta ya estaba en el pool y ahora tiene más rivales.
- **Beneficio**: la correcta solo está en PubChem. Se simula: se supone que no está en el pool, no tiene espectro
  de ISDB, y solo se ofrece si la red de huellas la deja entre las 5 (puestos fijos) o las 50 (competir) mejores.
- **A2 / A1 / B2**: report A como Clase 2 y como Clase 1 (250 productos naturales de Enveda), report B como
  Clase 2 (500 moléculas de librerías públicas); 5 sorteos de espectros.
- **f**: parte del test que está fuera del pool y dentro de PubChem. No la conocemos.

**En qué se apoya:** un notebook público (+0.011 en su LB con un envío, dentro del ruido) y medidas propias (los
puestos fijos dieron 0.000 en el LB). Ningún artículo.

**Lectura fijada antes de ejecutar** (hoja): la premisa pasa si el efecto neto de `compete_0.7` supera al de los
puestos fijos con f = 10 %, en report A y en report B, y la Clase 1 de report A no baja más de 0.005.
**Predicción:** coste en Clase 2 entre −0.02 y −0.06; beneficio por molécula recuperada entre 0.15 y 0.30; punto de
equilibrio entre el 5 y el 15 %.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
PJ = ROOT / "data" / "processed" / "pubchem_join" / "posthoc"
pd.set_option("display.width", 200)
grupos = pd.read_parquet(PJ / "groups.parquet")
resumen = pd.read_csv(PJ / "summary.csv")
neto = pd.read_csv(PJ / "net.csv")
DISENOS = ["slots", "compete", "compete_0.5", "compete_0.7", "compete_0.8"]
""")

md("""
## 1. ¿Llega la correcta a ofrecerse?

**Qué analizamos:** en qué puesto deja la red de huellas a la correcta entre las estructuras de solo-PubChem, en los
grupos de Clase 2.

**Qué hallazgo buscamos:** cuántas veces queda entre las 5 primeras (única forma de entrar con puestos fijos) y
cuántas entre las 50 (competir). Es el techo del beneficio: lo que no se ofrece no se puede acertar.
""")

code("""
c2 = grupos[grupos["slice"].isin(["A2", "B2"])]
puesto = c2["truth_pubchem_rank"]
tabla = pd.DataFrame({"grupos": c2.groupby("slice").size(),
                      "primera": (puesto == 1).groupby(c2["slice"]).mean(),
                      "entre las 5": (puesto <= 5).groupby(c2["slice"]).mean(),
                      "entre las 50": (puesto <= 50).groupby(c2["slice"]).mean(),
                      "solo-PubChem por grupo (mediana)": c2.groupby("slice")["n_extra"].median(),
                      "candidatos del pool (mediana)": c2.groupby("slice")["n_base"].median()})
print(tabla.round(3).to_string())
""")

findings()

md("""
## 2. Coste: la correcta ya estaba en el pool

**Qué analizamos:** el acierto (MRR) de cada diseño menos el de la referencia sin PubChem, por molécula, con su
intervalo. Primero todos los grupos y después solo aquellos donde la mejor coincidencia de librería es menor que 0.7.

**Qué hallazgo buscamos:** cuánto pierde "competir" frente a los puestos fijos, si el ranker defiende a la correcta
mejor que la fórmula antigua (que perdía la mitad del acierto), y si la condición de librería protege a la Clase 1.
""")

code("""
coste = resumen[resumen["reading"] == "truth in the pool"]
for nombre in ["A2", "A1", "B2", "A2, best library match < 0.7", "A1, best library match < 0.7", "B2, best library match < 0.7"]:
    parte = coste[coste["slice"] == nombre].set_index("arm").reindex(DISENOS)
    if parte["n"].notna().any():
        print(f"{nombre}: {int(parte['n'].dropna().iloc[0])} moléculas, referencia {parte['base_mrr'].dropna().iloc[0]:.3f}")
        print(parte[["mean", "ci_low", "ci_high"]].rename(columns={"mean": "diseño - referencia"}).round(4).to_string(), "\\n")
""")

findings()

md("""
## 3. Beneficio: la correcta solo está en PubChem

**Qué analizamos:** el acierto medio de una correcta que se supone fuera del pool, con cada diseño. Sin PubChem
sería 0.

**Qué hallazgo buscamos:** cuánto más vale una molécula recuperada compitiendo que en un puesto fijo. Aviso que ya
constaba en la hoja: se simula con moléculas de COCONUT; las que de verdad solo están en PubChem pueden ser más
difíciles (el foro habla de una exageración de hasta 3 veces).
""")

code("""
beneficio = resumen[resumen["reading"] == "truth only in PubChem"]
for nombre in ["A2", "B2"]:
    parte = beneficio[beneficio["slice"] == nombre].set_index("arm").reindex(DISENOS)
    print(f"{nombre}: acierto medio de una correcta que solo está en PubChem")
    print(parte[["mean", "ci_low", "ci_high"]].round(4).to_string(), "\\n")
ofrecida = c2[c2["truth_pubchem_rank"] <= 50]
print("Cuando llega a ofrecerse (entre las 50), con 'compete':")
print(pd.DataFrame({"acierto medio": ofrecida.groupby("slice")["ben_compete"].mean(),
                    "primera": (ofrecida["ben_compete"] == 1).groupby(ofrecida["slice"]).mean(),
                    "fuera de las 25": (ofrecida["ben_compete"] == 0).groupby(ofrecida["slice"]).mean()}).round(3).to_string())
""")

findings()

md("""
## 4. Efecto neto y punto de equilibrio

**Qué analizamos:** neto = 0.17 · (cambio en Clase 1) + 0.40 · (cambio en Clase 2) + f · (beneficio), frente a la
referencia sin PubChem, para f = 5, 10 y 20 %. Report B no tiene Clase 1 y usa la de report A. `minus_slots` es la
diferencia con los puestos fijos, con su intervalo. El punto de equilibrio es la f a partir de la cual el diseño gana
a los puestos fijos.

**Qué hallazgo buscamos:** si `compete_0.7` supera a los puestos fijos con f = 10 % en las dos cohortes (la regla), y
dónde queda el punto de equilibrio frente a lo que creemos de f (no medible en local).
""")

code("""
cols = {"arm": "diseño", "net": "neto", "class1_part": "Clase 1", "class2_part": "Clase 2", "outside_part": "fuera del pool",
        "minus_slots": "menos puestos fijos", "ci_low": "ci_low", "ci_high": "ci_high"}
for cohorte in ["report A", "report B"]:
    for f in [0.05, 0.10, 0.20]:
        parte = neto[(neto["cohort"] == cohorte) & (neto["f"] == f)]
        print(f"{cohorte}, f = {f:.0%}")
        print(parte[list(cols)].rename(columns=cols).round(4).to_string(index=False), "\\n")
print("Punto de equilibrio (f a partir de la cual gana a los puestos fijos; vacío = nunca):")
print(neto[neto["arm"] != "slots"].drop_duplicates(["cohort", "arm"]).pivot(index="arm", columns="cohort", values="break_even_f").round(3).to_string())

decide = neto[(neto["arm"] == "compete_0.7") & (neto["f"] == 0.10)].set_index("cohort")
a1 = resumen[(resumen["slice"] == "A1") & (resumen["arm"] == "compete_0.7") & (resumen["reading"] == "truth in the pool")]["mean"].iloc[0]
regla1 = bool((decide["minus_slots"] > 0).all())
print(f"\\nRegla 1 (compete_0.7 gana a los puestos fijos con f = 10 % en A y en B): {'SÍ' if regla1 else 'NO'}")
print(f"Regla 2 (Clase 1 de report A >= -0.005 frente a la referencia): {a1:+.4f} -> {'SÍ' if a1 >= -0.005 else 'NO'}")
print(f"La premisa {'PASA' if regla1 and a1 >= -0.005 else 'NO PASA'}")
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "19_pubchem_join.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
