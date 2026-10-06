"""Writes notebooks/15_isdb_with_ranker.ipynb (second-engine sheet docs/research/2026-10-06-second-engine-inventory-sheet.md,
section "ISDB con el ranker", step 1). Read-only: it reads data/processed/ranker_gfi/posthoc/ written by
`scripts/isdb_ranker_posthoc.py`. Refuses to overwrite a notebook whose findings are already filled in."""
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
# 15 — ISDB con el ranker, paso 1: ¿suma algo la librería simulada a la salida del ranker?

La referencia actual (kernel v31, 0.340 en el LB) ordena los candidatos con el **ranker** y no usa **ISDB**. Este
cuaderno mira qué pasa en report A si a la puntuación del ranker se le suma la señal de ISDB, **sin reentrenar
nada**. No calcula nada pesado: lee las tablas que dejó `scripts/isdb_ranker_posthoc.py`.

**Vocabulario mínimo:**

- **ISDB**: espectros **simulados** por ordenador (programa CFM-ID) para unos 149.000 productos naturales. Para cada
  candidato que tiene espectro simulado se mide cuánto se parece al espectro real que nos dan.
- **Cómo se suma**: orden = z(puntuación del ranker) + a · z(parecido ISDB). "z" significa que cada señal se pone en
  la misma escala dentro de los candidatos de una molécula (media 0, desviación 1). Un candidato **sin** espectro
  simulado recibe 0, que es la media de los que sí lo tienen.
- **a**: el peso de ISDB. **a = 0.5 es el que decide** (el valor de la receta pública); 0.25 y 1.0 se muestran solo
  para ver la forma. No se elige el mejor.
- **Report A**: 250 productos naturales de Enveda medidos en el mismo tipo de aparato que el test. **A1** = tratados
  como Clase 1 (tienen espectro de referencia), **A2** = como Clase 2 (no lo tienen; hay que elegir entre isómeros).
- **Acierto**: recíproco del puesto de la molécula correcta (1 = primera, 0.5 = segunda, 0 = fuera de las 25).
- **Diferencia**: ranker con ISDB menos ranker solo, sobre las mismas moléculas. Intervalo de confianza al 95 %.
- Las puntuaciones del ranker son las de la validación por turnos: cada molécula está puntuada por modelos que no
  la vieron.

**En qué se apoya:** medición propia (ISDB dio +0.013 en el LB a la fórmula; report A había previsto +0.036, o sea
acierta el signo y exagera unas 3 veces) y la receta de un notebook público. Ningún artículo.

**Lectura fijada antes de ejecutar** (hoja): en local solo se mira si hace daño: A1 ≥ −0.005 con a = 0.5. La
ganancia local no decide; decide el LB (≥ 0.340 se adopta, ≥ 0.346 mejora demostrada, ≤ 0.334 daño).
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
POST = ROOT / "data" / "processed" / "ranker_gfi" / "posthoc"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")
resumen = pd.read_csv(POST / "summary.csv")
grupos = pd.read_parquet(POST / "groups.parquet")
NOMBRES = {"class2_report_a": "A2 (class 2)", "class1_report_a": "A1 (class 1)"}
""")

md("""
## 1. Comprobación y resultado principal

**Qué analizamos:** primero, que las tablas reconstruidas son las mismas que usó el ranker: la diferencia ranker −
fórmula debe repetir lo ya registrado (A2 +0.088, A1 −0.002). Después, la diferencia "ranker con ISDB − ranker
solo" para los tres pesos.

**Qué hallazgo buscamos:** con a = 0.5, que A1 no baje de −0.005 (la condición fijada) y ver si A2 sube con
intervalo por encima de 0.
""")

code("""
control = resumen[resumen["arm"] == "ranker"].set_index("slice")[["mean", "ci_low", "ci_high", "n"]]
print("Comprobación, ranker - fórmula (esperado: A2 +0.088, A1 -0.002):")
print(control.to_string())
principal = resumen[resumen["slice"].isin(NOMBRES.values()) & (resumen["arm"] != "ranker")]
tabla = principal.assign(a=principal["arm"].str.replace("isdb_", "")).set_index(["slice", "a"])
print("\\nRanker con ISDB - ranker solo:")
print(tabla[["mean", "ci_low", "ci_high", "n", "base_mrr"]].to_string())
a1 = tabla.loc[("A1 (class 1)", "0.5")]
print(f"\\nCondición local (a = 0.5, A1 >= -0.005): {a1['mean']:+.4f} -> {'CUMPLE' if a1['mean'] >= -0.005 else 'NO CUMPLE'}")
""")

findings()

md("""
## 2. De dónde sale la ganancia: moléculas con y sin espectro simulado

**Qué analizamos:** la misma diferencia separando los casos en los que la molécula correcta **tiene** espectro
simulado en ISDB de los que **no**. Y qué parte de las correctas y de los candidatos está en ISDB.

**Qué hallazgo buscamos:** si ISDB ayuda cuando la correcta está cubierta y perjudica cuando no, la ganancia neta
depende de cuántas moléculas del test oculto estén en ISDB, un dato que no conocemos. En report B (otras librerías)
la cobertura medida fue del 42 %, frente al ~78 % de report A.
""")

code("""
cob = grupos.groupby("regime").agg(correcta_en_ISDB=("truth_covered", "mean"), candidatos_en_ISDB=("candidates_covered", "mean"))
cob.index = [NOMBRES[i] for i in cob.index]
print(cob.to_string(float_format=lambda v: f"{v:.1%}"))
medio = resumen[resumen["arm"] == "isdb_0.5"].set_index("slice")[["mean", "ci_low", "ci_high", "n"]]
print("\\na = 0.5, ranker con ISDB - ranker solo:")
print(medio.to_string())
for nombre in NOMBRES.values():
    con = medio.loc[f"{nombre}, truth has an ISDB spectrum", "mean"]
    sin = medio.loc[f"{nombre}, truth without ISDB spectrum", "mean"]
    equilibrio = -sin / (con - sin)
    print(f"\\n{nombre}: gana {con:+.3f} con la correcta cubierta y pierde {sin:+.3f} sin cubrir -> "
          f"la ganancia neta es 0 si solo el {equilibrio:.0%} de las correctas está en ISDB")
    for cobertura in (0.42, 0.60, 0.78):
        print(f"   con cobertura {cobertura:.0%}: {cobertura * con + (1 - cobertura) * sin:+.3f}")
""")

findings()

md("""
## 3. Molécula a molécula (a = 0.5)

**Qué analizamos:** para cada molécula (media de sus 5 sorteos), si el ranker con ISDB acierta más, igual o menos
que el ranker solo.

**Qué hallazgo buscamos:** si la ganancia viene de muchas moléculas que suben un poco o de unas pocas que suben
mucho, y cuántas empeoran.
""")

code("""
for regimen, nombre in NOMBRES.items():
    m = grupos[grupos["regime"] == regimen].groupby("molecule")[["formula", "ranker", "isdb_0.5"]].mean()
    dif = m["isdb_0.5"] - m["ranker"]
    print(f"{nombre}: {len(m)} moléculas; acierto medio fórmula {m['formula'].mean():.3f}, ranker {m['ranker'].mean():.3f}, "
          f"ranker con ISDB {m['isdb_0.5'].mean():.3f}")
    print(f"   con ISDB gana en {(dif > 0.01).sum()} ({(dif > 0.01).mean():.0%}), empata en {(dif.abs() <= 0.01).sum()} "
          f"({(dif.abs() <= 0.01).mean():.0%}), pierde en {(dif < -0.01).sum()} ({(dif < -0.01).mean():.0%})")
    print(f"   ganancia media de las que suben {dif[dif > 0.01].mean():+.3f}; pérdida media de las que bajan {dif[dif < -0.01].mean():+.3f}")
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "15_isdb_with_ranker.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
