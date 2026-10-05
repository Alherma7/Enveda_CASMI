"""Writes notebooks/11_combination.ipynb (recovery notebook, decision log section 1, 2026-10-04). Read-only: it reads
the tables that `scripts/combination_rules.py --cohort A|B --save` wrote to data/processed/bench/ (experiment sheet
docs/research/2026-10-02-combination-experiment-sheet.md, "Resultado"). Refuses to overwrite a notebook whose findings
are already filled in."""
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
# 11 — ¿Perdemos puntos por cómo combinamos las señales? (2 y 3 de octubre)

Tras el fallo de FPNet v2 quedó una sospecha: quizá las señales que tenemos ya saben más de lo que la fórmula final
aprovecha, y bastaría con combinarlas mejor. Este cuaderno **no calcula nada nuevo**: lee las tablas que dejó
`scripts/combination_rules.py` y ordena lo que se midió esos dos días. Tarda segundos en ejecutarse.

**Vocabulario mínimo:**

- **Candidatos**: para cada espectro del test tenemos una lista de moléculas posibles (las que pesan lo mismo). El
  trabajo es ordenarlas; puntúa que la correcta quede arriba (MRR@25: 1 si va 1.ª, 0.5 si va 2.ª, … 0 fuera de las 25).
- **Las cuatro señales** que puntúan a cada candidato:
  - **librería**: parecido del espectro medido con un espectro real ya publicado de ese candidato;
  - **análogos**: parecido con espectros reales de moléculas *parecidas* al candidato;
  - **FPNet**: nuestra red, que lee el espectro y dice cuánto encaja cada candidato;
  - **ISDB**: parecido con el espectro *simulado* por ordenador del candidato.
- **La fórmula**: puntuación = librería + **w**·análogos + **v**·FPNet + **u**·ISDB, con w = 16, v = 4, u = 8. Además,
  la **compuerta**: si un candidato tiene parecido de librería ≥ 0.8, pasa por delante de todos.
- **Report A**: 250 productos naturales medidos por Enveda (lo más parecido al test). **A2** = tratados como moléculas
  sin espectro conocido (Clase 2), **A1** = con espectro conocido (Clase 1), **mezcla** = 83 % A2 + 17 % A1.
  **Report B**: 483 moléculas de librerías públicas, como segunda opinión (solo Clase 2).
- **Delta e IC**: diferencia frente a la fórmula de referencia sobre las mismas moléculas, con su intervalo de
  confianza del 95 %. Si el intervalo incluye el 0, no sabemos si el cambio ayuda.
- **Regla fijada antes de mirar**: un cambio solo se envía si report A mezcla ≥ +0.02 con IC > 0 **y** report B > 0
  con IC > 0.
""")

md("""
## 1. Qué aporta cada señal: sola y al quitarla

**Qué analizamos:** la puntuación de la fórmula completa, la de cada señal usada sola, y la de la fórmula al quitarle
una señal, en report A (Clase 2 y Clase 1) y en report B.

**Qué hallazgo buscamos:** si alguna señal sola iguala a la fórmula (entonces sobraría el resto) y cuánto se pierde
al quitar cada una (eso mide lo que aporta de verdad, descontando lo que ya dan las demás).
""")
code("""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
BENCH = ROOT / "data/processed/bench"
pd.set_option("display.width", 200)


def load(kind):
    return {c: pd.read_csv(BENCH / f"combination_{kind}_{c}.csv") for c in "AB"}


names = {"ref": "fórmula completa", "lib only": "solo librería", "analog only": "solo análogos",
         "fpnet only": "solo FPNet", "isdb only": "solo ISDB", "no analog": "fórmula sin análogos",
         "no fpnet": "fórmula sin FPNet", "no isdb": "fórmula sin ISDB"}
terms = load("terms")
t = terms["A"].set_index("rule")[["A2", "A1"]].join(terms["B"].set_index("rule")[["B2"]]).rename(index=names).rename_axis(None)
t.columns = ["report A, Clase 2", "report A, Clase 1", "report B"]
print(t.round(4).to_string())
print("\\ncambio al quitar cada señal (fórmula sin ella − fórmula completa):")
print((t.loc[[n for n in t.index if n.startswith("fórmula sin")]] - t.loc["fórmula completa"]).round(4).to_string())

fig, ax = plt.subplots(figsize=(9, 3.8))
pos = np.arange(len(t))
for k, col in enumerate(t.columns):
    ax.bar(pos + (k - 1) * 0.27, t[col], width=0.27, label=col)
ax.set_xticks(pos, t.index, rotation=30, ha="right")
ax.set_ylabel("MRR@25")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
""")
findings()

md("""
## 2. Cuando la respuesta correcta no queda primera, ¿qué señal le da la victoria al candidato equivocado?

**Qué analizamos:** los casos de Clase 2 en que gana un candidato equivocado. Para cada uno, qué término de la
fórmula aporta más a la ventaja del ganador sobre la respuesta correcta (o si ganó por la compuerta de librería). Y
en qué porcentaje de esos casos FPNet, o los análogos, preferían por su cuenta a la respuesta correcta.

**Qué hallazgo buscamos:** si la fórmula **tapa** a una señal que acierta (esa señal preferiría a la correcta en la
mayoría de los fallos; se arreglaría combinando mejor) o si las señales **mismas** apuntan al candidato equivocado
(no hay nada que combinar mejor: faltan señales).
""")
code("""
decider = {"fpnet": "FPNet", "analog": "análogos", "gate (lib>=0.8)": "compuerta de librería",
           "lib": "librería (sin compuerta)", "isdb": "ISDB"}
blame = load("blame")
counts = pd.DataFrame({f"report {c}": blame[c]["decider"].map(decider).value_counts() for c in "AB"})
counts.loc["total de fallos"] = counts.sum()
print(counts.astype(int).to_string())
print("\\n% de los fallos por cada causa:")
print((100 * counts.iloc[:-1] / counts.iloc[-1]).round(1).to_string())
prefer = pd.DataFrame({f"report {c}": {"FPNet prefería la correcta": 100 * blame[c]["fp_prefers_truth"].mean(),
                                       "los análogos preferían la correcta": 100 * blame[c]["analog_prefers_truth"].mean()}
                       for c in "AB"})
print("\\n% de los fallos (sin contar la compuerta) en que la señal, por sí sola, ponía a la correcta por delante del ganador:")
print(prefer.round(1).to_string())

share = (100 * counts.iloc[:-1] / counts.iloc[-1]).sort_values("report A")
fig, ax = plt.subplots(figsize=(7, 3))
pos = np.arange(len(share))
ax.barh(pos - 0.2, share["report A"], height=0.4, label="report A")
ax.barh(pos + 0.2, share["report B"], height=0.4, label="report B")
ax.set_yticks(pos, share.index)
ax.set_xlabel("% de los fallos de Clase 2")
ax.legend()
plt.tight_layout()
plt.show()
""")
findings()

md("""
## 3. El techo con trampa: elegir el mejor peso para cada molécula

**Qué analizamos:** cuánto subiría la puntuación si, para cada molécula, pudiéramos elegir el mejor valor de **un**
peso (v, w o u) sabiendo la respuesta. Nadie puede hacerlo en el test: es un techo, no una predicción.

**Qué hallazgo buscamos:** si el techo es menor de +0.02 la línea se cerraba sin más. Si es mayor, solo dice que el
orden **se mueve** al tocar los pesos; falta ver si alguna regla que no conozca la respuesta captura parte
(apartado 4).
""")
code("""
weight = {"v": "v (FPNet)", "w": "w (análogos)", "u": "u (ISDB)"}
oracle = load("oracle")
o = oracle["A"].set_index("weight")[["A2", "A1", "mixed"]].join(oracle["B"].set_index("weight")[["B2"]]).rename(index=weight)
o.columns = ["report A, Clase 2", "report A, Clase 1", "report A, mezcla", "report B"]
print("ganancia máxima eligiendo el mejor peso por molécula (con la respuesta a la vista):")
print(o.round(4).to_string())
rules = load("rules")
single = rules["A"][rules["A"]["rule"].str.match(r"^[vwu]=")].set_index("rule")[["mixed", "ci_low", "ci_high"]]
print("\\nlo mismo SIN trampa: un único valor del peso para todas las moléculas (report A, mezcla, delta frente a la referencia):")
print(single.round(4).to_string())
""")
findings()

md("""
## 4. Reglas de combinación que no conocen la respuesta

**Qué analizamos:** cinco familias de reglas, cada una con 1 parámetro, frente a la fórmula de referencia, en report A
y en report B:

- **peso de FPNet según su dispersión**: fiarse más de FPNet cuando separa mucho a los candidatos;
- **peso de FPNet según su margen**: fiarse más cuando su 1.º destaca mucho sobre su 2.º;
- **peso de análogos según el mejor análogo** (y su inversa: menos FPNet cuando hay un análogo muy bueno);
- **análogos estandarizados**: poner los análogos en la misma escala que FPNet;
- **fusión por puestos**: sumar posiciones (1.º, 2.º, …) en vez de puntuaciones.

**Qué hallazgo buscamos:** alguna regla en el cuadrante de arriba a la derecha del gráfico: gana en A **y** en B, con
los dos IC por encima de 0. Una regla que gana en una cohorte y pierde en la otra está ajustándose al ruido.
""")
code("""
family = [("v*sd", "FPNet según su dispersión"), ("v*gap", "FPNet según su margen"), ("w*sim", "análogos según el mejor análogo"),
          ("v/sim", "menos FPNet si hay buen análogo"), ("z(analog)", "análogos estandarizados"), ("rrf", "fusión por puestos")]
a = rules["A"].set_index("rule")
b = rules["B"].set_index("rule")
tab = a[["A2", "A1", "mixed", "ci_low", "ci_high"]].add_prefix("A_").join(b[["mixed", "ci_low", "ci_high"]].add_prefix("B_"))
tab = tab[~tab.index.str.match(r"^[vwu]=")]
tab.insert(0, "familia", [next(name for key, name in family if r.startswith(key)) for r in tab.index])
tab["pasa_la_regla"] = (tab["A_mixed"] >= 0.02) & (tab["A_ci_low"] > 0) & (tab["B_ci_low"] > 0)
print(tab.round(4).to_string())
print(f"\\nreglas probadas: {len(tab)}; pasan la regla fijada: {int(tab['pasa_la_regla'].sum())}")
print(f"ganan en A con IC > 0: {int((tab['A_ci_low'] > 0).sum())}; ganan en B con IC > 0: {int((tab['B_ci_low'] > 0).sum())}; "
      f"pierden en alguna cohorte con IC < 0: {int(((tab['A_ci_high'] < 0) | (tab['B_ci_high'] < 0)).sum())}")

fig, ax = plt.subplots(figsize=(6.5, 5))
for key, name in family:
    g = tab[tab["familia"] == name]
    ax.errorbar(g["A_mixed"], g["B_mixed"], xerr=[g["A_mixed"] - g["A_ci_low"], g["A_ci_high"] - g["A_mixed"]],
                yerr=[g["B_mixed"] - g["B_ci_low"], g["B_ci_high"] - g["B_mixed"]], fmt="o", capsize=2, lw=0.8, label=name)
ax.axhline(0, color="0.3", lw=0.8)
ax.axvline(0, color="0.3", lw=0.8)
ax.axvline(0.02, color="0.6", lw=0.8, ls="--")
ax.set_xlabel("delta en report A, mezcla (discontinua = listón +0.02)")
ax.set_ylabel("delta en report B")
ax.legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.show()
""")
findings()

md("""
## 5. Lo único que parecía sostenerse: más peso a ISDB. Rejilla de 45 combinaciones y sonda en el LB

**Qué analizamos:** las 45 combinaciones de v ∈ {2, 3, 4}, w ∈ {16, 24, 32}, u ∈ {8, 12, 16, 24, 32} frente a la
referencia (4, 16, 8), en report A y en report B. De ahí salió la sonda que se envió: v = 4, w = 24, u = 16.

**Qué hallazgo buscamos:** si la ganancia depende de un peso de forma ordenada (creíble) o de una casilla suelta
(azar); cuántas combinaciones pasan la regla habiendo mirado 44 además de la referencia; y si la mejor combinación de A es también buena en
B. Al final, qué dijo el LB.
""")
code("""
grid = load("grid")
g = grid["A"].set_index(["v", "w", "u"])[["A2", "A1", "mixed", "ci_low", "ci_high"]].add_prefix("A_").join(
    grid["B"].set_index(["v", "w", "u"])[["mixed", "ci_low", "ci_high"]].add_prefix("B_"))
g["pasa_la_regla"] = (g["A_mixed"] >= 0.02) & (g["A_ci_low"] > 0) & (g["B_ci_low"] > 0)
print("media del delta según el peso de ISDB (u), promediando sobre v y w:")
print(g.groupby("u")[["A_mixed", "B_mixed"]].mean().round(4).to_string())
print("\\nmedia según w (análogos):")
print(g.groupby("w")[["A_mixed", "B_mixed"]].mean().round(4).to_string())
print("\\nmedia según v (FPNet):")
print(g.groupby("v")[["A_mixed", "B_mixed"]].mean().round(4).to_string())
print(f"\\ncombinaciones probadas (sin contar la referencia): {len(g)}")
print(f"con A ≥ +0.02 e IC > 0: {int(((g['A_mixed'] >= 0.02) & (g['A_ci_low'] > 0)).sum())}; "
      f"con B IC > 0: {int((g['B_ci_low'] > 0).sum())}; pasan la regla (las dos cosas): {int(g['pasa_la_regla'].sum())}")
print("\\nlas que pasan la regla:")
print(g[g["pasa_la_regla"]].round(4).to_string())
best_a, best_b = (tuple(float(x) for x in g[c].idxmax()) for c in ("A_mixed", "B_mixed"))
print(f"\\nmejor de A {best_a}: A {g.loc[best_a, 'A_mixed']:+.4f}, B {g.loc[best_a, 'B_mixed']:+.4f} "
      f"(IC B [{g.loc[best_a, 'B_ci_low']:+.4f}, {g.loc[best_a, 'B_ci_high']:+.4f}])")
print(f"mejor de B {best_b}: A {g.loc[best_b, 'A_mixed']:+.4f}, B {g.loc[best_b, 'B_mixed']:+.4f}")
print(f"correlación entre el delta de A y el de B en las {len(g)} combinaciones: {g['A_mixed'].corr(g['B_mixed']):+.2f}")

probe = (4.0, 24.0, 16.0)
LB_REFERENCE, LB_PROBE, NOISE = 0.330, 0.327, 0.013  # envío del 2026-10-03 (kernel v25)
print(f"\\nsonda enviada {probe}: A {g.loc[probe, 'A_mixed']:+.4f} [{g.loc[probe, 'A_ci_low']:+.4f}, {g.loc[probe, 'A_ci_high']:+.4f}], "
      f"B {g.loc[probe, 'B_mixed']:+.4f} [{g.loc[probe, 'B_ci_low']:+.4f}, {g.loc[probe, 'B_ci_high']:+.4f}]")
print(f"LB: {LB_PROBE:.3f} frente a {LB_REFERENCE:.3f} de la referencia -> {LB_PROBE - LB_REFERENCE:+.3f} (ruido de un envío ±{NOISE})")

fig, ax = plt.subplots(figsize=(6.5, 5))
us = sorted(g.index.get_level_values("u").unique())
for u in us:
    part = g.xs(u, level="u")
    ax.scatter(part["A_mixed"], part["B_mixed"], label=f"u = {u:g}", s=28)
ax.scatter(*g.loc[probe, ["A_mixed", "B_mixed"]], s=160, facecolors="none", edgecolors="k", label="sonda enviada")
ax.axhline(0, color="0.3", lw=0.8)
ax.axvline(0, color="0.3", lw=0.8)
ax.axvline(0.02, color="0.6", lw=0.8, ls="--")
ax.set_xlabel("delta en report A, mezcla (discontinua = listón +0.02)")
ax.set_ylabel("delta en report B")
ax.set_title("44 combinaciones de pesos (más la referencia, en el origen), por peso de ISDB")
ax.legend(fontsize=7)
plt.tight_layout()
plt.show()
""")
findings()

md("""
## 6. Resumen: qué sabemos, qué es probable y qué no sabemos

_(pendiente: se rellena cuando estén los hallazgos de los apartados 1–5)_

Base de esta línea (artículo, notebook público o foro, o solo medida propia): _(pendiente)_
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "casmi2026", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks/11_combination.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has findings filled in; delete it first if you really want to rebuild it")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
