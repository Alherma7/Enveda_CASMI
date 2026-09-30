"""Writes notebooks/08_bench.ipynb (isomer bench plan 2026-09-30, Task 3). Kept as a script so the code cells are
reviewable as plain Python; findings are filled in the notebook itself. Reads only data/processed/bench/*.csv
(written by scripts/backtest_bench.py)."""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def findings():
    md("**Qué hallazgo hemos encontrado:** _(pendiente de ejecución)_\n\n**Qué significa para el proyecto:** _(pendiente)_")


md(r"""
# 08 — Banco de isómeros: ¿podemos fiarnos de una validación local?

Hasta ahora el leaderboard (LB) decidía. Pero el LB público puntúa solo ~133 moléculas, así que las diferencias
pequeñas entre dos envíos pueden ser azar. El 5.º clasificado (hilo "Lessons from ~30 submissions") valida de otra
forma: **paneles de isómeros** (la molécula correcta + sus ~30 rivales con la misma fórmula mejor colocados), en
varias fuentes de consulta, y además la lista completa. Plan: `docs/superpowers/plans/2026-09-30-isomer-bench.md`.

**En sencillo:** casi todos nuestros errores son "elegimos una molécula con los mismos átomos pero unidos de otra
forma". Un panel mide solo esa decisión difícil, sin los candidatos fáciles que diluyen las diferencias.

**Cómo se usa este notebook:** comprobamos el banco contra envíos cuyo resultado en el LB **ya conocemos** (curva de
`v`, pesos públicos, rankers). La regla de decisión está escrita abajo **antes** de mirar los resultados. Si el banco
no acierta el signo de los envíos con diferencia clara en el LB, no lo usamos para juzgar el ranker sin compuerta.

**Nota de transparencia:** Claude ejecutó `scripts/backtest_bench.py` para comprobar que funciona, así que ya vio la
tabla de resultados antes de que ejecutes esto; la regla de la sección 4 es la del plan (commit anterior), sin cambios.
Tras una revisión independiente (Opus) el error típico del LB se calcula con **un solo sorteo** (el test es un sorteo;
la media de 5 sorteos lo subestimaba ~20 %) y se añadieron los pasos acumulados de `v` (0→1, 0→2, 0→4), que ya estaban
en las tablas del diagnóstico. La sección 5 recoge las tres pruebas posteriores, cada una con su criterio escrito antes
de ejecutarla (registro `.superpowers/sdd/2026-09-30-isomer-bench/progress.md`).
""")

md(r"""
## 1. Carga y tamaño de los paneles

**Qué analizamos:** los dos ficheros que escribe `scripts/backtest_bench.py`: `panel_sizes.csv` (cuántos grupos
molécula-sorteo hay por fuente y cuántos rivales de la misma fórmula tiene cada panel) y `backtest.csv` (una fila por
par de envíos × fuente × condición × tipo de medida).

**Qué hallazgo buscamos:** paneles con ~30 rivales (el tope) en la mayoría de fuentes, y un número de rivales sin tope
parecido a los 46 que publica el foro (NeckBeard). Fuentes con muy pocos grupos (mona+msdial) serán las más ruidosas.
""")

code(r"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
BENCH = ROOT / "data/processed/bench"
sizes = pd.read_csv(BENCH / "panel_sizes.csv")
bt = pd.read_csv(BENCH / "backtest.csv")
pd.set_option("display.width", 200)
print(sizes.to_string(index=False))
print(f"\n{len(bt)} filas en backtest.csv; pares: {sorted(bt['pair'].unique())}")
""")
findings()

md(r"""
## 2. Ruido real del LB

**Qué analizamos:** para cada par de envíos, la desviación típica de la diferencia de RR por molécula en el informe A
(moléculas tipo test, espectros timsTOF) dividida por √133 → error típico de la diferencia en el LB público
(`lb_se`). Tomamos el mayor entre la condición clase 2 (A2) y clase 1 (A1), por prudencia. Un par es **claro** si
|diferencia en el LB| > 2 × `lb_se`.

**Qué hallazgo buscamos:** el foro estima ~0.016. Si el nuestro es parecido, los cambios de ~0.014 que decidimos por
LB (R1+R2 frente a R1, v=4 frente a v=2) no se distinguían del azar. Cambios que tocan pocas moléculas deberían tener
`lb_se` menor.
""")

code(r"""
a = bt[(bt["slice"] == "timstof_np") & (bt["kind"] == "full")]
se = a.pivot_table(index="pair", columns="condition", values="lb_se")
se["lb_se"] = se.max(axis=1)
se["lb_delta"] = a.groupby("pair")["lb_delta"].first()
se["claro"] = se["lb_delta"].abs() > 2 * se["lb_se"]
print(se.round(4).sort_values("lb_se").to_string())
print(f"\nmediana lb_se = {se['lb_se'].median():.4f} (foro: ~0.016)")
""")
findings()

md(r"""
## 3. ¿Qué dice cada trozo del banco por separado?

**Qué analizamos:** para cada par y cada trozo (fuente × condición × lista completa / panel), si el signo de la
diferencia local coincide con el signo de la diferencia en el LB. Solo informativo: aquí vemos qué trozos engañan.

**Qué hallazgo buscamos:** que los trozos de clase 2 acierten el signo de los pares claros, y ver si la condición
clase 1 (A1) va en contra cuando sube el peso de FPNet (ya vimos que el arnés infravalora `v`).
""")

code(r"""
bt["acierta"] = np.sign(bt["mean"]) == np.sign(bt["lb_delta"])
table = bt.pivot_table(index=["pair", "lb_delta"], columns=["condition", "kind", "slice"], values="mean")
print(table.round(3).T.to_string())
print("\naciertos de signo por trozo (todos los pares):")
print(bt.groupby(["condition", "kind", "slice"])["acierta"].agg(["sum", "count"]).to_string())
""")
findings()

md(r"""
## 4. Regla del plan y decisión

**Qué analizamos:** la regla fijada en el plan antes de ver resultados, aplicada a cada par:
- pares con paneles en las 6 fuentes (`r1r2 v2->v4`): **+** si la media del panel clase 2 es > 0 en al menos 4 de
  las 6 fuentes **y** la media de la lista completa clase 1 (ponderada por nº de moléculas entre fuentes) es ≥ 0;
- pares solo con informe A (rankers): **+** si panel A2 > 0 **y** lista completa A1 ≥ 0;
- pares del diagnóstico (solo listas completas): **+** si A2 > 0 **y** A1 ≥ 0;
- en otro caso **−**.

**Qué hallazgo buscamos:** el banco se **acepta** como juez del ranker sin compuerta solo si su signo coincide con
el del LB en **todos** los pares claros de la sección 2. Si falla alguno, anotamos qué trozo engañó y paramos antes
del ranker.
""")

code(r"""
def pick(pair, condition, kind, slice_):
    r = bt[(bt["pair"] == pair) & (bt["condition"] == condition) & (bt["kind"] == kind) & (bt["slice"] == slice_)]
    return float(r["mean"].iloc[0]) if len(r) else np.nan


rows = []
for pair, lb in bt.groupby("pair")["lb_delta"].first().items():
    p = bt[bt["pair"] == pair]
    c2_panels = p[(p["condition"] == "class2") & (p["kind"] == "panel")]
    if c2_panels["slice"].nunique() >= 6:
        c1 = p[(p["condition"] == "class1") & (p["kind"] == "full")]
        c1_mean = float((c1["mean"] * c1["n"]).sum() / c1["n"].sum())
        plus = (c2_panels["mean"] > 0).sum() >= 4 and c1_mean >= 0
        why = f"paneles C2 > 0: {(c2_panels['mean'] > 0).sum()}/6; C1 completa {c1_mean:+.4f}"
    elif len(c2_panels):
        a2, a1 = pick(pair, "class2", "panel", "timstof_np"), pick(pair, "class1", "full", "timstof_np")
        plus, why = a2 > 0 and a1 >= 0, f"A2 panel {a2:+.4f}; A1 completa {a1:+.4f}"
    else:
        a2, a1 = pick(pair, "class2", "full", "timstof_np"), pick(pair, "class1", "full", "timstof_np")
        plus, why = a2 > 0 and a1 >= 0, f"A2 completa {a2:+.4f}; A1 completa {a1:+.4f}"
    rows.append({"pair": pair, "lb_delta": lb, "claro": bool(se.loc[pair, "claro"]) if pair in se.index else False,
                 "banco": "+" if plus else "-", "acierta": (1 if plus else -1) == np.sign(lb), "por qué": why})
decision = pd.DataFrame(rows).sort_values(["claro", "pair"], ascending=[False, True])
print(decision.to_string(index=False))
clear = decision[decision["claro"]]
print(f"\npares claros: {len(clear)}; aciertos: {int(clear['acierta'].sum())}")
print("BANCO ACEPTADO" if len(clear) and clear["acierta"].all() else "BANCO NO ACEPTADO: paramos antes del ranker")
""")
findings()

md(r"""
## 5. ¿Por qué report A sobrevalora los rankers? Tres pruebas

**Qué analizamos:** tres explicaciones de por qué los rankers entrenados ganan en report A (+0.05 a +0.07 en la mezcla
83 % clase 2 + 17 % clase 1) y pierden en el LB, cada una con su criterio escrito antes:
1. **Moléculas "demasiado conocidas":** report A partido por la similitud (Tanimoto) de la molécula correcta con su
   mejor análogo de train (`familiarity_split.csv`); se acepta si la mitad poco parecida acierta el signo de todos los
   pares claros.
2. **Pocos espectros por molécula:** nuestras tablas usan ~2.4 espectros por molécula; np-examples tiene 4.7 (hasta
   17). Tablas reconstruidas con todos los espectros (`spectra_count_check.csv`); se acepta si la ganancia de los
   rankers cae a la mitad o desaparece.
3. **El kernel calcula algo distinto:** el propio código del envío (`build_channel2_submission`) sobre report A como
   test falso, puntuado con la métrica (`data/processed/diag/skew_check.csv`); hay bug si la ganancia de los rankers
   cae a menos de la mitad de la local.

**Qué hallazgo buscamos:** alguna que explique la diferencia; si ninguna lo hace, el problema está en las moléculas
del test oculto, no en el banco ni en el código.
""")

code(r"""
fam = pd.read_csv(BENCH / "familiarity_split.csv")
print("1. familiaridad (predicción mezclada por mitad):")
print(fam[["pair", "LB", "se", "clear", "all", "low", "high"]].round(4).to_string(index=False))
print("\n2. número de espectros:")
print(pd.read_csv(BENCH / "spectra_count_check.csv")[["queries", "model", "LB", "class2", "class1", "mixed", "ci_low", "ci_high", "spectra_c2"]].round(4).to_string(index=False))
print("\n3. código del envío frente a tablas locales:")
print(pd.read_csv(ROOT / "data/processed/diag/skew_check.csv").round(4).to_string(index=False))
""")
findings()

md(r"""
## 6. Conclusión

**Qué analizamos:** lo que dicen las secciones 2-5 juntas.

**Qué hallazgo buscamos:** qué cambios puede juzgar report A (y cuáles no), y qué significa para el siguiente paso
(el ranker sin compuerta al estilo de Özer).
""")
findings()

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).resolve().parent.parent.joinpath("notebooks/08_bench.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
