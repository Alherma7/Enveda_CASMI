"""Writes notebooks/10_isdb_fpnet.ipynb (recovery notebook, decision log section 1, 2026-10-04). Read-only: the LB
history is embedded (kaggle competitions submissions, 2026-10-04) and the rest comes from the tables that
scripts/isdb_library_report_a.py, scripts/compare_fpnet_report_a.py and data/processed/bench/v_sweep.py already wrote
to data/processed/bench/. Re-running this script overwrites the findings cells of the notebook."""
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
# 10 — Qué hemos conseguido del 30 de septiembre al 3 de octubre: ISDB y FPNet

Desde el notebook 09 todo se midió con scripts y se anotó en hojas de experimento, sin notebook. Este cuaderno
**no calcula nada nuevo**: lee las tablas que esos scripts dejaron guardadas y el historial de envíos, para ver en un
solo sitio qué subió el marcador, qué no, y cuánto podemos fiarnos de cada cosa. Tarda segundos en ejecutarse.

**Vocabulario mínimo:**

- **LB**: la puntuación pública de Kaggle (MRR@25: 1 si la molécula correcta va la 1.ª de la lista, 0.5 si va la
  2.ª, …, 0 si no está entre las 25). Se calcula con unas 133 moléculas, así que dos envíos que difieren en menos de
  **~0.013** pueden ser iguales en realidad: a eso lo llamamos *ruido de un envío*.
- **Report A**: 250 productos naturales medidos por Enveda con el mismo tipo de aparato que el test; es nuestra
  muestra local más parecida al test. **A2** = los tratamos como moléculas sin espectro conocido (Clase 2), **A1** =
  con espectro conocido (Clase 1), **mezcla** = 83 % A2 + 17 % A1.
- **Report B**: 483 moléculas poco estudiadas de librerías públicas (otros aparatos), como segunda opinión.
- **Delta e IC**: diferencia de puntuación entre dos configuraciones sobre las mismas moléculas, con su intervalo de
  confianza del 95 %. Si el intervalo incluye el 0, no sabemos si el cambio ayuda.
- **FPNet**: nuestra red que lee el espectro y predice rasgos de la molécula. **R1** y **R2** son sus dos variantes
  (un espectro / varios espectros fusionados). **v** es el peso que le damos en la fórmula final.
- **ISDB**: base de datos pública de espectros *simulados* por ordenador (programa CFM-ID) para ~149,000 productos
  naturales. La usamos como una librería más: si el espectro medido se parece al simulado de un candidato, ese
  candidato sube. **u** es el peso de ese término.
""")

md(r"""
## 1. La escalera del LB: todos los envíos

**Qué analizamos:** los 26 envíos hechos hasta hoy, en orden, marcando cuáles se adoptaron como configuración de
referencia. La banda gris es el ruido de un envío (±0.013) alrededor de la referencia vigente en cada momento.

**Qué hallazgo buscamos:** cuántos escalones son mayores que el ruido (mejoras demostradas) y cuántos caben dentro
de la banda (mejoras posibles, no demostradas). Y cuántos envíos descartados cayeron claramente por debajo.
""")

code(r"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
BENCH = ROOT / "data/processed/bench"
NOISE = 0.013  # error estándar de un envío frente a otro en el LB público (notebook 08)
pd.set_option("display.width", 200)

# Fuente: `kaggle competitions submissions` el 2026-10-04. adoptado = pasó a ser la configuración de referencia.
lb = pd.DataFrame([
    ("09-23", "Canal 1: búsqueda en librería", 0.151, True),
    ("09-23", "Canal 1 + 2: análogos", 0.245, True),
    ("09-25", "FPNet propio (v=1)", 0.269, True),
    ("09-25", "FPNet pesos públicos (v=1)", 0.284, False),
    ("09-26", "FPNet público, repetición idéntica", 0.284, False),
    ("09-26", "FPNet público v=0 (control)", 0.245, False),
    ("09-26", "FPNet público v=2", 0.298, False),
    ("09-26", "FPNet público v=0.5", 0.276, False),
    ("09-26", "FPNet público v=4", 0.303, False),
    ("09-27", "R1+R2 propios, v=4", 0.317, True),
    ("09-27", "R1 solo, v=4", 0.303, False),
    ("09-27", "FPNet públicos s2+m1, v=4", 0.307, False),
    ("09-27", "FPNet público v=8", 0.299, False),
    ("09-27", "R1+R2 v=2", 0.303, False),
    ("09-28", "Ranker con librería", 0.247, False),
    ("09-28", "Ranker sin librería", 0.297, False),
    ("09-29", "Vista MIST", 0.279, False),
    ("09-29", "Ranker reponderado (c1w)", 0.313, False),
    ("09-30", "Compuerta 0.7", 0.316, False),
    ("10-01", "Bolsa de 4 vistas FPNet", 0.310, False),
    ("10-02", "+ ISDB positivo (u=8)", 0.327, True),
    ("10-02", "+ ISDB negativo", 0.330, True),
    ("10-02", "FPNet v2", 0.315, False),
    ("10-03", "Más peso a ISDB (w=24, u=16)", 0.327, False),
    ("10-03", "FPNet con todo train", 0.336, True),
    ("10-03", "+ canal PubChem", 0.336, True),
], columns=["fecha", "envío", "lb", "adoptado"])
lb["referencia_previa"] = lb["lb"].where(lb["adoptado"]).ffill().shift(1)
lb["cambio"] = lb["lb"] - lb["referencia_previa"]
lb["fuera_del_ruido"] = lb["cambio"].abs() > NOISE
print(lb.round(3).to_string())

fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(lb))
ref = lb["lb"].where(lb["adoptado"]).ffill()
ax.fill_between(x, ref - NOISE, ref + NOISE, step="post", color="0.85", label="referencia ± ruido de un envío")
ax.step(x, ref, where="post", color="0.4", lw=1)
ax.scatter(x[~lb["adoptado"]], lb["lb"][~lb["adoptado"]], color="tab:orange", marker="x", label="no adoptado")
ax.scatter(x[lb["adoptado"]], lb["lb"][lb["adoptado"]], color="tab:blue", zorder=3, label="adoptado")
ax.set_xticks(x, lb["fecha"] + " " + lb["envío"], rotation=75, ha="right", fontsize=7)
ax.set_ylabel("LB público (MRR@25)")
ax.set_title("Todos los envíos, en orden")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

adopted = lb[lb["adoptado"]].iloc[1:]
print(f"\nescalones adoptados: {len(adopted)}; mayores que el ruido: {int(adopted['fuera_del_ruido'].sum())}")
print(f"no adoptados: {int((~lb['adoptado']).sum())}; claramente peores que su referencia (más que el ruido): "
      f"{int((lb['cambio'][~lb['adoptado']] < -NOISE).sum())}")
since = lb[lb["fecha"] >= "09-28"]
print(f"desde el 09-28: de 0.317 a {lb['lb'][lb['adoptado']].iloc[-1]:.3f} en {len(since)} envíos")
""")
findings()

md(r"""
## 2. ISDB como librería de espectros simulados: ¿cuánto peso darle?

**Qué analizamos:** lo que cambia la puntuación local al añadir el término ISDB con distintos pesos **u**, frente a
no usarlo, en report A (por condición) y en report B. Los pesos 16 y 32 se añadieron después de ver los primeros
resultados (exploratorios: no contaban para la regla).

**Qué hallazgo buscamos:** que la ganancia crezca de forma ordenada con u (no un punto suelto), que el IC quede por
encima de 0, y que la Clase 1 (A1) no se estropee. Regla fijada antes: pasa si algún u da mezcla ≥ +0.02 con IC > 0
y report B lo confirma con IC > 0.
""")

code(r"""
isdb_a = pd.read_csv(BENCH / "isdb_library.csv")
isdb_b = pd.read_csv(BENCH / "isdb_library_report_b.csv")
print(pd.concat([isdb_a, isdb_b]).round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4))
for frame, cond, color in ((isdb_a, "mixed", "tab:blue"), (isdb_a, "A1", "tab:green"), (isdb_b, "B2", "tab:red")):
    t = frame[frame["condition"] == cond]
    pos = np.arange(len(t))
    ax.errorbar(pos, t["delta"], yerr=[t["delta"] - t["ci_low"], t["ci_high"] - t["delta"]], marker="o", capsize=3,
                color=color, label={"mixed": "report A (mezcla)", "A1": "report A, Clase 1", "B2": "report B"}[cond])
ax.axhline(0, color="0.3", lw=0.8)
ax.axhline(0.02, color="0.6", lw=0.8, ls="--")
ax.set_xticks(pos, [f"u={u:g}" for u in t["u"]])
ax.set_ylabel("delta de MRR@25 frente a no usar ISDB")
ax.set_title("Término ISDB: ganancia local según su peso (línea discontinua = listón +0.02)")
ax.legend()
plt.tight_layout()
plt.show()
""")
findings()

md(r"""
## 3. Ampliar ISDB: espectros en modo negativo y un catálogo mucho mayor (Wikidata)

**Qué analizamos:** dos ampliaciones sobre el ISDB positivo ya adoptado: (1) añadir los espectros simulados en modo
negativo (148,908 estructuras), (2) añadir un catálogo de ~854,000 estructuras más (Wikidata). Para cada una, cuánto
sube la puntuación (`arm - current`) y cuánto sube la **cobertura**: el porcentaje de moléculas cuya respuesta
correcta tiene espectro simulado.

**Qué hallazgo buscamos:** si más cobertura se traduce en más puntuación. Regla fijada antes: report A mezcla
≥ +0.01 con IC > 0 **y** report B > 0 con IC > 0.
""")

code(r"""
rows = []
for arm, name in (("neg", "ISDB negativo"), ("wiki", "Wikidata positivo")):
    for suffix, cohort in (("", "A"), ("_report_b", "B")):
        t = pd.read_csv(BENCH / f"isdb_coverage_{arm}{suffix}.csv")
        t = t[t["comparison"] == "arm - current"].assign(ampliación=name, cohorte=cohort)
        cov = pd.read_csv(BENCH / f"isdb_coverage_{arm}{suffix}_cov.csv")
        cov = cov[cov["cond"] == cov["cond"].iloc[0]]  # una condición basta: la cobertura no depende de ella
        t["verdad_con_espectro_antes"] = cov["truth_covered"].mean()
        t["verdad_con_espectro_después"] = cov["truth_covered_arm"].mean()
        rows.append(t)
ext = pd.concat(rows)[["ampliación", "cohorte", "condition", "n", "delta", "ci_low", "ci_high",
                       "verdad_con_espectro_antes", "verdad_con_espectro_después"]]
print(ext.round(4).to_string(index=False))

show = ext[ext["condition"].isin(["mixed", "B2"])].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 3))
pos = np.arange(len(show))
ax.errorbar(show["delta"], pos, xerr=[show["delta"] - show["ci_low"], show["ci_high"] - show["delta"]], fmt="o", capsize=3)
ax.axvline(0, color="0.3", lw=0.8)
ax.set_yticks(pos, show["ampliación"] + " · report " + show["cohorte"])
ax.set_xlabel("delta de MRR@25 frente a ISDB positivo")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
""")
findings()

md(r"""
## 4. Cambios en FPNet: otra semilla, bolsa de vistas, ISDB como datos de entrenamiento y FPNet v2

**Qué analizamos:** cuatro comparaciones en report A, cada una entre dos juegos de redes con todo lo demás igual:

- `shipped_vs_seed1`: la misma red entrenada con otra semilla (otro punto de partida al azar). No es una mejora:
  mide **cuánto se mueve la puntuación local solo por azar del entrenamiento**.
- `shipped_vs_bag4`: promediar 4 vistas (dos semillas de R1 y de R2) en vez de 2.
- `seed1_vs_isdb`: R2 entrenada además con los espectros simulados de ISDB.
- `seed1_vs_v2`: R2 con la arquitectura nueva (v2: más capas, más picos, energía de colisión).

**Qué hallazgo buscamos:** algún delta con IC > 0 y claramente mayor que el que da cambiar solo la semilla. Regla
fijada antes para enviar: mezcla ≥ +0.02 con IC > 0.
""")

code(r"""
labels = {"shipped_vs_seed1": "otra semilla (solo azar)", "shipped_vs_bag4": "bolsa de 4 vistas",
          "seed1_vs_isdb": "R2 entrenada con ISDB", "seed1_vs_v2": "FPNet v2"}
lb_result = {"shipped_vs_bag4": "LB 0.310 vs 0.317", "seed1_vs_v2": "LB 0.315 vs 0.330"}
comp = pd.concat([pd.read_csv(BENCH / f"compare_{k}.csv").assign(cambio=v, enviado=lb_result.get(k, "no enviado"))
                  for k, v in labels.items()])
print(comp[["cambio", "condition", "n", "delta", "ci_low", "ci_high", "enviado"]].round(4).to_string(index=False))

mixed = comp[comp["condition"].str.startswith("mixed")].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 3))
pos = np.arange(len(mixed))
ax.errorbar(mixed["delta"], pos, xerr=[mixed["delta"] - mixed["ci_low"], mixed["ci_high"] - mixed["delta"]], fmt="o", capsize=3)
ax.axvline(0, color="0.3", lw=0.8)
ax.axvline(0.02, color="0.6", lw=0.8, ls="--")
ax.set_yticks(pos, mixed["cambio"] + " (" + mixed["enviado"] + ")")
ax.set_xlabel("delta de MRR@25 en report A, mezcla (línea discontinua = listón +0.02)")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
""")
findings()

md(r"""
## 5. ¿Cuánto peso darle a FPNet? Barrido de v con la red de control y con la v2

**Qué analizamos:** la puntuación local (report A, mezcla) al variar el peso **v** de FPNet en la fórmula, de 0 (sin
FPNet) a 1000 (prácticamente solo FPNet), con la red de control y con la v2.

**Qué hallazgo buscamos:** si la v2 es mejor red (gana cuando FPNet manda sola) pero pierde con el peso que
enviamos (v = 4); eso diría que el freno está en cómo se combinan las señales y no en la red. Y si algún v distinto
de 4 mejora de forma clara.
""")

code(r"""
P_CLASS1 = 0.17
sweep = pd.read_parquet(BENCH / "v_sweep_rows.parquet")
per = sweep.groupby(["model", "v", "cond", "molecule"])["rr"].mean().unstack("cond")
per["mezcla"] = (1 - P_CLASS1) * per["A2"] + P_CLASS1 * per["A1"]
curve = per.groupby(["model", "v"])[["A2", "A1", "mezcla"]].mean().unstack("model")
print(curve.round(4).to_string())
diff = (per["mezcla"].xs("v2") - per["mezcla"].xs("seed1")).groupby("v")
gap = pd.DataFrame({"v2 - control": diff.mean(), "error_estándar": diff.sem()})
print("\nv2 - control (mezcla), por v:")
print(gap.round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 3.5))
vs = sorted(sweep["v"].unique())
for model, name in (("seed1", "control"), ("v2", "FPNet v2")):
    ax.plot(range(len(vs)), [curve[("mezcla", model)][v] for v in vs], marker="o", label=name)
ax.set_xticks(range(len(vs)), ["solo FPNet" if v >= 1000 else f"v={v:g}" for v in vs])
ax.set_ylabel("MRR@25 en report A (mezcla)")
ax.set_title("Peso de FPNet en la fórmula")
ax.legend()
plt.tight_layout()
plt.show()
""")
findings()

md(r"""
## 6. El termómetro: lo que predijo report A frente a lo que pasó en el LB

**Qué analizamos:** para cada cambio que llegó a enviarse en estos días, el delta que medimos en report A antes de
enviar y el cambio real en el LB frente a la referencia de ese momento. "FPNet con todo train" no tiene medida local
(la red ya ha visto report A); el canal PubChem solo tenía una estimación (+0.001 a +0.006; se anota el punto medio).

**Qué hallazgo buscamos:** si report A acierta al menos el **signo** del cambio en el LB, y si exagera el tamaño.
De eso depende que podamos encontrar mejoras por nuestra cuenta o tengamos que gastar un envío en cada idea.
""")

code(r"""
thermo = pd.DataFrame([
    ("ISDB positivo (u=8)", 0.021, 0.317, 0.327),
    ("ISDB negativo", 0.015, 0.327, 0.330),
    ("Bolsa de 4 vistas", 0.008, 0.317, 0.310),
    ("FPNet v2", -0.007, 0.330, 0.315),
    ("Más peso a ISDB (w=24, u=16)", 0.027, 0.330, 0.327),
    ("Canal PubChem (estimación)", 0.0035, 0.336, 0.336),
    ("FPNet con todo train", np.nan, 0.330, 0.336),
], columns=["cambio", "delta_report_A", "lb_referencia", "lb_envío"])
thermo["delta_lb"] = thermo["lb_envío"] - thermo["lb_referencia"]
same = np.sign(thermo["delta_report_A"]) == np.sign(thermo["delta_lb"].round(4))
undecided = thermo["delta_report_A"].isna() | (thermo["delta_lb"].round(4) == 0)  # sin medida local, o empate en el LB
thermo["mismo_signo"] = np.where(undecided, "—", np.where(same, "sí", "no"))
thermo["lb_fuera_del_ruido"] = thermo["delta_lb"].abs() > NOISE
print(thermo.round(4).to_string(index=False))

known = thermo.dropna(subset=["delta_report_A"])
fig, ax = plt.subplots(figsize=(6, 5))
ax.axhspan(-NOISE, NOISE, color="0.9", label="ruido de un envío")
lim = 0.03
ax.plot([-lim, lim], [-lim, lim], color="0.6", ls="--", lw=0.8, label="predicción perfecta")
ax.axhline(0, color="0.3", lw=0.8)
ax.axvline(0, color="0.3", lw=0.8)
ax.scatter(known["delta_report_A"], known["delta_lb"], color="tab:blue", zorder=3)
for row in known.itertuples():
    ax.annotate(row.cambio, (row.delta_report_A, row.delta_lb), fontsize=7, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("delta medido en report A antes de enviar")
ax.set_ylabel("cambio real en el LB")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.show()
print(f"\nsigno acertado: {int((known['mismo_signo'] == 'sí').sum())} de {int((known['mismo_signo'] != '—').sum())}; "
      f"cambios en el LB mayores que el ruido: {int(thermo['lb_fuera_del_ruido'].sum())} de {len(thermo)}")
""")
findings()

md(r"""
## 7. Resumen: qué sabemos, qué es probable y qué no sabemos

_(pendiente: se rellena cuando estén los hallazgos de los apartados 1–6)_

Base de cada línea de este cuaderno (artículo, notebook público o foro, o solo medida propia): _(pendiente)_
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "casmi2026", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks/10_isdb_fpnet.ipynb"
# The notebook was run and its findings filled by hand on 2026-10-05: never regenerate over that.
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has findings filled in; delete it first if you really want to rebuild it")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
