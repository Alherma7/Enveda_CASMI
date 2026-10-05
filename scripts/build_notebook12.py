"""Writes notebooks/12_reach_and_discards.ipynb (recovery notebook, decision log section 1, 2026-10-04). Read-only: it
reads data/processed/pubchem_channel/{rows_A,rows_B}.parquet and designs.csv (`scripts/pubchem_channel_report.py
--analyze --save`), data/processed/generation/premise_check_summary.csv (`scripts/generation_premise_check.py`) and an
embedded table of every closed line (decision log sections 3 and 4, notebooks 06-11). Refuses to overwrite a notebook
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
# 12 — Llegar a las moléculas que no tenemos, y balance de todo lo descartado (3 de octubre)

Nuestro sistema solo puede acertar una molécula si está en su **lista de candidatos**. El 3 de octubre probamos dos
formas de llegar a las que no están: buscarlas en una base de datos mucho mayor (PubChem) e inventarlas a partir de
moléculas parecidas (generación). Este cuaderno **no calcula nada nuevo**: lee las tablas que dejaron los scripts.
Y cierra la serie 09–12 con la **tabla de descartes**: todo lo que hemos probado y cerrado, con qué evidencia.

**Vocabulario mínimo:**

- **Pool**: nuestra lista de moléculas conocidas (~740,000 productos naturales de la base COCONUT más las de train).
  Para cada espectro, los candidatos son las moléculas del pool que pesan lo mismo.
- **PubChem**: la mayor base pública de moléculas (más de 100 millones). Casi cualquier molécula publicada está, pero
  para cada peso hay miles de ellas.
- **Ventana**: las estructuras de PubChem que pesan lo mismo que la molécula buscada y **no** están en el pool.
- **Canal PubChem con puestos fijos**: la lista final sigue saliendo del pool; las mejores de PubChem (según FPNet,
  nuestra red) se intercalan en puestos reservados, por ejemplo el 5.º, 10.º, 15.º, 20.º y 25.º. Así el daño a lo
  que ya acertábamos está acotado.
- **Coste / beneficio / punto de equilibrio**: lo que se pierde cuando la respuesta sí estaba en el pool (baja
  puestos), lo que se gana cuando solo estaba en PubChem, y qué porcentaje del test tendría que estar "fuera del pool
  y dentro de PubChem" para que lo ganado compense lo perdido.
- **Clase 3**: moléculas del test que no están en ninguna base de datos. Solo se pueden acertar generándolas.
- **Alcance** de un generador: porcentaje de moléculas para las que llega a producir la estructura exacta.
- **Report A / report B**: nuestras dos cohortes locales (250 productos naturales de Enveda / 483 moléculas de
  librerías públicas). **LB**: puntuación pública de Kaggle; dos envíos que difieren en menos de ~0.013 pueden ser
  iguales en realidad (*ruido de un envío*).
""")

md("""
## 1. PubChem: cuántas moléculas compiten y dónde deja FPNet a la correcta

**Qué analizamos:** para cada molécula de report A y B, cuántas estructuras de PubChem fuera del pool pesan lo
mismo. Y un simulacro: si la respuesta correcta solo estuviera en PubChem, en qué posición la pondría FPNet entre
todas esas.

**Qué hallazgo buscamos:** que FPNet deje a la correcta entre las primeras con frecuencia. Solo las 5 mejores de
PubChem entran en la lista final, así que lo que quede más abajo no puntúa.
""")
code("""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
PC = ROOT / "data/processed/pubchem_channel"
GEN = ROOT / "data/processed/generation"
NOISE = 0.013
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 70)

rows = {c: pd.read_parquet(PC / f"rows_{c}.parquet") for c in "AB"}
class2 = {c: t[t["cond"] != "A1"] for c, t in rows.items()}  # una fila por molécula y sorteo
summary = {}
for c, t in class2.items():
    j = t["j_n2000"]  # posición de la correcta entre las de solo-PubChem (tras el filtro rápido de 2,000)
    summary[f"report {c}"] = {
        "moléculas": t["molecule"].nunique(),
        "estructuras en la ventana (mediana)": t["n_window"].median(),
        "estructuras en la ventana (percentil 90)": t["n_window"].quantile(0.9),
        "% con la correcta 1.ª": 100 * (j == 1).mean(),
        "% con la correcta entre las 2 primeras": 100 * (j <= 2).mean(),
        "% con la correcta entre las 5 primeras": 100 * (j <= 5).mean(),
        "% con la correcta entre las 12 primeras": 100 * (j <= 12).mean(),
    }
print(pd.DataFrame(summary).round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for c, t in class2.items():
    axes[0].hist(np.log10(t.groupby("molecule")["n_window"].first().clip(lower=1)), bins=30, alpha=0.6, label=f"report {c}")
    ks = np.arange(1, 26)
    axes[1].plot(ks, [100 * (t["j_n2000"] <= k).mean() for k in ks], marker=".", label=f"report {c}")
axes[0].set_xticks([1, 2, 3, 4], ["10", "100", "1,000", "10,000"])
axes[0].set_xlabel("estructuras de PubChem del mismo peso, fuera del pool")
axes[0].set_ylabel("moléculas")
axes[0].legend()
axes[1].axvline(5, color="0.6", lw=0.8, ls="--")
axes[1].set_xlabel("la correcta queda entre las k primeras de PubChem (discontinua = las 5 que entran)")
axes[1].set_ylabel("% de las moléculas")
axes[1].set_ylim(0, 100)
axes[1].legend()
plt.tight_layout()
plt.show()
""")
findings()

md("""
## 2. Puestos fijos: lo que cuesta, lo que da y cuándo compensa

**Qué analizamos:** cinco formas de reservar puestos para PubChem, de la más prudente (solo la cola: puestos 21–25)
a la más agresiva (2, 4, 6, 8, 10). Para cada una: el coste cuando la respuesta estaba en el pool, el beneficio
cuando solo estaba en PubChem, el punto de equilibrio y la ganancia neta según qué parte del test esté fuera del
pool y dentro de PubChem (ese porcentaje **no lo podemos medir**; la cuenta supone además un 40 % del test en el pool
como Clase 2 y un 17 % de Clase 1).

**Qué hallazgo buscamos:** un diseño con punto de equilibrio ≤ 10 % en las dos cohortes (regla fijada antes) **y**
una ganancia neta mayor que el ruido de un envío (0.013) para porcentajes creíbles. Si la ganancia queda por debajo
del ruido, el LB no podrá decirnos si el canal funciona.
""")
code("""
label = {"5,10,15,20,25": "5, 10, 15, 20, 25 (el enviado)", "4,8,12,16,20": "4, 8, 12, 16, 20",
         "21,22,23,24,25": "21–25 (solo la cola)", "3,6,9,12,15": "3, 6, 9, 12, 15", "2,4,6,8,10": "2, 4, 6, 8, 10 (agresivo)"}
d = pd.read_csv(PC / "designs.csv")
d = d[(d["lib_tau"] == 0.8) & ~d["conditional"] & d["slots"].isin(label)].copy()
d["puestos"] = d["slots"].map(label)
c2_cost = d["cost_A2"].fillna(d["cost_B2"])
d["pérdida"] = 0.40 * c2_cost + 0.17 * d["cost_A1"].fillna(0.0)  # lo que se pierde si nada del test está en PubChem
wide = d.assign(coste_clase2=c2_cost).pivot(index="puestos", columns="cohort",
                                            values=["coste_clase2", "benefit_RR", "break_even_share", "net@10%", "net@20%"])
wide = wide.loc[[label[k] for k in ("21,22,23,24,25", "5,10,15,20,25", "4,8,12,16,20", "3,6,9,12,15", "2,4,6,8,10")]]
wide = wide.rename(columns={"coste_clase2": "coste Clase 2", "benefit_RR": "beneficio", "break_even_share": "equilibrio",
                            "net@10%": "neto al 10 %", "net@20%": "neto al 20 %"}, level=0)
print(wide.round(4).to_string())

shares = np.linspace(0, 0.4, 41)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, cohort in zip(axes, "AB"):
    for r in d[d["cohort"] == cohort].itertuples():
        ax.plot(100 * shares, r.pérdida + shares * r.benefit_RR, lw=2.5 if "enviado" in r.puestos else 1, label=r.puestos)
    ax.axhspan(-NOISE, NOISE, color="0.9")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_title(f"report {cohort} (banda gris = ruido de un envío)")
    ax.set_xlabel("% del test fuera del pool y dentro de PubChem (desconocido)")
axes[0].set_ylabel("ganancia neta esperada (MRR@25)")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.show()

sent = d[d["slots"] == "5,10,15,20,25"].set_index("cohort")
need = {c: (NOISE - sent.loc[c, "pérdida"]) / sent.loc[c, "benefit_RR"] for c in "AB"}
print("\\ndiseño enviado: para que su ganancia superase el ruido de un envío haría falta que el "
      + " / ".join(f"{100 * need[c]:.0f} % (report {c})" for c in "AB") + " del test estuviera fuera del pool y dentro de PubChem")
LB_BEFORE, LB_AFTER = 0.336, 0.336  # kernel v27 -> v29, 2026-10-03
print(f"LB con el canal: {LB_AFTER:.3f} frente a {LB_BEFORE:.3f} sin él -> {LB_AFTER - LB_BEFORE:+.3f}")
""")
findings()

md("""
## 3. Generar candidatos nuevos para la Clase 3: ¿llega el generador a la molécula exacta?

**Qué analizamos:** un generador sencillo: toma moléculas parecidas a la buscada (**análogos**) y les aplica una o
dos ediciones pequeñas (61 tipos: quitar o poner un grupo, alargar una cadena…). Medimos su **alcance** en tres
grupos de moléculas de prueba y según de dónde puedan venir los análogos. La prueba es un **techo optimista**: los
análogos se eligen conociendo la respuesta (los 10 más parecidos), cosa que el sistema real no puede hacer.

- *ausentes*: 500 moléculas de train que no están ni en COCONUT ni en PubChem (lo más parecido a Clase 3 que tenemos);
- *borradas*: 300 moléculas de COCONUT tratadas como si no estuvieran;
- *ausentes sintéticas*: 200 fármacos sintéticos, como contraste.

**Qué hallazgo buscamos:** el alcance en el caso que se parece al test: una molécula nueva cuyas parientes más
cercanas **no** están en la misma fuente (análogos de otra base). Regla fijada antes: construir solo si ese alcance
es ≥ 15 %.
""")
code("""
g = pd.read_csv(GEN / "premise_check_summary.csv")
population = {"absent": "ausentes", "deleted": "borradas (COCONUT)", "absent_syn": "ausentes sintéticas"}
analogs = {"pool": "toda la lista", "library": "solo moléculas de train", "coconut": "solo COCONUT"}
# misma fuente = los análogos pueden ser parientes de la misma colección que la molécula; otra fuente = no
cross = {("absent", "coconut"), ("deleted", "library"), ("absent_syn", "coconut")}
main = g[(g["stratum"] == "all") & (g["k"] == 10) & (g["max_steps"] == 2)].copy()
main["caso"] = [("otra fuente" if (p, a) in cross else "misma fuente") for p, a in zip(main["population"], main["analogs"])]
main["moléculas de prueba"] = main["population"].map(population)
main["análogos permitidos"] = main["analogs"].map(analogs)
main["alcance %"] = 100 * main["reach"]
main["IC bajo %"] = 100 * main["ci95_low"]
main["IC alto %"] = 100 * main["ci95_high"]
main = main.sort_values(["caso", "population", "analogs"])
print(main[["caso", "moléculas de prueba", "análogos permitidos", "n", "alcance %", "IC bajo %", "IC alto %",
            "new_candidates_median", "new_candidates_mean"]].round(1).to_string(index=False))

print("\\ncaso de otra fuente, según lo parecido que sea el mejor análogo (Tanimoto: 0 = nada, 1 = idéntico):")
strata = g[(g["k"] == 10) & (g["max_steps"] == 2) & g["stratum"].str.startswith("best analog")]
strata = strata[[(p, a) in cross and p != "absent_syn" for p, a in zip(strata["population"], strata["analogs"])]]
print(strata.assign(prueba=strata["population"].map(population), alcance=(100 * strata["reach"]).round(1))[
    ["prueba", "stratum", "n", "alcance"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 3.6))
pos = np.arange(len(main))
colors = ["tab:red" if c == "otra fuente" else "tab:blue" for c in main["caso"]]
ax.barh(pos, main["alcance %"], xerr=[main["alcance %"] - main["IC bajo %"], main["IC alto %"] - main["alcance %"]],
        color=colors, capsize=3)
ax.axvline(15, color="0.4", lw=0.8, ls="--")
ax.set_yticks(pos, main["moléculas de prueba"] + " · análogos: " + main["análogos permitidos"], fontsize=8)
ax.set_xlabel("alcance % (rojo = análogos de otra fuente, el caso del test; discontinua = listón del 15 %)")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
""")
findings()

md("""
## 4. Tabla de descartes: todo lo que hemos cerrado y con qué evidencia

**Qué analizamos:** cada línea probada desde el 27 de septiembre (cuando llegamos a 0.317), con: de dónde venía la
idea, qué medimos en local, qué dijo el LB frente a la referencia de ese momento y si esa diferencia supera el ruido
de un envío.

**Qué hallazgo buscamos:** tres grupos distintos, que no deben tratarse igual:

- **cerradas con evidencia**: el LB cayó más que el ruido, o una medida local falló con claridad;
- **cerradas sin evidencia concluyente**: diferencias dentro del ruido (no sabemos si eran malas);
- **apartadas sin medir**: nunca se probaron (por coste, por instalación o por fiarnos del foro).

Las dos últimas son las candidatas a revisar. Además, de dónde venían las ideas que sí funcionaron.
""")
code("""
# origen: propia = idea nuestra sin referencia externa con efecto medido; público = notebook público de la competición;
# foro = hilo del foro; artículo = modelo publicado. lb / ref = envío y referencia de ese momento (None = sin envío).
discards = pd.DataFrame([
    ("09-27", "Peso de FPNet distinto de 4 (v = 2, v = 8)", "propia", "curva de v", 0.303, 0.317, "cerrada", ""),
    ("09-28", "Ranker entrenado, con librería", "público", "ganaba en local", 0.247, 0.317, "cerrada", "REVISAR"),
    ("09-28", "Ranker entrenado, sin librería", "público", "ganaba en local", 0.297, 0.317, "cerrada", "REVISAR"),
    ("09-29", "Ranker reponderado (c1w)", "propia", "ganaba en local", 0.313, 0.317, "cerrada", "REVISAR"),
    ("09-29", "Vista MIST promediada con FPNet", "artículo", "memorizaba report A", 0.279, 0.317, "cerrada", ""),
    ("09-30", "Compuerta de librería en 0.7", "propia", "curva plana", 0.316, 0.317, "cerrada", ""),
    ("09-30", "Ranker de evidencia (fragmentación)", "propia", "+0.012, 2 de 5 fuentes (nb 09)", None, None, "cerrada", "REVISAR"),
    ("10-01", "Ranker sin compuerta", "público", "Clase 1 −0.40 en report A", None, None, "cerrada", "REVISAR"),
    ("10-01", "Bolsa de 4 vistas de FPNet", "propia", "+0.008 [+0.001, +0.016] (nb 10)", 0.310, 0.317, "cerrada", ""),
    ("10-01", "FPNet (R2) entrenada con espectros de ISDB", "propia", "+0.0004 [−0.008, +0.008] (nb 10)", None, None, "cerrada", ""),
    ("10-02", "FPNet v2 (red mayor)", "público", "−0.007 [−0.016, +0.003] (nb 10)", 0.315, 0.330, "cerrada", ""),
    ("10-02", "ISDB con catálogo Wikidata", "propia", "+0.003, IC incluye 0 (nb 10)", None, None, "cerrada", ""),
    ("10-02", "PubChemLite dentro del pool", "foro", "−0.018 en local", None, None, "aparcada", ""),
    ("10-03", "14 reglas de combinación", "propia", "ninguna gana en A y en B (nb 11)", None, None, "cerrada", ""),
    ("10-03", "Más peso a ISDB (w = 24, u = 16)", "propia", "+0.027 en A, +0.006 en B (nb 11)", 0.327, 0.330, "cerrada", ""),
    ("10-03", "Canal PubChem, puestos agresivos", "público", "pierde salvo > 18–30 % fuera del pool", None, None, "cerrada", ""),
    ("10-03", "Generar candidatos (Clase 3) editando análogos", "público", "alcance 6–11 % < 15 %", None, None, "cerrada", ""),
    ("09-30", "Simulador de espectros ICEBERG", "público", "no medido: no se pudo instalar en Windows", None, None, "apartada sin medir", "REVISAR"),
    ("10-02", "DreaMS como lector de espectros para FPNet", "artículo", "no medido: hoja escrita, sin ejecutar", None, None, "apartada sin medir", ""),
    ("09-30", "Ampliar el pool con otras bases; prior de bases curadas; pérdidas neutras", "foro", "no medido: el foro las da por inertes", None, None, "apartada sin medir", ""),
], columns=["fecha", "línea", "origen", "evidencia local", "lb", "ref", "estado", "revisar"])
discards["cambio_lb"] = discards["lb"] - discards["ref"]
discards["veredicto"] = np.select(
    [discards["estado"] == "apartada sin medir", discards["cambio_lb"] < -NOISE, discards["cambio_lb"].notna()],
    ["sin medir", "LB peor, fuera del ruido", "LB dentro del ruido"], default="solo medida local")
print(discards[["fecha", "línea", "origen", "evidencia local", "lb", "ref", "cambio_lb", "veredicto", "revisar"]]
      .round(3).fillna("").to_string(index=False))
print("\\nlíneas por veredicto:")
print(discards["veredicto"].value_counts().to_string())
print("\\nlíneas por origen de la idea y veredicto:")
print(pd.crosstab(discards["origen"], discards["veredicto"]).to_string())
print("\\na revisar:")
print(discards.loc[discards["revisar"] != "", ["línea", "origen", "veredicto"]].to_string(index=False))

# Lo adoptado, para comparar de dónde venía lo que sí funcionó (LB frente a la referencia anterior; notebook 10).
adopted = pd.DataFrame([
    ("09-23", "Análogos + pool de productos naturales", "público", 0.245, 0.151),
    ("09-25", "FPNet propio", "público", 0.269, 0.245),
    ("09-27", "R1 + R2 con v = 4", "público", 0.317, 0.269),
    ("10-02", "ISDB positivo como librería simulada", "propia", 0.327, 0.317),
    ("10-02", "ISDB negativo", "propia", 0.330, 0.327),
    ("10-03", "FPNet con todo train", "público", 0.336, 0.330),
    ("10-03", "Canal PubChem (5, 10, 15, 20, 25)", "público", 0.336, 0.336),
], columns=["fecha", "línea", "origen", "lb", "ref"])
adopted["cambio_lb"] = adopted["lb"] - adopted["ref"]
adopted["fuera_del_ruido"] = adopted["cambio_lb"] > NOISE
print("\\nlo adoptado:")
print(adopted.round(3).to_string(index=False))
print("\\nganancia de LB acumulada por origen de la idea:")
print(adopted.groupby("origen")["cambio_lb"].agg(["sum", "count"]).round(3).to_string())
""")
findings()

md("""
## 5. Síntesis de la serie 09–12: dónde estamos y qué decide la siguiente línea

_(pendiente: se rellena cuando estén los hallazgos de los apartados 1–4)_
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "casmi2026", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks/12_reach_and_discards.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has findings filled in; delete it first if you really want to rebuild it")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
