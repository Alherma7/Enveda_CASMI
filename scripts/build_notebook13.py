"""Writes notebooks/13_iceberg_premise.ipynb (experiment sheet docs/research/2026-10-05-iceberg-experiment-sheet.md,
step 1). Read-only: it reads data/processed/iceberg/report_rows_{A,B}.parquet (`scripts/iceberg_report.py`),
massspecgym_folds.csv (which molecules the simulator saw in training) and the Kaggle run's timing.json. Refuses to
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
# 13 — ¿Ordena mejor un simulador de espectros moderno (ICEBERG) que el que usamos (ISDB)?

Los cuadernos 09–12 concluyen que nos falta una señal nueva para ordenar candidatos. Aquí probamos la candidata que
salió de la revisión de literatura: un simulador de espectros de 2025, ICEBERG, aplicado a **todos** los candidatos.
Este cuaderno **no calcula nada pesado**: lee las tablas que dejó `scripts/iceberg_report.py`. La regla para decidir
se fijó antes de simular nada (hoja `docs/research/2026-10-05-iceberg-experiment-sheet.md`).

**Vocabulario mínimo:**

- **Simulador de espectros**: programa que, dada la estructura de una molécula, predice el espectro que daría en el
  aparato. Si el espectro medido se parece al simulado de un candidato, ese candidato sube en la lista.
- **ISDB**: los espectros simulados que usamos hoy. Los hizo otro grupo con un simulador de 2021 (CFM-ID) y solo
  existen para ~149,000 productos naturales: alrededor de un tercio de nuestros candidatos.
- **ICEBERG**: simulador de 2025 (MIT). Lo hemos ejecutado nosotros en Kaggle sobre los 54,793 candidatos de las dos
  cohortes, en modo positivo y negativo y a tres energías (20, 40 y 60 eV), con los pesos públicos entrenados con
  datos abiertos (MassSpecGym), que el organizador permite.
- **Cuatro configuraciones**, todas con el mismo peso (u = 8) y sin afinar nada:
  **referencia** (fórmula con ISDB, la que está enviada), **sin simulados** (la fórmula sin ese término),
  **ICEBERG** (en lugar de ISDB) e **ISDB + ICEBERG** (los dos; cada candidato usa el que mejor le encaje).
- **Report A**: 250 productos naturales de Enveda. **A2** = tratados como sin espectro conocido (Clase 2), **A1** =
  con espectro conocido (Clase 1), **mezcla** = 83 % A2 + 17 % A1. **Report B**: 483 moléculas de librerías públicas.
- **Vista / no vista por el simulador**: ICEBERG aprendió con MassSpecGym, una colección de librerías públicas. Si
  una molécula de nuestras cohortes estaba en la parte de entrenamiento de MassSpecGym, el simulador **ya vio su
  espectro real** y simularla le resulta más fácil de lo que será en el test con una molécula de Clase 2, que por
  definición no tiene espectro público. Por eso solo cuentan las **no vistas**.
- **Delta e IC**: diferencia frente a la referencia sobre las mismas moléculas, con su intervalo de confianza del
  95 %. Si el intervalo incluye el 0, no sabemos si el cambio ayuda.
""")

md("""
## 1. Qué se simuló y cuántas moléculas quedan para juzgar

**Qué analizamos:** cuántos espectros produjo ICEBERG y cuánto tardó; qué parte de los candidatos tiene ahora
espectro simulado con cada simulador; y cuántas moléculas de cada cohorte vio el simulador en su entrenamiento.

**Qué hallazgo buscamos:** cobertura de ICEBERG cercana al 100 % (era el motivo de la prueba) y al menos 100
moléculas no vistas por cohorte. Regla fijada: una cohorte con menos de 100 no decide.
""")
code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
D = ROOT / "data/processed/iceberg"
P_CLASS1 = 0.17
SETTINGS = {"no_sim": "sin simulados", "iceberg": "ICEBERG", "both": "ISDB + ICEBERG"}
pd.set_option("display.width", 220)

timing = json.loads((D / "timing.json").read_text())
print(f"simulación en Kaggle: {timing['spectra_written']:,} espectros en {timing['gpus']} GPU, "
      f"{timing['spectra_per_second_all_gpus']:.1f} por segundo, "
      f"{sum(s['seconds'] for s in timing['shards']) / 3600:.1f} horas de GPU")

rows = {c: pd.read_parquet(D / f"report_rows_{c}.parquet") for c in "AB"}
folds = pd.read_csv(D / "massspecgym_folds.csv", index_col=0)["fold"]
for t in rows.values():
    fold = t["molecule"].map(folds).fillna("ausente")
    # visto = el simulador entrenó con su espectro real (parte de entrenamiento de MassSpecGym)
    t["simulador"] = np.where(fold.str.contains("train"), "vista", "no vista")
    t["en_massspecgym"] = fold

cover = []
for c, t in rows.items():
    ok = t[t["truth_in_candidates"]]
    cover.append({"cohorte": c, "candidatos con ISDB %": 100 * ok["cand_covered_isdb"].mean(),
                  "candidatos con ICEBERG %": 100 * ok["cand_covered_iceberg"].mean(),
                  "correcta con ISDB %": 100 * ok["truth_covered_isdb"].mean(),
                  "correcta con ICEBERG %": 100 * ok["truth_covered_iceberg"].mean()})
print(pd.DataFrame(cover).round(1).to_string(index=False))

print("\\nmoléculas de cada cohorte según si el simulador las vio:")
seen = pd.concat([t.drop_duplicates("molecule").assign(cohorte=c) for c, t in rows.items()], ignore_index=True)
print(pd.crosstab(seen["cohorte"], seen["en_massspecgym"]).to_string())
count = pd.crosstab(seen["cohorte"], seen["simulador"])
print()
print(count.to_string())
decides = count["no vista"] >= 100
print("\\n¿la cohorte decide? (≥ 100 moléculas no vistas):", decides.to_dict())
""")
findings()

md("""
## 2. El resultado: delta frente a la referencia, en las moléculas que el simulador no vio

**Qué analizamos:** la puntuación de cada configuración menos la de la referencia, por molécula, con su IC. Por
separado para moléculas no vistas (las que cuentan) y vistas (solo informativo: ahí el simulador juega con ventaja).

**Qué hallazgo buscamos:** la regla fijada antes de simular (con su enmienda, también anterior a simular: report A
solo tiene 36 moléculas no vistas, así que no decide y report B decide en solitario con el listón subido): la premisa
pasa si **ICEBERG** o **ISDB + ICEBERG** da, en las no vistas de report B, ≥ +0.02 con IC > 0, y la Clase 1 de
report A (todas sus moléculas) no baja más de 0.005. Para el envío de sondeo basta con no dañar: delta ≥ 0 en
report B no vistas y la misma condición de Clase 1. "Sin simulados" sirve de escala: lo que hoy aporta ISDB es el
delta de esa fila cambiado de signo.
""")
code("""
def bootstrap_ci(values, n=10000, seed=0):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def deltas(t, cohort, group):
    per = t.groupby(["cond", "molecule"])[[f"rr_{s}" for s in ("reference", *SETTINGS)]].mean()
    out = []
    conds = {"A": ("A2", "A1", "mezcla"), "B": ("B2",)}[cohort]
    for s, name in SETTINGS.items():
        d = (per[f"rr_{s}"] - per["rr_reference"]).unstack("cond")
        if cohort == "A":
            d["mezcla"] = (1 - P_CLASS1) * d["A2"] + P_CLASS1 * d["A1"]
        for cond in conds:
            v = d[cond].dropna()
            low, high = bootstrap_ci(v.to_numpy())
            out.append({"cohorte": cohort, "simulador": group, "configuración": name, "condición": cond, "n": len(v),
                        "delta": v.mean(), "ic_bajo": low, "ic_alto": high})
    return out


res = pd.DataFrame([r for c, t in rows.items() for g in ("no vista", "vista", "todas")
                    for r in deltas(t if g == "todas" else t[t["simulador"] == g], c, g) if len(t)])
base = pd.concat([t.groupby(["cond", "molecule"])["rr_reference"].mean().groupby("cond").mean() for t in rows.values()])
print("referencia (todas las moléculas):", base.round(4).to_dict())
for g in ("no vista", "vista", "todas"):
    print(f"\\n=== moléculas: {g}")
    print(res[res["simulador"] == g].drop(columns="simulador").round(4).to_string(index=False))

main = res[(res["simulador"] == "no vista") & res["condición"].isin(["mezcla", "B2"])].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, 3.6))
pos = np.arange(len(main))
ax.errorbar(main["delta"], pos, xerr=[main["delta"] - main["ic_bajo"], main["ic_alto"] - main["delta"]], fmt="o", capsize=3)
ax.axvline(0, color="0.3", lw=0.8)
ax.axvline(0.02, color="0.6", lw=0.8, ls="--")
ax.set_yticks(pos, "report " + main["cohorte"] + " · " + main["configuración"] + " (n=" + main["n"].astype(str) + ")")
ax.set_xlabel("delta de MRR@25 frente a la referencia, moléculas no vistas (discontinua = listón +0.02)")
ax.invert_yaxis()
plt.tight_layout()
plt.show()

print("\\nregla fijada (enmienda del 2026-10-05):")
for s in ("ICEBERG", "ISDB + ICEBERG"):
    r = res[(res["simulador"] == "no vista") & (res["configuración"] == s)].set_index("condición")
    c1 = res[(res["simulador"] == "todas") & (res["configuración"] == s)].set_index("condición").loc["A1", "delta"]
    b_ok = bool(r.loc["B2", "delta"] >= 0.02 and r.loc["B2", "ic_bajo"] > 0)
    c1_ok = bool(c1 >= -0.005)
    probe_ok = bool(r.loc["B2", "delta"] >= 0 and c1_ok)
    print(f"  {s}: report B no vistas ≥ +0.02 con IC > 0: {b_ok} (decide: {bool(decides['B'])}) | "
          f"Clase 1 de report A ≥ −0.005: {c1_ok} | premisa pasa: {b_ok and c1_ok} | "
          f"condición local del envío de sondeo (no daña): {probe_ok}")
    print(f"      informativo, report A mezcla no vistas: {r.loc['mezcla', 'delta']:+.4f} "
          f"[{r.loc['mezcla', 'ic_bajo']:+.4f}, {r.loc['mezcla', 'ic_alto']:+.4f}] (decide: {bool(decides['A'])})")
""")
findings()

md("""
## 3. ¿Es información nueva? Qué hace ICEBERG donde hoy fallamos

**Qué analizamos:** los casos de Clase 2 en que la referencia pone primero a un candidato equivocado (sin contar
los que gana la compuerta de librería). En qué porcentaje cada señal, por sí sola, prefería la respuesta correcta al
candidato que ganó. Y dónde queda la respuesta correcta si se ordena **solo** con ICEBERG.

**Qué hallazgo buscamos:** que ICEBERG prefiera la correcta bastante más a menudo que las señales actuales. En el
cuaderno 11, FPNet lo hacía en el 25 % de los fallos de report A y el 6 % de report B: ese es el número a batir. Un
50 % sería lo que da tirar una moneda entre dos candidatos.
""")
code("""
prefer = []
for c, t in rows.items():
    cond = "A2" if c == "A" else "B2"
    for g in ("no vista", "vista"):
        f = t[(t["cond"] == cond) & (t["simulador"] == g) & t["reference_wrong"].fillna(False).astype(bool)
              & ~t["reference_winner_gated"].fillna(True).astype(bool)]
        if not len(f):
            continue
        both = f[f["iceberg_has_both"].astype(bool)]
        prefer.append({"cohorte": c, "simulador": g, "fallos": len(f),
                       "FPNet prefería la correcta %": 100 * f["fpnet_prefers_truth"].astype(float).mean(),
                       "análogos %": 100 * f["analog_prefers_truth"].astype(float).mean(),
                       "ISDB %": 100 * f["isdb_prefers_truth"].astype(float).mean(),
                       "ICEBERG %": 100 * f["iceberg_prefers_truth"].astype(float).mean(),
                       "ICEBERG %, si simuló a las dos": 100 * both["iceberg_prefers_truth"].astype(float).mean(),
                       "fallos con las dos simuladas": len(both)})
print("fallos de Clase 2 de la referencia: % en que cada señal prefería la correcta al ganador")
print(pd.DataFrame(prefer).round(1).to_string(index=False))

print("\\nposición de la correcta ordenando solo con ICEBERG (Clase 2, moléculas con la correcta simulada):")
solo = []
for c, t in rows.items():
    cond = "A2" if c == "A" else "B2"
    for g in ("no vista", "vista"):
        r = t[(t["cond"] == cond) & (t["simulador"] == g)]["iceberg_only_rank"].dropna()
        if len(r):
            solo.append({"cohorte": c, "simulador": g, "casos": len(r), "1.ª %": 100 * (r == 1).mean(),
                         "entre 5 %": 100 * (r <= 5).mean(), "entre 20 %": 100 * (r <= 20).mean()})
print(pd.DataFrame(solo).round(1).to_string(index=False))
print("referencia de la literatura (auditoría de MassSpecGym, fórmula conocida): 36 % / 61 % / 79 %")
""")
findings()

md("""
## 4. Decisión

_(pendiente: se rellena con los apartados 1–3 y la regla fijada)_
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "casmi2026", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).resolve().parent.parent / "notebooks/13_iceberg_premise.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has findings filled in; delete it first if you really want to rebuild it")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
