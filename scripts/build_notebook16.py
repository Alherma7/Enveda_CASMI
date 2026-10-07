"""Writes notebooks/16_isdb_as_ranker_features.ipynb (second-engine sheet docs/research/2026-10-06-second-engine-inventory-sheet.md,
section "ISDB paso 2"). Read-only: it reads data/processed/ranker_gfi/step2/ written by
`scripts/isdb_ranker_posthoc.py --oof <control> --oof-features <ranker with ISDB features>` and the saved bag
models/ranker/ranker_gfi_ra_c1_0.8_s*.txt. Refuses to overwrite a notebook whose findings are already filled in."""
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
# 16 — ISDB con el ranker, paso 2: ¿es mejor darle ISDB al ranker como variables propias?

La referencia (kernel v35, 0.359 en el LB) ordena con el **ranker** y después le **suma por fuera** la señal de
**ISDB**, con el mismo peso para todas las moléculas (cuaderno 15). Aquí se mira la alternativa: reentrenar el
ranker con ISDB **dentro**, como variables, para que decida él cuándo fiarse. No calcula nada pesado: lee las tablas
que dejó `scripts/isdb_ranker_posthoc.py`.

**Vocabulario mínimo:**

- **ISDB**: espectros **simulados** por ordenador (programa CFM-ID) para unos 149.000 productos naturales. Para cada
  candidato que tiene espectro simulado se mide cuánto se parece al espectro real que nos dan.
- **Cubierto**: un candidato (o la molécula correcta) que tiene espectro simulado en ISDB. Muchos no lo tienen.
- **Los tres rankers que se comparan**, todos puntuados por turnos (cada molécula la puntúan modelos que no la
  vieron):
  1. **control**: el ranker de siempre, sin ISDB;
  2. **referencia local**: control + 0.25 · z(parecido ISDB) sumado por fuera (lo que hace el v35);
  3. **paso 2**: ranker reentrenado con 6 variables de ISDB (parecido, si está cubierto, parecido estandarizado,
     puesto entre los cubiertos, distancia al mejor y qué parte de los candidatos está cubierta), sin nada por fuera.
- **Report A**: 250 productos naturales de Enveda medidos en el mismo tipo de aparato que el test. **A1** = tratados
  como Clase 1 (tienen espectro de referencia), **A2** = como Clase 2 (no lo tienen; hay que elegir entre isómeros).
- **Acierto**: recíproco del puesto de la molécula correcta (1 = primera, 0.5 = segunda, 0 = fuera de las 25).
  Las diferencias son sobre las mismas moléculas, con intervalo de confianza al 95 %.

**En qué se apoya:** solo en una medición propia (cuaderno 15): por fuera, ISDB ayuda cuando la correcta está
cubierta y perjudica cuando no (con peso 0.25: A2 −0.033, A1 −0.031). En contra: la receta pública de la que sale la idea deja
los simuladores fuera del ranker. Ningún artículo.

**Lectura fijada antes de construir las tablas** (hoja): en local solo se mira si hace daño: A1 del paso 2 ≥ −0.005
respecto a la referencia local. La ganancia local no decide (report A exagera ISDB unas 3 veces); decide el LB:
≥ 0.359 se adopta, ≥ 0.365 es mejora demostrada, ≤ 0.353 es daño (fallo 1 de 2 de la sublínea).
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
STEP2 = ROOT / "data" / "processed" / "ranker_gfi" / "step2"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")
resumen = pd.read_csv(STEP2 / "summary.csv")
grupos = pd.read_parquet(STEP2 / "groups.parquet")
NOMBRES = {"class2_report_a": "A2 (class 2)", "class1_report_a": "A1 (class 1)"}
COLUMNAS = ["mean", "ci_low", "ci_high", "n"]


def diferencia(brazo, menos):
    return resumen[(resumen["arm"] == brazo) & (resumen["minus"] == menos)].set_index("slice")[COLUMNAS]
""")

md("""
## 1. Comprobación y resultado principal

**Qué analizamos:** primero, que el ranker de control entrenado sobre las tablas nuevas repite lo ya registrado
(ranker − fórmula: A2 +0.088, A1 −0.002) y que la referencia local repite el cuaderno 15 (A2 +0.044, A1 +0.018
sobre el ranker). Después, el paso 2 frente a la referencia local.

**Qué hallazgo buscamos:** que A1 del paso 2 no baje de −0.005 respecto a la referencia local (la condición
fijada), y si A2 queda por encima, igual o por debajo.
""")

code("""
print("Comprobación 1, control - fórmula (esperado: A2 +0.088, A1 -0.002, tolerancia 0.002):")
print(diferencia("ranker", "formula").to_string())
print("\\nComprobación 2, referencia local - control (cuaderno 15: A2 +0.044, A1 +0.018):")
print(diferencia("isdb_0.25", "ranker").loc[list(NOMBRES.values())].to_string())
principal = diferencia("features", "isdb_0.25").loc[list(NOMBRES.values())]
print("\\nPaso 2 - referencia local:")
print(principal.to_string())
print("\\nPaso 2 - control (cuánto aporta ISDB cuando va dentro):")
print(diferencia("features", "ranker").loc[list(NOMBRES.values())].to_string())
a1 = principal.loc["A1 (class 1)", "mean"]
print(f"\\nCondición local (A1 del paso 2 >= -0.005 respecto a la referencia): {a1:+.4f} -> "
      f"{'CUMPLE' if a1 >= -0.005 else 'NO CUMPLE'}")
""")

findings()

md("""
## 2. ¿Deja de castigar a las correctas sin espectro simulado?

**Qué analizamos:** la ganancia sobre el control, separando las moléculas cuya correcta **está cubierta** de las
que **no**, para las dos formas de usar ISDB: por fuera (referencia, peso 0.25) y dentro (paso 2).

**Qué hallazgo buscamos:** la razón de ser del paso 2 era que la pérdida en las no cubiertas (A2 −0.033, A1 −0.031
por fuera) desapareciera sin perder la ganancia en las cubiertas. Y un aviso: si el paso 2 **gana** en las cubiertas
mucho más que la referencia, puede estar usando "estar en ISDB" como pista en sí misma. En report A la correcta está
cubierta el 78 % de las veces; en el resto de cohortes, 40–43 %.
""")

code("""
cob = grupos.groupby("regime").agg(correcta_cubierta=("truth_covered", "mean"), candidatos_cubiertos=("candidates_covered", "mean"))
cob.index = [NOMBRES[i] for i in cob.index]
print(cob.to_string(float_format=lambda v: f"{v:.1%}"))
fuera, dentro = diferencia("isdb_0.25", "ranker"), diferencia("features", "ranker")
tabla = pd.DataFrame({"por fuera (referencia)": fuera["mean"], "dentro (paso 2)": dentro["mean"], "n": fuera["n"]})
print("\\nGanancia sobre el control:")
print(tabla.to_string())
for nombre in NOMBRES.values():
    con, sin = (dentro.loc[f"{nombre}, truth {s}", "mean"] for s in ("has an ISDB spectrum", "without ISDB spectrum"))
    print(f"\\n{nombre}, paso 2 según la cobertura que tenga el test oculto:")
    for cobertura in (0.42, 0.60, 0.78):
        print(f"   {cobertura:.0%} de correctas cubiertas: {cobertura * con + (1 - cobertura) * sin:+.3f}")
""")

findings()

md("""
## 3. Qué mira el ranker del paso 2

**Qué analizamos:** en el modelo final (5 semillas), qué parte de lo que aprende viene de cada variable
("ganancia": cuánto mejora el ajuste cada vez que el modelo la usa para separar candidatos), y dentro del bloque
ISDB, cuánto es **parecido** (`isdb_score`, `isdb_z`, `isdb_rank`, `isdb_gap`) y cuánto es **cobertura**
(`isdb_covered`, `isdb_cov_share`).

**Qué hallazgo buscamos:** si el bloque ISDB pesa algo, y si lo que pesa es el parecido (la señal que queremos) o
la cobertura (la pista que puede no valer en el test oculto).
""")

code("""
import lightgbm as lgb

modelos = sorted((ROOT / "models" / "ranker").glob("ranker_gfi_ra_c1_0.8_s?.txt"))
peso = pd.concat([pd.Series(m.feature_importance("gain"), index=m.feature_name())
                  for m in (lgb.Booster(model_file=str(p)) for p in modelos)], axis=1).mean(axis=1)
peso = (peso / peso.sum()).sort_values(ascending=False)
print(f"{len(modelos)} modelos, {len(peso)} variables. Las 12 que más pesan:")
print(peso.head(12).to_string(float_format=lambda v: f"{v:.1%}"))
isdb = peso[peso.index.str.startswith("isdb_")]
print(f"\\nBloque ISDB: {isdb.sum():.1%} del total")
print(isdb.to_string(float_format=lambda v: f"{v:.1%}"))
cobertura = isdb[["isdb_covered", "isdb_cov_share"]].sum()
print(f"\\nDentro del bloque: parecido {(isdb.sum() - cobertura) / isdb.sum():.0%}, cobertura {cobertura / isdb.sum():.0%}")
""")

findings()

md("""
## 4. Molécula a molécula: paso 2 frente a la referencia local

**Qué analizamos:** para cada molécula (media de sus 5 sorteos), si el paso 2 acierta más, igual o menos que la
referencia local.

**Qué hallazgo buscamos:** si las dos formas de usar ISDB aciertan en las mismas moléculas (entonces da igual cuál)
o en moléculas distintas.
""")

code("""
for regimen, nombre in NOMBRES.items():
    m = grupos[grupos["regime"] == regimen].groupby("molecule")[["ranker", "isdb_0.25", "features"]].mean()
    dif = m["features"] - m["isdb_0.25"]
    print(f"{nombre}: {len(m)} moléculas; acierto medio control {m['ranker'].mean():.3f}, referencia {m['isdb_0.25'].mean():.3f}, "
          f"paso 2 {m['features'].mean():.3f}")
    print(f"   el paso 2 gana en {(dif > 0.01).sum()} ({(dif > 0.01).mean():.0%}), empata en {(dif.abs() <= 0.01).sum()} "
          f"({(dif.abs() <= 0.01).mean():.0%}), pierde en {(dif < -0.01).sum()} ({(dif < -0.01).mean():.0%})")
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "16_isdb_as_ranker_features.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
