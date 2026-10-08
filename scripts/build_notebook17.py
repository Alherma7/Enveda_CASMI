"""Writes notebooks/17_iceberg_with_ranker.ipynb (sheet docs/research/2026-10-08-iceberg-with-ranker-sheet.md, step 0).
Read-only: it reads data/processed/iceberg/ranker_posthoc/ written by `scripts/iceberg_ranker_posthoc.py`. Refuses to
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
# 17 — ICEBERG sobre el ranker, paso 0: ¿hace daño sumar un simulador moderno a la referencia?

La referencia (kernel v35, 0.359 en el LB) ordena los candidatos con el **ranker** y le suma **ISDB** con peso 0.25.
Este cuaderno mira qué pasa en local si además se suma **ICEBERG**, sin reentrenar nada y sin GPU. No calcula nada
pesado: lee las tablas que dejó `scripts/iceberg_ranker_posthoc.py`.

**Vocabulario mínimo:**

- **Simulador de espectros**: programa que, a partir de la estructura de un candidato, predice el espectro que daría
  en el aparato. Si el espectro medido se parece al simulado, ese candidato sube.
- **ISDB**: espectros simulados con un programa antiguo (CFM-ID) para ~149.000 productos naturales. Solo un tercio
  de nuestros candidatos tiene uno.
- **ICEBERG**: simulador moderno (2025). Los espectros de los candidatos de report A y B se simularon el 2026-10-05;
  cubre a casi todos (98–99 %).
- **Cómo se suma**: orden = z(ranker) + 0.25 · z(ISDB) + a · z(ICEBERG). "z" pone cada señal en la misma escala dentro
  de los candidatos de una molécula; un candidato sin espectro simulado recibe 0.
- **a**: el peso de ICEBERG. **a = 0.5 es el que decide** (valor inicial de la receta pública); 0.25 y 1.0 se
  muestran solo para ver la forma. No se elige el mejor.
- **Report A**: 250 productos naturales de Enveda, medidos en el mismo tipo de aparato que el test. **A1** = tratados
  como Clase 1 (tienen espectro de referencia), **A2** = como Clase 2 (no lo tienen).
- **Report B (B2)**: 500 moléculas poco estudiadas de librerías públicas, tratadas como Clase 2.
- **Vistas / no vistas**: ICEBERG se entrenó con una colección pública de espectros (MassSpecGym). Si entrenó con el
  espectro real de una molécula, con ella juega con ventaja; en el test eso no pasa con las moléculas de Clase 2.
  Por eso lo que cuenta son las **no vistas**.
- **Acierto**: recíproco del puesto de la molécula correcta (1 = primera, 0.5 = segunda, 0 = fuera de las 25).
- **Diferencia**: con ICEBERG menos la referencia, sobre las mismas moléculas. Intervalo de confianza al 95 %.

**En qué se apoya:** un notebook público (con los simuladores caídos, 0.393 frente a 0.415 declarado; no es una
ablación limpia) y medida propia (releyendo las tablas del 10-05, ICEBERG rinde igual o más que ISDB en report B no
vistas, y a ISDB el LB le dio +0.019 sobre el ranker). Ningún artículo.

**Lectura fijada antes de ejecutar** (hoja): decide a = 0.5. Se pasa al paso 1 (simular en la inferencia y sonda al
LB) si A1 ≥ −0.005 **y** B2 no vistas ≥ 0 respecto a la referencia. Si falla una, la línea se cierra (fallo 2 de 2).
A2 no decide: solo 34 de sus moléculas son no vistas. **Predicción:** B2 no vistas entre +0.003 y +0.012; A1 entre
−0.005 y +0.005.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
POST = ROOT / "data" / "processed" / "iceberg" / "ranker_posthoc"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")
resumen = pd.read_csv(POST / "summary.csv")
grupos = pd.read_parquet(POST / "groups.parquet")
CORTES = ["A2 (class 2)", "A1 (class 1)", "B2 (class 2)"]
COLUMNAS = ["mean", "ci_low", "ci_high", "n"]


def fila(corte, brazo, menos="reference"):
    sel = resumen[(resumen["slice"] == corte) & (resumen["arm"] == brazo) & (resumen["minus"] == menos)]
    return sel.iloc[0][COLUMNAS]
""")

md("""
## 1. Comprobación y resultado que decide

**Qué analizamos:** primero, que las tablas son las mismas que usó el ranker: la diferencia ranker − fórmula debe
repetir lo registrado (A2 +0.088, A1 −0.002) y la referencia − ranker lo que dio ISDB (A2 +0.044, A1 +0.018).
Después, la diferencia "con ICEBERG (a = 0.5) − referencia" en los dos cortes que deciden.

**Qué hallazgo buscamos:** A1 ≥ −0.005 y B2 no vistas ≥ 0.
""")

code("""
print("Comprobación:")
print(pd.DataFrame({c: fila(c, "ranker", "formula") for c in CORTES}).T.to_string())
print("\\nReferencia (ranker + 0.25 ISDB) - ranker solo:")
print(pd.DataFrame({c: fila(c, "reference", "ranker") for c in CORTES}).T.to_string())
a1 = fila("A1 (class 1)", "ice_0.5")
b2 = fila("B2 (class 2), not seen by ICEBERG", "ice_0.5")
print("\\nCon ICEBERG (a = 0.5) - referencia:")
print(pd.DataFrame({"A1, todas": a1, "B2, no vistas": b2}).T.to_string())
pasa = a1["mean"] >= -0.005 and b2["mean"] >= 0
print(f"\\nA1 >= -0.005: {a1['mean']:+.4f} -> {'CUMPLE' if a1['mean'] >= -0.005 else 'NO CUMPLE'}")
print(f"B2 no vistas >= 0: {b2['mean']:+.4f} -> {'CUMPLE' if b2['mean'] >= 0 else 'NO CUMPLE'}")
print("Paso 1:", "ABIERTO" if pasa else "CERRADO")
""")

findings()

md("""
## 2. Vistas frente a no vistas

**Qué analizamos:** la misma diferencia (a = 0.5) separando las moléculas con las que ICEBERG entrenó de las que no,
en los tres cortes.

**Qué hallazgo buscamos:** cuánto de la ganancia es ventaja por haber visto el espectro real (no se repetirá en la
Clase 2 del test) y qué queda en las no vistas. En report A las no vistas son solo 34–36: su intervalo será ancho.
""")

code("""
filas = {}
for corte in CORTES:
    for nombre, sufijo in (("todas", ""), ("vistas", ", seen by ICEBERG"), ("no vistas", ", not seen by ICEBERG")):
        filas[(corte, nombre)] = fila(corte + sufijo, "ice_0.5")
print(pd.DataFrame(filas).T.to_string())
""")

findings()

md("""
## 3. ¿Arregla el defecto de ISDB?

**Qué analizamos:** ISDB perjudica a las moléculas cuya estructura correcta no tiene espectro simulado en ISDB
(notebooks 15 y 16). ICEBERG cubre a casi todos los candidatos. Se separan las moléculas según si la correcta tiene
o no espectro de ISDB, y se miran dos diferencias: lo que hace ISDB (referencia − ranker) y lo que añade ICEBERG
(con ICEBERG − referencia).

**Qué hallazgo buscamos:** si ICEBERG aporta información donde ISDB no llega, su ganancia debe estar sobre todo en
las moléculas sin espectro de ISDB, y debe compensar lo que ISDB les quita.
""")

code("""
cob = grupos.groupby("slice").agg(correcta_en_ISDB=("truth_isdb", "mean"), correcta_en_ICEBERG=("truth_iceberg", "mean"),
                                  candidatos_en_ISDB=("candidates_isdb", "mean"), candidatos_en_ICEBERG=("candidates_iceberg", "mean"))
print(cob.to_string(float_format=lambda v: f"{v:.1%}"))
filas = {}
for corte in CORTES:
    for nombre, sufijo in (("correcta con ISDB", ", truth has an ISDB spectrum"), ("correcta sin ISDB", ", truth without ISDB spectrum")):
        isdb, ice = fila(corte + sufijo, "reference", "ranker"), fila(corte + sufijo, "ice_0.5")
        filas[(corte, nombre)] = {"ISDB sobre ranker": isdb["mean"], "ICEBERG sobre referencia": ice["mean"],
                                  "ci_low": ice["ci_low"], "ci_high": ice["ci_high"], "n": int(ice["n"])}
print()
print(pd.DataFrame(filas).T.to_string())
""")

findings()

md("""
## 4. Forma: pesos y variantes (no deciden)

**Qué analizamos:** la diferencia frente a la referencia con a = 0.25, 0.5 y 1.0; con ICEBERG **en lugar de** ISDB
(`iceonly_0.5`); y con ICEBERG apagado en las moléculas que tienen una coincidencia de librería ≥ 0.9, como hace la
receta pública (`ice_0.5_nolib`). Y, molécula a molécula, cuántas suben y cuántas bajan con a = 0.5.

**Qué hallazgo buscamos:** si el resultado depende mucho del peso (mala señal: habría que afinarlo contra el LB) y
si apagarlo con librería protege la Clase 1. Ninguna de estas variantes se elige aquí.
""")

code("""
brazos = ["ice_0.25", "ice_0.5", "ice_1.0", "iceonly_0.5", "ice_0.5_nolib"]
cortes = ["A1 (class 1)", "A1 (class 1), not seen by ICEBERG", "A2 (class 2), not seen by ICEBERG",
          "B2 (class 2), not seen by ICEBERG", "B2 (class 2)"]
print(pd.DataFrame({c: {b: fila(c, b)["mean"] for b in brazos} for c in cortes}).T.to_string())
print()
for corte in CORTES:
    m = grupos[grupos["slice"] == corte].groupby("molecule")[["reference", "ice_0.5"]].mean()
    dif = m["ice_0.5"] - m["reference"]
    print(f"{corte}: {len(m)} moléculas; con ICEBERG sube {(dif > 0.01).sum()} ({(dif > 0.01).mean():.0%}), igual "
          f"{(dif.abs() <= 0.01).sum()} ({(dif.abs() <= 0.01).mean():.0%}), baja {(dif < -0.01).sum()} ({(dif < -0.01).mean():.0%}); "
          f"media de las que suben {dif[dif > 0.01].mean():+.3f}, de las que bajan {dif[dif < -0.01].mean():+.3f}")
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "17_iceberg_with_ranker.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
