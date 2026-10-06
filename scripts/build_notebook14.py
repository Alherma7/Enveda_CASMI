"""Writes notebooks/14_second_engine_stage1.ipynb (inventory sheet docs/research/2026-10-06-second-engine-inventory-sheet.md,
stage 1). Read-only: it reads data/processed/ranker_gf/results/ (gate-free ranker of 2026-10-01, report A never seen)
and data/processed/ranker_gf/results_with_ra/ (`scripts/train_ranker_gatefree.py --with-report-a`: report A inside the
folds, read out-of-fold). Refuses to overwrite a notebook whose findings are already filled in."""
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
# 14 — Segundo modelo, etapa 1: ¿el ranker estropea la Clase 1 porque nunca vio consultas como las del test?

Queremos un segundo modelo, con la receta que funciona en los notebooks públicos (un **ranker**: un modelo que
aprende a ordenar los candidatos a partir de muchas medidas), para contrastarlo con el nuestro (una **fórmula** que
suma tres señales con pesos fijos). El ranker que construimos el 1 de octubre ya sigue buena parte de esa receta,
pero no se envió porque hundía la Clase 1. Este cuaderno comprueba la explicación más barata de ese hundimiento.
**No calcula nada pesado**: lee las tablas que dejó `scripts/train_ranker_gatefree.py`.

**Vocabulario mínimo:**

- **Clase 1**: la molécula tiene un espectro de referencia en la librería. Hoy la resolvemos con una **compuerta**:
  si la coincidencia de librería es alta (0.8 o más), ese candidato va primero y no se discute.
- **Clase 2**: la molécula es conocida pero no tiene espectro de referencia; hay que elegir entre candidatos de la
  misma masa (isómeros).
- **Ranker sin compuerta**: ordena todos los candidatos con su propia puntuación, sin la regla anterior. Es como
  funciona el público.
- **Report A**: 250 productos naturales de Enveda medidos en el mismo tipo de aparato que el test (timsTOF). Es lo
  más parecido al test que tenemos. **A1** = tratados como Clase 1, **A2** = como Clase 2.
- **Antes**: el ranker se entrenó sin ver ninguna molécula de report A. **Ahora**: report A entra en el
  entrenamiento por turnos, y cada molécula se puntúa solo con modelos que no la vieron (validación cruzada).
- **Diferencia**: ranker menos fórmula, sobre las mismas moléculas. Negativo = el ranker lo hace peor que lo que
  tenemos enviado. El intervalo es de confianza al 95 %.
- **Pista que se comprueba**: en el código público, uno de los grupos reservados se llama `np` y los modelos finales
  se entrenan con todo. Si `np` son estas 250 moléculas (inferido, no confirmado), su ranker aprendió con las únicas
  consultas parecidas al test, y el nuestro no.

**Regla fijada antes de ejecutar** (hoja, regla 3): si la Clase 1 de report A sigue perdiendo más de 0.10, no se
pasa a la etapa 2 sin el visto bueno del usuario.
""")

code("""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
GF = ROOT / "data" / "processed" / "ranker_gf"
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:+.3f}")


def leer(carpeta, fichero):
    t = pd.read_csv(GF / carpeta / fichero).set_index("slice")
    return t[["mean", "ci_low", "ci_high", "n"]]
""")

md("""
## 1. Antes y después en report A

**Qué analizamos:** la diferencia ranker − fórmula en report A, con el ranker que nunca vio report A (antes) y con
el que la incluye por turnos (ahora). Cada condición se parte en dos: grupos donde el primer candidato de la
fórmula tiene coincidencia de librería y grupos donde no.

**Qué hallazgo buscamos:** que la fila "A1 (class 1)" suba de −0.40 hasta quedar por encima de −0.10. Si sube poco,
la falta de ejemplos parecidos al test no es la causa principal.
""")

code("""
antes = leer("results", "report_a.csv")
ahora = leer("results_with_ra", "report_a.csv")
tabla = pd.DataFrame({"antes": antes["mean"], "ahora": ahora["mean"], "ahora IC bajo": ahora["ci_low"],
                      "ahora IC alto": ahora["ci_high"], "moléculas": ahora["n"].astype(int)})
tabla["cambio"] = tabla["ahora"] - tabla["antes"]
print(tabla.to_string())
a1 = tabla.loc["A1 (class 1)"]
print(f"\\nClase 1 de report A: {a1['antes']:+.3f} -> {a1['ahora']:+.3f}; "
      f"listón de la regla 3 (mejor que -0.10): {'CUMPLE' if a1['ahora'] > -0.10 else 'NO CUMPLE'}")
""")

findings()

md("""
## 2. El resto de grupos: ¿cambia algo al añadir report A?

**Qué analizamos:** la misma diferencia en los grupos con los que ya se entrenaba: Clase 2, Clase 1 de librerías
públicas y Clase 1 timsTOF de moléculas tipo fármaco (esta última con fuga conocida: la red FPNet ya había visto
esos espectros, así que su número es optimista).

**Qué hallazgo buscamos:** que no empeoren. Y un dato que ya estaba: si la Clase 1 de librerías públicas sigue
negativa **aunque el ranker se entrena con ese tipo de grupo**, el problema no es solo de ejemplos.
""")

code("""
antes = leer("results", "regimes.csv")
ahora = leer("results_with_ra", "regimes.csv")
nombres = {"all": "todo junto", "class2": "Clase 2", "class1_np": "Clase 1, librerías públicas",
           "class1_tims": "Clase 1, timsTOF tipo fármaco (con fuga)", "class2_report_a": "Clase 2, report A",
           "class1_report_a": "Clase 1, report A"}
tabla = pd.DataFrame({"antes": antes["mean"], "ahora": ahora["mean"], "ahora IC bajo": ahora["ci_low"],
                      "ahora IC alto": ahora["ci_high"], "moléculas": ahora["n"]}).reindex(ahora.index)
tabla.index = [nombres.get(i, i) for i in tabla.index]
print(tabla.to_string())
""")

findings()

md("""
## 3. Contraste molécula a molécula en la Clase 1 de report A

**Qué analizamos:** para cada una de las 250 moléculas (media de sus 5 sorteos de espectros), el acierto de la
fórmula y el del ranker. "Acierto" aquí es el recíproco del puesto de la correcta: 1 = primera, 0.5 = segunda, 0 =
fuera de las 25.

**Qué hallazgo buscamos:** si el ranker pierde un poco en casi todas o se hunde en unas pocas; y si hay moléculas
donde gana. De eso depende que combinar los dos modelos tenga sentido.
""")

code("""
g = pd.read_parquet(GF / "results_with_ra" / "oof_groups.parquet")
a1 = g[g["regime"] == "class1_report_a"].groupby("molecule")[["rr_formula", "rr_ranker"]].mean()
dif = a1["rr_ranker"] - a1["rr_formula"]
n = len(a1)
print(f"moléculas: {n}; acierto medio fórmula {a1['rr_formula'].mean():.3f}, ranker {a1['rr_ranker'].mean():.3f}")
print(f"el ranker gana en {(dif > 0.01).sum()} ({(dif > 0.01).mean():.0%}), empata en {(dif.abs() <= 0.01).sum()} "
      f"({(dif.abs() <= 0.01).mean():.0%}), pierde en {(dif < -0.01).sum()} ({(dif < -0.01).mean():.0%})")
print(f"pierde más de 0.5 (de primera a tercera o peor) en {(dif < -0.5).sum()} moléculas, "
      f"que explican el {dif[dif < -0.5].sum() / dif.sum():.0%} de la pérdida total")
mejor = a1.max(axis=1).mean()
print(f"si para cada molécula pudiéramos elegir el mejor de los dos: {mejor:.3f} "
      f"(fórmula sola {a1['rr_formula'].mean():.3f}) -> techo de combinar: {mejor - a1['rr_formula'].mean():+.3f}")
a2 = g[g["regime"] == "class2_report_a"].groupby("molecule")[["rr_formula", "rr_ranker"]].mean()
mejor2 = a2.max(axis=1).mean()
print(f"\\nClase 2 de report A ({len(a2)} moléculas): fórmula {a2['rr_formula'].mean():.3f}, ranker "
      f"{a2['rr_ranker'].mean():.3f}, el mejor de los dos {mejor2:.3f}")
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
out = Path(__file__).resolve().parent.parent / "notebooks" / "14_second_engine_stage1.ipynb"
if out.exists() and "_(pendiente de ejecución)_" not in out.read_text(encoding="utf-8"):
    raise SystemExit(f"{out} already has its findings filled in; not overwriting")
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out}")
