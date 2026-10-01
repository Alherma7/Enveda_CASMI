"""Writes notebooks/09_evidence_ranker.ipynb (evidence-ranker plan 2026-09-30, Task 6). Reads only the CSV/JSON
written by scripts/train_ranker_evidence.py (data/processed/ranker_ev/results/) and the builder's build.json."""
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
# 09 — Ranker de evidencia (paso 1)

Nuestros rankers anteriores solo aprendían una regla ("un candidato con acierto de librería por debajo de la
compuerta es incorrecto"), que en el test falla (notebook 08, estudio de Opus). Este ranker **no puede aprenderla**:
los candidatos con acierto de librería se quedan en el hueco que les da la fórmula y el modelo solo reordena los que
no tienen ninguno, usando evidencia nueva: **fragmentación con parsimonia** (qué parte del espectro explican los
trozos que salen al romper 1-2 enlaces del candidato) y las **vistas de FPNet por separado**.
Spec `docs/superpowers/specs/2026-09-30-evidence-ranker-design.md`, plan `docs/superpowers/plans/2026-09-30-evidence-ranker.md`.

**Cómo leerlo:** lo local es solo un **filtro** (report A no sabe juzgar modelos entrenados). Filtros fijados antes:
(a) control de fontanería exacto; (b) ganancia con IC > 0 en al menos 3 de las 5 fuentes; (e) clase 1 ≥ −0.005.
Si pasa, un único envío con predicción escrita antes; se adopta solo si el LB llega a **≥ 0.340**.
Referencia sin evidencia (mismo orden fijado, features antiguos): −0.006 fuera de pliegue, −0.015 en report A.
""")

md(r"""
## 1. Tablas y control de fontanería

**Qué analizamos:** el resumen del constructor (`build.json`: moléculas, recall, grupos con candidatos demasiado
grandes para fragmentar con dos cortes) y el control: con la puntuación de la fórmula, el orden fijado debe dar
exactamente el RR de la fórmula.

**Qué hallazgo buscamos:** `differing = 0`; pocos grupos solo con fragmentos de un corte.
""")

code(r"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
D = ROOT / "data/processed/ranker_ev"
R = D / "results"
pd.set_option("display.width", 200)
build = json.loads((D / "build.json").read_text())
print({k: build.get(k) for k in ("molecules", "recall", "realized_spectra_per_molecule", "groups_one_cut_only", "seconds")})
print("control:", json.loads((R / "plumbing.json").read_text()))
print("entrenamiento:", {k: v for k, v in json.loads((R / "run.json").read_text()).items() if k != "features"})
""")
findings()

md(r"""
## 2. Ganancia fuera de pliegue por fuente (filtro b) y sin fragmentación

**Qué analizamos:** ranker − fórmula, cada molécula puntuada por modelos que no la vieron, por fuente de consulta,
con IC por molécula. Y el mismo ranker sin los features `frag_*` (ablación).

**Qué hallazgo buscamos:** IC > 0 en al menos 3 de las 5 fuentes; y que quitar la fragmentación reste ganancia (si
no, esos features son peso muerto).
""")

code(r"""
src = pd.read_csv(R / "sources.csv")
print(src.round(4).to_string(index=False))
by_source = src[src["slice"] != "all"]
print(f"\nfuentes con IC > 0: {(by_source['ci_low'] > 0).sum()} de {len(by_source)}")
print("\nablación:")
print(pd.read_csv(R / "ablation.csv").round(4).to_string(index=False))
""")
findings()

md(r"""
## 3. Dónde gana y clase 1 (filtro e)

**Qué analizamos:** la ganancia repartida según la posición que la fórmula le daba a la respuesta correcta, y la
clase 1 (tablas `ranker_c1_ev`, fuera de pliegue).

**Qué hallazgo buscamos:** ganancia en las posiciones 2-25 (donde se puede subir); clase 1 ≥ −0.005 (por
construcción solo se mueven respuestas correctas sin acierto de librería).
""")

code(r"""
print(pd.read_csv(R / "by_formula_rank.csv").round(4).to_string(index=False))
print()
print(pd.read_csv(R / "class1.csv").round(4).to_string(index=False))
""")
findings()

md(r"""
## 4. Report A (una sola mirada) y decisión

**Qué analizamos:** el conjunto final de modelos sobre report A (clase 2 y clase 1). **No decide nada**: report A
sobrevaloró todos los modelos entrenados anteriores; se anota para compararlo con el LB.

**Qué hallazgo buscamos:** los filtros (a), (b) y (e) juntos deciden si se envía.
""")

code(r"""
print(pd.read_csv(R / "report_a.csv").round(4).to_string(index=False))
ok_a = json.loads((R / "plumbing.json").read_text())["differing"] == 0
ok_b = (by_source["ci_low"] > 0).sum() >= 3
ok_e = pd.read_csv(R / "class1.csv")["mean"].iloc[0] >= -0.005
print(f"\nfiltro a {ok_a}, filtro b {ok_b}, filtro e {ok_e} ->", "SE ENVÍA" if ok_a and ok_b and ok_e else "NO SE ENVÍA")
""")
findings()

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).resolve().parent.parent.joinpath("notebooks/09_evidence_ranker.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
