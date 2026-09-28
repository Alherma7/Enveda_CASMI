"""Writes notebooks/06_ranker.ipynb (sub-project C plan, Task 7). Kept as a script so the code
cells are reviewable as plain Python; findings are filled in the notebook itself."""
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
# 06 — Ranker entrenado (sub-proyecto C)

Hoy el orden de los candidatos que no pasan la compuerta de librería (similitud < 0.8) sale de una **suma a mano**:
`librería + 16·primos + 4·FPNet`. Aquí entrenamos un modelo (LightGBM, objetivo de ranking) que aprende a combinar
esas señales, con moléculas que FPNet **no vio** al entrenar. Spec: `docs/superpowers/specs/2026-09-28-subproject-c-ranker-design.md`.

**En sencillo:** en vez de fijar nosotros cuánto vale cada pista, dejamos que un modelo lo aprenda de ejemplos
donde sabemos la respuesta. El banco local solo **filtra** (no enviamos si pierde claramente); quien decide es el
leaderboard (política de validación del README).
""")

md(r"""
## 1. Preparación

**Qué analizamos:** la tabla construida por `scripts/build_ranker_dataset.py`: una fila por candidato, un grupo por
(molécula, sorteo). Cohortes: ajuste (1.500) y B (500) = limpias; A (250) = solo filtro final; `internal_val_np`
(1.093) = casi limpias (eligieron el checkpoint de FPNet).

**Qué hallazgo buscamos:** tamaños esperados; recall (verdad entre los candidatos) alto en A, B e `internal_val_np`
(~0.9 en la prueba reducida) y **bajo en ajuste (~0.4)**, porque esa cohorte no se filtró a COCONUT y la verdad solo
cuenta como candidata si está en COCONUT (los grupos sin verdad puntúan 0 en ambos brazos y no entrenan); espectros
por molécula algo por debajo del 3.03 del test (cada molécula aporta como mucho los que tiene).
""")

code(r"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import channel2, config, ranker, ranker_eval, ranker_features

DIR = config.DATA_PROCESSED_DIR / "ranker"
TAU = channel2.SHIPPED_PARAMS.gate_tau
COLS = [*ranker_features.FEATURES, "label", "group", "molecule", "draw", "gated", "mass_error_da"]
groups = pd.read_parquet(DIR / "groups.parquet")
table = {c: pd.read_parquet(DIR / f"{c}.parquet", columns=COLS) for c in ("tuning", "report_b", "report_a", "internal_val_np")}
print(json.loads((DIR / "build.json").read_text()))
print(groups.groupby("cohort").agg(moleculas=("molecule", "nunique"), grupos=("group", "size"),
                                   recall=("truth_in_candidates", "mean"), formula_rr=("formula_rr", "mean"),
                                   candidatos_mediana=("n_candidates", "median")).round(4).to_string())
print({c: f"{len(f):,} filas" for c, f in table.items()})
""")
findings()

md(r"""
## 2. Control de fontanería (obligatorio)

**Qué analizamos:** puntuamos cada grupo con la columna `formula_score` usando el camino de evaluación del ranker
(`order_candidates` + `group_rr`) y lo comparamos con el RR que calculó, al construir la tabla, el código
**independiente** del banco actual (`class2eval.channel2_rr`).

**Qué hallazgo buscamos (escrito antes):** diferencia **0** en todos los grupos, con una sola excepción admitida:
grupos donde la verdad **empata exactamente** en `formula_score` con otro candidato una vez guardado en float32 (7
cifras). Son estructuras con la misma huella (mismo `f·z`, mismos primos); en float64 su orden lo decide ruido
aritmético (~1e-12) y en float32 el error de masa, ninguno con significado (primera ejecución: 2 de 10.150 grupos, en
ajuste). Cualquier discrepancia **sin** ese empate → **paramos**: las variables o el orden no son los del envío de
0.317 y nada de lo que sigue sería fiable.
""")

code(r"""
control = {}
for c, frame in table.items():
    rr = ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(), TAU)
    ref = groups.set_index("group").loc[rr.index, "formula_rr"]
    bad = rr.index[np.abs(rr.to_numpy() - ref.to_numpy()) > 1e-12]
    unexplained = []
    for grp in bad:
        part = frame[frame["group"] == grp]
        truth = part.loc[part["label"] == 1, "formula_score"].iloc[0]
        if (part["formula_score"] == truth).sum() < 2:  # no float32 tie with the truth
            unexplained.append(grp)
    control[c] = {"grupos": len(rr), "distintos": len(bad), "sin_empate": len(unexplained),
                  "diferencia_media": round(float((rr - ref).mean()), 6)}
print(pd.DataFrame(control).T.to_string())
assert all(v["sin_empate"] == 0 for v in control.values()), "control fallido: parar"
""")
findings()

md(r"""
## 3. Paso 1a — Validación cruzada en las cohortes limpias (ajuste + B)

**Qué analizamos:** 5 particiones por molécula (sus 5 sorteos juntos). Cada partición se puntúa con un modelo
entrenado en las otras (menos una, usada para parar a tiempo). Comparamos el RR@25 por molécula del ranker con el de
la fórmula enviada, sobre los mismos candidatos.

**Qué hallazgo buscamos (escrito antes):** IC 95% bootstrap pareado de (ranker − fórmula). **IC entero < 0 → no se
envía.** Cualquier otro resultado sigue adelante (el tamaño lo decide el leaderboard, no este banco).
""")

code(r"""
clean = pd.concat([table["tuning"], table["report_b"]], ignore_index=True)
clean_groups = groups[groups["cohort"].isin(["tuning", "report_b"])]
folds = ranker_eval.assign_folds(clean_groups["molecule"])
formula_clean = ranker_eval.molecule_rr(clean_groups, clean_groups.set_index("group")["formula_rr"])
oof, iters = ranker_eval.cross_validate(clean, clean_groups, folds, gate_tau=TAU)
print(f"fórmula {formula_clean.mean():.4f} | ranker {oof.mean():.4f} | iteraciones {iters}")
print("ranker − fórmula:", ranker_eval.paired_delta(oof, formula_clean))
""")
findings()

md(r"""
## 4. Paso 1b — ¿Ayuda añadir `internal_val_np` al entrenamiento?

**Qué analizamos:** las mismas particiones; en cada una entrenamos **con** y **sin** las moléculas de validación
interna de FPNet, y medimos solo en la partición limpia apartada.

**Qué hallazgo buscamos (escrito antes):** si la media de (con − sin) es > 0 se quedan (`USE_EXTRA = True`); si no,
fuera. Se anota el IC sea cual sea.
""")

code(r"""
extra = set(groups.loc[groups["cohort"] == "internal_val_np", "molecule"])
both = pd.concat([clean, table["internal_val_np"]], ignore_index=True)
oof_x, iters_x = ranker_eval.cross_validate(both, clean_groups, folds, extra_molecules=extra, gate_tau=TAU)
d = ranker_eval.paired_delta(oof_x, oof)
USE_EXTRA = d["mean"] > 0
print(f"con extra {oof_x.mean():.4f} | sin {oof.mean():.4f} | con − sin {d} | USE_EXTRA = {USE_EXTRA}")
print("con extra − fórmula:", ranker_eval.paired_delta(oof_x, formula_clean))
""")
findings()

md(r"""
## 5. Paso 2 — Curva de aprendizaje (¿hacen falta más datos?)

**Qué analizamos:** RR fuera de muestra entrenando con 25%, 50% y 100% de las moléculas de entrenamiento.

**Qué hallazgo buscamos (escrito antes):** si (100% − 50%) tiene IC entero > 0, la curva sigue subiendo → se
redacta la propuesta de fase 2 (reentrenar FPNet por particiones para tener más moléculas fuera de muestra, con las
horas de GPU frente a la cuota). Si no, no hay fase 2.
""")

code(r"""
base, extra_set = (both, extra) if USE_EXTRA else (clean, frozenset())
curve = {1.0: oof_x if USE_EXTRA else oof}
for f in (0.25, 0.5):
    curve[f], _ = ranker_eval.cross_validate(base, clean_groups, folds, extra_molecules=extra_set, fraction=f, gate_tau=TAU)
print({f: round(s.mean(), 4) for f, s in sorted(curve.items())})
print("100% − 50%:", ranker_eval.paired_delta(curve[1.0], curve[0.5]))
print("50% − 25%:", ranker_eval.paired_delta(curve[0.5], curve[0.25]))
""")
findings()

md(r"""
## 6. Pasos 3 y 4 — Modelo final e informe A (una sola mirada)

**Qué analizamos:** entrenamos el modelo final con todas las moléculas de entrenamiento elegidas (número de rondas =
mediana de la validación cruzada) y lo miramos **una vez** en el informe A (np-examples, 250 moléculas, 5 sorteos)
frente a la fórmula. Nada se ajusta con este resultado. Guardamos el modelo y una muestra de 200 filas con sus
puntuaciones esperadas para la auto-comprobación en Kaggle.

**Qué hallazgo buscamos (escrito antes):** IC de (ranker − fórmula) en A. **IC entero < 0 → no se envía.** Sabemos que
este banco no predice el tamaño del efecto en el leaderboard (README), así que solo filtra.
""")

code(r"""
rounds = int(np.median(iters_x if USE_EXTRA else iters))
final = ranker.train(base[~base["gated"]], num_boost_round=rounds)
ra, ra_groups = table["report_a"], groups[groups["cohort"] == "report_a"]
rr_model = ranker_eval.molecule_rr(ra_groups, ranker_eval.group_rr(ra, ranker.predict(final, ra), TAU))
rr_formula = ranker_eval.molecule_rr(ra_groups, ra_groups.set_index("group")["formula_rr"])
print(f"rondas {rounds} | A fórmula {rr_formula.mean():.4f} | A ranker {rr_model.mean():.4f}")
print("A: ranker − fórmula:", ranker_eval.paired_delta(rr_model, rr_formula))
gain = pd.Series(final.feature_importance("gain"), index=final.feature_name())
print((gain / gain.sum()).sort_values(ascending=False).round(3).to_string())
MODEL = ROOT / "models/ranker/ranker_r1r2.txt"
ranker.save(final, MODEL)
check = ra.head(200)[list(ranker_features.FEATURES)].copy()
check["expected"] = ranker.predict(final, check)
check.to_parquet(MODEL.with_name("ranker_check.parquet"), index=False)
print("guardado:", MODEL, "|", final.num_trees(), "árboles")
""")
findings()

md(r"""
## 7. Variante sin `lib` (añadida tras el hallazgo de la sección 6)

**Qué analizamos:** el modelo de la sección 6 se entrenó solo con grupos de clase 2, donde todo candidato con
coincidencia de librería es incorrecto; una prueba de sensibilidad mostró que castiga la librería por debajo de la
compuerta (verdad con `lib` 0.3-0.79 en informe A: RR 0.65 → 0.10). Aquí entrenamos la **misma receta sin `lib` ni
`max_lib`** (la librería sigue entrando a través de `formula_score`), la comparamos en la misma validación cruzada y
repetimos la prueba de sensibilidad para los dos modelos. Ambos van al leaderboard (decisión del usuario,
2026-09-28): la diferencia entre los dos mide en el test real cuánto cuesta el problema de clase 1.

**Qué hallazgo buscamos (escrito antes):** (1) validación cruzada (clase 2): sin `lib` − con `lib`, IC 95%; se espera
una pérdida pequeña o nula (la librería casi no discrimina en clase 2). (2) Sensibilidad: con el modelo sin `lib`, el
RR de la verdad **no debe caer** al subirle la `lib` por debajo de 0.8 (como en la fórmula). (3) Informe A (segunda
mirada, solo como filtro de este modelo nuevo): IC de (sin `lib` − fórmula) no entero < 0.
""")

code(r"""
NOLIB = [f for f in ranker_features.FEATURES if f not in ("lib", "max_lib")]
oof_nl, iters_nl = ranker_eval.cross_validate(base, clean_groups, folds, extra_molecules=extra_set,
                                              feature_names=NOLIB, gate_tau=TAU)
print(f"CV: sin lib {oof_nl.mean():.4f} | con lib {curve[1.0].mean():.4f} | fórmula {formula_clean.mean():.4f}")
print("sin lib − con lib:", ranker_eval.paired_delta(oof_nl, curve[1.0]))
print("sin lib − fórmula:", ranker_eval.paired_delta(oof_nl, formula_clean))

final_nl = ranker.train(base[~base["gated"]], feature_names=NOLIB, num_boost_round=int(np.median(iters_nl)))


def with_truth_lib(frame, value):
    # la verdad recibe `lib` = value (por debajo de la compuerta); la fórmula lo suma como en el envío
    out = frame.copy()
    truth = out["label"] == 1
    out.loc[truth, "lib"] = value
    out.loc[truth, "formula_score"] = out.loc[truth, "formula_score"] + value
    out["max_lib"] = out.groupby("group")["lib"].transform("max").astype(np.float32)
    return out


rows = []
for value in (0.0, 0.3, 0.5, 0.7, 0.79):
    probe = with_truth_lib(ra, value)
    rows.append({"lib_verdad": value,
                 "fórmula": ranker_eval.group_rr(probe, probe["formula_score"].to_numpy(), TAU).mean(),
                 "con lib": ranker_eval.group_rr(probe, ranker.predict(final, probe), TAU).mean(),
                 "sin lib": ranker_eval.group_rr(probe, ranker.predict(final_nl, probe), TAU).mean()})
print(pd.DataFrame(rows).round(4).to_string(index=False))

rr_nl = ranker_eval.molecule_rr(ra_groups, ranker_eval.group_rr(ra, ranker.predict(final_nl, ra), TAU))
print(f"A: sin lib {rr_nl.mean():.4f} | con lib {rr_model.mean():.4f} | fórmula {rr_formula.mean():.4f}")
print("A: sin lib − fórmula:", ranker_eval.paired_delta(rr_nl, rr_formula))
gain = pd.Series(final_nl.feature_importance("gain"), index=final_nl.feature_name())
print((gain / gain.sum()).sort_values(ascending=False).round(3).to_string())
MODEL_NL = ROOT / "models/ranker/ranker_r1r2_nolib.txt"
ranker.save(final_nl, MODEL_NL)
check_nl = ra.head(200)[NOLIB].copy()
check_nl["expected"] = ranker.predict(final_nl, check_nl)
check_nl.to_parquet(MODEL_NL.with_name("ranker_r1r2_nolib_check.parquet"), index=False)
print("guardado:", MODEL_NL, "|", final_nl.num_trees(), "árboles")
""")
findings()

md(r"""
## 8. Entrenamiento con clase 1 + clase 2 (tras el par del leaderboard)

**Qué analizamos:** en el leaderboard, el ranker entrenado solo con clase 2 perdió (con `lib` 0.247, sin `lib` 0.297,
fórmula 0.317): el test tiene mucha clase 1 por debajo de la compuerta y el modelo nunca vio una coincidencia de
librería que **fuese** la respuesta. Aquí añadimos grupos en **condición clase 1** (`data/processed/ranker_c1/`: cada
molécula consulta desde una librería y conserva sus espectros de las otras como referencia pública; informe A en esta
condición = "A1" del notebook 05) y entrenamos con las dos condiciones mezcladas en su proporción natural, con las 16
variables. La validación cruzada usa las mismas particiones por molécula y se puntúa **por separado** en cada condición.

**Qué hallazgo buscamos (escrito antes):** (1) control exacto en la tabla nueva (solo empates float32 admitidos);
(2) validación cruzada: mezclado − fórmula en clase 2 y en clase 1, cada uno con su IC; (3) sensibilidad: la verdad no
debe hundirse al subir su `lib`; (4) informe A: **se envía si en A1 el IC de (mezclado − fórmula) no es entero < 0 y
en A2 la media es > 0**.
""")

code(r"""
DIR1 = config.DATA_PROCESSED_DIR / "ranker_c1"
OFFSET = int(groups["group"].max()) + 1  # ids de grupo de la tabla clase 1 empiezan en 0: se desplazan
groups1 = pd.read_parquet(DIR1 / "groups.parquet").assign(group=lambda d: d["group"] + OFFSET)
table1 = {c: pd.read_parquet(DIR1 / f"{c}.parquet", columns=COLS).assign(group=lambda d: d["group"] + OFFSET)
          for c in ("tuning", "report_a", "internal_val_np")}
build1 = json.loads((DIR1 / "build.json").read_text())
print({k: build1[k] for k in ("molecules", "recall", "truth_lib_positive", "truth_gated", "seconds")})
for c, frame in table1.items():
    rr = ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(), TAU)
    ref = groups1.set_index("group").loc[rr.index, "formula_rr"]
    bad = rr.index[np.abs(rr.to_numpy() - ref.to_numpy()) > 1e-12]
    unexplained = []
    for g in bad:  # admitted: exact float32 truth ties -- on formula_score, or on lib among gated candidates
        part = frame[frame["group"] == g]
        truth = part[part["label"] == 1].iloc[0]
        if truth["gated"]:
            tied = (part["gated"] & (part["lib"] == truth["lib"])).sum() > 1
        else:
            tied = (part["formula_score"] == truth["formula_score"]).sum() > 1
        if not tied:
            unexplained.append(g)
    print(f"control {c}: {len(rr)} grupos, {len(bad)} distintos, {len(unexplained)} sin empate")
    assert not unexplained, "control fallido: parar"

# validación cruzada mezclada, puntuada por condición
mixed = pd.concat([base, table1["tuning"], table1["internal_val_np"]], ignore_index=True)
g1_clean = groups1[groups1["cohort"] == "tuning"]
rr_mixed, iters_mixed = ranker_eval.cross_validate(mixed, pd.concat([clean_groups, g1_clean]), folds,
                                                   extra_molecules=extra_set, gate_tau=TAU, by_group=True)
c2_mixed = ranker_eval.molecule_rr(clean_groups, rr_mixed)
c1_mixed = ranker_eval.molecule_rr(g1_clean, rr_mixed)
c1_formula = ranker_eval.molecule_rr(g1_clean, g1_clean.set_index("group")["formula_rr"])
print(f"CV clase 2: mezclado {c2_mixed.mean():.4f} | solo-clase-2 {curve[1.0].mean():.4f} | fórmula {formula_clean.mean():.4f}")
print("   mezclado − fórmula:", ranker_eval.paired_delta(c2_mixed, formula_clean))
print(f"CV clase 1 ({len(c1_formula)} moléculas): mezclado {c1_mixed.mean():.4f} | fórmula {c1_formula.mean():.4f}")
print("   mezclado − fórmula:", ranker_eval.paired_delta(c1_mixed, c1_formula))

final_mx = ranker.train(mixed[~mixed["gated"]], num_boost_round=int(np.median(iters_mixed)))
rows = []
for value in (0.0, 0.3, 0.5, 0.7, 0.79):
    probe = with_truth_lib(ra, value)
    rows.append({"lib_verdad": value,
                 "fórmula": ranker_eval.group_rr(probe, probe["formula_score"].to_numpy(), TAU).mean(),
                 "mezclado": ranker_eval.group_rr(probe, ranker.predict(final_mx, probe), TAU).mean()})
print(pd.DataFrame(rows).round(4).to_string(index=False))

ra1, ra1_groups = table1["report_a"], groups1[groups1["cohort"] == "report_a"]
a2_mx = ranker_eval.molecule_rr(ra_groups, ranker_eval.group_rr(ra, ranker.predict(final_mx, ra), TAU))
a1_mx = ranker_eval.molecule_rr(ra1_groups, ranker_eval.group_rr(ra1, ranker.predict(final_mx, ra1), TAU))
a1_formula = ranker_eval.molecule_rr(ra1_groups, ra1_groups.set_index("group")["formula_rr"])
d_a2, d_a1 = ranker_eval.paired_delta(a2_mx, rr_formula), ranker_eval.paired_delta(a1_mx, a1_formula)
print(f"A2: mezclado {a2_mx.mean():.4f} | fórmula {rr_formula.mean():.4f} | {d_a2}")
print(f"A1: mezclado {a1_mx.mean():.4f} | fórmula {a1_formula.mean():.4f} | {d_a1}")
SEND = d_a1["ci_high"] >= 0 and d_a2["mean"] > 0
print("SE ENVÍA:", SEND)
gain = pd.Series(final_mx.feature_importance("gain"), index=final_mx.feature_name())
print((gain / gain.sum()).sort_values(ascending=False).round(3).to_string())
MODEL_MX = ROOT / "models/ranker/ranker_r1r2_mixed.txt"
ranker.save(final_mx, MODEL_MX)
check_mx = ra1.head(200)[list(ranker_features.FEATURES)].copy()
check_mx["expected"] = ranker.predict(final_mx, check_mx)
check_mx.to_parquet(MODEL_MX.with_name("ranker_r1r2_mixed_check.parquet"), index=False)
print("guardado:", MODEL_MX, "|", final_mx.num_trees(), "árboles")
""")
findings()

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).resolve().parent.parent.joinpath("notebooks/06_ranker.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
