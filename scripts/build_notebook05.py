"""Writes notebooks/05_harness_diagnosis.ipynb (plan 2026-09-26, Phase 1). Kept as a script so the
notebook's code cells are reviewable as plain Python; findings are filled in the notebook itself."""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


md(r"""
# 05 — Diagnóstico del banco de pruebas local

CASMI 2026. En el leaderboard, añadir FPNet al Canal 1 + 2 subió de **0.245** a **0.269** con nuestros pesos y
a **0.284** con los pesos públicos. Nuestro banco de pruebas local había predicho casi **nada** (-0.003 a +0.002).
Este notebook busca **por qué** (plan `docs/superpowers/plans/2026-09-26-harness-diagnosis-and-fpnet-retrain.md`,
Fase 1, hipótesis H1-H8).

**En sencillo:** el banco local es un "examen de prueba" que nos hacemos antes del examen real (Kaggle). Ha
fallado dos veces al predecir la nota. Aquí comprobamos si al menos sabe **ordenar** qué modelo es mejor, y en
qué tipo de moléculas se equivoca.

Informe A (`enveda-np-examples`) se mira aquí por **quinta vez**, solo para diagnóstico: de aquí no se elige
ningún `v`, modelo ni umbral (aprobado por el usuario el 2026-09-26).
""")

md(r"""
## 1. Preparación

**Qué analizamos:** cargamos los grupos congelados, la base de candidatos y **cuatro** variantes de FPNet: la
nuestra (`all`), la pública de un espectro (`public_s2`), la pública "fundida" (`public_m1`, lee todos los
espectros de la molécula juntos) y la media de las dos públicas (`public_s2m1`, lo que su autor envía).

**Qué hallazgo buscamos:** que todo cargue, que los bits de cada modelo casen con su fichero de huellas y que no
haya fugas entre entrenamiento y grupos de evaluación.
""")

code(r"""
import dataclasses
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import (analogs, candidates, channel1, channel2, class2eval, config, data, evaluate, features, fpnet,
                 fpnet_data, fpnet_train, spectra_store, submission)
from src import pool as pool_mod

cohorts = fpnet_data.load_cohorts()
pool = pool_mod.load_pool()
fps = {"fp_fpnet.npy": pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy"),
       "fp_public.npy": pool_mod.load_fpnet_fingerprints(name="fp_public.npy")}
SPECS = {  # nombre -> (checkpoint, vista, fichero de huellas)
    "all": (ROOT / "models/fpnet/all/best.pt", "single", "fp_fpnet.npy"),
    "public_s2": (ROOT / "models/fpnet/public/fp_single_s2.pt", "single", "fp_public.npy"),
    "public_m1": (ROOT / "models/fpnet/public/fp_merged_m1.pt", "merged", "fp_public.npy"),
}
COMBOS = {"public_s2m1": ("public_s2", "public_m1")}   # media de logits, como el notebook público
FP_OF = {**{n: s[2] for n, s in SPECS.items()}, "public_s2m1": "fp_public.npy"}
MODEL_NAMES = [*SPECS, *COMBOS]
models = {}
for name, (path, _view, fp_name) in SPECS.items():
    model, _bits = fpnet.load_checkpoint(path, "cuda")
    fpnet.check_compatible(model, fps[fp_name])
    models[name] = model
fpnet_data.assert_no_leak(set(cohorts["train"]) | set(cohorts["internal_val"]),
                          {k: cohorts[k] for k in fpnet_data.EVALUATION_COHORTS})

TRAIN = config.TRAIN_PARQUET
meta = data.load_metadata(TRAIN)
counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
WIDEST = channel2.Channel2Params(analog_window_da=200.0, n_analog=200)
OUT = ROOT / "data/processed/diagnosis"
OUT.mkdir(parents=True, exist_ok=True)
print({k: len(v) for k, v in cohorts.items()}, "| modelos:", MODEL_NAMES)
""")

md(r"""
**Qué analizamos (función de recogida):** la misma recogida de evidencias del notebook 04 §5 (Canal 1 + primos
+ FPNet, 5 sorteos con el número de espectros por molécula del test), con tres cambios: (1) cada modelo usa su
propio fichero de huellas y su vista (un espectro o fundida); (2) guardamos cuántos espectros tiene cada
molécula en cada sorteo y la familia de instrumento de la consulta y de sus 10 primos principales; (3) el
resultado se guarda en disco (`data/processed/diagnosis/*.pkl`) para no recalcularlo.
""")

code(r"""
def collect(tag, held_out, query_libs, keep_ref, check_leaks=True, draws=5, query_pool=None, counts_=None):
    cache = OUT / f"runs_{tag}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    t0 = time.time()
    held = set(held_out)
    if query_pool is None:
        query_pool = meta.index[meta["inchikey14"].isin(held) & meta["ingest_lib"].isin(query_libs)]
    draw_rows = [class2eval.sample_query_rows(meta, query_pool, counts if counts_ is None else counts_, seed=d)
                 for d in range(draws)]
    all_query = pd.Index(np.unique(np.concatenate([r.to_numpy() for r in draw_rows])))
    query_df = data.load_rows_by_position(TRAIN, all_query, columns=SPEC_COLS)
    query_df["molecule_id"] = query_df["inchikey14"]
    query_mass = features.neutral_mass(query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy())
    ref_meta = meta.loc[keep_ref]
    ref_mass = features.neutral_mass(ref_meta["precursor_mz"].to_numpy(), ref_meta["adduct"].to_numpy())
    ok = ~np.isnan(ref_mass)
    order = np.argsort(ref_mass[ok], kind="stable")
    lib_rows = ref_meta.index[ok][order][candidates.reachable_row_mask(ref_mass[ok][order], query_mass, 8.5)]
    library = candidates.build_reference_library(data.load_rows_by_position(TRAIN, lib_rows, columns=SPEC_COLS),
                                                 entropy_weight=True)
    rep = analogs.representative_rows(ref_meta)
    rep_df = data.load_rows_by_position(TRAIN, rep, columns=SPEC_COLS)
    index = analogs.build_analog_index(rep_df, pool)
    rep_family = dict(zip(rep_df["inchikey14"], [spectra_store.instr_family(x) for x in rep_df["instrument_type"]]))
    del rep_df
    print(f"[{time.time()-t0:6.0f}s] librería {len(lib_rows):,} filas; primos {len(index.inchikey14):,}", flush=True)
    encoded = spectra_store.encode_rows(query_df)
    row_z = {n: fpnet.predict_logits(models[n], encoded) for n, s in SPECS.items() if s[1] == "single"}
    position = pd.Series(np.arange(len(query_df)), index=query_df.index)
    runs = []
    for d, rows in enumerate(draw_rows):
        q = query_df.loc[rows]
        lib_pred = channel1.predict_channel1(q, library)
        if check_leaks:
            leaks = class2eval.check_no_leaks(lib_pred, index, held)
            assert not leaks["lib_leaks"] and not leaks["analog_leaks"], leaks
        evidence = {mid: channel2.gather_evidence(g, pool, index, WIDEST) for mid, g in q.groupby("molecule_id")}
        ids = q["molecule_id"].to_numpy(dtype=object)
        pos = position[rows].to_numpy()
        fp = {n: fpnet.average_by_molecule(z[pos], ids) for n, z in row_z.items()}
        for n, s in SPECS.items():
            if s[1] == "merged":
                fp[n] = fpnet.molecule_logits(models[n], q, "merged")
        for combo, parts in COMBOS.items():
            fp[combo] = {}
            for mid in evidence:
                found = [fp[p][mid] for p in parts if fp[p].get(mid) is not None]
                fp[combo][mid] = np.mean(found, axis=0) if found else None
        query_timstof = (q["instrument_type"].map(spectra_store.instr_family) == 0).groupby(q["molecule_id"]).mean()
        analog_timstof = {}
        for mid, ev in evidence.items():
            top = ev.analog_rows[np.argsort(-ev.analog_sims, kind="stable")[:10]]
            fams = [rep_family.get(k, 4) for k in index.inchikey14[top]]
            analog_timstof[mid] = float(np.mean([f == 0 for f in fams])) if fams else np.nan
        runs.append({"lib": lib_pred, "evidence": evidence, "fp": fp,
                     "n_spectra": q.groupby("molecule_id").size().to_dict(),
                     "query_timstof": query_timstof.to_dict(), "analog_timstof": analog_timstof})
        print(f"[{time.time()-t0:6.0f}s] sorteo {d}: {len(evidence)} moléculas, "
              f"{q.groupby('molecule_id').size().mean():.2f} espectros/molécula", flush=True)
    assert all(list(r["evidence"]) == list(runs[0]["evidence"]) for r in runs)
    result = (runs, index)
    with open(cache, "wb") as fh:
        pickle.dump(result, fh)
    return result
""")

md(r"""
**Qué analizamos (tabla por molécula):** para cada molécula, sorteo, modelo y peso `v`, su puntuación (RR@25)
dentro del Canal 2 con FPNet, más lo que puede explicarla: nº de espectros, nº de candidatos, mejor puntuación de
librería (Canal 1) de cualquier candidato y de la propia verdad, similitud del mejor primo, y la parte timsTOF de
la consulta y de sus primos. `v = 0` es el Canal 2 sin FPNet. La variante `fpmax0.5` apaga FPNet cuando la mejor
coincidencia de librería llega a 0.5 (sonda P4 del plan). Se guarda en `data/processed/diagnosis/<grupo>.parquet`.
""")

code(r"""
V_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)


def per_molecule_table(runs, index, excl, cohort, names=MODEL_NAMES):
    rows = []
    for d, run in enumerate(runs):
        for name in names:
            prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index, excl, run["fp"][name],
                                                fps[FP_OF[name]])
            variants = [(v, "base", dataclasses.replace(channel2.SHIPPED_PARAMS, v=v)) for v in V_GRID]
            variants.append((1.0, "fpmax0.5", dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0, fp_max_lib=0.5)))
            for v, variant, params in variants:
                rr = class2eval.channel2_rr(prep, params)
                for (mol, ev), p, r in zip(run["evidence"].items(), prep, rr):
                    lib = dict(run["lib"].get(mol, []))
                    rows.append({"cohort": cohort, "molecule": mol, "draw": d, "model": name, "v": v,
                                 "variant": variant, "rr": r, "n_spectra": run["n_spectra"][mol],
                                 "n_candidates": 0 if p is None else len(p.lib),
                                 "best_lib": max(lib.values(), default=0.0), "truth_lib": lib.get(mol, 0.0),
                                 "top_analog_sim": float(ev.analog_sims.max()) if len(ev.analog_sims) else 0.0,
                                 "truth_in_candidates": p is not None,
                                 "query_timstof": run["query_timstof"][mol],
                                 "analog_timstof": run["analog_timstof"][mol]})
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT / f"{cohort}.parquet", index=False)
    return frame


def summary(frame):
    base = frame[frame.variant == "base"]
    return base.groupby(["model", "v"])["rr"].mean().unstack("v").round(4)


def paired(frame, a, b, v=1.0, variant="base", va=None):
    # Diferencia por molécula (media de sorteos) de a en v menos b en v (o en va si se da).
    sel = frame[frame.variant == variant]
    x = sel[(sel.model == a) & (sel.v == v)].groupby("molecule")["rr"].mean()
    y = sel[(sel.model == b) & (sel.v == (v if va is None else va))].groupby("molecule")["rr"].mean()
    diff = (x - y.reindex(x.index)).to_numpy()
    lo, hi = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
    return {"mean": round(float(diff.mean()), 4), "ci": (round(lo, 4), round(hi, 4)), "n": len(diff)}
""")

md(r"""
## 2. Tarea 1.1 — ¿Ordena el banco local los modelos como el leaderboard? (H1, H7)

**Qué analizamos:** los pesos públicos (`public_s2`) contra los nuestros (`all`) con `v = 1`, en informe A clase 2
(el único grupo que **ninguno** de los dos modelos vio al entrenar), informe A clase 1, informe B clase 2 y el
grupo de ajuste. En el leaderboard: público 0.284 > nuestro 0.269 (+0.015).

**Qué hallazgo buscamos (escrito antes de ejecutar):**
- Informe A clase 2, `public_s2 − all` en v = 1, IC 95% bootstrap pareado: **IC entero > 0 → el banco ordena
  estos modelos como el leaderboard** (sirve para ordenar, no para medir el tamaño). **IC que incluye 0 → el
  banco no distingue una diferencia de 0.015 en el leaderboard**; la elección de modelo se hace en Kaggle.
  **IC entero < 0 → el banco ordena al revés**; nunca usarlo para elegir modelo.
- Ajuste e informe B (el público entrenó con casi todas esas moléculas): se espera `public − all` mayor que en A.
  Si es ≥ 2× el de A, anotamos "el público tiene fuga local" y no se compara el público en esos grupos.
- Clase 1 (informe A): `public − all` en v = 1, sin regla; entra en H5.
- Comprobación: la diferencia `all` v=1 − v=0 en A clase 2 debe parecerse a la del notebook 04 (+0.0061).
""")

code(r"""
ra, rb, tuning = cohorts["report_a"], cohorts["report_b"], cohorts["tuning"]
tables = {}
runs_a2, index_a2 = collect("A2", ra, (class2eval.REPORT_LIB,), ~meta["inchikey14"].isin(set(ra)))
tables["A2"] = per_molecule_table(runs_a2, index_a2, class2eval.pool_exclusions(set(ra), pool), "A2")
runs_a1, index_a1 = collect("A1", ra, (class2eval.REPORT_LIB,), meta["ingest_lib"] != class2eval.REPORT_LIB,
                            check_leaks=False)
tables["A1"] = per_molecule_table(runs_a1, index_a1, frozenset(), "A1")
runs_b2, index_b2 = collect("B2", rb, class2eval.REPORT_B_LIBS, ~meta["inchikey14"].isin(set(rb)))
tables["B2"] = per_molecule_table(runs_b2, index_b2, class2eval.pool_exclusions(set(rb), pool), "B2")
for tag in ("A2", "A1", "B2"):
    print(f"== {tag}\n{summary(tables[tag]).to_string()}")
""")

code(r"""
runs_t2, index_t2 = collect("T2", tuning, class2eval.TUNING_LIBS, ~meta["inchikey14"].isin(set(tuning)))
tables["T2"] = per_molecule_table(runs_t2, index_t2, class2eval.pool_exclusions(set(tuning), pool), "T2")
print(f"== T2\n{summary(tables['T2']).to_string()}")
""")

code(r"""
checks = []
for tag, frame in tables.items():
    for a, b in [("public_s2", "all"), ("public_s2m1", "public_s2"), ("public_s2m1", "all")]:
        checks.append({"grupo": tag, "comparación": f"{a} − {b} (v=1)", **paired(frame, a, b)})
    for name in MODEL_NAMES:
        checks.append({"grupo": tag, "comparación": f"{name} v=1 − v=0", **paired(frame, name, name, 1.0, va=0.0)})
print(pd.DataFrame(checks).to_string(index=False))
""")

md(r"""
**Qué hallazgo hemos encontrado:** _(pendiente de ejecución)_

**Qué significa para el proyecto:** _(pendiente)_
""")

md(r"""
## 3. Tarea 1.2 — Calidad del modelo por sí solo (H2)

**Qué analizamos:** FPNet **solo** (sin librería ni primos): posición de la verdad entre todos los candidatos de
la base a ±8.5 ppm ordenados por `f · z` (`window_mrr`), y la misma medida solo entre **isómeros** (candidatos con
la misma masa que la verdad, |Δm| < 1e-4 Da), que es donde se decide la clase 2.

**Qué hallazgo buscamos:** si el público está claramente por encima del nuestro aquí, la diferencia está en el
**modelo** (reentrenar es lo correcto). El autor del público mide ~0.48 en su propio grupo de 250 (distinta base y
ventana, así que ±0.05 cuenta como reproducido). La razón ajuste/A por modelo es la prueba de fuga (H7): si el
público sale mucho mejor en ajuste que en A, es que vio esas moléculas.
""")

code(r"""
def isomer_mrr(molecule_z, fp_packed):
    rr = []
    for key, z in molecule_z.items():
        row = pool.row_of.get(key)
        if z is None or row is None:
            rr.append(0.0)
            continue
        cand = pool_mod.window(pool, float(pool.neutral_mass[row]), 8.5)
        cand = cand[np.abs(pool.neutral_mass[cand] - pool.neutral_mass[row]) < 1e-4]
        scores = pool_mod.fp_dot(fp_packed[cand], z)
        rank = 1 + int((scores > scores[np.flatnonzero(cand == row)[0]]).sum())
        rr.append(1.0 / rank if rank <= config.TOPN else 0.0)
    return float(np.mean(rr))


alone = []
for tag, runs in [("A2", runs_a2), ("B2", runs_b2), ("T2", runs_t2)]:
    for name in MODEL_NAMES:
        w = [fpnet_train.window_mrr(run["fp"][name], pool, fps[FP_OF[name]])["window_mrr"] for run in runs]
        iso = [isomer_mrr(run["fp"][name], fps[FP_OF[name]]) for run in runs]
        alone.append({"grupo": tag, "modelo": name, "window_mrr": round(np.mean(w), 4), "isomer_mrr": round(np.mean(iso), 4)})
alone = pd.DataFrame(alone)
print(alone.pivot(index="modelo", columns="grupo", values=["window_mrr", "isomer_mrr"]).to_string())
""")

md(r"""
**Qué hallazgo hemos encontrado:** _(pendiente)_

**Qué significa para el proyecto:** _(pendiente)_
""")

md(r"""
## 4. Tarea 1.3 — ¿Dónde gana FPNet? (H3, H8)

**Qué analizamos:** solo con las tablas guardadas: la ganancia por molécula `rr(v=1) − rr(v=0)` de cada modelo,
separada por cuartiles de similitud del mejor primo, por nº de candidatos, por la mejor puntuación de librería y
por la parte timsTOF de los primos (el test se midió en timsTOF; la regla "espectro más rico" suele elegir primos
de Orbitrap/QTOF).

**Qué hallazgo buscamos (escrito antes):** si la ganancia se concentra en el cuartil de primos **más débiles**
(≥ 2× la media del grupo) → H3 apoyada: en el test, cuyas moléculas de clase 2 no tienen espectros públicos y cuyos
primos son de otros instrumentos, FPNet trabaja sobre todo en ese régimen, y el banco local lo infravalora por
construcción. Cualquier estimación re-ponderada que salga de aquí es **a posteriori** y se etiqueta así.
""")

code(r"""
def gains(frame, name):
    base = frame[(frame.variant == "base") & (frame.model == name)]
    wide = base.pivot_table(index=["molecule", "draw"], columns="v", values="rr")
    info = base[base.v == 0.0].set_index(["molecule", "draw"])[
        ["top_analog_sim", "n_candidates", "best_lib", "analog_timstof", "query_timstof", "n_spectra"]]
    return info.assign(gain=wide[1.0] - wide[0.0], rr0=wide[0.0])


for tag in ("A2", "B2", "T2"):
    for name in ("all", "public_s2"):
        g = gains(tables[tag], name)
        g["sim_q"] = pd.qcut(g.top_analog_sim.rank(method="first"), 4, labels=["Q1 débil", "Q2", "Q3", "Q4 fuerte"])
        g["n_cand"] = pd.cut(g.n_candidates, [-1, 20, 60, np.inf], labels=["≤20", "21-60", ">60"])
        g["lib"] = pd.cut(g.best_lib, [-0.01, 0.0, 0.5, 0.8, 1.01], labels=["0", "(0,0.5)", "[0.5,0.8)", "≥0.8"])
        g["timstof_primos"] = pd.cut(g.analog_timstof, [-0.01, 0.0, 0.5, 1.01], labels=["0", "(0,0.5]", ">0.5"])
        print(f"== {tag} {name}: ganancia media {g.gain.mean():+.4f}")
        for col in ("sim_q", "n_cand", "lib", "timstof_primos"):
            print(g.groupby(col, observed=True)["gain"].agg(["mean", "size"]).round(4).T.to_string())
    q = tables[tag].query("model == 'all' and v == 0 and variant == 'base'")
    print(f"{tag}: consultas timsTOF {q.query_timstof.mean():.2f}; primos timsTOF (top-10) {q.analog_timstof.mean():.2f}")
""")

md(r"""
**Qué hallazgo hemos encontrado:** _(pendiente)_

**Qué significa para el proyecto:** _(pendiente)_
""")

md(r"""
## 5. Tarea 1.4 — Espectros por molécula (H4)

**Qué analizamos:** repetimos informe B clase 2 dejando hasta **6 espectros por molécula** (en vez del reparto del
test, que aquí sale a 2.1-2.5 de media porque muchas moléculas tienen pocos), y tabulamos la ganancia de FPNet según
el número real de espectros (1, 2, 3, 4+).

**Qué hallazgo buscamos:** si la ganancia con 3 espectros es ≥ 1.5× la ganancia con 2, la media local (2.1-2.5)
infravalora el efecto en el test (3.03 de media). Limitación: muchas moléculas no tienen más espectros.
""")

code(r"""
runs_b6, index_b6 = collect("B6", rb, class2eval.REPORT_B_LIBS, ~meta["inchikey14"].isin(set(rb)), counts_=np.array([6]))
tables["B6"] = per_molecule_table(runs_b6, index_b6, class2eval.pool_exclusions(set(rb), pool), "B6",
                                  names=["all", "public_s2", "public_s2m1"])
both = pd.concat([tables["B2"], tables["B6"]])
for name in ("all", "public_s2", "public_s2m1"):
    g = pd.concat([gains(tables[t], name).assign(grupo=t) for t in ("B2", "B6")])
    g["n"] = pd.cut(g.n_spectra, [0, 1, 2, 3, np.inf], labels=["1", "2", "3", "4+"])
    print(f"== {name}")
    print(g.groupby(["grupo", "n"], observed=True)["gain"].agg(["mean", "size"]).round(4).to_string())
print("B6 espectros/molécula:", round(tables["B6"].query("model == 'all' and v == 0").n_spectra.mean(), 2))
""")

md(r"""
**Qué hallazgo hemos encontrado:** _(pendiente)_

**Qué significa para el proyecto:** _(pendiente)_
""")

md(r"""
## 6. Tarea 1.5 — Cómo pierde FPNet en la clase 1 (H5, mitad local)

**Qué analizamos:** en informe A clase 1 (moléculas que sí tienen espectro de referencia en otra librería),
cuántas empeoran con `v = 1`, separadas por la puntuación de librería de la **propia verdad** (≥ 0.8 = protegida por
la compuerta; < 0.8 = expuesta), y qué pasa con la variante que apaga FPNet si la mejor librería ≥ 0.5.

**Qué hallazgo buscamos:** si ≥ 80% de la pérdida viene de verdades con librería en [0.5, 0.8), la sonda P4 del
leaderboard prueba exactamente esa franja en el test.
""")

code(r"""
for name in ("all", "public_s2", "public_s2m1"):
    f = tables["A1"][tables["A1"].model == name]
    wide = f.pivot_table(index=["molecule", "draw"], columns=["variant", "v"], values="rr")
    info = f[(f.v == 0.0) & (f.variant == "base")].set_index(["molecule", "draw"])[["truth_lib", "best_lib"]]
    info = info.assign(loss=wide[("base", 1.0)] - wide[("base", 0.0)],
                       loss_fpmax=wide[("fpmax0.5", 1.0)] - wide[("base", 0.0)])
    info["franja"] = pd.cut(info.truth_lib, [-0.01, 0.0, 0.5, 0.8, 1.01], labels=["0", "(0,0.5)", "[0.5,0.8)", "≥0.8"])
    total = info.loss[info.loss < 0].sum()
    print(f"== {name}: cambio medio v=1 {info.loss.mean():+.4f}; con fpmax0.5 {info.loss_fpmax.mean():+.4f}; "
          f"empeoran {(info.loss < 0).mean():.1%} de (molécula, sorteo)")
    print(info.groupby("franja", observed=True).agg(cambio=("loss", "mean"), cambio_fpmax=("loss_fpmax", "mean"),
                                                    n=("loss", "size"),
                                                    parte_de_la_perdida=("loss", lambda s: s[s < 0].sum() / total)).round(3).to_string())
for tag in ("A2", "B2", "T2"):
    f = tables[tag][(tables[tag].model == "public_s2") & (tables[tag].v == 1.0)]
    by = f.groupby(["variant", "molecule"])["rr"].mean().unstack("variant")
    print(f"{tag} clase 2, public_s2 v=1: fpmax0.5 − base = {(by['fpmax0.5'] - by['base']).mean():+.4f}")
""")

md(r"""
**Qué hallazgo hemos encontrado:** _(pendiente)_

**Qué significa para el proyecto:** _(pendiente)_
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).resolve().parent.parent.joinpath("notebooks/05_harness_diagnosis.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
