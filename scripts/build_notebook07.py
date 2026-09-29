"""Writes notebooks/07_mist.ipynb (MIST view plan, Task 6). Kept as a script so the code cells are
reviewable as plain Python; findings are filled in the notebook itself."""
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
# 07 — MIST como segunda opinión junto a FPNet

Hoy el orden de los candidatos que no pasan la compuerta de librería sale de `librería + 16·primos + 4·z_FPNet`
(LB 0.317). Aquí añadimos **MIST** (codificador espectro → huella molecular de FRIGID, entrenado con MassSpecGym)
como segunda opinión: el término pasa a `4·media(z_FPNet, z_MIST)`. Spec:
`docs/superpowers/specs/2026-09-28-mist-view-design.md`.

**En sencillo:** FPNet "adivina" qué piezas tiene la molécula a partir del espectro; MIST hace lo mismo con otro
método y otros datos. Si las dos opiniones se equivocan en sitios distintos, su media acierta más.

**Límite importante:** MIST se entrenó con espectros de MoNA / MassBank / GNPS, las mismas librerías donde están las
moléculas del informe A, así que aquí los números están **contaminados** (pueden salir mejor de lo real). Este
notebook solo **filtra** (no enviamos si pierde claramente o si MIST no funciona); quien decide es el leaderboard.
""")

md(r"""
## 1. Preparación y control de fontanería

**Qué analizamos:** reutilizamos lo que el notebook 05 ya recogió del informe A (`data/processed/diagnosis/runs_A2.pkl`
y `runs_A1.pkl`: aciertos de librería, primos y candidatos de cada sorteo), en las dos condiciones: **A2** (la
molécula no está en ninguna librería = clase 2) y **A1** (sus espectros de otras librerías siguen = clase 1).
Como control recalculamos, desde esos ficheros, el RR@25 de los pesos públicos (`public_s2`, v = 4) que el
notebook 05 guardó en `A2.parquet` / `A1.parquet`.

**Qué hallazgo buscamos (escrito antes):** diferencia **0** en todas las (molécula, sorteo). Cualquier diferencia →
**paramos**: el camino de evaluación ya no es el del notebook 05 y nada de lo que sigue sería fiable.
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
from src import channel2, class2eval, config, data, evaluate, fpnet, fpnet_data, mist_view
from src import pool as pool_mod

LIMIT = None  # moléculas por sorteo; None = todas (solo para pruebas rápidas)
DIAG = config.DATA_PROCESSED_DIR / "diagnosis"
TRAIN = config.TRAIN_PARQUET
SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
pool = pool_mod.load_pool()
fp_public = pool_mod.load_fpnet_fingerprints(name="fp_public.npy")
fp_ours = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
meta = data.load_metadata(TRAIN)
counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
ra = fpnet_data.load_cohorts()["report_a"]
EXCL = {"A2": class2eval.pool_exclusions(set(ra), pool), "A1": frozenset()}  # as notebook 05
runs, index = {}, {}
for tag in ("A2", "A1"):
    with open(DIAG / f"runs_{tag}.pkl", "rb") as fh:
        runs[tag], index[tag] = pickle.load(fh)
    if LIMIT:
        for run in runs[tag]:
            run["evidence"] = dict(list(run["evidence"].items())[:LIMIT])

params4 = dataclasses.replace(channel2.SHIPPED_PARAMS, v=4.0)
for tag in ("A2", "A1"):
    saved = pd.read_parquet(DIAG / f"{tag}.parquet")
    saved = saved[(saved.model == "public_s2") & (saved.v == 4.0) & (saved.variant == "base")]
    got = []
    for d, run in enumerate(runs[tag]):
        prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], EXCL[tag],
                                            run["fp"]["public_s2"], fp_public)
        got += [(m, d, r) for m, r in zip(run["evidence"], class2eval.channel2_rr(prep, params4))]
    got = pd.DataFrame(got, columns=["molecule", "draw", "rr"]).merge(saved, on=["molecule", "draw"])
    diff = float((got.rr_x - got.rr_y).abs().max())
    print(f"{tag}: control max |diff| = {diff} en {len(got)} (molécula, sorteo)")
    assert diff < 1e-12, "control fallido: parar"
""")
findings()

md(r"""
## 2. FPNet enviado (R1 + R2) y MIST en cada sorteo

**Qué analizamos:** para cada sorteo rehacemos exactamente las mismas consultas que el notebook 05 (mismas
semillas, mismo número de espectros por molécula) y comprobamos que coinciden. Calculamos la opinión de FPNet con
los pesos **enviados** (R1 vista de un espectro + R2 vista fundida, media) y la de MIST para cada candidato.
Guardamos cuánto tarda MIST por molécula.

**Qué hallazgo buscamos:** que las moléculas y su número de espectros coincidan con el notebook 05 en cada sorteo
(si no, paramos); tiempos razonables (segundos por molécula, no minutos).
""")

code(r"""
query_pool = meta.index[meta["inchikey14"].isin(set(ra)) & meta["ingest_lib"].isin((class2eval.REPORT_LIB,))]
draw_rows = [class2eval.sample_query_rows(meta, query_pool, counts, seed=d) for d in range(len(runs["A2"]))]
all_rows = pd.Index(np.unique(np.concatenate([r.to_numpy() for r in draw_rows])))
query_df = data.load_rows_by_position(TRAIN, all_rows, columns=SPEC_COLS)
query_df["molecule_id"] = query_df["inchikey14"]
r1, _ = fpnet.load_checkpoint(ROOT / "models/fpnet/s_ctr_aug/best.pt", "cpu")
r2, _ = fpnet.load_checkpoint(ROOT / "models/fpnet/m_ctr_aug/best.pt", "cpu")
fpnet.check_compatible(r1, fp_ours)
fpnet.check_compatible(r2, fp_ours)
scorer = mist_view.MistScorer.load(ROOT / "models/mist/mist_msg.pt", config.DATA_PROCESSED_DIR / "pool", len(pool.inchikey14))
mist_seconds = []


def timed(rows):
    def score(cand):
        t0 = time.perf_counter()
        out = scorer.scores(rows, cand)
        mist_seconds.append(time.perf_counter() - t0)
        return out
    return score


prepared = {"A2": [], "A1": []}
t_start = time.time()
for d, rows in enumerate(draw_rows):
    q = query_df.loc[rows]
    for tag in ("A2", "A1"):
        run = runs[tag][d]
        n_spec = q.groupby("molecule_id").size().to_dict()
        assert all(n_spec[m] == run["n_spectra"][m] for m in run["evidence"]), f"sorteo {d} {tag}: consultas distintas"
    z1, z2 = fpnet.molecule_logits(r1, q, "single"), fpnet.molecule_logits(r2, q, "merged")
    z = {m: np.mean([v for v in (z1.get(m), z2.get(m)) if v is not None], axis=0)
         if (z1.get(m) is not None or z2.get(m) is not None) else None for m in set(z1) | set(z2)}
    groups = dict(tuple(q.groupby("molecule_id")))
    for tag in ("A2", "A1"):
        run = runs[tag][d]
        fns = {m: timed(groups[m]) for m in run["evidence"]}
        prepared[tag].append(class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], EXCL[tag],
                                                          z, fp_ours, mist_fns=fns))
    print(f"[{time.time() - t_start:6.0f}s] sorteo {d} listo", flush=True)
with open(DIAG / "prep_mist.pkl", "wb") as fh:
    pickle.dump(prepared, fh)
print(f"MIST: {len(mist_seconds)} llamadas, media {np.mean(mist_seconds):.2f} s, p95 {np.percentile(mist_seconds, 95):.2f} s")
""")
findings()

md(r"""
## 3. ¿Funciona MIST con nuestros espectros? (parada obligatoria)

**Qué analizamos:** en A2 ordenamos los candidatos de cada molécula por **una sola señal** (empates por error de
masa): solo masa, solo FPNet, solo MIST. RR@25 por molécula (media de sorteos).

**Qué hallazgo buscamos (escrito antes):** IC 95% bootstrap pareado de (solo MIST − solo masa) **entero > 0**; si no,
**paramos** (casi seguro el etiquetado de picos está mal) y revisamos moléculas a mano antes de seguir. "Solo FPNet"
se muestra como referencia, sin regla.
""")

code(r"""
def single_signal_rr(prepared_draws, signal):
    rows = []
    for d, prep in enumerate(prepared_draws):
        for m, mol in zip(runs["A2"][d]["evidence"], prep):
            if mol is None:
                rows.append((m, d, 0.0))
                continue
            order = np.lexsort((mol.mass_error, -signal(mol)))
            rank = int(np.flatnonzero(order == mol.truth_position)[0]) + 1
            rows.append((m, d, 1.0 / rank if rank <= config.TOPN else 0.0))
    return pd.DataFrame(rows, columns=["molecule", "draw", "rr"]).groupby("molecule")["rr"].mean()


def paired(a, b):
    diff = (a - b.reindex(a.index)).to_numpy()
    low, high = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
    return {"media": round(float(diff.mean()), 4), "IC": (round(float(low), 4), round(float(high), 4)), "n": len(diff)}


zeros = lambda mol: np.zeros(len(mol.lib))  # noqa: E731
mass_only = single_signal_rr(prepared["A2"], zeros)
fp_only = single_signal_rr(prepared["A2"], lambda mol: zeros(mol) if mol.fp is None else mol.fp)
mist_only = single_signal_rr(prepared["A2"], lambda mol: zeros(mol) if mol.mist is None
                             else np.nan_to_num(mol.mist, nan=-np.inf))
print(f"A2 solo masa {mass_only.mean():.4f} | solo FPNet {fp_only.mean():.4f} | solo MIST {mist_only.mean():.4f}")
d_mist = paired(mist_only, mass_only)
print("solo MIST − solo masa:", d_mist)
print("solo FPNet − solo masa:", paired(fp_only, mass_only))
assert d_mist["IC"][0] > 0, "MIST no supera a la masa: parar y revisar el etiquetado"
""")
findings()

md(r"""
## 4. Filtro de envío (regla de siempre)

**Qué analizamos:** la fórmula enviada (`4·z_FPNet`, R1 + R2) frente a la fórmula con MIST (`4·media(z_FPNet,
z_MIST)`), mismos candidatos y sorteos, en A2 (clase 2) y A1 (clase 1).

**Qué hallazgo buscamos (escrito antes):** **no se envía si alguno de los dos IC pareados (MIST − enviado) queda
entero por debajo de 0.** Cualquier otro resultado va al leaderboard (el tamaño lo decide Kaggle).
""")

code(r"""
def formula_rr(tag, with_mist):
    rows = []
    for d, prep in enumerate(prepared[tag]):
        prep = prep if with_mist else [None if m is None else dataclasses.replace(m, mist=None) for m in prep]
        rows += list(zip(runs[tag][d]["evidence"], [d] * len(prep), class2eval.channel2_rr(prep, channel2.SHIPPED_PARAMS)))
    return pd.DataFrame(rows, columns=["molecule", "draw", "rr"]).groupby("molecule")["rr"].mean()


result = {}
for tag in ("A2", "A1"):
    shipped, mist = formula_rr(tag, False), formula_rr(tag, True)
    result[tag] = paired(mist, shipped)
    print(f"{tag}: enviado {shipped.mean():.4f} | con MIST {mist.mean():.4f} | MIST − enviado {result[tag]}")
SEND = all(r["IC"][1] >= 0 for r in result.values())
print("SE ENVÍA:", SEND)
""")
findings()

md(r"""
## 5. Cobertura y tiempo

**Qué analizamos:** qué parte de las moléculas recibe opinión de MIST (necesita espectros en modo positivo con un
aducto que MIST conozca), en el informe A y en el `test.parquet` visible (ojo: es una copia de `enveda-180`, no el
test real), y cuánto costaría MIST en el test oculto.

**Qué hallazgo buscamos:** cobertura alta (≈ la fracción de moléculas con espectros positivos); tiempo proyectado
muy por debajo de las 9 h del kernel (hoy tarda ~20 min en CPU).
""")

code(r"""
covered = np.mean([mol is not None and mol.mist is not None for prep in prepared["A2"] for mol in prep])
test = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id", "adduct"])
test_cov = test.assign(ok=test["adduct"].isin(set(mist_view.MIST_ION))).groupby("molecule_id")["ok"].any().mean()
n_test = test["molecule_id"].nunique()
print(f"informe A (A2): {covered:.1%} de (molécula, sorteo) con puntuación MIST")
print(f"test visible: {test_cov:.1%} de {n_test} moléculas con algún espectro usable por MIST")
print(f"tiempo MIST proyectado para el test: {n_test * np.mean(mist_seconds) / 60:.1f} min")
""")
findings()

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).resolve().parent.parent.joinpath("notebooks/07_mist.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
