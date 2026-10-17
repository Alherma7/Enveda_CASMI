"""PubChem popularity on top of the v42 order (sheet docs/research/2026-10-17-popularity-sheet.md).

Order = z(ranker) + 0.25 * z(ISDB) (the reference) + w * pop, pop = log(1 + substances) + log(1 + PubMed articles)
of the candidate (scripts/build_pubchem_popularity.py; 0 outside PubChem). Judges: A2 / A1 / B2 with the out-of-fold
scores of the v42 ranker (results_with_ra_notims_0.615), cohort E (ranker_gfi_e180) with v42's final bag.
Paired by molecule against the reference (w = 0).

    python scripts/popularity_posthoc.py

Writes data/processed/popularity/posthoc.csv and prints the sheet's pre-fixed reading (w = 0.15).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, config, ranker, ranker_eval, simlib  # noqa: E402
from iceberg_ranker_posthoc import ISDB_U, SLICES  # noqa: E402
from isdb_ranker_posthoc import TAU, aligned  # noqa: E402

P = config.DATA_PROCESSED_DIR
OOF = P / "ranker_gfi" / "results_with_ra_notims_0.615"
TABLES = {"data": P / "ranker_gfi", "data_c1": P / "ranker_gfi_c1"}
E180 = P / "ranker_gfi_e180"
BAG = [ROOT / "models" / "ranker" / f"ranker_gf_ra_notims_0.615_s{i}.txt" for i in range(5)]  # kernel v42
POP = P / "popularity" / "pool_popularity.parquet"
WEIGHTS = (0.05, 0.10, 0.15, 0.25, 0.5)
DECIDES = 0.15
VETO = {"E2 (cohort E)": -0.010, "A1 (class 1)": -0.005, "B2 (class 2)": -0.005}


def popularity(variant: str) -> pd.Series:
    t = pd.read_parquet(POP).set_index("inchikey14")
    pop = np.log1p(t["sid_sum"]) + np.log1p(t["pmid_sum"])
    if variant == "patents":
        pop = pop + np.log1p(t["patent_sum"])
    return pop


def reference(frame: pd.DataFrame) -> np.ndarray:
    score, isdb = frame["score"].to_numpy(np.float64), frame["isdb_sim"].to_numpy(np.float64)
    out, start = np.empty(len(frame)), 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        out[part] = channel2.standardize(score[part]) + ISDB_U * simlib.zscore(isdb[part])
        start += size
    return out


def molecule_rr(frame: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    rr = ranker_eval.group_rr(frame, scores, TAU, free=True)
    return rr.groupby(frame.groupby("group")["molecule"].first().reindex(rr.index).to_numpy()).mean()


def judges() -> dict:
    out = {}
    for label, cohort, _class1, source, saved_file, regime in SLICES:
        table = pd.read_parquet(TABLES[source] / f"{cohort}.parquet")
        saved = pd.read_parquet(OOF / saved_file)
        out[label] = aligned(saved[saved["regime"] == regime], table, label)
    if (E180 / "e180.parquet").exists():
        frame = pd.read_parquet(E180 / "e180.parquet")
        frame["score"] = ranker.predict(ranker.load_bag(BAG), frame)
        out["E2 (cohort E)"] = frame
    return out


def main():
    rows = []
    variants = {v: popularity(v) for v in ("sid+pmid", "patents")}
    for label, frame in judges().items():
        base = reference(frame)
        base_rr = molecule_rr(frame, base)
        truth = frame[frame["label"] == 1]
        for variant, pop in variants.items():
            p = frame["candidate"].map(pop).fillna(0.0).to_numpy(np.float64)
            for w in WEIGHTS:
                if variant == "patents" and w != DECIDES:
                    continue
                rr = molecule_rr(frame, base + w * p)
                rows.append({"slice": label, "variant": variant, "w": w, **ranker_eval.paired_delta(rr, base_rr),
                             "reference_mrr": float(base_rr.mean())})
        tp = truth["candidate"].map(variants["sid+pmid"]).fillna(0.0)
        rows.append({"slice": label, "variant": "info", "w": np.nan, "mean": float((tp > 0).mean()),
                     "ci_low": float(tp.median()), "ci_high": float(frame["candidate"].map(variants["sid+pmid"])
                                                                   .fillna(0.0).median()), "n": int(len(base_rr)),
                     "reference_mrr": float(base_rr.mean())})
    summary = pd.DataFrame(rows)
    out = POP.parent / "posthoc.csv"
    summary.to_csv(out, index=False)
    print("info rows: mean = share of truths in PubChem with any record, ci_low = truth median pop, ci_high = "
          "all-candidate median pop")
    print(summary.round(4).to_string(index=False))
    pick = summary[(summary["variant"] == "sid+pmid") & (summary["w"] == DECIDES)].set_index("slice")
    vetoes = [s for s, bar in VETO.items() if s in pick.index and pick.loc[s, "mean"] < bar]
    missing = [s for s in VETO if s not in pick.index]
    verdict = "VETO (failure 1 of 2)" if vetoes else "INCOMPLETE" if missing else "NO VETO -> build v43, ask for LB"
    print(f"\nw = {DECIDES}: " + "; ".join(f"{s} {pick.loc[s, 'mean']:+.4f} [{pick.loc[s, 'ci_low']:+.4f}, "
                                          f"{pick.loc[s, 'ci_high']:+.4f}]" for s in pick.index)
          + f" -> {verdict}" + (f" ({', '.join(vetoes)})" if vetoes else "") + (f" missing {missing}" if missing else ""))


if __name__ == "__main__":
    main()
