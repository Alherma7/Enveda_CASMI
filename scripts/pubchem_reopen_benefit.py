"""Benefit side of the PubChemLite reopen (docs/research/2026-10-02-pubchem-reopen.md, pre-registered).

For test-like populations of train structures: the share outside our pool's COCONUT keys and inside PubChemLite
(s2, would be recovered), outside both (t2, stays at RR 0), and the full-PubChem ceiling. Primary population:
"Class-2-like" = measured by exactly one library among riken/massbank/msdial/mona and in PubChem or COCONUT.

    python scripts/pubchem_reopen_benefit.py
Writes data/processed/pubchem_reopen/benefit.csv.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import class2eval, config, data, fpnet_data, pubchemlite  # noqa: E402
from src import pool as pool_mod  # noqa: E402

PCL = ROOT / "data" / "external" / "pubchem" / "PubChemLite_exposomics_20260925.csv"
OUT = config.DATA_PROCESSED_DIR / "pubchem_reopen" / "benefit.csv"


def shares(name: str, keys, coconut: set, pcl: set, pubchem: set) -> dict:
    keys = set(keys)
    out_coco = {k for k in keys if k not in coconut}
    return {"population": name, "n": len(keys),
            "in_coconut": 1 - len(out_coco) / len(keys),
            "s2_out_coconut_in_pcl": sum(k in pcl for k in out_coco) / len(keys),
            "t2_out_both": sum(k not in pcl for k in out_coco) / len(keys),
            "ceiling_out_coconut_in_pubchem": sum(k in pubchem for k in out_coco) / len(keys)}


def main():
    pool_frame = pd.read_parquet(pool_mod.POOL_DIR / "pool.parquet", columns=["inchikey14", "source"])
    coconut = set(pool_frame.loc[pool_frame["source"] == "coconut", "inchikey14"])
    pcl_frame = pubchemlite.read_pubchemlite(PCL)
    pcl = set(pcl_frame["inchikey14"])
    pubchem = set(pd.read_parquet(config.DATA_PROCESSED_DIR / "pubchem_membership.parquet")["inchikey14"])
    print(f"PubChemLite rows {len(pcl_frame):,}, unique keys {len(pcl):,}; in our pool {len(pcl & set(pool_frame['inchikey14'])):,}; "
          f"COCONUT keys {len(coconut):,}; PubChem-member keys (train+COCONUT+CASMI17 only) {len(pubchem):,}", flush=True)

    meta = data.load_metadata(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib"])
    per_key = meta.groupby("inchikey14", sort=True)["ingest_lib"].agg(["nunique", "first"])
    single = per_key[per_key["nunique"] == 1]
    four = set(meta.loc[meta["ingest_lib"].isin(class2eval.REPORT_B_LIBS), "inchikey14"])
    class2_like = {k for k in single.index[single["first"].isin(class2eval.REPORT_B_LIBS)] if k in pubchem or k in coconut}
    gnps_single = set(single.index[single["first"] == "gnps"])
    casmi = pd.read_csv(ROOT / "data/external/casmi2017/CASMI-solutions.csv")["InChIkey"].str[:14]

    rows = [shares("primary: class-2-like (1 lib of riken/massbank/msdial/mona, in PubChem or COCONUT)", class2_like, coconut, pcl, pubchem),
            shares("report A (np-examples, 250)", fpnet_data.load_cohorts()["report_a"], coconut, pcl, pubchem),
            shares("all 4-lib structures", four, coconut, pcl, pubchem),
            shares("gnps single-library", gnps_single, coconut, pcl, pubchem),
            shares("CASMI 2017 solutions", casmi, coconut, pcl, pubchem)]
    for lib in ("riken", "massbank", "msdial", "mona"):
        rows.append(shares(f"class-2-like, {lib} only", {k for k in class2_like if single.at[k, "first"] == lib}, coconut, pcl, pubchem))
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
