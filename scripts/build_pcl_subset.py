"""PubChemLite subset F5 as extra pool rows (sheet docs/research/2026-11-14-pcl-subset-f5-sheet.md, attempt 2 of 2).

Filters the rows of scripts/build_pubchemlite_pool.py (data/processed/pubchemlite_pool) with the rule chosen in
docs/research/2026-11-14-pcl-subset-screening.md, read from the PubChemLite file itself (available for any test
molecule, no labels):

    keep if any of DrugMedicInfo, DisorderDisease, FoodRelated, BioPathway, PharmacoInfo, KnownUse > 0

PubChemLite row <-> structure: `FirstBlock` (PubChem's InChIKey first block) = `pubchem_key` of the described row.
Metric twins (the 904 described rows the full build dropped because an earlier kept PubChemLite row has the same
metric key): a kept row passes if it or any of its dropped twins passes, so the subset never loses a structure that
the rule keeps only because its twin was the one written. No RDKit, no recompute: rows and fingerprints are sliced.

    python scripts/build_pcl_subset.py            # -> data/processed/pubchemlite_pool_f5/

Writes extra_pool.parquet, extra_morgan.npy, extra_fpnet.npy (same row order as the source), pcl_keys.parquet (the
RDKit keys of the source's pcl_keys whose PubChemLite row passes: the benefit cohort's "inside the subset"), and
subset_report.json (rule, counts, md5 of the inputs).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

PCL_CSV = ROOT / "data" / "external" / "pubchem" / "PubChemLite_exposomics_20260925.csv"
PCL_MD5 = "3023e89b20e5b57bd3e2c70dc1366be1"
SOURCE = config.DATA_PROCESSED_DIR / "pubchemlite_pool"
OUT = config.DATA_PROCESSED_DIR / "pubchemlite_pool_f5"
F5 = ("DrugMedicInfo", "DisorderDisease", "FoodRelated", "BioPathway", "PharmacoInfo", "KnownUse")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def passing_blocks(csv: pd.DataFrame) -> set:
    """FirstBlocks with at least one PubChemLite row that passes F5."""
    flags = csv[list(F5)].fillna(0).to_numpy()
    return set(csv.loc[(flags > 0).any(axis=1), "FirstBlock"])


def keep_mask(extra: pd.DataFrame, described: pd.DataFrame, metric_new: pd.DataFrame, passing: set) -> np.ndarray:
    """Per extra row: passes itself, or one of its dropped metric twins passes.

    `described` = every new-plain-key structure (stage 1), `metric_new` = their metric keys by stage-1 row; the
    extra rows are the described rows that survived the metric dedup, each the representative of its metric key."""
    desc = described.reset_index(drop=True).assign(metric_key=metric_new.set_index("row")["metric_key"])
    if desc["metric_key"].isna().any():
        raise SystemExit("a described row has no metric key")
    desc["passes"] = desc["pubchem_key"].isin(passing)
    by_metric = desc.groupby("metric_key")["passes"].any()
    own = extra["pubchem_key"].isin(passing).to_numpy()
    twin = extra["metric_key"].map(by_metric).fillna(False).to_numpy(bool)
    return own | twin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.resolve() == SOURCE.resolve():
        raise SystemExit("--out is the source directory")
    if md5(PCL_CSV) != PCL_MD5:
        raise SystemExit(f"{PCL_CSV} md5 differs from the one the pool was built from")
    csv = pd.read_csv(PCL_CSV, usecols=["FirstBlock", *F5])
    passing = passing_blocks(csv)
    extra = pd.read_parquet(SOURCE / "extra_pool.parquet")
    described = pd.read_parquet(SOURCE / "stage1_described.parquet")
    metric = pd.read_parquet(SOURCE / "stage2_metric.parquet")
    metric_new = metric[metric["side"] == "new"]
    if len(metric_new) != len(described):
        raise SystemExit("stage-2 metric keys do not cover the stage-1 rows")
    keep = keep_mask(extra, described, metric_new, passing)
    morgan = np.load(SOURCE / "extra_morgan.npy", mmap_mode="r")
    fpnet = np.load(SOURCE / "extra_fpnet.npy", mmap_mode="r")
    if not len(extra) == len(morgan) == len(fpnet):
        raise SystemExit("source arrays are not row-aligned")
    args.out.mkdir(parents=True, exist_ok=True)
    sub = extra[keep].reset_index(drop=True)
    sub.to_parquet(args.out / "extra_pool.parquet", index=False)
    np.save(args.out / "extra_morgan.npy", np.ascontiguousarray(morgan[keep]))
    np.save(args.out / "extra_fpnet.npy", np.ascontiguousarray(fpnet[keep]))
    keys = pd.read_parquet(SOURCE / "pcl_keys.parquet")
    # pcl_keys are RDKit keys; PubChem's FirstBlock differs for a few (review 2026-11-14: 14 passing blocks absent,
    # 49 keys added through extra rows = 43 twins + 6 differing keys; the benefit cohort is unaffected)
    sub_keys = keys[keys["inchikey14"].isin(passing | set(sub["inchikey14"]))]
    sub_keys.to_parquet(args.out / "pcl_keys.parquet", index=False)
    own = int(extra["pubchem_key"].isin(passing).sum())
    report = {"rule": "any of " + ", ".join(F5) + " > 0", "pubchemlite_md5": PCL_MD5,
              "source": str(SOURCE.relative_to(ROOT)),
              "source_md5": {f: md5(SOURCE / f) for f in ("extra_pool.parquet", "extra_morgan.npy", "extra_fpnet.npy")},
              "pubchemlite_blocks_passing": len(passing), "source_rows": int(len(extra)), "kept": int(keep.sum()),
              "kept_by_own_row": own, "kept_only_through_a_twin": int(keep.sum()) - own,
              "pcl_keys": [int(len(keys)), int(len(sub_keys))]}
    (args.out / "subset_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
