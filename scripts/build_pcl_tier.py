"""PubChemLite tiers for the LB census (docs/research/2026-11-15-lb-census-sheet.md): the rows a pool-extra directory
adds to the pool (`extra_pool.parquet`, all outside the pool), written in the PubChem tier format so the kernel's
PubChem-only mode can list them:

    pc_mass.npy     float64 (n,)      neutral monoisotopic mass, ascending
    pc_off.npy      uint64  (n + 1,)  byte offsets into pc_smiles.bin
    pc_smiles.bin   bytes             the SMILES, concatenated
    tier_info.json  {"name", "rows", "source", "source_md5"}: the kernel selects the tier by `name` and checks `rows`

No extra filter: the same rows that enter the pool locally (charged ones included).

    python scripts/build_pcl_tier.py data/processed/pubchemlite_pool_f5 f5 data/processed/f5_tier
    python scripts/build_pcl_tier.py data/processed/pubchemlite_pool pcl data/processed/pcl_tier

Upload (private dataset; staging folder, binaries never in git):
    STAGE=f5_tier_stage && mkdir -p $STAGE && cp data/processed/f5_tier/* kaggle/f5_tier_dataset/dataset-metadata.json $STAGE
    kaggle datasets create -p $STAGE
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tier(frame: pd.DataFrame, out: Path) -> int:
    """Sort by neutral_mass (stable) and write the three tier files; returns the row count."""
    frame = frame.sort_values("neutral_mass", kind="stable")
    encoded = [s.encode("ascii") for s in frame["smiles"]]
    off = np.zeros(len(encoded) + 1, dtype=np.uint64)
    off[1:] = np.cumsum([len(b) for b in encoded], dtype=np.uint64)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pc_mass.npy", frame["neutral_mass"].to_numpy(dtype=np.float64))
    np.save(out / "pc_off.npy", off)
    (out / "pc_smiles.bin").write_bytes(b"".join(encoded))
    return len(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("extra_dir", type=Path, help="pool-extra directory holding extra_pool.parquet")
    parser.add_argument("name", help="tier name the kernel selects (PUBCHEM_TIER)")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    source = args.extra_dir / "extra_pool.parquet"
    frame = pd.read_parquet(source, columns=["inchikey14", "smiles", "neutral_mass"])
    if frame["inchikey14"].duplicated().any():
        raise ValueError("duplicate inchikey14 in the extra rows")
    if frame["neutral_mass"].isna().any():
        raise ValueError("rows without a neutral mass")
    rows = write_tier(frame, args.out)
    info = {"name": args.name, "rows": rows, "source": str(source), "source_md5": md5(source)}
    (args.out / "tier_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
