"""Plan Task 3 (hard stop): our annotation + featurization reproduce MassSpecGym's own subformula
JSON files (the input mist_msg.pt was trained on), and our encoder path gives the same fingerprints as
FRIGID's original PeakFormula + encoder. Usage: FRIGID_SRC=<checkout> python scripts/check_mist_equivalence.py"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import mist_model, mist_view  # noqa: E402

MSG = ROOT / "data/external/msg_preprocessed"
MIST_SRC = Path(os.environ["FRIGID_SRC"]) / "src" / "mist"
for name, path in (("mist", MIST_SRC), ("mist.data", MIST_SRC / "data")):
    package = types.ModuleType(name)  # bare packages: skip the __init__ files (they import the HDF5/Lightning stack)
    package.__path__ = [str(path)]
    sys.modules[name] = package
from mist.utils import parse_utils  # noqa: E402

labels = pd.read_csv(next(MSG.rglob("labels.tsv")), sep="\t")
subform_dir = next(MSG.rglob("default_subformulae"))
spec_dir = next(p for p in MSG.rglob("spec_files") if p.is_dir())
sample = labels.sample(n=300, random_state=0)

same, differ, examples = 0, 0, []
for row in sample.itertuples():
    ref_path = subform_dir / f"{row.spec}.json"
    if not ref_path.exists():
        continue
    ref = json.loads(ref_path.read_text())
    meta, tuples = parse_utils.parse_spectra(spec_dir / f"{row.spec}.ms")
    spec = mist_model.process_spec_file(meta, tuples, max_inten=mist_view.INTEN_THRESH, max_peaks=mist_view.MAX_PEAKS)
    ours = mist_model.get_output_dict(row.spec, spec, row.formula, "ppm", mist_view.MASS_DIFF_PPM, row.ionization)
    a, b = ours["output_tbl"], ref["output_tbl"]
    # compared as a set: peaks tied in intensity come out in a different order, and the encoder pools the
    # peaks as a set (order-invariant, measured: identical outputs on those spectra)
    ok = (a is None and b is None) or (
        a is not None and b is not None
        and sorted(zip(a["formula"], np.round(a["ms2_inten"], 6))) == sorted(zip(b["formula"], np.round(b["ms2_inten"], 6))))
    same += ok
    differ += not ok
    if not ok and len(examples) < 5:
        examples.append((row.spec, None if a is None else a["formula"][:5], None if b is None else b["formula"][:5]))
print(f"annotation: {same} identical, {differ} different ({differ / max(1, same + differ):.2%})")
for e in examples:
    print("  ", e)

# encoder path: our featurize/collate vs FRIGID's PeakFormula on the same JSON trees
from mist.data.featurizers import PeakFormula  # noqa: E402

model = mist_view.load_encoder(ROOT / "models/mist/mist_msg.pt")
theirs_feat = PeakFormula(subform_folder=str(subform_dir), augment_data=False, cls_type="ms1", inten_transform="float")
diffs = []
for row in sample.head(50).itertuples():
    ref_path = subform_dir / f"{row.spec}.json"
    if not ref_path.exists():
        continue
    tree = json.loads(ref_path.read_text())
    if tree["output_tbl"] is None:
        continue
    spec_obj = types.SimpleNamespace(get_spec_name=lambda s=row.spec: s, get_instrument=lambda: "Unknown (LCMS)")
    theirs = PeakFormula.collate_fn([theirs_feat._featurize(spec_obj)])
    ours = mist_view.collate([mist_view.featurize(tree)])
    with torch.no_grad():
        diffs.append(float((model(ours)[0] - model(theirs)[0]).abs().max()))
print(f"encoder: {len(diffs)} spectra, max |ours - FRIGID| = {max(diffs):.2e}")
passed = differ / max(1, same + differ) <= 0.01 and max(diffs) < 1e-5
print("PASS" if passed else "FAIL -- stop and report to the user")
