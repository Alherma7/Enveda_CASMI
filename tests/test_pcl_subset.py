import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "build_pcl_subset", Path(__file__).resolve().parents[1] / "scripts" / "build_pcl_subset.py")
subset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(subset)


def _csv(rows):
    cols = {f: [r.get(f, 0) for r in rows] for f in subset.F5}
    return pd.DataFrame({"FirstBlock": [r["block"] for r in rows], "SafetyInfo": 1, **cols})


def test_passing_blocks_needs_one_f5_flag_and_ignores_other_annotations():
    csv = _csv([{"block": "A", "KnownUse": 1}, {"block": "B"}, {"block": "C", "FoodRelated": 3},
                {"block": "C"}, {"block": "D", "BioPathway": np.nan}])
    assert subset.passing_blocks(csv) == {"A", "C"}


def test_keep_mask_keeps_a_row_whose_dropped_metric_twin_passes():
    described = pd.DataFrame({"pubchem_key": ["K1", "K2", "K3", "K4"]})
    metric_new = pd.DataFrame({"row": [0, 1, 2, 3], "metric_key": ["M1", "M1", "M3", "M4"]})
    # K2 was dropped as the metric twin of K1; only K2's PubChemLite row passes
    extra = pd.DataFrame({"pubchem_key": ["K1", "K3", "K4"], "metric_key": ["M1", "M3", "M4"]})
    keep = subset.keep_mask(extra, described, metric_new, passing={"K2", "K4"})
    assert keep.tolist() == [True, False, True]
