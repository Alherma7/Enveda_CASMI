# CASMI 2026 Foundation: Environment, Data, Metric, Split, EDA — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the project's foundation — dedicated conda environment, downloaded
competition data, the official MRR@25 evaluation metric, a leakage-safe grouped split
utility, a statistically-correct paired comparison gate, and our own re-derivation of the
community's EDA claims — so that Channel 1 (and every later channel) has a trustworthy
harness to be validated against.

**Architecture:** A small `src/` package (`config`, `data`, `features`, `evaluate`) with
one clear responsibility per module, each covered by unit tests in `tests/` per the
`structuring-ml-projects` skill's graduation rule. `notebooks/01_eda.ipynb` re-derives the
community EDA findings this project already depends on, using the actual downloaded
parquet files rather than trusting the forum write-ups.

**Tech Stack:** Python 3.11, RDKit 2026.03.3 (exact pin — matches the grader), pandas,
pyarrow, numpy, scikit-learn, scipy, pytest, Jupyter. PyTorch with CUDA is installed in
this plan (needed by later channel plans) but not exercised by any task here.

**Spec:** `docs/superpowers/specs/2026-09-17-casmi-molecule-id-design.md`

## Global Constraints

- RDKit version pinned to **2026.03.3** exactly everywhere a SMILES/InChIKey match is
  computed — this is the version the competition grader uses (spec Section 1).
- All grouping/splitting uses `inchikey14`, never row-level or `spectrum_id`-level (spec
  Section 4.1).
- `RANDOM_STATE = 42` for every stochastic operation in this project.
- Every comparison between two configurations is **paired** — same fold/molecule split
  for both arms — never independent unpaired arms (spec Section 4.4).
- Competition data (`data/raw/`, `data/processed/`) must never be committed to git or
  redistributed outside the competition (Kaggle rules, data-security clause; spec
  Section 6).
- Conda environment name: `casmi2026`.
- Test-set adducts are exactly the ten documented in `data/dataset.txt`: `[M+H]+`,
  `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M-H2O-H]-`,
  `[M+CH2O2-H]-`, `[M+Cl]-`. This plan's adduct table covers only these ten (YAGNI — the
  training set's extra adducts are added later if/when a channel needs them).

---

## Task 1: Conda Environment Setup

**Files:**
- Create: `environment.yml`
- Create: `.gitignore`

**Interfaces:**
- Produces: a working `casmi2026` conda environment with RDKit 2026.03.3, PyTorch+CUDA,
  and the scientific-Python stack every later task imports.

- [ ] **Step 1: Create the environment and install the pinned scientific stack**

Run:
```bash
conda create -n casmi2026 python=3.11 -y
conda activate casmi2026
conda install -c conda-forge rdkit=2026.03.3 numpy pandas pyarrow scikit-learn scipy matplotlib numba pytest jupyter -y
```

- [ ] **Step 2: Verify the RDKit version is the exact pin**

Run: `python -c "import rdkit; assert rdkit.__version__ == '2026.03.3', rdkit.__version__; print('RDKit OK:', rdkit.__version__)"`
Expected: prints `RDKit OK: 2026.03.3` with no assertion error.

- [ ] **Step 3: Install GPU PyTorch — check the available build before pinning it**

Run: `pip index versions torch --index-url https://download.pytorch.org/whl/cu126`
Read the newest version listed for that CUDA tag (do not assume the plain PyPI `torch`
resolves to a CUDA build — it doesn't). Then install exactly that version:
```bash
pip install torch==<version_from_previous_command>+cu126 --index-url https://download.pytorch.org/whl/cu126
```

- [ ] **Step 4: Verify CUDA is actually available (a green import is not proof)**

Run: `python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"`
Expected: prints the torch version, CUDA version, and `NVIDIA GeForce RTX 4060 Laptop GPU`
with no assertion error.

- [ ] **Step 5: Install the Kaggle CLI (already present system-wide, but pin it in-env too)**

Run: `pip install kaggle`

- [ ] **Step 6: Write `environment.yml`**

```bash
conda env export --from-history > environment.yml
```

Open `environment.yml` and manually add the pip section if `conda env export
--from-history` didn't capture the pip-installed packages (`torch`, `kaggle`):

```yaml
name: casmi2026
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - rdkit=2026.03.3
  - numpy
  - pandas
  - pyarrow
  - scikit-learn
  - scipy
  - matplotlib
  - numba
  - pytest
  - jupyter
  - pip
  - pip:
      - kaggle
      # torch: installed separately in Step 3 above with a CUDA-tag-specific wheel;
      # record the exact resolved version (e.g. torch==2.9.0+cu126) here once known.
```

- [ ] **Step 7: Write `.gitignore`**

If `.gitignore` already exists (e.g. it already contains a `.worktrees/` line from
workspace setup), append to it rather than overwriting it — keep any existing lines and
add the ones below.

```gitignore
# Isolated worktree scratch space (subagent-driven-development workspace)
.worktrees/

# Competition data — never redistribute (Kaggle rules, data-security clause)
data/raw/
data/processed/

# Generated artifacts
models/
outputs/
checkpoints/
submission/*.zip

# Python
__pycache__/
*.pyc
.pytest_cache/
.ipynb_checkpoints/

# Environment
.env
```

- [ ] **Step 8: Commit**

```bash
git add environment.yml .gitignore
git commit -m "Set up casmi2026 conda environment (RDKit 2026.03.3, GPU PyTorch)"
```

---

## Task 2: Download Competition Data

**Files:**
- Modify: (none — this is data acquisition, not code)

**Interfaces:**
- Produces: `data/raw/train.parquet`, `data/raw/test.parquet`,
  `data/raw/sample_submission.csv` on disk (gitignored, not committed).

- [ ] **Step 1: Create the data directories**

Run: `mkdir -p data/raw data/processed`

- [ ] **Step 2: Download via the already-authenticated Kaggle CLI**

Run:
```bash
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw/
```

- [ ] **Step 3: Unzip and verify the expected files are present**

Run:
```bash
cd data/raw && unzip -o enveda-CASMI26-molecule-id-mass-spectra.zip && cd ../..
ls data/raw
```
Expected: `train.parquet`, `test.parquet`, `sample_submission.csv` are present (the zip
itself can be deleted after unzipping — it's also gitignored).

- [ ] **Step 4: Sanity-check the files load and match the documented shapes**

Run:
```bash
python -c "
import pyarrow.parquet as pq
train = pq.read_table('data/raw/train.parquet')
test = pq.read_table('data/raw/test.parquet')
print('train rows:', train.num_rows, 'columns:', train.num_columns)
print('test rows:', test.num_rows, 'columns:', test.num_columns)
"
```
Expected: train has ~2.5 million rows and 18 columns; test has ~1,500 rows and 12 columns
(per `data/dataset.txt`). Note the exact numbers in this task's completion notes — the
plan checkpoint (subagent-driven-development or executing-plans) records them for the
EDA notebook to cross-check in Task 8.

- [ ] **Step 5: Commit the now-safe reference material and the empty data directories**

The existing `discussion/`, `overview.txt`, `rules.txt`, and `data/dataset.txt` files are
competition *description* text (not competition data), safe to version now that
`.gitignore` protects the real parquet files from ever being added by accident.

```bash
git add discussion/ overview.txt rules.txt data/dataset.txt
git commit -m "Add existing competition reference material (overview, rules, EDA, solutions)"
```

---

## Task 3: Config Module

**Files:**
- Create: `src/__init__.py` (empty)
- Create: `src/config.py`
- Test: `tests/__init__.py` (empty)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `config.RANDOM_STATE: int`, `config.PROJECT_ROOT/DATA_RAW_DIR/
  DATA_PROCESSED_DIR/TRAIN_PARQUET/TEST_PARQUET/SAMPLE_SUBMISSION_CSV: Path`,
  `config.RDKIT_VERSION_REQUIRED: str`, `config.ADDUCTS: dict[str, tuple[int, int,
  float]]` (adduct name -> (n_multimer, charge, mass_delta)), `config.TOPN: int`.
  Every later task imports from this module.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from src import config

REQUIRED_TEST_ADDUCTS = {
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+",
    "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
}


def test_adducts_cover_all_ten_documented_test_adducts():
    assert set(config.ADDUCTS.keys()) == REQUIRED_TEST_ADDUCTS


def test_adducts_are_all_single_charge_single_multimer():
    for name, (n, z, delta) in config.ADDUCTS.items():
        assert n == 1, f"{name} has unexpected multimer count {n}"
        assert z == 1, f"{name} has unexpected charge {z}"
        assert isinstance(delta, float)


def test_rdkit_version_required_matches_pinned_version():
    assert config.RDKIT_VERSION_REQUIRED == "2026.03.3"


def test_topn_is_25():
    assert config.TOPN == 25
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.config'` (or `src`).

- [ ] **Step 3: Write `src/config.py`**

```python
"""Project-wide paths, constants, and the adduct mass-delta table.

Adduct mass deltas match the community top-1 CASMI 2026 solution's ADDUCTS
table (discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb),
restricted to the ten adducts documented for the test set (data/dataset.txt).
"""
from pathlib import Path

RANDOM_STATE = 42
TOPN = 25

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PARQUET = DATA_RAW_DIR / "train.parquet"
TEST_PARQUET = DATA_RAW_DIR / "test.parquet"
SAMPLE_SUBMISSION_CSV = DATA_RAW_DIR / "sample_submission.csv"

RDKIT_VERSION_REQUIRED = "2026.03.3"

ATOMIC_MASSES = {
    "H": 1.00782503207,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Cl": 34.96885268,
}
ELECTRON_MASS = 0.00054857990

PROTON_MASS = ATOMIC_MASSES["H"] - ELECTRON_MASS
WATER_MASS = 2 * ATOMIC_MASSES["H"] + ATOMIC_MASSES["O"]
AMMONIUM_MASS = ATOMIC_MASSES["N"] + 4 * ATOMIC_MASSES["H"]
FORMATE_MASS = ATOMIC_MASSES["C"] + 2 * ATOMIC_MASSES["H"] + 2 * ATOMIC_MASSES["O"]

# adduct name -> (n_multimer, charge, mass_delta)
# neutral_mass = (measured_mz * charge - mass_delta) / n_multimer
ADDUCTS: dict[str, tuple[int, int, float]] = {
    "[M+H]+": (1, 1, PROTON_MASS),
    "[M+NH4]+": (1, 1, AMMONIUM_MASS - ELECTRON_MASS),
    "[M-H2O+H]+": (1, 1, PROTON_MASS - WATER_MASS),
    "[M-2H2O+H]+": (1, 1, PROTON_MASS - 2 * WATER_MASS),
    "[M+Na]+": (1, 1, ATOMIC_MASSES["Na"] - ELECTRON_MASS),
    "[M+K]+": (1, 1, ATOMIC_MASSES["K"] - ELECTRON_MASS),
    "[M-H]-": (1, 1, -PROTON_MASS),
    "[M-H2O-H]-": (1, 1, -PROTON_MASS - WATER_MASS),
    "[M+CH2O2-H]-": (1, 1, FORMATE_MASS - PROTON_MASS),
    "[M+Cl]-": (1, 1, ATOMIC_MASSES["Cl"] + ELECTRON_MASS),
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/__init__.py src/config.py tests/__init__.py tests/test_config.py
git commit -m "Add src.config: paths, RDKit version pin, ten test-set adducts"
```

---

## Task 4: Data Loading and Leakage-Safe Grouped Split

**Files:**
- Create: `src/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `config.RANDOM_STATE` (from Task 3).
- Produces: `data.load_raw_data(path: Path) -> pd.DataFrame`,
  `data.split_by_inchikey14(df: pd.DataFrame, n_splits: int = 5, random_state: int =
  config.RANDOM_STATE) -> list[tuple[np.ndarray, np.ndarray]]` (list of `(train_idx,
  val_idx)` per fold), `data.save_output(df: pd.DataFrame, path: Path) -> None`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_data.py
import numpy as np
import pandas as pd
import pytest

from src import data


def test_load_raw_data_reads_parquet(tmp_path):
    path = tmp_path / "fixture.parquet"
    expected = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    expected.to_parquet(path)

    result = data.load_raw_data(path)

    pd.testing.assert_frame_equal(result.reset_index(drop=True), expected)


def _make_grouped_fixture():
    # 5 unique inchikey14 groups, with 2-5 rows each (mimics multiple spectra
    # per structure) — the exact scenario a row-level split would leak.
    rows = []
    for group_id, n_rows in zip(["G1", "G2", "G3", "G4", "G5"], [5, 4, 3, 2, 6]):
        for _ in range(n_rows):
            rows.append({"inchikey14": group_id, "value": np.random.rand()})
    return pd.DataFrame(rows)


def test_split_by_inchikey14_never_splits_a_group_across_folds():
    df = _make_grouped_fixture()

    folds = data.split_by_inchikey14(df, n_splits=5)

    assert len(folds) == 5
    for train_idx, val_idx in folds:
        train_groups = set(df.iloc[train_idx]["inchikey14"])
        val_groups = set(df.iloc[val_idx]["inchikey14"])
        assert train_groups.isdisjoint(val_groups)


def test_split_by_inchikey14_covers_every_row_exactly_once_as_validation():
    df = _make_grouped_fixture()

    folds = data.split_by_inchikey14(df, n_splits=5)

    all_val_idx = np.concatenate([val_idx for _, val_idx in folds])
    assert sorted(all_val_idx) == list(range(len(df)))
    assert len(all_val_idx) == len(df)  # each row validated exactly once


def test_split_by_inchikey14_is_deterministic_given_random_state():
    df = _make_grouped_fixture()

    folds_a = data.split_by_inchikey14(df, n_splits=5, random_state=42)
    folds_b = data.split_by_inchikey14(df, n_splits=5, random_state=42)

    for (train_a, val_a), (train_b, val_b) in zip(folds_a, folds_b):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(val_a, val_b)


def test_save_output_writes_csv(tmp_path):
    path = tmp_path / "out.csv"
    df = pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCO"]})

    data.save_output(df, path)

    result = pd.read_csv(path)
    pd.testing.assert_frame_equal(result, df)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.data'`.

- [ ] **Step 3: Write `src/data.py`**

```python
"""Loading and leakage-safe splitting for CASMI 2026 spectra data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config


def load_raw_data(path: Path) -> pd.DataFrame:
    """Read a competition parquet file into a DataFrame."""
    return pd.read_parquet(path)


def split_by_inchikey14(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
    group_col: str = "inchikey14",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group K-Fold split on `group_col` so one structure's spectra never
    span train and validation (spec Section 4.1). `GroupKFold` has no
    `random_state` — determinism instead comes from row order, so this
    function does not shuffle; callers wanting a fresh grouping should
    shuffle `df` themselves before calling, with `random_state` as the seed.
    """
    rng = np.random.default_rng(random_state)
    shuffled_positions = rng.permutation(len(df))
    groups = df[group_col].to_numpy()[shuffled_positions]

    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for train_pos, val_pos in gkf.split(np.zeros(len(df)), groups=groups):
        folds.append((shuffled_positions[train_pos], shuffled_positions[val_pos]))
    return folds


def save_output(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV without the pandas index column."""
    df.to_csv(path, index=False)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/data.py tests/test_data.py
git commit -m "Add src.data: parquet loading and inchikey14-grouped K-Fold split"
```

---

## Task 5: Adduct Neutral-Mass Feature

**Files:**
- Create: `src/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `config.ADDUCTS` (from Task 3).
- Produces: `features.neutral_mass(mz: np.ndarray, adduct: np.ndarray) -> np.ndarray`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_features.py
import numpy as np

from src import config, features


def test_neutral_mass_round_trips_for_every_documented_adduct():
    true_neutral_mass = 300.123456
    for name, (n, z, delta) in config.ADDUCTS.items():
        mz = (true_neutral_mass * n + delta) / z
        result = features.neutral_mass(np.array([mz]), np.array([name]))
        assert np.isclose(result[0], true_neutral_mass, atol=1e-6), name


def test_neutral_mass_handles_mixed_adducts_in_one_call():
    # [M+H]+ delta = PROTON_MASS; [M-H]- delta = -PROTON_MASS
    proton = config.ADDUCTS["[M+H]+"][2]
    mz = np.array([100.0 + proton, 200.0 - proton])
    adduct = np.array(["[M+H]+", "[M-H]-"])

    result = features.neutral_mass(mz, adduct)

    assert np.allclose(result, [100.0, 200.0], atol=1e-6)


def test_neutral_mass_returns_nan_for_unknown_adduct():
    result = features.neutral_mass(np.array([100.0]), np.array(["[M+Unknown]+"]))
    assert np.isnan(result[0])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features'`.

- [ ] **Step 3: Write `src/features.py`**

```python
"""Spectrum and precursor feature engineering."""
import numpy as np

from src import config


def neutral_mass(mz: np.ndarray, adduct: np.ndarray) -> np.ndarray:
    """Convert measured precursor m/z to neutral monoisotopic mass.

    neutral_mass = (mz * charge - mass_delta) / n_multimer, using
    `config.ADDUCTS`. Rows with an adduct outside that table return NaN.
    """
    mz = np.asarray(mz, dtype=np.float64)
    adduct = np.asarray(adduct, dtype=object)
    out = np.full(len(mz), np.nan, dtype=np.float64)
    for name, (n, z, delta) in config.ADDUCTS.items():
        mask = adduct == name
        if mask.any():
            out[mask] = (mz[mask] * z - delta) / n
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_features.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "Add src.features.neutral_mass for the ten documented test adducts"
```

---

## Task 6: MRR@25 Evaluation Metric

**Files:**
- Create: `src/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `evaluate.canonicalize_to_inchikey14(smiles: str) -> str | None`,
  `evaluate.reciprocal_rank(predicted_smiles: list[str], true_smiles: str, k: int = 25)
  -> float`, `evaluate.mrr_at_25(predictions: dict[str, list[str]], answers: dict[str,
  str]) -> float`. Every later channel/gate task depends on these three functions.

- [ ] **Step 1: Write the failing tests**

Use the exact worked example from `overview.txt`'s "Matching" section — both strings
reduce to glucose's real InChIKey14, `WQZGKKKJIJFFOK` — so this test is sourced directly
from the competition's own documentation, not an assumption about RDKit's behavior.

```python
# tests/test_evaluate.py
from src import evaluate

GLUCOSE_STEREO = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
GLUCOSE_FLAT = "OCC1OC(O)C(O)C(O)C1O"
GLUCOSE_INCHIKEY14 = "WQZGKKKJIJFFOK"


def test_canonicalize_matches_documented_glucose_stereo_form():
    assert evaluate.canonicalize_to_inchikey14(GLUCOSE_STEREO) == GLUCOSE_INCHIKEY14


def test_canonicalize_matches_documented_glucose_flat_form():
    assert evaluate.canonicalize_to_inchikey14(GLUCOSE_FLAT) == GLUCOSE_INCHIKEY14


def test_canonicalize_invalid_smiles_returns_none():
    assert evaluate.canonicalize_to_inchikey14("not a smiles") is None


def test_reciprocal_rank_scores_first_position_as_one():
    assert evaluate.reciprocal_rank([GLUCOSE_FLAT, "CCO"], GLUCOSE_STEREO) == 1.0


def test_reciprocal_rank_scores_second_position_as_half():
    assert evaluate.reciprocal_rank(["CCO", GLUCOSE_FLAT], GLUCOSE_STEREO) == 0.5


def test_reciprocal_rank_returns_zero_when_no_match():
    assert evaluate.reciprocal_rank(["CCO", "CCN"], GLUCOSE_STEREO) == 0.0


def test_reciprocal_rank_ignores_candidates_past_k():
    predicted = ["CCO"] * 25 + [GLUCOSE_FLAT]
    assert evaluate.reciprocal_rank(predicted, GLUCOSE_STEREO, k=25) == 0.0


def test_reciprocal_rank_raises_on_unparseable_answer():
    import pytest
    with pytest.raises(ValueError):
        evaluate.reciprocal_rank(["CCO"], "not a smiles")


def test_mrr_at_25_averages_across_molecules():
    predictions = {"m1": [GLUCOSE_FLAT], "m2": ["CCO"]}
    answers = {"m1": GLUCOSE_STEREO, "m2": GLUCOSE_STEREO}
    assert evaluate.mrr_at_25(predictions, answers) == 0.5


def test_mrr_at_25_scores_zero_for_missing_prediction():
    predictions = {"m1": [GLUCOSE_FLAT]}
    answers = {"m1": GLUCOSE_STEREO, "m2": GLUCOSE_STEREO}
    assert evaluate.mrr_at_25(predictions, answers) == 0.5  # m2 defaults to []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_evaluate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluate'`.

- [ ] **Step 3: Write `src/evaluate.py`**

```python
"""The official CASMI 2026 MRR@25 metric.

Matching rule per overview.txt's "Matching" section: both the prediction
and the answer are passed through RDKit's tautomer canonicalization then
reduced to the first block of their InChIKey (InChIKey14); a prediction is
correct when the two InChIKey14s match. This means stereocenters and
tautomer form are never penalized.
"""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def canonicalize_to_inchikey14(smiles: str) -> str | None:
    """Reduce a SMILES string to its tautomer-canonical InChIKey14, or None
    if the SMILES doesn't parse."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        canonical = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical)
    except Exception:
        return None
    if not inchikey:
        return None
    return inchikey.split("-")[0]


def reciprocal_rank(predicted_smiles: list[str], true_smiles: str, k: int = 25) -> float:
    """Reciprocal rank of the first correct candidate among the first `k`,
    matching by InChIKey14. Raises ValueError if `true_smiles` itself
    doesn't parse — that indicates a data problem, not a scoring outcome."""
    true_key = canonicalize_to_inchikey14(true_smiles)
    if true_key is None:
        raise ValueError(f"Answer SMILES did not parse: {true_smiles!r}")
    for rank, smiles in enumerate(predicted_smiles[:k], start=1):
        if canonicalize_to_inchikey14(smiles) == true_key:
            return 1.0 / rank
    return 0.0


def mrr_at_25(predictions: dict[str, list[str]], answers: dict[str, str]) -> float:
    """Mean reciprocal rank @ 25 across every molecule in `answers`. A
    molecule with no entry in `predictions` scores 0, matching the
    competition's own rule that a molecule scores 0 if none of the guesses
    (including zero guesses) is correct."""
    scores = [
        reciprocal_rank(predictions.get(molecule_id, []), true_smiles)
        for molecule_id, true_smiles in answers.items()
    ]
    return float(np.mean(scores))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_evaluate.py -v`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add src/evaluate.py tests/test_evaluate.py
git commit -m "Add src.evaluate.mrr_at_25, sourced against the official glucose example"
```

---

## Task 7: Statistically-Correct Paired Comparison Gate

**Files:**
- Modify: `src/evaluate.py`
- Modify: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `evaluate.GateResult` (dataclass: `mean: float, ci_low: float, ci_high:
  float, n: int, passed: bool`), `evaluate.paired_repeat_gate(deltas: np.ndarray,
  confidence: float = 0.95, min_effect_size: float = 0.0) -> GateResult`,
  `evaluate.paired_bootstrap_ci(deltas: np.ndarray, n_bootstrap: int = 10000, confidence:
  float = 0.95, random_state: int | None = None) -> tuple[float, float]`. Every future
  channel-vs-baseline gate (spec Section 4.4-4.7) calls `paired_repeat_gate`.

This directly implements the fix for the documented DaT-Parkinson rung-4 bug (spec
Section 4.4): the CI must be built from the standard error of the *paired per-repeat
deltas* (`sd / sqrt(n)`), never from a single repeat's own spread compared against the
raw multi-repeat mean.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_evaluate.py
import numpy as np

from src import evaluate  # already imported above; re-listed for clarity


def test_paired_repeat_gate_passes_on_a_clear_consistent_win():
    deltas = np.array([0.05, 0.06, 0.055, 0.052, 0.048])
    result = evaluate.paired_repeat_gate(deltas)
    assert result.passed is True
    assert result.mean > 0
    assert result.ci_low > 0


def test_paired_repeat_gate_fails_when_ci_crosses_min_effect_size():
    deltas = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    result = evaluate.paired_repeat_gate(deltas)
    assert result.passed is False
    assert result.ci_low <= 0.0 <= result.ci_high


def test_paired_repeat_gate_requires_min_effect_size_not_just_a_positive_ci():
    # CI is fully positive but tiny (below a stated minimum effect size) —
    # must not pass once a minimum effect size is required.
    deltas = np.array([0.0011, 0.0009, 0.0010, 0.0012, 0.0008])
    result = evaluate.paired_repeat_gate(deltas, min_effect_size=0.003)
    assert result.ci_low > 0  # CI itself is positive
    assert result.passed is False  # but doesn't clear the minimum effect size


def test_paired_repeat_gate_raises_on_fewer_than_two_repeats():
    import pytest
    with pytest.raises(ValueError):
        evaluate.paired_repeat_gate(np.array([0.05]))


def test_paired_repeat_gate_uses_standard_error_not_single_repeat_spread():
    # Regression test for the exact DaT-Parkinson rung-4 bug: the CI width
    # must shrink as more (consistent) repeats are added, because it's
    # built from sd/sqrt(n), not from a fixed single-repeat sd.
    few_repeats = np.array([0.04, 0.06])
    many_repeats = np.array([0.04, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])

    few_result = evaluate.paired_repeat_gate(few_repeats)
    many_result = evaluate.paired_repeat_gate(many_repeats)

    few_width = few_result.ci_high - few_result.ci_low
    many_width = many_result.ci_high - many_result.ci_low
    assert many_width < few_width


def test_paired_bootstrap_ci_is_ordered_and_deterministic_given_seed():
    deltas = np.array([0.01, 0.02, -0.01, 0.03, 0.015, 0.005, -0.005, 0.02])

    low_a, high_a = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=2000, random_state=0)
    low_b, high_b = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=2000, random_state=0)

    assert low_a <= high_a
    assert (low_a, high_a) == (low_b, high_b)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_evaluate.py -v -k "gate or bootstrap"`
Expected: FAIL with `AttributeError: module 'src.evaluate' has no attribute
'paired_repeat_gate'`.

- [ ] **Step 3: Append to `src/evaluate.py`**

```python
from dataclasses import dataclass

from scipy import stats


@dataclass
class GateResult:
    """Result of a paired comparison gate (spec Section 4.4-4.5)."""
    mean: float
    ci_low: float
    ci_high: float
    n: int
    passed: bool


def paired_repeat_gate(
    deltas: np.ndarray,
    confidence: float = 0.95,
    min_effect_size: float = 0.0,
) -> GateResult:
    """Gate a candidate-vs-baseline comparison from PAIRED per-repeat deltas
    (same fold/molecule split for both arms; delta = candidate - baseline,
    positive = candidate better, since MRR@25 is higher-is-better).

    Uses a one-sample t-interval on the deltas: mean +/- t_crit * (sd /
    sqrt(n)) — the standard error of the paired deltas, NOT a single
    repeat's own spread. This is the exact fix for the DaT-Parkinson
    rung-4 bug, where a multi-repeat mean was checked against 2x a
    single-repeat standard deviation instead of the standard error,
    making real effects unclearable (spec Section 4.4).

    `passed` requires the whole CI to sit above `min_effect_size`, per the
    pre-registered-rule requirement (spec Section 4.5) — a CI that is
    merely positive but below the stated minimum effect size does not
    pass.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    n = len(deltas)
    if n < 2:
        raise ValueError("paired_repeat_gate requires at least 2 paired repeats")

    mean = float(deltas.mean())
    standard_error = deltas.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)
    ci_low = float(mean - t_crit * standard_error)
    ci_high = float(mean + t_crit * standard_error)
    passed = ci_low > min_effect_size

    return GateResult(mean=mean, ci_low=ci_low, ci_high=ci_high, n=n, passed=passed)


def paired_bootstrap_ci(
    deltas: np.ndarray,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    random_state: int | None = None,
) -> tuple[float, float]:
    """Bootstrap CI on the mean of paired deltas. Used when a
    `paired_repeat_gate` verdict sits close to zero: raise `n_bootstrap`
    here and recheck before trusting the verdict (spec Section 4.7) — a
    boundary-hugging CI may be Monte Carlo imprecision, not a true null."""
    deltas = np.asarray(deltas, dtype=np.float64)
    n = len(deltas)
    rng = np.random.default_rng(random_state)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(deltas, size=n, replace=True)
        boot_means[i] = sample.mean()
    alpha = 1 - confidence
    ci_low, ci_high = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(ci_low), float(ci_high)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_evaluate.py -v`
Expected: 16 passed (10 from Task 6 + 6 new).

- [ ] **Step 5: Commit**

```bash
git add src/evaluate.py tests/test_evaluate.py
git commit -m "Add paired_repeat_gate and paired_bootstrap_ci (fixes the DaT-Parkinson rung-4 SE bug)"
```

---

## Task 8: Own EDA Notebook — Re-derive Community Findings

**Files:**
- Create: `notebooks/01_eda.ipynb`

**Interfaces:**
- Consumes: `config.TRAIN_PARQUET`, `config.TEST_PARQUET` (Task 3),
  `data.load_raw_data` (Task 4), `features.neutral_mass` (Task 5).
- Produces: findings recorded in this notebook's markdown cells, then copied into
  `README.md`'s Progress log and `RESOURCES.md` (manual step, not code).

Per spec Section 2c and the `structuring-ml-projects` skill's EDA discipline: every
subsection below states the question first, computes it as a chart wherever the data has
a natural visual form, then states the finding and what it means as a markdown cell — in
that order. Pick one fixed color (e.g. one color per `ingest_lib` value) and reuse it
across every chart in this notebook, not re-picked per plot.

- [ ] **Step 1: Set up the notebook**

Cell 1 (code):
```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data, features

train = data.load_raw_data(config.TRAIN_PARQUET)
test = data.load_raw_data(config.TEST_PARQUET)
print(f"train: {train.shape}, test: {test.shape}")

LIB_COLORS = dict(zip(sorted(train["ingest_lib"].unique()), plt.cm.tab20.colors))
```

- [ ] **Step 2: Re-derive finding 1 — spectra-per-structure and cross-library duplication (justifies `inchikey14` grouping)**

Cell (markdown): "**What we're looking for:** does the training set really have enough
compounds measured multiple times, and across enough different libraries, that a
row-level split would leak the same structure across train/validation?"

Cell (code):
```python
spectra_per_structure = train.groupby("inchikey14").size()
libs_per_structure = train.groupby("inchikey14")["ingest_lib"].nunique()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(spectra_per_structure, bins=50, log=True)
axes[0].set(title="Spectra per structure", xlabel="# spectra", ylabel="# structures (log)")
axes[1].hist(libs_per_structure, bins=range(1, libs_per_structure.max() + 2), log=True)
axes[1].set(title="Libraries per structure", xlabel="# distinct ingest_lib", ylabel="# structures (log)")
plt.tight_layout()
plt.show()

print("median spectra/structure:", spectra_per_structure.median())
print("% structures spanning >1 library:", (libs_per_structure > 1).mean() * 100)
```

Cell (markdown): "**Finding + what this means:** [fill in the printed numbers once run].
If a meaningful fraction of structures span multiple libraries and/or have multiple
spectra, a row-level or spectrum-level split would put the same compound on both sides of
a fold — confirms `split_by_inchikey14` (Task 4) is required, not optional."

- [ ] **Step 3: Re-derive finding 2 — precursor peak presence rate (community claim: ~56% within 0.01 Da)**

Cell (markdown): "**What we're looking for:** the community EDA claims a peak within 0.01
Da of `precursor_mz` appears in only 56% of test spectra. Do we get the same number on
the actual downloaded test file?"

Cell (code):
```python
def has_precursor_peak(row, tol=0.01):
    mzs = np.asarray(row["ms2_mzs"])
    return bool(len(mzs)) and np.any(np.abs(mzs - row["precursor_mz"]) <= tol)

precursor_present = test.apply(has_precursor_peak, axis=1)
rate = precursor_present.mean() * 100

plt.figure(figsize=(5, 4))
plt.bar(["precursor peak present", "absent"], [rate, 100 - rate])
plt.ylabel("% of test spectra")
plt.title("Precursor peak presence (0.01 Da tolerance)")
plt.show()

print(f"precursor peak present in {rate:.1f}% of test spectra (community claim: ~56%)")
```

Cell (markdown): "**Finding + what this means:** [fill in the measured %, and explicitly
say whether it matches or diverges from the community's 56% claim — a large divergence is
itself a finding worth investigating, not something to quietly reconcile]."

- [ ] **Step 4: Re-derive finding 3 — intensity-floor sensitivity (community claim: median peak count 230 -> 18 at a 1% floor)**

Cell (markdown): "**What we're looking for:** how much does a relative-intensity floor
change the effective peak count, and does it match the community's claimed 230 -> 18
(1% floor) shift?"

Cell (code):
```python
def peak_count_after_floor(row, floor):
    intensities = np.asarray(row["ms2_normalized_intensities"])
    return int((intensities >= floor).sum())

raw_counts = test["ms2_mzs"].apply(len)
floor_1pct_counts = test.apply(lambda r: peak_count_after_floor(r, 0.01), axis=1)
floor_01pct_counts = test.apply(lambda r: peak_count_after_floor(r, 0.001), axis=1)

fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot(
    [raw_counts, floor_01pct_counts, floor_1pct_counts],
    tick_labels=["raw", "0.1% floor", "1% floor"],
)
ax.set(ylabel="peak count", title="Peak count sensitivity to intensity floor")
plt.show()

print("median raw:", raw_counts.median())
print("median @ 1% floor:", floor_1pct_counts.median(), "(community claim: 18)")
print("median @ 0.1% floor:", floor_01pct_counts.median(), "(community claim: 52)")
```

Cell (markdown): "**Finding + what this means:** [record the measured medians and whether
they match the community's 230/52/18 claims; this directly informs which intensity floor
Channel 1/2 preprocessing should use]."

- [ ] **Step 5: Re-derive finding 4 — collision-energy sign in negative mode (community claim: `collision_energy_orig` is negative, `collision_energy_ev` is positive)**

Cell (markdown): "**What we're looking for:** does `collision_energy_orig` really carry
the wrong sign in negative mode, confirming `collision_energy_ev` is the column to use?"

Cell (code):
```python
negative_mode = test[test["ionization_mode"] == "negative"]

print("sample collision_energy_orig (negative mode):", negative_mode["collision_energy_orig"].head(5).tolist())
print("sample collision_energy_ev (negative mode):", negative_mode["collision_energy_ev"].head(5).tolist())
print("any collision_energy_ev negative values?", (negative_mode["collision_energy_ev"].explode().astype(float) < 0).any())
```

Cell (markdown): "**Finding + what this means:** [confirm whether `collision_energy_orig`
is sign-flipped and `collision_energy_ev` is not — if confirmed, this locks in
`collision_energy_ev` as the only column any channel should consume]."

- [ ] **Step 6: Re-derive finding 5 — multi-adduct neutral-mass consensus (community claim: median 1.3 ppm agreement)**

Cell (markdown): "**What we're looking for:** for molecules measured with more than one
adduct, do the neutral masses derived via `features.neutral_mass` agree as tightly as the
community's claimed median 1.3 ppm?"

Cell (code):
```python
test = test.assign(neutral_mass=features.neutral_mass(test["precursor_mz"].to_numpy(), test["adduct"].to_numpy()))

by_molecule = test.groupby("molecule_id")["neutral_mass"]
multi_adduct = by_molecule.filter(lambda s: s.notna().sum() > 1)
ppm_spread = multi_adduct.groupby(test["molecule_id"]).apply(
    lambda s: (s.max() - s.min()) / s.mean() * 1e6
)

plt.figure(figsize=(6, 4))
plt.hist(ppm_spread.dropna(), bins=30)
plt.xlabel("neutral-mass spread across adducts (ppm)")
plt.ylabel("# molecules")
plt.title("Multi-adduct neutral-mass consensus")
plt.show()

print("median ppm spread:", ppm_spread.median(), "(community claim: 1.3 ppm)")
print("90th percentile:", ppm_spread.quantile(0.9), "(community claim: 3.1 ppm)")
```

Cell (markdown): "**Finding + what this means:** [record the measured median/90th
percentile — if it matches the community claim, this confirms the multi-adduct consensus
mass is a reliable per-molecule anchor for later channels]."

- [ ] **Step 7: Feasibility-audit the tier-simulation heuristic**

Cell (markdown): "**What we're looking for:** does a plausible tier-simulation rule (spec
Section 4.2) produce a Tier 1/2/3 balance in the same ballpark as the top-1 author's
~10-15% / ~45-55% / ~30-40% estimate?"

Cell (code):
```python
# Sample 400 structures (matches the real test's molecule count) to check
# feasibility before building the full harness in a later plan.
rng = np.random.default_rng(config.RANDOM_STATE)
sample_keys = rng.choice(train["inchikey14"].unique(), size=400, replace=False)

lib_counts = train[train["inchikey14"].isin(sample_keys)].groupby("inchikey14")["ingest_lib"].nunique()
tier1_sim = (lib_counts > 0).sum()  # placeholder rule: has >=1 library spectrum at all
print(f"Sampled {len(sample_keys)} structures; {tier1_sim} would be Tier-1-sim under the simplest rule.")
print("This is a feasibility check only — the real tier-sim rule (holding out COCONUT/PubChem")
print("reachability and candidate-pool exclusion) is built in the Channel work plan.")
```

Cell (markdown): "**Finding + what this means:** [record whether this rough check is in
a plausible range; flag explicitly that the full tier-simulation implementation is
deferred to the Channel 1 plan, not built here]."

- [ ] **Step 8: Save findings to README.md and RESOURCES.md**

After running every cell above and filling in the markdown "Finding" placeholders with
real numbers, manually copy the key numbers into `README.md`'s Progress log (create
`README.md` if Task 9 hasn't run yet — order doesn't matter, both are independent) and
update `RESOURCES.md`'s "CASMI community EDA notebooks" entry to note it's now been
independently re-derived (or flag any finding that failed to reproduce).

- [ ] **Step 9: Commit**

```bash
git add notebooks/01_eda.ipynb
git commit -m "Add 01_eda.ipynb: re-derive 5 community EDA claims + tier-sim feasibility check"
```

---

## Task 9: README.md Initialization

**Files:**
- Create: `README.md`

**Interfaces:**
- Produces: the living Progress log / Next steps checklist every later task updates
  (`structuring-ml-projects` skill, step 9).

- [ ] **Step 1: Write `README.md`**

```markdown
# Enveda CASMI 2026 — Molecule ID from Mass Spectra

Kaggle competition: predict 2D chemical structures (SMILES) from LC-MS/MS spectra,
scored by MRR@25. See `docs/superpowers/specs/2026-09-17-casmi-molecule-id-design.md`
for the full project design and `RESOURCES.md` for technique sources.

## Progress

- 2026-09-17: Foundation plan (`docs/superpowers/plans/2026-09-17-casmi-foundation.md`)
  implemented — conda environment, data download, `src.config`/`src.data`/
  `src.features`/`src.evaluate` (MRR@25 metric + paired statistical gate), own EDA
  notebook re-deriving community findings.

## Next steps

- [ ] Complete Section 2b research tracks (business context, CASMI 2012-2022 history,
  2023-2026 state of the art) before starting Channel 1.
- [ ] Write the Channel 1 (library match) implementation plan.
- [ ] Write the tier-simulation harness implementation plan (spec Section 4.2), gated on
  Task 8's feasibility check above.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "Add README.md with Progress log and Next steps checklist"
```

---

## What this plan deliberately does not cover

Per the spec's Section 5 (channels) and Section 6 (submission packaging): those are
separate, later plans, because (a) Channel 4's architecture depends on Section 2b Track C
research that hasn't happened yet, and (b) writing detailed TDD tasks for a model whose
design isn't chosen yet would mean placeholder steps, which this skill disallows. Once
this plan's tasks are complete and Section 2b's research tracks have at least an initial
pass (per spec Section 5's entry requirement), the next plan is Channel 1 (the simplest,
best-sourced channel) plus the full tier-simulation harness referenced in Task 8, Step 7.
