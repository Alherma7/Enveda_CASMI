# Evidence Ranker (step 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a LightGBM ranker that reorders only the candidates without a library hit, using new isomer evidence
(parsimony fragmentation, separate FPNet views), with library-hit candidates pinned at their formula slots — so it
cannot learn "library hit below the gate = wrong" — and one LB submission judged at ≥ 0.340.

**Architecture:** new `src/fragments.py` (numba cut enumeration + peak scoring) and `src/evidence.py` (per-candidate
evidence columns); `channel2.candidate_arrays` gains an optional evidence block; `ranker_features.candidate_features`
emits `FEATURES + EVIDENCE_FEATURES` when it is present; `ranker.order_candidates_pinned` does the slot-preserving
merge; a model that uses any evidence feature switches both on (in the builder and in the submission, same code).

**Tech Stack:** numpy, numba (already used by `src/fastsim.py`), RDKit, LightGBM, pandas 3.0.5, pytest. Python
`C:\Users\alher\anaconda3\envs\casmi2026\python.exe`.

**Spec:** `docs/superpowers/specs/2026-09-30-evidence-ranker-design.md`.
**Spec correction (ruling, recorded here):** the spec's `fp_loglik` equals `fp_raw` up to a per-molecule constant
(`pool.fp_dot` docstring: `f·z` *is* the Bernoulli log-likelihood up to a constant), so it adds nothing; it is
dropped. `fp_cos` (cosine of bits vs σ(z̄)) is kept.

## Global Constraints

- Fragmentation parameters fixed, never tuned on our data: cuts 1 and 2; two-cut weight `0.6`; hydrogen shifts
  `-2..+3` (positive) / `-3..+2` (negative); tolerance `0.005` Da; top `30` peaks per spectrum; linear intensity.
- Masses: `H = 1.00782503207`, electron `config.ELECTRON_MASS`; atom masses from RDKit's most common isotope.
- `FEATURES` (16) unchanged — shipped models keep loading. New list `EVIDENCE_FEATURES`.
- A model whose feature names include any `EVIDENCE_FEATURES` entry ⇒ evidence computed + pinned ordering.
- Never load the full `train.parquet` in tests or smoke scripts; molecule sets via `set`/`isin`, never `np.isin` on
  object arrays.
- Report A never used for any choice; LB threshold 0.340; pre-register in README before any upload.
- Kaggle uploads/submissions are run by the user (give commands + URL).

## Review Focus

- A candidate SMILES RDKit cannot parse, or a single-atom structure: evidence = zeros, never an exception.
- A molecule with no usable peaks after cleaning (or spectra of both polarities): score only against the spectra it
  has; zero spectra ⇒ `frag_score = 0` for all candidates, ranks tie.
- Very large structures (> 150 bonds): pair enumeration skipped (one-cut fragments only) — must be counted and logged
  by the builder, not silent.
- Missing FPNet logits for a molecule (`z is None`) with evidence on: `fp_*` columns zero, ranks = n.
- Pinned ordering when every ungated candidate has a library hit, or none does: must degenerate to the formula order
  (tested).

---

### Task 1: `src/fragments.py` — cut enumeration (numba) + speed probe

**Files:** Create `src/fragments.py`; Test `tests/test_fragments.py`.

**Interfaces — Produces:**
- `H_MASS: float`, `TWO_CUT_WEIGHT = 0.6`, `TOL_DA = 0.005`, `MAX_BONDS_FOR_PAIRS = 150`
- `fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray]` — unique neutral fragment masses (float64, rounded
  to 1e-5) and their minimal cut count (int8, 1 or 2); empty arrays when unparsable / no bond.
- `cached_fragment_masses(smiles: str)` — `functools.lru_cache(maxsize=50_000)` wrapper.

- [ ] **Step 1: failing tests**

```python
# tests/test_fragments.py
import time

import numpy as np
import pytest

from src import fragments

C, O = 12.0, 15.99491461957
H = fragments.H_MASS


def _as_set(masses, cuts):
    return {(round(float(m), 4), int(c)) for m, c in zip(masses, cuts)}


def test_ethanol_fragments_one_and_two_cuts():
    m, c = fragments.fragment_masses("CCO")
    got = _as_set(m, c)
    ch3, ch2, oh = C + 3 * H, C + 2 * H, O + H
    assert (round(ch3, 4), 1) in got and (round(ch2 + oh, 4), 1) in got   # C-C cut
    assert (round(ch3 + ch2, 4), 1) in got and (round(oh, 4), 1) in got   # C-O cut
    assert (round(ch2, 4), 2) in got                                      # only both cuts free the middle CH2
    assert len(got) == 5


def test_ring_bond_needs_two_cuts():
    m, c = fragments.fragment_masses("C1CC1")  # cyclopropane: no single cut disconnects it
    assert set(c.tolist()) == {2}
    assert np.allclose(sorted(m), sorted([C + 2 * H, 2 * (C + 2 * H)]), atol=1e-4)


def test_unparsable_and_single_atom_give_empty():
    for smi in ("not a smiles", "C"):
        m, c = fragments.fragment_masses(smi)
        assert len(m) == 0 and len(c) == 0


def test_min_cut_count_kept_when_a_fragment_has_both():
    m, c = fragments.fragment_masses("CCCO")
    by_mass = {}
    for mass, cut in zip(m, c):
        by_mass.setdefault(round(float(mass), 4), set()).add(int(cut))
    assert all(len(v) == 1 for v in by_mass.values())  # one entry per mass, the minimal cut count


def test_speed_on_natural_product_sized_molecules():
    smiles = ["CC(C)=CCC/C(C)=C/CO", "COc1cc(/C=C/C(=O)O)ccc1O",
              "OC[C@H]1O[C@@H](Oc2cc(O)c3c(c2)O[C@H](c2ccc(O)c(O)c2)[C@@H](O)C3)[C@H](O)[C@@H](O)[C@@H]1O"] * 20
    fragments.fragment_masses(smiles[0])  # numba compile
    t0 = time.perf_counter()
    for s in smiles:
        fragments.fragment_masses(s)
    assert (time.perf_counter() - t0) / len(smiles) < 0.005
```

- [ ] **Step 2:** `...python.exe -m pytest tests/test_fragments.py -q` → FAIL (`ImportError: cannot import name 'fragments'`).

- [ ] **Step 3: implement**

```python
# src/fragments.py
"""MetFrag-lite fragmentation with parsimony (evidence-ranker spec, Section 3.2): neutral fragment masses from one
and two bond cuts of a candidate structure, and how much of a query spectrum they explain. Own implementation;
parameters fixed from the forum's held-out ablation (2026-09-30), never tuned on our data."""
from functools import lru_cache

import numpy as np
from numba import njit
from rdkit import Chem, RDLogger

from src import config

RDLogger.DisableLog("rdApp.*")
H_MASS = 1.00782503207
TWO_CUT_WEIGHT = 0.6
TOL_DA = 0.005
TOP_PEAKS = 30
MAX_BONDS_FOR_PAIRS = 150
POS_SHIFTS = np.arange(-2, 4, dtype=np.float64)   # hydrogens added to the neutral fragment (+1 = protonated)
NEG_SHIFTS = np.arange(-3, 3, dtype=np.float64)   # -1 = deprotonated
_EMPTY = (np.zeros(0, np.float64), np.zeros(0, np.int8))


@njit(cache=True)
def _label(n, ptr, nbr, bond, cut1, cut2, label, stack):
    for a in range(n):
        label[a] = -1
    comp = 0
    for s in range(n):
        if label[s] >= 0:
            continue
        label[s] = comp
        stack[0] = s
        top = 1
        while top > 0:
            top -= 1
            a = stack[top]
            for p in range(ptr[a], ptr[a + 1]):
                b = bond[p]
                if b == cut1 or b == cut2:
                    continue
                v = nbr[p]
                if label[v] < 0:
                    label[v] = comp
                    stack[top] = v
                    top += 1
        comp += 1
    return comp


@njit(cache=True)
def _enumerate(n, atom_mass, ptr, nbr, bond, n_bonds, pairs):
    label = np.empty(n, np.int64)
    stack = np.empty(n, np.int64)
    sums = np.empty(n, np.float64)
    out_m = [0.0]
    out_c = [0]
    out_m.pop()
    out_c.pop()
    for i in range(n_bonds):
        for j in range(i, n_bonds if pairs else i + 1):
            cut2 = -1 if j == i else j
            k = _label(n, ptr, nbr, bond, i, cut2, label, stack)
            if k < 2:
                continue
            for c in range(k):
                sums[c] = 0.0
            for a in range(n):
                sums[label[a]] += atom_mass[a]
            for c in range(k):
                out_m.append(sums[c])
                out_c.append(1 if j == i else 2)
    return np.array(out_m), np.array(out_c)


def fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumBonds() == 0:
        return _EMPTY
    table = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    atom_mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS
                          for a in mol.GetAtoms()], dtype=np.float64)
    ends = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(ends):
        adj[a].append((b, k))
        adj[b].append((a, k))
    ptr = np.zeros(n + 1, np.int64)
    ptr[1:] = np.cumsum([len(x) for x in adj])
    nbr = np.array([v for x in adj for v, _ in x], np.int64)
    bond = np.array([k for x in adj for _, k in x], np.int64)
    masses, cuts = _enumerate(n, atom_mass, ptr, nbr, bond, len(ends), len(ends) <= MAX_BONDS_FOR_PAIRS)
    if len(masses) == 0:
        return _EMPTY
    key = np.round(masses, 5)
    order = np.lexsort((cuts, key))            # by mass, minimal cut first
    key, cuts = key[order], cuts[order]
    first = np.r_[True, key[1:] != key[:-1]]
    return key[first], cuts[first].astype(np.int8)


@lru_cache(maxsize=50_000)
def cached_fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    return fragment_masses(smiles)
```

- [ ] **Step 4:** run the tests → PASS (5). If the speed test fails, profile `_enumerate` before changing anything.
- [ ] **Step 5: real-data speed probe** (scratchpad script, not committed): 2,000 random `pool.smiles` from
  `pool_mod.load_pool()`; report median / p95 ms and the share with > 150 bonds. Gate: median ≤ 5 ms. Put the numbers
  in the commit message.
- [ ] **Step 6: commit** `git add src/fragments.py tests/test_fragments.py` — "fragments: MetFrag-lite cut enumeration (numba) + cache".

### Task 2: fragment peak scoring

**Files:** Modify `src/fragments.py`; Test `tests/test_fragments.py`.

**Interfaces — Produces:**
- `query_spectra(rows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, bool]]` — per spectrum: top-30 cleaned
  peaks (`similarity.clean_spectrum(mz, it, precursor_mz=..., max_peaks=TOP_PEAKS, intensity_power=1.0,
  entropy_weight=False)`), intensities summing to 1, and `positive` from `ionization_mode == "positive"`; spectra
  with no peak left are dropped.
- `explained(masses, cuts, spectra) -> tuple[float, float]` — mean over spectra of explained intensity (weight 1 or
  0.6 per peak, best ion within `TOL_DA`) and mean number of explained peaks; `(0.0, 0.0)` when no masses or no spectra.

- [ ] **Step 1: failing tests** (append)

```python
import pandas as pd

E = 0.00054857990


def test_explained_counts_weighted_intensity():
    masses, cuts = np.array([100.0, 150.0]), np.array([1, 2], np.int8)
    mz = np.array([100.0 + H - E, 150.0 + H - E, 300.0])       # protonated one-cut, protonated two-cut, unexplained
    inten = np.array([0.5, 0.3, 0.2])
    score, n = fragments.explained(masses, cuts, [(mz, inten, True)])
    assert score == pytest.approx(0.5 * 1.0 + 0.3 * 0.6)
    assert n == 2


def test_negative_mode_uses_deprotonation():
    masses, cuts = np.array([100.0]), np.array([1], np.int8)
    score, _ = fragments.explained(masses, cuts, [(np.array([100.0 - H + E]), np.array([1.0]), False)])
    assert score == pytest.approx(1.0)
    score, _ = fragments.explained(masses, cuts, [(np.array([57.0]), np.array([1.0]), False)])
    assert score == 0.0  # a peak away from every ion scores 0
```

```python
def test_empty_inputs_score_zero():
    assert fragments.explained(np.zeros(0), np.zeros(0, np.int8), [(np.array([1.0]), np.array([1.0]), True)]) == (0.0, 0.0)
    assert fragments.explained(np.array([1.0]), np.array([1], np.int8), []) == (0.0, 0.0)


def test_query_spectra_cleans_and_keeps_polarity():
    rows = pd.DataFrame({"ms2_mzs": [np.array([50.0, 60.0, 500.0]), np.array([], float)],
                         "ms2_normalized_intensities": [np.array([1.0, 0.5, 0.9]), np.array([], float)],
                         "precursor_mz": [101.0, 101.0], "ionization_mode": ["negative", "positive"]})
    out = fragments.query_spectra(rows)
    assert len(out) == 1                                   # the empty spectrum is dropped
    mz, inten, positive = out[0]
    assert positive is False and 500.0 not in mz           # precursor + 2 Da strip
    assert inten.sum() == pytest.approx(1.0)
```

- [ ] **Step 2:** run → FAIL (`AttributeError: explained`).
- [ ] **Step 3: implement** (append to `src/fragments.py`; add `import pandas as pd` and `from src import similarity`)

```python
def query_spectra(rows) -> list:
    out = []
    for mz, it, prec, mode in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"],
                                  rows["ionization_mode"]):
        clean_mz, clean_it = similarity.clean_spectrum(np.asarray(mz, float), np.asarray(it, float), precursor_mz=prec,
                                                       max_peaks=TOP_PEAKS, intensity_power=1.0, entropy_weight=False)
        if len(clean_mz):
            out.append((clean_mz, clean_it / clean_it.sum(), mode == "positive"))
    return out


def _ions(masses, cuts, positive):
    shifts = POS_SHIFTS if positive else NEG_SHIFTS
    carrier = -config.ELECTRON_MASS if positive else config.ELECTRON_MASS
    ions = (masses[:, None] + shifts[None, :] * H_MASS + carrier).ravel()
    weight = np.repeat(np.where(cuts == 1, 1.0, TWO_CUT_WEIGHT), len(shifts))
    order = np.argsort(ions, kind="stable")
    return ions[order], weight[order]


def explained(masses, cuts, spectra) -> tuple[float, float]:
    if len(masses) == 0 or not spectra:
        return 0.0, 0.0
    tables = {}
    scores, counts = [], []
    for mz, inten, positive in spectra:
        if positive not in tables:
            tables[positive] = _ions(np.asarray(masses, float), np.asarray(cuts), positive)
        ions, weight = tables[positive]
        lo = np.searchsorted(ions, mz - TOL_DA, "left")
        hi = np.searchsorted(ions, mz + TOL_DA, "right")
        best = np.array([weight[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi)])
        scores.append(float((best * inten).sum()))
        counts.append(float((best > 0).sum()))
    return float(np.mean(scores)), float(np.mean(counts))
```

- [ ] **Step 4:** run → PASS. **Step 5:** commit — "fragments: peak scoring (explained intensity, parsimony weight, polarity)".

### Task 3: `src/evidence.py` — per-candidate evidence columns

**Files:** Create `src/evidence.py`; Test `tests/test_evidence.py`.

**Interfaces:**
- Consumes: `fragments.cached_fragment_masses`, `fragments.explained`, `channel2.standardize`, `pool_mod.fp_dot`.
- Produces: `EVIDENCE_FEATURES` (tuple below) and
  `evidence_columns(smiles: np.ndarray, spectra: list, fp_bits_packed: np.ndarray | None, z: np.ndarray | None,
  z_views: dict | None, analog: np.ndarray) -> dict[str, np.ndarray]` (float64 arrays, one per feature, length n).

```python
EVIDENCE_FEATURES = ("frag_score", "frag_rank", "frag_gap_to_max", "frag_z", "frag_n_peaks",
                     "fp_single", "fp_single_rank", "fp_merged", "fp_merged_rank", "fp_cos",
                     "analog_rank", "analog_z")
```

- [ ] **Step 1: failing tests**

```python
# tests/test_evidence.py
import numpy as np

from src import evidence, fragments

H, E = fragments.H_MASS, 0.00054857990


def _packed(rows):
    return np.packbits(np.array(rows, np.uint8), axis=1)


def test_columns_and_ranks():
    m_ethanol, _ = fragments.fragment_masses("CCO")
    spectra = [(np.sort(m_ethanol[:2] + H - E), np.array([0.5, 0.5]), True)]
    out = evidence.evidence_columns(np.array(["CCO", "COC"]), spectra, _packed([[1, 0, 1, 0], [0, 1, 0, 1]]),
                                    np.array([2.0, -2.0, 2.0, -2.0]),
                                    {"single": np.array([1.0, 0, 1, 0]), "merged": np.array([0.0, 1, 0, 1])},
                                    np.array([0.2, 0.9]))
    assert set(out) == set(evidence.EVIDENCE_FEATURES)
    assert out["frag_score"][0] > out["frag_score"][1] and out["frag_rank"][0] == 1
    assert out["fp_single"].tolist() == [2.0, 0.0] and out["fp_merged_rank"].tolist() == [2, 1]
    assert out["fp_cos"][0] > out["fp_cos"][1]
    assert out["analog_rank"].tolist() == [2, 1]


def test_missing_logits_and_bad_smiles_give_neutral_values():
    out = evidence.evidence_columns(np.array(["???", "CCO"]), [], None, None, None, np.zeros(2))
    assert out["frag_score"].tolist() == [0.0, 0.0]
    assert out["fp_single"].tolist() == [0.0, 0.0] and out["fp_single_rank"].tolist() == [2, 2]
```

- [ ] **Step 2:** run → FAIL (`ImportError`).
- [ ] **Step 3: implement**

```python
# src/evidence.py
"""Per-candidate isomer evidence for the evidence ranker (spec 2026-09-30, Section 3.2). Pure function shared by the
dataset builder and the submission (through channel2.candidate_arrays)."""
import numpy as np

from src import channel2, fragments
from src import pool as pool_mod

EVIDENCE_FEATURES = ("frag_score", "frag_rank", "frag_gap_to_max", "frag_z", "frag_n_peaks",
                     "fp_single", "fp_single_rank", "fp_merged", "fp_merged_rank", "fp_cos",
                     "analog_rank", "analog_z")


def _rank(x: np.ndarray) -> np.ndarray:
    """1 = best (largest); ties share the best rank."""
    order = np.argsort(-x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        same = x == value
        ranks[same] = ranks[same].min()
    return ranks


def evidence_columns(smiles, spectra, fp_bits_packed, z, z_views, analog) -> dict:
    n = len(smiles)
    frag = np.zeros(n)
    peaks = np.zeros(n)
    for i, smi in enumerate(smiles):
        masses, cuts = fragments.cached_fragment_masses(str(smi))
        frag[i], peaks[i] = fragments.explained(masses, cuts, spectra)
    out = {"frag_score": frag, "frag_rank": _rank(frag), "frag_gap_to_max": frag.max(initial=0.0) - frag,
           "frag_z": channel2.standardize(frag), "frag_n_peaks": peaks}
    for view in ("single", "merged"):
        zv = None if z_views is None else z_views.get(view)
        if zv is None or fp_bits_packed is None:
            out[f"fp_{view}"], out[f"fp_{view}_rank"] = np.zeros(n), np.full(n, float(n))
        else:
            s = pool_mod.fp_dot(fp_bits_packed, zv).astype(np.float64)
            out[f"fp_{view}"], out[f"fp_{view}_rank"] = s, _rank(s)
    if z is None or fp_bits_packed is None:
        out["fp_cos"] = np.zeros(n)
    else:
        bits = np.unpackbits(np.asarray(fp_bits_packed), axis=1, count=len(z)).astype(np.float64)
        p = 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))
        norm = np.linalg.norm(bits, axis=1) * np.linalg.norm(p)
        out["fp_cos"] = np.divide(bits @ p, norm, out=np.zeros(n), where=norm > 0)
    analog = np.asarray(analog, np.float64)
    out["analog_rank"], out["analog_z"] = _rank(analog), channel2.standardize(analog)
    return out
```

- [ ] **Step 4:** run → PASS (fix the expected `fp_merged_rank` in the test only if the tie rule makes it differ —
  it should be `[2, 1]`: merged scores 0 and 2). **Step 5:** commit — "evidence: fragmentation + FPNet-view + analog-rank columns".

### Task 4: wiring — arrays, features, pinned ordering, submission path

**Files:** Modify `src/channel2.py` (`CandidateArrays`, `candidate_arrays`, `rank_evidence`, `predict_channel2`),
`src/ranker_features.py`, `src/ranker.py`, `src/submission.py`; Tests in `tests/test_channel2.py`,
`tests/test_ranker.py` (create if absent: check `tests/` first), `tests/test_submission.py`.

**Interfaces — Produces:**
- `CandidateArrays.evidence: dict | None = None` (new last field, default None).
- `candidate_arrays(..., z_views: dict | None = None, query_rows=None, with_evidence: bool = False)`: when
  `with_evidence`, `evidence = evidence.evidence_columns(pool.smiles[cand], fragments.query_spectra(query_rows),
  None if fp_packed is None else fp_packed[cand], z, z_views, analog)` where `analog` is the same analog score the
  features use (`(tan * sims**p).max(axis=1)`, 0 without analogs).
- `ranker_features.candidate_features(...)`: if `arrays.evidence is not None`, append the `EVIDENCE_FEATURES`
  columns (float32) after `FEATURES`.
- `ranker.uses_evidence(model) -> bool` (any feature name in `EVIDENCE_FEATURES`); `ranker.load` accepts
  `FEATURES + EVIDENCE_FEATURES` names.
- `ranker.order_candidates_pinned(scores, lib, gate_tau, mass_error, formula_score) -> np.ndarray` (spec 3.1).
- `rank_evidence(..., z_views=None, query_rows=None)`: model path computes evidence iff `uses_evidence(model)` and
  then orders with `order_candidates_pinned(..., feats["formula_score"])`, else as today.
- `predict_channel2(..., fp_view_logits: dict | None = None)` passes `z_views={v: fp_view_logits[v].get(mid)}` and
  `query_rows=molecule_rows`.
- `build_channel2_submission` keeps `per_view` as `{view: logits}` and passes it as `fp_view_logits`.

- [ ] **Step 1: failing tests**

```python
# in tests/test_ranker.py (create with `import numpy as np; from src import ranker` if absent)
def test_pinned_ordering_keeps_library_hit_slots():
    formula = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    lib = np.array([0.0, 0.5, 0.0, 0.0, 0.9])        # idx 4 gated, idx 1 pinned
    scores = np.array([0.0, 9.0, 1.0, 2.0, 0.0])     # model prefers 3 > 2 > 0 among lib = 0
    order = ranker.order_candidates_pinned(scores, lib, 0.8, np.zeros(5), formula)
    assert order.tolist() == [4, 3, 1, 2, 0]         # gated first; slot 2 (formula rank of idx 1) stays idx 1


def test_pinned_ordering_with_formula_scores_is_the_formula():
    rng = np.random.default_rng(0)
    formula, lib = rng.normal(size=30), np.where(rng.random(30) < 0.3, rng.random(30), 0.0)
    me = rng.random(30)
    got = ranker.order_candidates_pinned(formula, lib, 0.8, me, formula)
    assert got.tolist() == ranker.order_candidates(formula, lib, 0.8, me).tolist()
```

```python
# in tests/test_submission.py: the builder path and the submission path give the same evidence rows
def test_evidence_features_same_through_submission_path(tmp_path, monkeypatch):
    from src import channel2, ranker_features
    train, test, pool_dir = _channel2_fixture(tmp_path)
    seen = []
    real = ranker_features.candidate_features
    monkeypatch.setattr(ranker_features, "candidate_features",
                        lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    class Stub:  # a "model" that uses evidence and returns the formula score
        def feature_name(self):
            return ["formula_score", "frag_score"]
        def num_trees(self):
            return 1
        best_iteration = 0
        def predict(self, x, num_iteration=None):
            return x[:, 0]
    monkeypatch.setattr("src.ranker.load", lambda path, feature_names=None: Stub())
    (tmp_path / "m.txt").write_text("stub")
    submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None,
                                         ranker_path=tmp_path / "m.txt")
    assert seen and all("frag_score" in f.columns for f in seen)
```

The shared `_channel2_fixture` test frame has no `ionization_mode` column (the real test file does): add
`"ionization_mode": ["positive"] * 3` to its `test` DataFrame (harmless for the existing tests).

Also in `tests/test_channel2.py`: `candidate_arrays(..., with_evidence=True, query_rows=rows)` on the existing tiny
fixture returns `arrays.evidence` with every `EVIDENCE_FEATURES` key and length = number of candidates; without the
flag `arrays.evidence is None` (reuse the file's existing fixture helpers; read the file first).

- [ ] **Step 2:** run the three files → FAIL.
- [ ] **Step 3: implement.** `order_candidates_pinned`:

```python
def order_candidates_pinned(scores, lib, gate_tau: float, mass_error, formula_score) -> np.ndarray:
    """Evidence ranker (spec 2026-09-30, 3.1): gated first by lib; the rest keep the formula's slots for library-hit
    candidates, and lib = 0 candidates fill the other slots in model order (ties by mass error)."""
    lib = np.asarray(lib, np.float64)
    formula_order = order_candidates(formula_score, lib, gate_tau, mass_error)
    gated = lib[formula_order] >= gate_tau
    rest = formula_order[~gated]
    free = lib[rest] == 0
    movers = rest[free]
    movers = movers[np.lexsort((np.asarray(mass_error)[movers], -np.asarray(scores)[movers]))]
    merged = rest.copy()
    merged[free] = movers
    return np.concatenate([formula_order[gated], merged])
```

`uses_evidence(model)`: `return any(n in EVIDENCE_FEATURES for n in model.feature_name())`; `ranker.load`'s
default `feature_names` becomes `FEATURES + EVIDENCE_FEATURES` (import from `src.evidence`). In `rank_evidence`'s
model path: `with_evidence = ranker.uses_evidence(model)`; build arrays with it; `order = (ranker.order_candidates_pinned(
scores, arrays.lib, params.gate_tau, arrays.mass_error, feats["formula_score"].to_numpy(np.float64)) if with_evidence
else ranker.order_candidates(...))`. Import `evidence`/`fragments` lazily inside `candidate_arrays` (RDKit only on
that path).
- [ ] **Step 4:** run the three files, then the full suite → all green (304 + new).
- [ ] **Step 5:** commit — "evidence ranker wiring: arrays, features, pinned ordering, submission path".

### Task 5: dataset builder with evidence + rebuild (user runs)

**Files:** Modify `scripts/build_ranker_dataset.py`.

- [ ] **Step 1:** add `--evidence` flag: `molecule_z` returns `(mean, per_view)`; `candidate_arrays(...,
  z_views=per_view.get(mid), query_rows=g, with_evidence=args.evidence)`; `PART_COLUMNS` gains
  `EVIDENCE_FEATURES` when the flag is on; log the count of molecules whose candidates include a structure with
  > `MAX_BONDS_FOR_PAIRS` bonds (Review Focus). `ranker_data.molecule_frame` already calls
  `candidate_features(arrays, ...)`, so the columns flow through — check and adjust if it slices `FEATURES`.
- [ ] **Step 2: smoke** — `--limit 20 --cohorts report_a --evidence --out <scratchpad>/ev_smoke` (the builder reads
  train by row groups; the smoke only limits molecules). Check: evidence columns present, no NaN, `frag_score` > 0
  for most truths, seconds per molecule. Estimate the full run time from it and tell the user.
- [ ] **Step 3: commit** — "builder: --evidence columns".
- [ ] **Step 4: user runs** (their terminal):
  `...python.exe scripts/build_ranker_dataset.py --evidence --out data/processed/ranker_ev` and
  `...python.exe scripts/build_ranker_dataset.py --condition class1 --evidence --out data/processed/ranker_c1_ev`.

### Task 6: training, CV and filters + notebook 09

**Files:** Create `scripts/train_ranker_evidence.py`, `scripts/build_notebook09.py`, `notebooks/09_evidence_ranker.ipynb`;
Modify `src/ranker.py` (`train(..., params=None)` override), `src/ranker_eval.py` (`group_rr(..., pinned=False,
formula=None)`); Tests `tests/test_ranker_eval.py` for the pinned `group_rr`.

- [ ] **Step 1 (TDD):** `group_rr(frame, scores, gate_tau, pinned=True)` uses `order_candidates_pinned` with
  `frame["formula_score"]`; test: scores = formula_score ⇒ identical RR to the unpinned formula.
- [ ] **Step 2: script** — loads `data/processed/ranker_ev/{tuning,report_b,internal_val_np,report_a}.parquet`;
  training rows = `~gated & lib == 0`; params = PARAMS + `num_leaves 63, learning_rate 0.03, feature_fraction 0.7,
  bagging_fraction 0.8, bagging_freq 1`; 5-fold by molecule (`ranker_eval.assign_folds`) over tuning + report_b +
  internal_val_np, early stopping on the next fold, rounds = median; 5 seeds averaged; outputs:
  (a) plumbing control (scores = formula ⇒ RR identical, count of differing groups must be 0);
  (b) OOF gain per source panel (`bench.molecule_sources`) with molecule-level paired CI, full lists;
  (c) the same without the 5 `frag_*` features (ablation);
  (d) gain split by the formula's rank of the truth (1, 2-5, 6-25, >25);
  (e) Class-1 check on `data/processed/ranker_c1_ev` (tuning + internal_val_np, OOF by the same folds): mean change;
  (f) report A single look (model trained on all three cohorts, 5 seeds) — reported, never used to choose;
  (g) final model: all three cohorts, 5 seeds, saved to `models/ranker/ranker_evidence_s{0..4}.txt` + a self-check
  parquet (features + expected score) like the existing `*_check.parquet`.
  All tables to `data/processed/ranker_ev/results/*.csv`.
- [ ] **Step 3:** smoke on `--limit`-sized tables from Task 5's smoke, then commit.
- [ ] **Step 4:** notebook 09 (Spanish, 4-part format) reads the CSVs; user runs the script (their terminal) and the
  notebook; Claude fills findings. Filters (spec 3.4): (a) exact; (b) CI > 0 on ≥ 3 of 5 sources; (c) reported;
  (e) ≥ −0.005. If a filter fails: stop, report, no submission.

### Task 7: Kaggle submission (user runs, pre-registered)

**Files:** Modify `kaggle/fpnet_submission/fpnet_submission.py` (seed bag: `RANKER` may name a list of 5 files whose
predictions are averaged — implement in `ranker.load_bag`/`predict_bag` with a test), `kaggle/ranker_dataset/`
metadata, `README.md`.

- [ ] **Step 1 (TDD):** `ranker.predict_bag(models, feats)` = mean of `predict`; a bag's `uses_evidence` = any member.
- [ ] **Step 2:** kernel: `GATE_PROBE = None`, `RANKER = [f"ranker_evidence_s{i}.txt" for i in range(5)]`, self-check
  per model. Kernel runtime check: fragmentation of ~400 × ~90 candidates on CPU must add ≤ 20 min (measure on
  the local fake test from `scripts/diag_submission_path.py` first).
- [ ] **Step 3:** README pre-registration: predicted LB range (from (b)/(d) with the rule "only no-library-hit groups
  transfer"), adopt iff ≥ 0.340.
- [ ] **Step 4:** give the user the commands: re-version `casmi2026-src` (src with fragments/evidence), version
  `casmi2026-ranker` with the 5 models + checks, `kaggle kernels push -p kaggle/fpnet_submission`, then submit.
