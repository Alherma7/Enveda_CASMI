# Evidence ranker (step 1) — design

Date 2026-09-30. Branch `ranker-evidence`. Source: Opus study
`.superpowers/sdd/2026-09-30-isomer-bench/ozer_ranker_study.md` (numbers re-checked), README bullets "Isomer
bench…" and "Why our rankers fail…". Principle: learn from Özer's public pipeline, reimplement in our own code,
never copy ([[feedback-learn-not-copy]]).

## 1. Problem

Every trained ranker we shipped lost on the LB (0.247 / 0.297 / 0.313 vs formula 0.317). Their whole local gain is
one rule — "a candidate with a library hit below the 0.8 gate is wrong" — learned because no Class-2 training truth
has a library hit (27.5% of wrong ungated candidates do). Outside those groups the gain is −0.008..+0.012: our 16
features re-weight the formula's own three signals and carry no evidence that separates isomers. Same-formula
isomer choice is ~95% of the remaining error (forum). Report A cannot judge learned models (it over-predicted all
of them) but did predict the direction of every FPNet-weight change.

## 2. Goal

A ranker that (a) **cannot learn the library rule**, by construction, and (b) reorders the candidates **without a
library hit** using new, structure-dependent evidence. Success = LB ≥ 0.340 (0.317 + ~2 paired SE); a result in
(0.322, 0.340) is informative but not adopted. Honest expectation: the forum's best held-out fragmentation gain was
+0.023 on an isomer panel and invisible on its LB, so step 1 alone probably lands at 0.317-0.335. Its features are
the prerequisite of step 2 (gate removal with test-like Class-1 groups), so the work is not lost if the LB is flat.

## 3. Design

### 3.1 Ordering: library-hit candidates pinned
`ranker.order_candidates_pinned(scores, lib, gate_tau, mass_error, formula_score)`:
1. gated candidates (lib ≥ gate_tau) first, by lib (as today);
2. the remaining candidates in formula order (formula_score desc, mass error asc) define slots;
3. candidates with 0 < lib < gate_tau keep their slots;
4. candidates with lib = 0 fill the other slots in model-score order (ties by mass error).
With a model that returns `formula_score` the result equals the formula exactly (plumbing control).

### 3.2 New evidence features (all per candidate, computed by one shared function)
- **Fragmentation, MetFrag-lite with parsimony** (`src/fragments.py`, own implementation). Per structure: fragments
  from 1 and 2 bond cleavages (acyclic single bond: one cut; ring bonds: two cuts in the same ring), fragment
  neutral mass = heavy atoms + their hydrogens, H shifts −2..+3, ion mass ± proton by spectrum polarity. Per
  molecule: each query spectrum cleaned as the rest of the pipeline (`similarity.clean_spectrum`, precursor+2 Da
  strip), top 30 peaks; a peak is explained within 0.005 Da; weight 1 for a one-cut fragment, 0.6 for a two-cut one
  (best weight per peak); score = explained intensity (linear) / total intensity, averaged over spectra. Parameters
  fixed from the forum's held-out ablation (NeckBeard, 2026-09-30 thread), **never tuned on our data**. Fragment
  masses cached per inchikey14 (numba kernel for the cut enumeration; speed probe gate ≤ 5 ms median per
  structure on real candidates). Features: `frag_score`, `frag_rank`, `frag_gap_to_max`, `frag_z`, `frag_n_peaks`.
- **FPNet views** from the per-view logits we already compute (single = R1, merged = R2): `fp_single`, `fp_merged`
  (raw f·z each), `fp_loglik` (Bernoulli log-likelihood of the candidate's bits under σ(z̄)), `fp_cos` (cosine of
  bits vs σ(z̄)), each with group rank and gap to max. z̄ = the averaged logits the formula uses.
- **Group-relative** versions of the existing analog score (rank, z).
- Existing 16 features stay. No membership / "is a train structure" flag (known LB trap).

Not in step 1: subformula features (identical across same-formula isomers, so no isomer evidence), per-spectrum
library aggregates and agreement features (they describe library hits, which step 1 pins; step 2), Class-3
generation, PubChem, tautomer relabelling (small, −0.006..−0.011 shrink; later).

### 3.3 One feature path for training and submission
`channel2.CandidateArrays` gains `fp_views` (per-view raw f·z) and `query` (the molecule's cleaned peak lists with
polarity); `ranker_features.candidate_features` gains the new columns under a second list `EVIDENCE_FEATURES`
(`FEATURES` unchanged, so shipped models still load). The dataset builder and `rank_evidence` both call it; a test
asserts the two paths give identical rows for one molecule.

### 3.4 Training data and validation
- Rebuild the Class-2 tables (`build_ranker_dataset.py`, all cohorts, 5 test-like draws) with the new columns.
- Train on rows with lib = 0 and not gated, groups = (molecule, draw); lambdarank, 63 leaves, lr 0.03,
  feature_fraction 0.7, bagging 0.8, 5 seeds averaged, rounds = median early-stopping iteration of the CV.
- 5-fold CV by molecule over tuning + report_b + internal_val_np; report A scored by the model trained on all three
  (never used for any choice).
- **Local filters (not selectors):** plumbing control exact; out-of-fold gain CI > 0 on at least 3 of the 5 source
  panels (`src/bench.py` sources: gnps, riken, massbank, pluskal_ms2, mona+msdial); Class-1 condition (c1 tables):
  mean change ≥ −0.005 (only Class-1 truths with lib = 0 can move); an ablation without the fragmentation features
  reported next to it (the feature must carry part of the gain, else it is dead weight).
- **LB:** one submission, pre-registered in README before upload with a predicted range; adopt only if ≥ 0.340.

### 3.5 Kaggle
Submission kernel unchanged except `RANKER` pointing to the new model and the pinned ordering switched on by the
model's metadata. Fragment enumeration runs on the test's candidates in the kernel (CPU; budget: ≤ 20 extra
minutes for ~400 molecules × ~90 candidates); `casmi2026-src` and `casmi2026-ranker` re-versioned.

## 4. Risks
- Fragmentation cost: mitigated by the numba kernel, the per-structure cache and the speed-probe gate; fallback =
  one-cut fragments only (reported, not silent).
- The gain may be mostly on groups the formula already gets right; report the gain split by the formula's rank of
  the truth (1, 2-5, 6-25, >25).
- LB noise: a +0.01 true effect is invisible; accepted — the threshold stays 0.340 and step 2 follows either way.
