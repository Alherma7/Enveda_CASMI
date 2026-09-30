# Özer's ranker vs ours: why his transfers and ours over-fits report A

Date 2026-09-30, branch `isomer-bench`, read-only study. Özer = `data/external/ozer_v2/*.py` (study copy, Apache 2.0 notebook code; learn, do not copy). "(inferred)" = not read in code. His **training-group script is not in the download** (memory note `project_casmi2026_public_v4_pipeline.md`); everything about his group construction comes from the `Engine.run` signature and `cv_report`, and is marked (inferred).

## 0. New measurement made for this study

Scratch script `scratchpad/cohort_gain.py`. It trains one LightGBM on the existing `data/processed/ranker` tables (tuning + internal_val_np, ungated rows, `src/ranker.py:PARAMS`, 120 rounds, one seed), scores report_b and report_a, and splits the groups by whether the **formula's top ungated candidate has a library hit (lib > 0)**. In the Class-2 condition that candidate is always wrong: no truth row has lib > 0 (`scripts/build_ranker_dataset.py:main` asserts it).

| features | cohort | ranker - formula | share of groups with lib-hit top-1 | dRR there | dRR elsewhere |
|---|---|---|---|---|---|
| 16 (with-lib) | report_a | +0.114 | 0.40 | **+0.278** | +0.005 |
| 16 (with-lib) | report_b | +0.057 | 0.24 | **+0.197** | +0.012 |
| no-lib (14) | report_a | +0.061 | 0.40 | +0.164 | -0.007 |
| no-lib, no formula_score (13) | report_a | +0.069 | 0.40 | +0.185 | -0.008 |
| no group priors (9) | report_a | +0.112 | 0.40 | +0.286 | -0.003 |

Share of groups whose formula top-1 has a library hit, per cohort: tuning 0.29, internal_val_np 0.29, report_b 0.31 (ungated top-1), **report_a 0.41**. In the Class-2 condition, 27.5% of wrong ungated candidates have lib > 0 and 0% of truths do (`scratchpad/selfanalog.py`).

**Our ranker's whole local gain comes from one rule: "a train structure that matches the spectrum but sits below the gate is wrong."** It learns nothing that separates isomers. Group-constant "prior" features contribute nothing. Dropping `lib`/`max_lib`/`formula_score` only halves the rule: the model rebuilds it from the other features (inferred: analog features of train structures). Report A has the most groups where this rule applies, so it over-predicts most.

## 1. Side-by-side

| Aspect | Özer v2 | Ours |
|---|---|---|
| **Candidates scored** | **All** pool entries in ±10 ppm of the target, widened to 30 ppm if the window is empty. Pool entries only in simulation: `drop_pid` removes the truth for Class 3. Optional generated derivatives (`is_gen`); `EngineCfg.generate=False` by default (`engine.py:Engine.candidates`, `EngineCfg`). Whether v2-baseline turns generation on is unknown (inferred: off). | Pool rows in ±8.5 ppm **plus Channel-1 library hits outside the window** (`channel2.py:_candidates`). The ranker orders only candidates with lib < 0.8. Gated candidates go first, ordered by lib (`ranker.py:order_candidates`). |
| **Library window** | Library spectra whose **labelled structure mass** is within ±10 ppm, same polarity, minus the `exclude` mask (`library.py:Library.window`). | Channel 1 at ±8.5 ppm on precursor-derived masses (`build_ranker_dataset.py:main` → `channel1.predict_channel1`). |
| **Analog references** | One representative per (structure, polarity, library), polarity-matched mass-shifted search, NP-library flag (`engine.py:Engine._reps`, `Engine.analogs`). Hidden with `exclude_sid` / `exclude_lib`. | One representative per inchikey14 (`analogs.py:representative_rows`). Held molecules removed completely. |
| **Training regimes** | Class 1/2/3 simulated through `Engine.run(exclude, exclude_sid, exclude_lib, drop_pid)`. Class 1 = hide only the same library's spectra of the truth (`exclude_lib`). Class 2 = hide all its spectra. Class 3 = remove the truth from the pool (`drop_pid`) (`engine.py:Engine.run` docstring). Per-regime MRR per fold comes from `ranker.py:cv_report` (`meta.regime`, `meta.fold`). Mix, query libraries and number of groups are unknown. The FPNet holdout folds `np, nplib, syn, plusk, twin` (`traindata.py:Data.__init__`) are probably the ranker's query sets (inferred). | Class 2: every spectrum of the 3,343 held molecules (all cohorts at once) removed from references and analogs, and the truth kept only if it is a COCONUT pool entry (`class2eval.py:pool_exclusions`). Class 1: query from the molecule's biggest tuning library, other libraries kept (`ranker_data.py:class1_assignment`). 5 draws per molecule with test-like spectra counts (`class2eval.py:sample_query_rows`). Recall: tuning 0.33, report_b 0.79, internal_val_np 0.86 (`ranker/build.json`). |
| **Spectra per group** | ≤16 query spectra (`EngineCfg.max_query_spectra`). | Test-like draw, 2.1-2.5 realised (`ranker/build.json`). |
| **Instrument matching** | `instr` is loaded (`build.py:instr_family`, `library.py:Library.__init__`) but `Engine` never uses it. Whether training queries are selected by instrument is unknown (inferred). | None in the Class-2 tables. c1w reweights Class-1 groups to a timsTOF-vs-other target (`scripts/train_ranker_c1w.py`). |
| **Label** | Binary (`label_gain=[0,1]`), presumably score-key match (inferred). | Binary, plain inchikey14 (`ranker_data.py:molecule_frame`). The metric's tautomer matching is missed (diag `skew_check.csv`). |
| **Rows trained** | All candidates, including library-matched truths (inferred from the missing gate). | Ungated rows only (`ranker_eval.py:cross_validate`, `train_ranker_c1w.py`). 84.5% of Class-1 truths are gated and drop out (tuning c1 table). |
| **Objective / hyperparameters** | lambdarank, lr 0.03, **63 leaves**, min_data 40, feature_fraction 0.7, bagging 0.8, L2 1, truncation 30, **600 rounds, 4 seeds averaged** (`ranker.py:DEFAULT_PARAMS`, `RankerBag.fit/predict`). CV folds grouped by structure (`cv_report`). | lambdarank, lr 0.05, **15 leaves**, min_data 50, feature_fraction 0.8, truncation 25, early-stopped at 100-175 trees, one seed (`src/ranker.py:PARAMS`, `train`). |
| **At inference** | Ranker score over all candidates. Dedup, padding and fallback live in the unpublished inference notebook (inferred: rank by score, top 25). | Gate first, then the ranker; ties broken by mass error (`ranker.py:order_candidates`). Padded with nearest-mass train structures (`submission.py:pad_with_nearest_mass`). |

### Features (his 90, `engine.py:FEATURES`, computed in `Engine.run`)

Nearly every raw signal also comes with group-relative versions (rank / gap to max / group max / z-score).

- **Library (10).** Per query spectrum, the max entropy similarity per candidate. From those, candidate-level max, mean over spectra, top-3 mean, spectra-hit count, cosine variant, rank, gap, group max, hit flag and same-adduct max. What they add over our `lib`/`max_lib`: **consistency across spectra and adducts**, which separates a true Class-1 match from a chance isomer hit.
- **Analog (16).** Our analog score (`ap`) plus `a1` (sim^1), best/top/mean Tanimoto, rank/gap/max, top_sim, NP-library-only versions, log-sum, count of analogs with sim > 0.5, and zero-shift analog Tanimoto (`tan_zero_shift`). The zero-shift one is a direct "this candidate matches a same-mass reference" flag.
- **FPNet (17 + 5 element).** f·z for single, merged and average views; z, rank, gap, per-bit-normalised score, top flag, softmax and its entropy, top-2 gap; Bernoulli log-likelihood and its gap; cosine and Tanimoto of the fingerprint vs the thresholded prediction. Plus an element-count head (C/N/O/sum distance, rank).
- **Fragmentation (9).** MetFrag-lite: 1-2 bond cleavages, ±2 H shifts, sqrt-intensity explained fraction, counts, top-10 fraction, strict ±1 H (`frag.py:frag_features`).
- **Subformula (6 + 3).** Explained fraction, count, top-10, rank, gap; formula share, number of formulas, formula-is-top (`frag.py:subformula_features`).
- **Priors / group (11).** ppm error and its rank, n_heavy, fingerprint bits, n_cand, n_query, n_pos, n_neg, target_mass, number of query peaks.
- **Interactions (5).** `lib_x_fz`, `ap_x_fz`, `agree_lib` (FPNet rank of the library-best candidate), `agree_ap`, `fr_x_fz`.
- **Generated (6)** and **cross-encoder (8)**: zero when switched off.

**What we already have:** `lib`, `max_lib`, analog score and gap, best Tanimoto, sim of the best-Tanimoto analog, max analog sim, fp raw/z/rank/gap, mass error, formula_score, n_candidates, n_spectra, target_mass (`ranker_features.py:FEATURES`). **Missing:** all per-spectrum library aggregates, NP / zero-shift analog variants, FPNet likelihood/cos/tan and single-vs-merged views, elements, fragmentation, subformula, agreement interactions.

## 2. Ranked hypotheses

### H1: our ranker learns only "library-matched train isomer below the gate = wrong", which is false often enough on the test (most likely)

- **Mechanism.** In the Class-2 condition the truth never has a library hit, so any candidate with 0 < lib < 0.8 is a free negative. That is 27.5% of wrong ungated candidates, and in 29-41% of groups it is the formula's top-1. On the test, candidates with a library hit below the gate are sometimes the truth:
  - Class-1 molecules: only 46% of test-like timsTOF Class-1 truths reach the 0.8 gate (README c1w bullet).
  - Tautomer twins of the truth that are train structures: the metric counts them as correct.
- **Evidence.**
  - Section 0: all of the gain sits in those groups, and the rule survives removing `lib`.
  - Notebook 06 (README Sub-project C): "all of the ranker's Class-2 gain comes from demoting wrong candidates with a library hit".
  - LB ordering follows how strongly each model uses the rule: with-lib 0.247 < no-lib 0.297 < c1w 0.313.
  - Our training uses ungated rows only (`ranker_eval.py:cross_validate`), and 84.5% of Class-1 truths are gated, so the model barely sees true library matches below the gate.
- **Cheap tests.**
  1. From existing tables, re-score report A and report_b with library-hit candidates pinned at their formula positions. Notebook 06 did this and the gain vanished, which confirms that nothing else is learned.
  2. From `ranker_c1/*.parquet`, estimate the rule's precision by lib bin on test-like Class-1 truths (`timstof_truth_lib.parquet`) mixed at the test's class shares.
  3. Optional LB probe: the already pre-registered gate 0.8→0.7 (G1). A score ≥ 0.317 means mid-lib hits are right more often than the Class-2 simulation implies.

### H2: our features carry no evidence for telling isomers apart, so the ranker has no gain that could transfer

- **Mechanism.** Outside the library-hit groups the ranker gains -0.008 to +0.012 (section 0). Our 16 features are re-weightings of the same three channels the formula already combines. Özer's model adds evidence tied to connectivity (fragmentation), formula (subformula, elements) and richer FPNet views (likelihood, single vs merged). Spectrum-evidence changes are exactly the kind report A predicted correctly: all 4 FPNet-weight steps (`bench/backtest.csv`). The forum's 5th-place team also finds gains only in "evidence that depends on the structure itself".
- **Evidence.** Section 0 "elsewhere" column. The feature lists above: `engine.py:FEATURES` vs `ranker_features.py:FEATURES`.
- **Cheap test.** Add a subformula explained-fraction feature and a MetFrag-lite feature (own implementation) to the report_b / report_a / internal_val_np rows. Measure the ranker gain **only on groups without a library-hit top-1**, per source, with a paired CI.

### H3: the gate plus Class-2-dominated training sets the wrong base rate for library evidence

- **Mechanism.**
  - Ours ranks only below the gate, and Class-1 positives there are scarce: 515 ungated truths out of 3,315 tuning c1 groups, and c1w's Kish-effective size is 782.
  - His model sees every lib level, with Class-1 regime groups as positives. He gives it multi-spectrum library consistency and FPNet agreement (`agree_lib`, `lib_x_fz`), which carry information about whether a library match is correct.
  - The ratio of Class-1 to Class-2 groups in his training sets the prior "a library match at 0.6 is right". Ours was either 0 (Class-2 only) or pinned by reweighting to a truth-lib histogram.
- **Evidence.** `ranker.py:order_candidates`; `train_ranker_c1w.py` (bin reweighting, Kish 782); `engine.py:Engine.run` (library block and interaction block).
- **Cheap test.** On the c1 + c2 tables, train without the gate on all rows, with Class-1 group weight set so that Class-1 : Class-2 ≈ 16 : 45. Report per-regime RR as `cv_report` does, and read the model's response curve in `lib` at a fixed `max_lib`. Only a sanity check: no report-A adoption.

### H4: report A has more of the pattern than the test (a size effect, not the cause)

- **Mechanism.** Report-A molecules are well-studied NPs. All of them are in other public libraries (forum, CV-LB thread), so their windows hold many measured isomers: 41% of groups have a library-hit top-1, against 24-31% elsewhere. The test's Class-2 molecules have never been measured and probably come from sparser chemistry (inferred). Report A also ignores Class 3 (about 39% of the test), where RR is 0 whatever the ranking.
- **Evidence.** Section 0 shares; with-lib gain report_a +0.114 vs report_b +0.057 vs CV +0.035 (README).
- **Test.** Already done in section 0. Size local ranker gains with `share_libhit × dRR_libhit` and treat them as upper bounds.

### H5: tautomer label noise teaches "library hit = wrong" on metric-correct candidates (small)

- **Mechanism.** Held molecules are removed by inchikey14. A train tautomer twin under a different key keeps its spectra, gets lib > 0, is labelled 0, and the metric would score it as correct.
- **Evidence.** The submission-path check (`diag/skew_check.csv`) shrinks every ranker gain by 0.006-0.011 relative to the local tables.
- **Test.** Relabel the tables with the metric's tautomer key and count lib-hit label flips.

Not supported: group-constant priors (removing them changes nothing, section 0), and familiarity, spectra count and train/serve skew (README, refuted).

A caveat on the comparison itself: nothing shows that his **ranker**, rather than his **features**, makes the 0.354. No public no-ranker baseline of his engine exists.

## 3. Reimplementation proposal (learn, don't copy)

**Step 1 (first, smallest change, targets H2 and removes H1's risk): an evidence-feature ranker that cannot use the library rule.**

- **Features, reimplemented in our `src/` from our own reading:**
  - (a) subformula explanation: explained intensity fraction, count, top-10, rank/gap, formula share, number of formulas;
  - (b) MetFrag-lite fragmentation: 1-2 cleavages, parsimony weighting per the forum ablation, rank/gap/z;
  - (c) FPNet views: single vs merged f·z, Bernoulli log-likelihood, cosine, Tanimoto to the thresholded prediction, softmax entropy / top-2 gap;
  - (d) group-relative versions of our existing features.
- **Ordering:** keep the formula and gate. Keep candidates with lib > 0 at their formula positions and let the ranker reorder **only the no-library-hit candidates** (a slot-preserving merge). This ranker cannot learn the H1 rule by construction.
- **Training:** the current Class-2 tables (tuning + report_b + internal_val_np), rows with lib = 0; one group per (molecule, draw); folds by molecule; 5 seeds averaged; num_leaves 31-63, lr 0.03, fixed rounds taken from the CV median.
- **Validation (filters only):**
  - leak / recall / NaN checks;
  - plumbing control: an empty ranker reproduces the formula exactly;
  - gain on no-lib-hit groups with CI > 0 on at least 3 sources (report_b, internal_val_np, report_a, plus the gnps/massbank panels from `src/bench.py`);
  - a Class-1 A1 delta of exactly 0 by construction.
- **LB:** adopt only if ≥ 0.34.

**Step 2 (targets H3; only after step 1): drop the gate and train on regime-mixed data.**

- Add per-spectrum library aggregates (max / mean / top-3 / n-hit / same-adduct / cos), `agree_lib`, `lib_x_fz` and a zero-shift analog flag.
- Build groups for:
  - Class 1: timsTOF queries against non-timsTOF references, near duplicates removed (`class2eval.py:dedup_class1_references`), enveda-180 + np-examples, Class-1 FPNet logits in-sample as on the test;
  - Class 2: as now.
- Weight regimes to about 16 : 45. Rank all candidates, with no gated-row filter.
- Sanity filters: the per-regime `cv_report`-style table, and a monotone response to `lib` at fixed `max_lib` on Class-1 rows. No report-A adoption.
- LB threshold ≥ 0.34, compared with step 1.

**Step 3 (later):** Class-3 generation. The forum says it has not paid off, so it is low priority.

**Do not repeat:** reading report A's A2 as a forecast for any learned model. Always report a learned model's local gain split into "library-hit groups" and "no-library-hit groups". Only the second part has been seen to transfer (FPNet steps).
