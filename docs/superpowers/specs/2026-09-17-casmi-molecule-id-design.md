# CASMI 2026 — Molecule ID from Mass Spectra: Project Design

Status: approved pending final user review
Competition: [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
Deadlines: entry/merger 2026-12-07, final submission 2026-12-14

## 1. Problem and goal

Predict up to 25 ranked candidate 2D structures (SMILES) per test molecule from its
LC-MS/MS spectra, scored by MRR@25 against the first-block InChIKey (InChIKey14) after
RDKit tautomer canonicalization pinned at **RDKit 2026.03.3** — this exact version must be
used everywhere a match is evaluated, since it is the version the grader uses.

Goal (user-stated): compete seriously for ranking/prize, but treat this explicitly as a
learning/portfolio project — full validation discipline applies (every technique sourced,
every change gated), not a quick hack for leaderboard points.

Starting point (user-stated): begin from the community's public top-1 solution
(`discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`, public
LB 0.339) as an architecture reference, but re-validate and improve every component
against external documentation (papers, established methods) rather than inherit its
hyperparameters or design choices uncritically.

## 2. Prior art already gathered (step 0)

- **Community EDA** (`discussion/EDA/`): training set is 11 heterogeneous libraries: split
  must be grouped on `inchikey14` (not row-level); `enveda-180` matches the test instrument
  (timsTOF) but is chemically a different domain (drug-like screening vs. natural
  products) — "instrument match or chemistry match, but not both"; `enveda-np-examples`
  (250 structures) is the only bridge; use `collision_energy_ev`, not
  `collision_energy_orig` (sign-flipped in negative mode); precursor peak is missing in
  ~44% of spectra; a 1% relative-intensity floor cuts median peak count from ~230 to ~18.
- **Public leaderboard semantics** (host clarification in discussion): the public LB is
  scored on a **public split of the real hidden test set**, not on the downloadable
  `test.parquet` (which is a dummy file of `enveda-180` training rows). The public LB is
  therefore a genuine, if small-N and noisy, signal — not to be dismissed outright, but
  also not to be over-trusted at face value (see Section 4).
- **Top-1 solution** (`discussion/SOLUTIONS/`): 4-channel architecture — (1) exact
  library match via entropy-weighted spectral similarity, (2) mass-shifted analog
  propagation (±200 Da window, Tanimoto-weighted), (3) MetFrag-lite in-silico
  fragmentation heuristics, (4) a 6-layer Transformer predicting a 6,930-bit molecular
  fingerprint, scored against candidates via an exact Bayes dot-product; final rerank via
  a 31-feature HistGradientBoosting ensemble (4 seeds x 2 priors). Documented negative
  results: blind PubChem isomer expansion (too many decoys), very wide mass-tolerance
  windows (worse precision/recall than ±8.5 ppm).
- **Working hypothesis on test difficulty tiers** (top-1 author's own estimate, not ground
  truth): ~10-15% of test molecules are Tier 1 (library-matchable), ~45-55% Tier 2
  (known structure, no public spectrum), ~30-40% Tier 3 (fully novel, de novo). Community
  EDA independently confirms Tier-1-like molecules already score MRR@25 ≈ 0.907 with plain
  library search — meaning essentially all of the achievable score differential lives in
  Tiers 2-3.

The two write-ups above are what one competitor happened to post publicly on the Kaggle
forum in the competition's first two days — a useful head start, but a narrow and
self-selected sample. Neither covers the competition's business motivation, the 10-year
history of the original CASMI challenges this one revives, or the broader academic
literature on MS/MS structure elucidation outside what that one author chose to cite.
Section 2b makes that gap explicit and schedules the work to close it, instead of treating
the two found documents as sufficient prior art.

## 2b. Deliberate research pass — business context and state of the art

This runs **before any channel implementation begins** (it gates entry into Section 5, not
something done opportunistically per-channel as coding happens). Three tracks, each with
its own `RESOURCES.md` heading:

**Track A — Problem framing and general landscape.** A broad, orienting primer, read
*before* Track C's technical deep-dive, not a substitute for it: (1) what "molecule
identification from MS/MS" actually is as a scientific problem — the structure
elucidation task in metabolomics/natural-product chemistry, why it's hard (spectra are a
lossy, ambiguous projection of structure), and why it's practically important (drug
discovery, biomarker identification, dereplication of known vs. novel natural products);
(2) why this specific problem matters for Enveda — their stated mission
(natural-product-derived drug discovery), what "helping researchers discover new
medicines and identify disease biomarkers" concretely implies about which errors matter
most (e.g., is a wrong scaffold worse than a wrong stereocenter for a downstream chemist?
— the metric already tells us stereocenters don't count, but are there other
practically-important near-misses the metric doesn't capture that should still shape
candidate ranking, like isomers a chemist could easily distinguish afterward vs. ones
they couldn't); read Enveda's public scientific output (the enveda-180 dataset paper, any
published papers by the competition's named organizers) to ground this, since the test
set's chemistry (confirmed/hypothesized natural products, NP analogs, plausible
synthetic-in-nature molecules) is deliberately different from Enveda's own screening
library; (3) a high-level map of how this problem has historically been solved —
spectral library search, in-silico fragmentation (MetFrag/CFM-ID/SIRIUS-style), and how
machine learning has reshaped the field (fingerprint prediction, retrieval+rerank,
generative/de novo approaches) — at the level of "what are the families of approaches and
why did the field move this way," leaving the specific 2023-2026 papers and architectures
to Track C.

**Track B — CASMI's own 10-year history (2012-2022).** This competition explicitly revives
a real predecessor series, not just a name — the earlier CASMI challenges are themselves
the closest possible comparable competitions, and several major tools referenced in
`dataset.txt` (SIRIUS, MetFrag, CFM-ID) were literally developed and benchmarked through
those events. Before assuming the current top-1 forum solution's channel design is the
right decomposition, find: past CASMI challenge tracks and their winning approaches/
methods papers, the CASMI organizers' own retrospective/benchmark publications, and
whether any of the classic CASMI test sets or benchmark tooling are reusable here as
external validation data.

**Track C — Broader academic state of the art (not just what one forum post cited).**
Where Track A sketches the landscape of approach *families*, this track goes deep on the
current technical frontier within them. Deliberately search beyond the top-1 author's
reference list for: recent (2023-2026)
deep-learning approaches to spectrum-to-structure prediction (e.g., MassFormer, MIST,
transformer-based de novo SMILES/molecular-graph generation from MS/MS, contrastive
spectrum-structure embedding methods), spectral library search and molecular networking
methods beyond GNPS's classic approach, and benchmark/review papers comparing these
methods on natural-product-focused test sets specifically (since most MS/MS ML benchmarks
skew toward drug-like or generic chemical space, per the EDA's own finding that
`enveda-180` is a "chemical island" relative to the natural-product test set). This is
where a genuinely novel Channel 4 improvement (Section 5) is most likely to come from,
rather than from re-tuning the top-1 author's existing architecture.

**Ongoing, not one-time:** since this is an active competition with three months left, the
Kaggle discussion forum will keep growing — re-scan it periodically (at minimum before
each major architecture decision) rather than treating the two documents gathered on day 2
as the final word on public prior art.

## 2c. Our own EDA — validate, extend, and visualize (before channel work starts)

The community EDA notebooks (Section 2), however extensive, are prose write-ups of
someone else's analysis of data we haven't independently touched yet — a pointer, not a
verified fact. This project's own validation discipline (Section 4) requires a source for
every technique; a *claim about our own data* needs re-derivation, not just citation,
before it drives an architecture decision like the split strategy or the tier-simulation
harness. This step runs immediately after the data is downloaded (Section 3) and before
Section 5's channel work starts, per the skill's own EDA discipline: every subsection
states the question first, prefers a chart over a printed table, and states the finding
plus its concrete consequence — one fixed categorical color mapping reused across every
chart in the notebook.

`notebooks/01_eda.ipynb`, on the actually-downloaded `train.parquet`/`test.parquet`, does
two things:

1. **Re-derive, not cite, every community finding a design decision already depends on** —
   specifically: the `inchikey14`-grouping necessity (chart spectra-per-structure and
   cross-library duplication directly), the ~44% precursor-peak-missing rate, the
   intensity-floor sensitivity (median peak count ~230 -> ~18 at a 1% floor), the
   negative-mode collision-energy sign issue, and the multi-adduct neutral-mass consensus
   claim (median 1.3 ppm). A number that fails to reproduce is itself a critical finding —
   surfaced and investigated, not silently dropped in favor of the cited figure.
2. **Extend past what the two forum notebooks covered**, since two self-selected write-ups
   are not exhaustive: chemical-space overlap between the candidate pool
   (COCONUT+PubChem) and the training libraries (how much of the natural-product space is
   actually reachable vs. genuinely absent), per-library instrument/collision-energy
   profiling specific to whichever libraries Channels 1-2 draw from, and a direct
   feasibility audit of the Section 4.2 tier-simulation heuristic — chart, for a sample of
   held-out molecules, how many would land in each simulated tier under candidate-pool
   configurations actually being considered, compared against the top-1 author's
   ~10-15/45-55/30-40% estimate, before that harness is trusted to gate anything.

Findings update `RESOURCES.md`/`README.md` directly; any Section 4/5 statement currently
citing a community number gets re-pointed at this notebook once it exists.

## 3. Project structure and environment

Standard `structuring-ml-projects` skeleton, with the code-execution-submission addendum
(this is a Kaggle Code Competition: a notebook is executed in a sandbox against the hidden
test set, ≤9h runtime, no internet):

```
Enveda_CASMI/
  data/{raw,processed}/
  discussion/                  # existing community material (reference only, not modified)
  notebooks/                   # 01_eda_*, 02_channel1_*, 03_channel2_*, ... numbered
  src/
    config.py                  # paths, RANDOM_STATE, adduct table, constants
    data.py                    # load_raw_data(), inchikey14-grouped splits, save_output()
    features.py                # spectrum cleaning, fingerprints, feature extraction
    model.py                   # per-channel builders + FPNet + rerank ensemble
    evaluate.py                # mrr_at_25(), paired_repeat_gate(), noise-floor helpers
    train.py                   # end-to-end: load -> features -> channels -> rerank -> output
  submission/                  # packaged Kaggle-notebook entrypoint (main.py + bundled data/weights)
  tests/                       # mirrors src/, one test file per module
  models/, outputs/
  environment.yml
  README.md                    # Progress log + Next steps
  RESOURCES.md                 # every technique's source, licenses for external data/models
```

**Environment:** dedicated conda env `casmi2026`, Python 3.11, RDKit pinned to
**2026.03.3** exactly (matches the grader). PyTorch with CUDA for local RTX 4060 (8GB
VRAM) for fast iteration; Kaggle Notebooks (free GPU quota) for full-scale training runs
and for the final submission notebook itself. `environment.yml` regenerated whenever a
dependency changes; removed when the project is archived.

## 4. Evaluation and validation strategy

This is the highest-risk part of the project (see Section 4 rationale below) and the
section where this project's own prior work (RSNA, DaT-Parkinson, Zindi Drought) had real,
documented validation bugs. The following rules are mandatory, not aspirational:

**4.1 Splitting.** `GroupKFold` (or grouped-stratified) on `inchikey14`, never row-level or
`spectrum_id`-level — a compound's spectra must never span train/validation.

**4.2 Tier simulation.** Because the real test's novelty-class distribution is hidden,
held-out molecules in each fold are labeled into a simulated tier:
- **Tier 1-sim**: has reference spectra remaining in the fold's "library" side.
- **Tier 2-sim**: no reference spectrum in-fold, but the structure exists in
  COCONUT/PubChem (candidate-pool-reachable).
- **Tier 3-sim**: structure deliberately excluded from the candidate pool for that
  evaluation, simulating "not in PubChem."

MRR@25 is reported **per simulated tier**, not only as a pooled number, mirroring the
top-1 author's own tier decomposition. The tier-simulation heuristic is itself an
auxiliary construct and must be validated before being trusted to drive per-tier
decisions: manually audit a sample of labeled molecules per tier, and sanity-check the
resulting class balance against the top-1 author's ~10-15/45-55/30-40% estimate before
using tier-level deltas as a gating signal (same principle as "never chain an unvalidated
helper model into the pipeline").

**4.3 Sample size and power.** The real test has only ~400 molecules (fewer per tier
after splitting into 3). A local proxy restricted to that size would suffer the same
failure this project hit in RSNA (58 gold studies, epochs statistically tied within noise
but one was arbitrarily picked as "best") and DaT-Parkinson (rung-4 experiments
underpowered at 5 repeats, needing 15-30 for modest effect sizes). Because the training
set has 275k unique structures, the local harness is **not** capped at ~400 molecules per
tier-sim: validation cohorts are built in the thousands per tier to get a materially
tighter noise floor than the real evaluation. Separately, before treating a local win as
competition-relevant, estimate whether the same delta would be visible at the real
evaluation's actual size (~400 total, smaller still for the public LB split) — a change
that only clears the gate on a large internal cohort but would be invisible at n≈400 is
flagged as such, not silently treated as equivalent to a real leaderboard gain.

**4.4 Paired comparisons only.** Every baseline-vs-candidate comparison uses the same
fold/molecule split for both arms (paired delta per repeat), never independent unpaired
arms compared via pooled/unpaired standard deviation. This directly fixes the DaT-Parkinson
rung-4 bug, where a 5-repeat mean was checked against 2x a *single-repeat* standard
deviation instead of the standard error (sd/sqrt(n)) of the paired deltas — a bar so
strict (4.5-7.7 sigma in SEM units) that real effects were invisible for an entire rung of
experiments. `src/evaluate.py::paired_repeat_gate()` implements: paired per-repeat delta,
t-interval using sd/sqrt(n) (or a paired bootstrap), CI-based pass/fail.

**4.5 Pre-registered decision rule.** Before running any comparison: fix which arms, which
metric (global MRR@25 and/or per-tier), and the exact pass rule (e.g., "95% CI of the
paired delta excludes zero in the improving direction AND |mean delta| exceeds a stated
minimum effect size") — decided before seeing the result, never fitted to it afterward.

**4.6 Noise floor, measured not assumed.** Before trusting any delta: measure the row-wise
(molecule-resampling) noise floor empirically for the current fold/candidate-pool
configuration, record it in `README.md`, and re-measure whenever the fold structure,
candidate pool, or model class changes. Row-wise resampling is preferred over seed-only
reshuffling since it is what predicts real leaderboard/production noise (seed-only floors
run several times smaller and can hide real generalization gaps).

**4.7 Bootstrap precision near the boundary.** If a paired bootstrap CI's edge sits close
to zero, raise `n_bootstrap` (e.g. 1000 -> 20000) and recheck before trusting the verdict
— this directly follows the DaT-Parkinson coverage-fix case, where a near-miss delta
turned out to be a Monte Carlo precision issue, not a real absence of effect.

**4.8 Suspiciously clean results get audited before being finalized.** A comparison that
comes back unanimous or unusually clean across every repeat/seed is not automatically more
trustworthy — in Zindi Drought, a unanimous 5/5-seed "refutation" turned out to be a
constant confound (an identical chronological data leak in every seed) masquerading as a
consistent real effect. Before writing up any negative or refuted conclusion, check for
a structural confound (e.g., is a hyperparameter correlated with a property of the
held-out set itself?), and prefer a second look (an independent fork/subagent review, or a
from-scratch re-derivation) for results that are either the biggest win/loss so far or that
close out an investigation.

**4.9 Weak-but-consistent proxy signals get confirmed with a real submission**, not
dismissed outright — Zindi Drought closed a feature as "negative" from a weak, only
directionally-consistent internal proxy, and a real submission later showed it was a real
+0.37% RMSE win. CASMI allows 5 submissions/day; a borderline local result that is cheap to
check gets checked on the real (now-confirmed-genuine) public LB split before being logged
as a negative result.

**4.10 The gate is symmetric.** A win smaller than the measured noise floor is not wired
into `src/` regardless of direction — it is logged as a negative/inconclusive result per
[[the structuring-ml-projects skill's step 7]].

## 5. Channel-by-channel audit and improvement plan

Entry into this section requires Section 2b's three research tracks to have produced at
least an initial pass (not necessarily exhaustive, but not skipped) — the "source(s) to
find/validate" column below is a starting list from what Section 2 already turned up, and
is expected to grow once Tracks A-C surface CASMI-history methods and 2023-2026 literature
the current forum posts don't mention.

Each channel is rebuilt using this loop: (a) reproduce the top-1 solution's version
faithfully and measure it on our own harness (never trust its self-reported public-LB
number as our baseline, since our harness differs); (b) find and record the technique's
real source in `RESOURCES.md` before implementing anything new; (c) treat every
inherited hyperparameter (e.g. `PPM_WIN=8.5`, `ANALOG_WIN=200`, `SIM_POWER=4.0`) as an
experiment to re-validate, not a given, since it was tuned against the original author's
own noisy LB proxy; (d) test literature-motivated alternatives — prioritizing anything
Section 2b's Track B (CASMI history) or Track C (broader state of the art) surfaced over
what the single forum post already cited; (e) gate per Section 4 before graduating
anything to `src/`.

| Channel | Reproduce from top-1 | Source(s) to find/validate | Open question / improvement candidate |
|---|---|---|---|
| 1 — Library match | Entropy-weighted spectral similarity | Li et al. 2021 (cited in the notebook) | Does entropy weighting actually beat plain cosine on our harness? |
| 2 — Analog propagation | Mass-shifted matching, ±200 Da, Tanimoto^4 weighting | Molecular networking literature (e.g. Watrous et al. 2012, GNPS) — uncited in the source notebook | Is the window/power combination tuned or arbitrary? |
| 3 — MetFrag-lite | 1-2 bond-breaking heuristic fragmentation | Real MetFrag (Ruttkies et al. 2016), SIRIUS/MIST-CF (named in `dataset.txt`) | Does the full method beat the "lite" heuristic enough to be worth the cost? |
| 4 — Spectrum-to-fingerprint | 6-layer Transformer, 6,930-bit output, trained from scratch | CSI:FingerID (Dührkop et al.); **DreaMS/GeMS** repository-scale pretraining (named in `dataset.txt`, unused by the top-1 solution) | Primary improvement bet: does starting from DreaMS pretrained spectrum embeddings beat training FPNet from scratch on this dataset? |
| Candidate pool | COCONUT + optional bio-DB toggle | COCONUT license (verify before use), PubChem | Confirm the top-1 author's "blind PubChem expansion hurts" negative result on our own harness before accepting it. |

Compute plan for Channel 4 (the only expensive one): cheap-proxy ladder first (a ~50k-spectrum
subset, 1-2 epochs, local RTX 4060) to filter ideas; the full 2.5M-spectrum training run,
which alone clears the gate, runs on Kaggle's free GPU quota or locally if time allows.

## 6. Submission packaging

- `submission/main.py` is the only Kaggle-executed entrypoint; it contains only channels/
  models that already cleared the Section 4 gate in `src/` — never notebook-only code.
- All external data/pretrained weights (COCONUT, DreaMS weights if adopted, precomputed
  fingerprints) are attached as Kaggle Datasets to the submission notebook, since the
  sandboxed run has no internet access.
- Every real submission is rehearsed offline first under the real 9-hour budget — no
  submission goes out on "it worked in the notebook" alone.
- Submission budget: 5/day, max 2 selected as final — rehearsal is not optional given this
  scarcity.

## 7. RESOURCES.md seed (to be filled in before implementation starts)

```markdown
## Business context (Track A)
- Enveda Therapeutics public scientific output — pending search, connects the metric/task
  to what actually matters for their natural-product drug-discovery pipeline.

## CASMI challenge history 2012-2022 (Track B)
- Past CASMI tracks and winning methods — pending search; SIRIUS/MetFrag/CFM-ID all trace
  back to this series per `dataset.txt`, so the earlier events are the closest possible
  comparable competitions, not just background reading.

## Comparable projects
- 0.339 Top-1 solution (discussion/SOLUTIONS) — architecture reference; hyperparameters
  re-validated, not inherited.
- CASMI community EDA notebooks (discussion/EDA) — split strategy, collision-energy units,
  Tier-1 baseline MRR@25 ~0.907 via plain library search.

## Papers (read before implementing the corresponding channel)
- Li et al. 2021 — spectral entropy similarity (Channel 1)
- Watrous et al. 2012 — molecular networking / mass-shift propagation (Channel 2)
- Ruttkies et al. 2016 — MetFrag (Channel 3)
- Dührkop et al. — CSI:FingerID (Channel 4)
- DreaMS / GeMS — repository-scale MS/MS pretraining (Channel 4, primary improvement bet)
- (Track C, pending) 2023-2026 spectrum-to-structure deep learning literature beyond what
  the top-1 forum post cited — e.g. MassFormer, MIST, contrastive spectrum-structure
  embedding methods.

## Pretrained models & external data
- COCONUT 2.0 (discussion/DATASET) — license to be confirmed before use
- DreaMS pretrained weights — license to be confirmed before use
```

## 8. Open risks / explicitly deferred decisions

- ~~PubChem redistribution risk for Class 2 candidate retrieval~~ — **resolved**: host
  confirmed (`discussion/CLARIFICATIONS/`) that a formula-filtered PubChem subset packaged
  as a public Kaggle Dataset is prize-eligible. Section 5's candidate pool can use PubChem
  directly, not just COCONUT/ChEBI/LipidMaps.
- Exact DreaMS/GeMS license and public-availability terms are unverified as of this
  writing — must be resolved (Section 7) before that channel is built, per the
  competition's external-data rules. Host clarification on pretrained-model licensing
  (`discussion/CLARIFICATIONS/pretrained models with commercially restricted data.txt`)
  gives the applicable test once the underlying data license is found: derivatives
  (checkpoints) are usable if that license permits redistributing them, independent of
  whether the underlying training data itself has non-commercial restrictions.
- The tier-simulation heuristic (Section 4.2) is a modeling assumption; its own validity
  is checked before it's trusted to drive channel-level decisions, but it can never be
  fully confirmed against the real hidden distribution.
- Team status (solo vs. team up to 5) was not specified by the user; assumed solo unless
  stated otherwise.
