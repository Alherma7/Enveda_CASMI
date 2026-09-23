# Channel 2 (sub-project A): candidate pool + analog propagation — Design

Date: 2026-09-23. Status: approved in conversation (Parts 1-3), pending review of this
written spec. Parent design: `2026-09-17-casmi-molecule-id-design.md` (Section 5, row
"2 — Analog propagation" and row "Candidate pool").

## 0. Why, and what this is not

Channel 1 (library match, public LB **0.151**) can only answer molecules that have a
reference spectrum in train; on our own harness 61.8% of even a Class-1-rich cohort has
none and scores ~0.03. The competition's Class 2 (no public spectrum, structure in
PubChem or COCONUT) needs a channel that proposes candidate structures from a database
and ranks them from the spectrum.

Channel 2 is split into three sub-projects, each with its own spec → plan → build →
Kaggle-submission cycle, confirmed step by step on the real leaderboard:

- **A (this spec):** candidate pool (COCONUT + train structures) + leak-free Class-2
  harness + analog-propagation ranking → a submission that beats 0.151.
- **B (later):** spectrum → fingerprint model (the isomer discriminator; forum evidence says
  same-formula isomer separation is ~95% of the remaining gap).
- **C (later):** a learned combiner over Channel 1, A and B.

Out of scope for A: PubChem (a separate, measured experiment after A — the top-1 author
reports blind PubChem expansion hurt; we will confirm or refute that with our own numbers,
not inherit it), any learned ranker, fragmentation/MetFrag-style heuristics (seven such
features were independently measured as inert once a ranker exists).

## 1. Architecture and data flow

Per test molecule:

1. **Neutral mass** — median over its spectra (`features.neutral_mass`, existing).
2. **Candidates** — every pool structure within ±8.5 ppm (`PPM_WIN`, top-1's value,
   re-validated as a parameter). Pool = COCONUT 2.0 (deduplicated by `inchikey14`) + train
   structures not in COCONUT, ~730k unique structures.
3. **Scores per candidate:**
   - `lib` — Channel 1's max entropy similarity to a train spectrum of *this* candidate
     (existing `channel1.predict_channel1`).
   - `analog` — the ~`N_ANALOG`=100 train structures ("analogs") whose representative
     spectrum best matches the query within ±`ANALOG_WIN`=200 Da, scoring each analog as
     max(plain, mass-shifted) entropy similarity (the shifted variant moves every reference
     peak by the precursor mass difference). Candidate score =
     `max_a Tanimoto(candidate, a) × sim(query, a) ** SIM_POWER` (`SIM_POWER`=4). Source:
     top-1 public solution (`discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`,
     cells "CONFIG", "Evidence Channels", "rank_features"); molecular-networking literature
     for the underlying idea (Watrous et al. 2012) — both recorded in `RESOURCES.md` before
     implementation.
   - Tie-break: smaller absolute mass error first.
4. **Final score** = `lib + w × analog`, `w` chosen on the tuning cohort (Section 2). This
   is the only hand-combined parameter; a learned combiner is sub-project C.
5. **Padding** — unchanged (`submission.pad_with_nearest_mass`) for molecules with fewer
   than 25 candidates.

Representative spectrum per train structure: the one with the most peaks (top-1's
`build_rep`), cleaned with `similarity.clean_spectrum` including the precursor+2 Da strip.

Structure similarity: Morgan radius-2, 2048-bit fingerprints, Tanimoto on packed bits.
Fingerprints are precomputed offline (Section 3), so the Kaggle notebook needs no RDKit.

### New code (follows existing `src/` layout)

| File | Responsibility |
|---|---|
| `scripts/build_pool.py` | Offline: build the pool file (keys, SMILES, neutral mass, source flag, packed fingerprints). |
| `src/pool.py` | Load the pool; ±ppm window lookup; packed-bit Tanimoto. |
| `src/fastsim.py` | numba entropy similarity (plain + shifted) over flat CSR peak arrays, batch over many references. |
| `src/analogs.py` | Representative spectra per structure; top-`N_ANALOG` analog search. |
| `src/channel2.py` | Per-molecule scoring and final ranking. |
| `src/submission.py` | Grows a Channel 1 + 2 entrypoint; Channel-1-only path kept. |
| `notebooks/03_channel2_analogs.ipynb` | Harness, tuning and the gate (Spanish, 4-part format). |

## 2. Validation (leak-free Class-2 harness)

**Reference definition (competition):** Class 2 = no public MS/MS spectrum, structure in
PubChem or COCONUT.
**Substitute measured:** train molecules held out by removing **all** their spectra from
**every** reference library (Channel 1 library and analog representatives alike), with the
structure kept in the pool only as described below.

1. **Cohorts.**
   - *Tuning cohort:* ~1,500 molecules sampled from the natural-product libraries (riken,
     massbank, mona, msdial, gnps). `w`, `SIM_POWER`, `N_ANALOG` and `ANALOG_WIN` are chosen
     here only.
   - *Report cohort:* the 250 `enveda-np-examples` molecules (timsTOF, the hidden test's
     own pipeline). Nothing is tuned on it; it is measured once, for the final tuned configuration against the baselines,
     in the final comparison. External reference point: the forum's ~0.73 for a full
     trained ranker under the same condition (not our baseline, only context).
2. **Pool-membership trap.** Train structures are in the pool, so a held-out truth would
   always be a candidate. In the harness the truth counts as present **only if it is in
   COCONUT**; otherwise it is removed from the pool for that evaluation. Both numbers
   (truth-in-COCONUT-only and truth-always-present) are reported, with pool recall
   (truth within the ±ppm window) alongside.
3. **Leak checks — the evaluation is invalid if either fails:** (a) Channel 1's score for
   the truth is exactly 0 for every held-out molecule; (b) no held-out `inchikey14` appears
   among the analog representatives.
4. **Spectra per molecule.** Resample each held-out molecule to the test's count
   distribution (mean ~3.03 spectra), 5 independent draws, report the mean over draws and
   the sampler's realized mean. (Channel 1's cap of 5 is kept for Channel 1's own numbers;
   the analog signal is more count-sensitive, hence count matching here.)
5. **Gate — fixed before running.** All arms in the same run: (i) Channel 1 + mass padding
   (today's submission); (ii) candidates ordered by mass error only; (iii) Channel 1 +
   Channel 2. Channel 2 passes if, on the report cohort, the paired per-molecule delta of
   (iii) over (i) has a 95% CI entirely above 0 **and** a mean above the measured noise
   floor 0.0118 (`evaluate.paired_bootstrap_ci`); and on the Channel 1 support cohort
   (Class-1 condition, MRR@25 0.6995) it does not regress (paired CI not entirely below
   0). Parameters touched after seeing report-cohort numbers are labelled post hoc.
6. **Runtime.** Seconds per molecule measured locally on a reduced sample that deliberately
   includes the worst real "hub" molecules and real dtypes; projected to 400 molecules; must
   fit well inside 9 h on 4 CPU cores.

## 3. Packaging and speed

1. **`scripts/build_pool.py`** (run by the user, once): COCONUT + train-only structures;
   per structure with RDKit 2026.03.3 (the metric's pinned version): neutral monoisotopic
   mass from the structure, Morgan-2048 packed to 256 bytes, source flag. Charged entries,
   multi-fragment entries (largest fragment kept) and unparsable SMILES are counted and
   reported, not silently dropped. Output ~250 MB → private Kaggle dataset
   `alherma7/casmi2026-pool` (uploaded only after the user's go-ahead, with the link).
2. **Kaggle notebook** (new sibling folder `kaggle/channel2_submission/`; the Channel 1 one stays as is): loads the
   pool, builds representatives, runs Channel 1 + 2. Offline; no `matchms`, no RDKit.
3. **Speed.** `src/fastsim.py` reimplements entropy similarity with numba (parallel over
   references, flat peak arrays). Budget estimate ≈ 400 molecules × 3 spectra × ~100k
   analog representatives ≈ 130M comparisons — expected minutes; measured first, before
   anything else is built. **Equivalence test:** the numba version must equal
   `similarity.entropy_similarity` (to float tolerance) on hundreds of random spectrum
   pairs, shifted and unshifted, so the rewrite cannot change results silently.
4. **Rehearsal before submitting** (each Kaggle action announced and approved, link
   given): run on the visible test; record total time; format checks as for the first
   submission; Channel 1's answers unchanged on molecules where it finds a match.

## 4. Order of work

1. numba speed probe + equivalence test (`src/fastsim.py`).
2. `scripts/build_pool.py` → pool file; counts of the edge cases above.
3. `notebooks/03_channel2_analogs.ipynb`: harness, leak checks, tuning, gate.
4. Graduate what wins to `src/` with unit tests.
5. Kaggle rehearsal on the visible test.
6. Submission (user approval), LB recorded in README next to 0.151.

## 5. Process rules carried over from earlier incidents

- Every decision records reference definition, substitute, validation line and status
  (`Decided` / `Conditional on X` / `To test` / `Owner's call` / `Superseded`).
- Smoke tests use reduced samples in the scratchpad, never the real `train.parquet`; reduced
  samples include the worst hub molecules and match real dtypes (object-dtype string keys).
- Notebook cells are run by the user; findings filled from pasted outputs.
- Negative results go to README's Progress log with numbers.
- Subagent reports are verified against git/data before being relayed.
