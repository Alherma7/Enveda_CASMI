# CASMI 2026 — Molecule ID from Mass Spectra

Naming an unknown molecule from its mass spectra, for Kaggle's
[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(2026-09-14 → 2026-12-14).

**Project closed.** Public LB 0.369 · **private 0.332 · rank 4,819 of 7,276** (1st: 0.509).

**[Read the full retrospective →](docs/index.html)** — what worked, where we went
wrong, what the winners did instead, and the lessons that transfer.

---

## The problem

A mass spectrometer breaks a molecule into fragments and weighs the pieces. The
task is to read that pattern backwards: return up to 25 candidate structures
(SMILES), ranked, for each unknown. Scoring is MRR@25 — 1.0 if the right
structure is first, 0.5 if second, 0 if it is not in the list at all.

Training data is ~2.5M spectra. The hidden test is a few hundred molecules,
mostly natural products measured on a timsTOF instrument. Each one falls into
one of three kinds, and only the first is easy:

| Class | The right answer is… | How to find it | Share (forum estimate) |
|---|---|---|---|
| 1 | in a public spectral library | look it up | ~28% |
| 2 | in a structure catalogue, but with no spectrum | pick it out of thousands of same-formula isomers | ~20% |
| 3 | in no catalogue at all | it has to be written from scratch | ~52% |

Two facts shaped every decision. The public leaderboard was only ~130
molecules, so one molecule was worth ~0.008 and the gap between two identical
resubmissions was 0.011–0.029. And literature popularity (how often a structure
is cited) predicts the answer well enough to be a shortcut — one the hosts were
expected to design against.

## Techniques used

| Component | What it does | Where | Measured |
|---|---|---|---|
| Library match | entropy-weighted spectral similarity against 2.5M training spectra | `src/channel1.py` | LB 0.151 (Class 1 solved) |
| Candidate pool | 726,800 structures (COCONUT + every training structure), ±8.5 ppm mass window | `scripts/build_pool.py` | — |
| Analog propagation | mass-shifted spectral neighbours transfer their structures onto catalogue candidates | `src/channel2.py` | LB 0.245 |
| Fingerprint networks | spectrum → molecular fingerprint, two views averaged, retrained on our data | `src/fpnet.py` | LB 0.317 |
| Simulated spectra | CFM-ID/ISDB predicted spectra of candidates, as a similarity term on the ranker's output | `src/simlib.py` | +0.014 |
| Ranker | gate-free LightGBM over 38 features, Class-1 groups at 61.5% weight, trained without the one leaky group | `ranker_stage/` | +0.016, then +0.006 |
| Popularity | PubChem literature counts, weight 0.15 | `src/popularity.py` | +0.006 |

Final order: `z(ranker) + 0.25·z(simulated-spectra similarity) + 0.15·z(popularity)`,
top 25, deduplicated on the metric's tautomer key.

**Tried and rejected,** each with its sheet in `docs/research/`: spectrum
simulators as re-rankers (ICEBERG, GLACIER), the MIST/FRIGID de novo encoder
(two separate attempts), PubChemLite added to the pool, test-to-test
propagation, a learned class detector, a library-trust stage, seed bagging and
several signal-combination rules.

## Methodology

- **Pre-registration.** Every submission had a predicted range and an adoption
  rule written down before it was sent, and the rule was not changed afterwards.
- **A measured noise bar.** 0.013 on the public leaderboard, derived from
  identical resubmissions. Differences below it were recorded as "unknown",
  not as wins.
- **Local judges with paired intervals.** Report A (250 natural-product
  molecules), report B (500 understudied structures), cohort E, each with
  bootstrap confidence intervals over molecules, and a veto on any cut that
  regressed.
- **Negative results logged, lines counted.** Two failures closed a line. All
  of them are in `docs/decision-log.md`.
- **One sheet per experiment** (48 of them in `docs/research/`), reviewed by a
  fresh agent before running, executed by the user, then read and decided.
- **Tests and graduation.** 329 unit tests; nothing entered `src/` without a
  notebook result and a test.

This caught what it was built to catch — re-uploaded duplicate references, a
training group whose answers the network had already seen, a badly defined
"unseen" cohort — and it kept public and private scores correlated at 0.961
while 2,708 teams above us on the public board lost 0.15 to the shakeup. What
it had no mechanism for was judging the plan itself; see the retrospective's
*Lessons*.

## Results

| Date | Change | Public | Private |
|---|---|---|---|
| 09-23 | Library match only | 0.151 | 0.171 |
| 09-23 | + analog propagation over the pool | 0.245 | — |
| 09-25 | + fingerprint net (public weights) | 0.284 | 0.251 |
| 09-27 | Fingerprint nets retrained on our data | 0.317 | 0.281 |
| 10-03 | + simulated spectra, nets trained on all of train | 0.334 | 0.293 |
| 10-06 | + gate-free ranker | 0.351 | 0.317 |
| 10-16 | Ranker without the leaky group | 0.363 | 0.326 |
| **10-17** | **v43 (final): + popularity** | **0.369** | **0.332** |

50 submissions (40 real, 10 diagnostic probes), 2026-09-23 → 2026-11-15.
Leaderboard census probes, by cutting the list: rank 1 is worth 0.299 of the
0.369, rank 2 another 0.043, ranks 3–25 only 0.017 — on this test the right
answer is either first or absent.

## Conclusion

The competition was decided on Classes 2 and 3, and we built a strong first
stage for Class 1 and 2 and nothing for Class 3. The winner (0.509) added three
families of fragmentation-physics models that reorder same-formula isomers, and
a generator that writes structures absent from every catalogue — worth +0.084
on its own. Both lines were measured here, on cohorts of 14 to 274 molecules,
and closed early; the project's own plan, on 2026-10-13, declared a ceiling of
0.37–0.38 against a bronze line of 0.44 and ran for nine more weeks anyway.

The method changes that came out of this are not in this repository: they are in
the `structuring-ml-projects` skill (score budget with oracle ceilings, approach
inventory, budget ledger, two gates) and in the `ml-project-auditor` agent, which
was backtested against this project's state on 2026-10-13 and reported the
ceiling problem from the project's own numbers.

## Repository

```
src/            pipeline: channels, fingerprint nets, ranker features, submission
scripts/        pool building, report-A/B harnesses, probes
notebooks/      26 notebooks, one per validation round
kaggle/         submission kernels and dataset metadata
tests/          47 test modules (329 unit tests) mirroring src/
docs/
  index.html                  the retrospective (start here)
  decision-log.md             every decision from 2026-10-01, with its evidence
  research/                   48 experiment sheets
  progress-log-2026-09-30.md  the detailed build log up to 2026-09-30
discussion/     exported forum threads (clarifications, EDA, solutions)
RESOURCES.md    every technique's source, with licences
```

Not in the repository: trained weights (`models/`, 336 MB), the ranker bags
(`ranker_stage/`) and the staged Kaggle dataset copies. They are build outputs,
reproducible from `src/` and the competition data.
