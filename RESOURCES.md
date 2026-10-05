# Resources

Every technique used in this project needs a source here before it's implemented
(`structuring-ml-projects` skill, step 3). See
`docs/superpowers/specs/2026-09-17-casmi-molecule-id-design.md` Section 2b for why these
tracks exist and Section 7 for the original seed this file was created from.

## Search keywords by track (for manual literature search, e.g. UOC library / Web of Science / Scopus)

### Track A — Business/domain context (metabolomics, natural products)
- untargeted metabolomics compound identification
- natural product dereplication mass spectrometry
- structure elucidation natural products LC-MS/MS
- metabolomics annotation confidence levels (Schymanski et al. 2014 — defines the
  confidence-level scheme this competition's Tier 1-3 novelty classes echo)
- dereplicación de productos naturales / metabolómica no dirigida

### Track B — CASMI history and in-silico fragmentation
- CASMI contest small molecule identification
- critical assessment small molecule identification benchmark
- in silico fragmentation tandem mass spectrometry
- MetFrag combinatorial fragmenter
- CFM-ID competitive fragmentation modeling
- SIRIUS CSI:FingerID molecular formula fingerprint
- MIST / MIST-CF molecular inference spectrum trees

### Track C — Deep learning / state of the art 2023-2026
- deep learning tandem mass spectrometry structure prediction
- spectrum to structure neural network small molecule
- molecular fingerprint prediction from MS/MS
- transformer mass spectrometry molecule identification
- graph neural network de novo molecule generation spectra
- contrastive learning spectra molecular structure
- self-supervised pretraining mass spectrometry embeddings (targets DreaMS/GeMS and similar)
- spectral library search cosine similarity spectral entropy
- molecular networking GNPS
- "MassFormer", "MIST spectrum" (search as exact phrases)

### Evaluation/validation methodology (Section 4)
- mean reciprocal rank retrieval evaluation
- grouped cross-validation chemical data leakage
- applicability domain QSAR validation
- bootstrap confidence interval machine learning benchmark
- nested cross-validation small sample size

### Cheminformatics fundamentals (background, not one-off papers)
- molecular fingerprints similarity searching Tanimoto
- extended connectivity fingerprints ECFP Morgan
- InChIKey structure representation / SMILES canonicalization tautomers
- Books: *An Introduction to Chemoinformatics* (Leach & Gillet), *Mass Spectrometry: A
  Textbook* (Gross), *Deep Learning for the Life Sciences* (Ramsundar et al., O'Reilly)

## Problem framing and general landscape (Track A)

*Scope note: this section is the broad orienting primer defined in spec Section 2b
("Track A — Problem framing and general landscape") — what the problem is, why it's
hard/important, and a high-level map of approach families. The deep 2023-2026 technical
literature (specific architectures/papers) is Track C, below.*

**1. What the problem is, and why it's hard.** "Molecule identification from MS/MS" is
the *structure elucidation* problem in metabolomics: a tandem mass spectrum is a lossy,
ambiguous projection of a molecule's structure (fragment masses + intensities), and the
task is to invert that projection back to the correct 2D structure. It's hard because (a)
many different structures can plausibly produce similar fragmentation patterns
(isomers/isobars are frequently indistinguishable even at high resolution), and (b) most
molecules encountered in an untargeted experiment have no reference spectrum in any
public library at all, so simple lookup doesn't apply to most of the problem. Community
review literature puts concrete numbers on this: a typical untargeted metabolomics
experiment detects tens of thousands of spectra but confidently annotates only a small
percentage of them with a structure, and per a 2022 CASMI-challenge summary, no submitted
method exceeded ~30% top-1 accuracy despite decades of algorithmic work — automated
methods still only marginally beat expert manual annotation (De Novo Structure Prediction
from Tandem Mass Spectra: Algorithms, Benchmarks, and Limitations,
https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/; Rethinking Mass Spectrometry-Based
Small Molecule Identification Strategies in Metabolomics,
https://pmc.ncbi.nlm.nih.gov/articles/PMC4321339/; Software Tools and Approaches for
Compound Identification of LC-MS/MS Data in Metabolomics,
https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6027441/). Why it matters practically: this
annotation gap is the rate-limiting step for natural-product drug discovery (which
molecules in a bioactive extract are actually responsible for the activity?), biomarker
identification in disease research, and dereplication (recognizing an already-known
compound before spending resources re-isolating and re-characterizing it).

**2. Why this matters specifically for Enveda.** Enveda Biosciences' stated mission is to
accelerate drug discovery by organizing, translating, and applying the vast, largely
unexplored natural chemical space — building the world's largest biologically-annotated
dataset of plant/natural-product chemistry as a substitute for one-molecule-at-a-time
traditional natural-product screening (Enveda Biosciences: Unlocking Our Planet's
Chemistry, https://centuryofbio.com/p/enveda-biosciences; SiliconANGLE funding coverage,
https://siliconangle.com/2024/11/21/enveda-biosciences-raises-130m-advance-ai-driven-drug-discovery-natural-compounds/).
Structure elucidation from MS/MS is the direct computational bottleneck this mission
depends on: Enveda's own published work is **MS2Mol**, a transformer-based de novo
structure-prediction model that predicts a candidate structure directly from a
fragmentation spectrum, released together with **EnvedaDark**, a benchmark of 226
experimental spectra from natural products absent from major public databases — i.e. a
benchmark specifically built for the "no reference spectrum, no database match" case
(Butler, Frandsen et al. 2023, MS2Mol: A transformer model for illuminating dark chemical
space from mass spectra, ChemRxiv,
https://chemrxiv.org/doi/full/10.26434/chemrxiv-2023-vsmpx-v2 — **directly read in full**,
not just search snippets; announcement: Enveda Biosciences unveils new AI algorithm to
unlock nature's chemical code, https://www.businesswire.com/news/home/20230621191398/en/).

  MS2Mol is directly relevant to this project's Channel 4 (Class 3/de novo) as a concrete
  existence proof and architecture reference, not just background: a BART-based
  transformer encoder-decoder, trained on 961,865 experimental spectra (49,119
  structures, merged public/commercial/Enveda-internal) plus CFM-ID-simulated LOTUS
  spectra as weak supervision, that (a) tokenizes SMILES via a *learned* byte-pair
  encoding vocabulary rather than one atom/token at a time — the paper's own ablation
  shows this is the single biggest architecture choice, removing it collapses close-match
  accuracy from 19% to 0%; (b) feeds the precursor m/z as an input token but randomly
  masks it 50% of the time during training specifically to stop the model from
  memorizing structure-by-mass instead of learning from the fragmentation pattern; (c)
  reranks the 25 beam-search candidates with a small gradient-boosted "learning to rank"
  model, and separately scores each prediction's reliability with a gradient-boosted
  confidence model — mirroring this project's own top-1 forum solution's reranking
  design ([[project-casmi2026-top-solution]]). On their own **EnvedaDark** benchmark
  (the closest available analogue to this competition's Class 3), MS2Mol's top-1
  prediction is a "close match" (Tanimoto > 0.675) for 21.4% of spectra and "meaningfully
  similar" (Tanimoto > 0.4) for 62.1%, vs. 11.0%/42.9% for CSI:FingerID (database
  retrieval+fingerprint) and 7.2%/31.0% for cosine spectral-library search — i.e. on
  genuinely novel structures, de novo generation beats both retrieval baselines by a
  wide margin, and restricting the confidence model to its most confident 10% of
  predictions raises close-match accuracy to 63.4%. Caveat for reuse: these Tanimoto
  thresholds were fit to blinded chemist annotations of *this specific* prediction/
  ground-truth pair distribution and the paper explicitly warns they "should not be
  expected to generalize perfectly to other contexts" (Appendix I) — they are not
  directly comparable to a generic analog-search similarity cutoff. On *known* molecules
  (CASMI 2022, their own EnvedaLight set), database retrieval (CSI:FingerID) still wins
  on exact match, confirming retrieval and de novo are complementary, not one replacing
  the other — consistent with this project's Channel 1-2 (retrieval) vs. Channel 4 (de
  novo) split.

  Enveda has since described a larger foundation model, **PRISM**, trained on over a
  billion small-molecule mass spectra (per company/press coverage, not yet independently
  verified against a peer-reviewed source, and not covered by the MS2Mol paper itself —
  still flagged below as needing a primary citation before relying on it). **What this implies
for candidate ranking**: since the competition's own metric already collapses
stereochemistry/tautomer differences (Section 1), and Enveda's business need is
identifying which natural product is responsible for an observed bioactivity or
biomarker signal, the practically costly errors are ones a downstream chemist could *not*
easily resolve afterward — wrong scaffold/wrong connectivity — rather than wrong
stereocenter. This is consistent with, not contradicted by, the competition's InChIKey14
matching rule; no source found so far states an explicit additional penalty structure
beyond what the metric already encodes, so this remains a design *heuristic* to keep in
mind for tie-breaking/confidence-gating, not a sourced additional requirement.

**3. High-level map of how the field has approached this.** Two families, in
chronological/conceptual order:

- **Classical: spectral library search + in-silico fragmentation.** *Library search*
  (MS2C, "spectrum-to-compound") matches a query spectrum against a database of reference
  spectra by similarity (cosine/entropy) — fast and reliable, but only covers molecules
  with a public reference spectrum (this project's Class 1). *In-silico fragmentation*
  (C2MS, "compound-to-spectrum") instead starts from a candidate structure, predicts its
  plausible fragmentation via rule-based bond-breaking, and scores candidates by how well
  the predicted fragments explain the observed peaks — this is what MetFrag (iterative
  bond cleavage), CFM-ID (probabilistic fragmentation modeling), and MS-FINDER
  (hydrogen-rearrangement rules) do; it extends coverage to any candidate in a structure
  database (not just ones with a reference spectrum) but is limited by how well hand-built
  rules capture real fragmentation chemistry (In silico fragmentation for computer
  assisted identification of metabolite mass spectra,
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2853470/; MetFrag relaunched,
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4732001/; in-silico tool comparison figure,
  https://www.researchgate.net/figure/In-silico-fragmentation-tools-such-as-MS-Finder-CFM-ID-CSIFingerID-and-Metfrag_fig2_325069620).
- **Machine learning reshaping both sides.** The first major ML shift was *fingerprint
  prediction*: instead of hand-built fragmentation rules, learn a mapping from spectrum to
  a molecular fingerprint (a vector of substructure bits), then rank candidates by
  fingerprint similarity — SIRIUS's CSI:FingerID (fragmentation trees + ML fingerprint
  prediction) reportedly reached ~39% top-1, beating rule-based fragmenters (Identification
  of metabolites from tandem mass spectra with a machine learning approach utilizing
  structural features, https://academic.oup.com/bioinformatics/article/36/4/1213/5586310).
  This generalizes the old MS2C/C2MS split into what this project's own top-1 reference
  solution calls "retrieval + rerank": pull a candidate pool from a database, then use a
  learned model (not hand-built rules) to score/rerank it — the same shape as this
  project's Channel 4 (spec Section 5). The newest shift is *de novo generation*: instead
  of only ranking a fixed candidate pool, generate a plausible structure directly from the
  spectrum (transformer/graph-generation models) — Enveda's own MS2Mol above is one
  instance; this is the only family that can address Class 3 (no candidate pool at all),
  and is exactly what the top-1 forum author's own post-mortem flagged as unsolved (see
  `discussion/SOLUTIONS/`, [[project-casmi2026-top-solution]] memory). Track C picks up the
  specific 2023-2026 architectures within this ML wave in technical depth.

**Open/uncertain:** Enveda's PRISM foundation-model claim (billion-spectrum pretraining)
still has no independently verified peer-reviewed source — only press/company coverage;
find and read a primary source (paper or preprint) before Channel 4 design decisions lean
on PRISM specifically. (The MS2Mol ChemRxiv PDF itself was initially blocked by a 403 on
automated fetch, but the user downloaded it manually and it has now been read in full —
see above; that caveat no longer applies to MS2Mol.)

## 2023-2026 deep learning frontier (Track C)

*Scope note: this is the deep technical dive defined in spec Section 2b ("Track C —
Broader academic state of the art"), deliberately searched beyond the top-1 forum
solution's own reference list. Where Track A (above) sketches the landscape of approach
*families* and Track B covers CASMI's own history, this section covers specific
2023-2026 architectures and benchmarks. Source: OpenAlex (title/abstract search +
`abstract_inverted_index` reconstruction via the `paper-lookup` skill's bundled script),
cross-checked by DOI.*

**The field's own standard benchmark now exists, and we should use it as a reference
point, not just train.parquet.** **MassSpecGym** (Bushuiev et al. 2024, *MassSpecGym: A
benchmark for the discovery and identification of molecules*, NeurIPS Datasets &
Benchmarks track, DOI: 10.52202/079017-3491) is explicitly framed as fixing the field's
lack of "standard datasets and evaluation protocols" — the same problem this project's
own EDA discipline (Section 2c) exists to avoid falling into. It's the current
leaderboard several of the papers below (DiffMS, FLARE) report against, so it's a
reasonable comparison point once we have our own model, though it is **not**
natural-product-focused specifically (drawn from general public spectral libraries) —
the natural-product-specific gap the spec asks about remains best covered by Enveda's
own EnvedaDark (Track A, above), not by this benchmark.

**De novo generation (Channel 4), beyond MS2Mol:**
- **DiffMS** (2025, *DiffMS: Diffusion Generation of Molecules Conditioned on Mass
  Spectra*, arXiv:2502.09571, DOI: 10.48550/arxiv.2502.09571) is architecturally a
  different bet than MS2Mol's autoregressive transformer: a formula-restricted
  encoder-decoder where the encoder is a transformer over spectrum peaks/neutral losses,
  but the decoder is a **discrete graph diffusion model** restricted to the heavy-atom
  composition of a known/predicted chemical formula. Its key trick for the same
  scarce-data problem MS2Mol also faces: pretrain the diffusion decoder on
  fingerprint-to-structure pairs, which exist in "virtually infinite" quantity (any
  structure database gives you this pair for free), and only fine-tune the
  spectrum-facing part on the genuinely scarce spectrum-structure pairs. Reports
  state-of-the-art on MassSpecGym. This is a concrete alternative decoder design worth
  comparing against MS2Mol's BPE-SMILES-autoregressive approach if we build a Channel 4
  de novo component.

**Contrastive spectrum-structure embedding (the spec's explicit Track C ask):**
- **FLARE** (2026, *FLARE: Fine-grained Learning for Alignment of spectra-molecule
  REpresentation Enhances Metabolite Annotation*, DOI: 10.64898/2026.01.27.702086) is the
  most direct hit on this: a contrastive framework that aligns spectra and molecules not
  just via one global embedding per side (as prior "implicit" retrieval-by-embedding
  models did) but via **peak-to-atom and atom-to-peak local correspondences**, under weak
  supervision — i.e. it learns which fragment peak plausibly corresponds to which part of
  the molecule, not just an overall similarity score. It reports 43.15% rank@1
  (mass-based) / 22.66% (formula-based) on MassSpecGym, "surpassing previous models by
  over 63%," and separately validates that the learned embeddings track molecular class
  and fingerprint similarity in a real breast-cancer metabolomics dataset. This is the
  most Channel-4-relevant new idea found in this pass: interpretable local
  peak-substructure alignment, rather than only a single fixed-length fingerprint/vector
  compared globally, could plausibly improve both ranking accuracy and the kind of
  confidence-gating this project's own top-1 reference solution already leans on.
- **SpecEmbedding** (2025, *Supervised Contrastive Learning Leads to More Reasonable
  Spectral Embeddings*, Analytical Chemistry, DOI: 10.1021/acs.analchem.5c02655) is a
  narrower but relevant precedent: a transformer-encoder spectral embedding trained with
  supervised contrastive learning, using **replicated spectra of the same compound as
  positive pairs**. Note this is spectrum-spectrum contrastive learning (a same-compound
  invariance signal), not spectrum-structure contrastive learning like FLARE — useful
  background for Channel 1/2 (library search / molecular networking) rather than Channel
  4 directly.

**Fingerprint/formula prediction transformers (extending Track A's CSI:FingerID
mention), already cited by name in this project's top-1 reference solution
([[project-casmi2026-top-solution]]) but not yet sourced here:**
- **MIST** (Goldman et al. 2023, *Annotating metabolite mass spectra with domain-inspired
  chemical formula transformers*, Nature Machine Intelligence, DOI:
  10.1038/s42256-023-00708-3) — the original "Formula Transformer" fingerprint-prediction
  model this project's `RESOURCES.md` "Papers" list already named (Dührkop et
  al./CSI:FingerID entry's neural-network successor).
- **MIST-CF** (Goldman et al. 2023, *MIST-CF: Chemical Formula Inference from Tandem Mass
  Spectra*, J. Chem. Inf. Model., DOI: 10.1021/acs.jcim.3c01082) extends the same
  Formula-Transformer idea specifically to **chemical formula assignment** (an
  energy-based ranking model over candidate formula+adduct pairs), explicitly built to
  avoid the "time-intensive, proprietary, expert-parametrized fragmentation tree
  construction" that SIRIUS/CSI:FingerID rely on — relevant if formula assignment turns
  out to be a useful intermediate step in our own pipeline (MS2Mol's own ablations, read
  in Track A above, show formula-conditioning is a real accuracy lever).
- **MassFormer** (Young, Wang, Röst & Bittremieux 2021/2024, *Tandem mass spectrum
  prediction for small molecules using graph transformers*, Nature Machine Intelligence,
  DOI: 10.1038/s42256-024-00816-8; preprint arXiv:2111.04824) predicts in the *opposite*
  direction from the rest of this list — structure→spectrum, not spectrum→structure — a
  graph-transformer replacement for classical in-silico fragmentation (MetFrag/CFM-ID).
  Relevant as a candidate-scoring component: simulate a candidate's spectrum with
  MassFormer and compare to the observed spectrum, the same "compound library search via
  synthetic spectra" strategy Track A's landscape map describes, but with a learned
  simulator instead of hand-built fragmentation rules.

**Molecular networking / analog search beyond classic GNPS cosine similarity:**
- **MS2Query** (Huber et al. 2023, *MS2Query: reliable and scalable MS2 mass
  spectra-based analogue search*, Nature Communications, DOI:
  10.1038/s41467-023-37446-4) directly answers the spec's "spectral library search and
  molecular networking methods beyond GNPS's classic approach" ask: it combines two
  learned spectral-embedding similarity predictors (Spec2Vec and MS2DeepScore, both
  already in this project's Track A landscape discussion) with detected precursor mass to
  rank both exact and *analog* library matches, aimed at being more reliable/faster than
  ad hoc analog search. Directly comparable to this project's own top-1 forum solution's
  "mass-shifted analog propagation" channel (Channel 2) — worth reading in full before
  finalizing that channel's design, since it's a published, benchmarked alternative to
  the forum author's self-reported approach.

**Repository-scale self-supervised pretraining — this project's flagged "primary Channel
4 improvement bet," now actually sourced:**
- **DreaMS / GeMS** (Bushuiev, Bushuiev, Samusevich, Brungs, Sivic & Pluskal, *Emergence
  of molecular structures from repository-scale self-supervised learning on tandem mass
  spectra*, ChemRxiv, DOI: 10.26434/chemrxiv-2023-kss3r-v3, 2024/2025 — directly read via
  OpenAlex's indexed abstract, not just search snippets). **GeMS** ("GNPS Experimental
  Mass Spectra") is a new dataset the authors mined from the MassIVE GNPS repository:
  millions of *unannotated* tandem mass spectra — i.e. spectra with no known structure
  attached, which is the vast majority of what's publicly available, and exactly the kind
  of data this project's Class 2/3 problem needs a model to generalize from without
  requiring a structure label. **DreaMS** ("Deep Representations Empowering the
  Annotation of Mass Spectra") is the transformer pre-trained on GeMS via two
  self-supervised objectives — predicting masked spectral peaks and chromatographic
  retention order — with no structure labels needed at pretraining time. Fine-tuning the
  pretrained model on the labeled downstream tasks (spectral similarity, molecular
  fingerprints, chemical properties, fluorine presence) reaches state-of-the-art on all
  of them, and the authors release a "DreaMS Atlas": a molecular network built over 201
  million MS/MS spectra using DreaMS-derived similarity. Why this is the most promising
  Channel 4 lever of everything found in Track A-C: it's the only approach here that
  gets useful signal from spectra that have **no structure label at all**, which directly
  addresses this competition's core asymmetry — vastly more unannotated spectra exist
  than annotated spectrum-structure pairs, and Class 3 molecules by definition can't be
  helped by more labeled pairs alone.

**Open/uncertain, flagged for later:** none of the benchmark papers found (MassSpecGym
included) specialize in natural-product chemical space the way this competition's test
set does — Enveda's own EnvedaDark (Track A) remains the closest available
natural-product-specific "dark chemical space" benchmark; worth a dedicated search pass
later for a natural-product-specific benchmark/review paper if one exists, since the spec
explicitly calls this out as a known gap in general MS/MS ML benchmarks. MassFormer's,
MIST's, and DiffMS's full methodology (beyond the abstract) has not yet been read in
depth — do that before any of these architectures gets adopted into an actual Channel
design, per this project's "notebook-validate-before-wiring" discipline.

## CASMI challenge history 2012-2022 (Track B)

*Scope note: this is the "10-year history" primer defined in spec Section 2b ("Track B —
CASMI's own 10-year history"). Source: the organizers' own site, `casmi-contest.org`
(fetched directly, not from search snippets), cross-checked against Europe PMC for the
methods papers.*

**This competition is the literal, official continuation of the series, not just a
name-alike.** `casmi-contest.org`'s own front page lists every edition — **2012, 2013,
2014, 2016, 2017, 2022, and now 2026** — and the "CASMI 2026" entry links directly to
*this* Kaggle competition ("This year the contest is organised by the Team of Enveda
Biosciences... Please head over to Enveda CASMI 2026 - Molecule ID From Mass Spectra"),
confirming Enveda is this edition's official organizer, not an outside party borrowing
the acronym.

**Origin and format.** CASMI ("Critical Assessment of Small Molecule Identification")
was founded in 2012, explicitly modeled on CASP (Critical Assessment of protein Structure
Prediction) — a blinded, standardized-dataset contest format borrowed from structural
biology and applied to metabolite identification (Schymanski & Neumann 2013, *The
Critical Assessment of Small Molecule Identification (CASMI): Challenges and Solutions*,
Metabolites 3(3):517-538, DOI: 10.3390/metabo3030517). The inaugural CASMI 2012 already
used a **category system** — separate tracks for molecular-formula vs. full-structure
determination, each from LC-HRMS and GC-EI-MS data — that is a direct conceptual
predecessor to this competition's own novelty-class (Class 1/2/3) split and to
Schymanski's later confidence-level scheme (already noted in the Track A keyword list
above).

**Edition-by-edition, per the organizers' own site and the methods papers each drew:**
- **CASMI 2012** (1st edition): winning/notable approaches included spectral-library
  matching (Oberacher 2013, DOI: 10.3390/metabo3020312), an early machine-learning
  fingerprint-prediction method that is the direct ancestor of SIRIUS's CSI:FingerID
  (Shen, Zamboni, Heinonen & Rousu 2013, *Metabolite Identification through Machine
  Learning — Tackling CASMI Challenge Using FingerID*, DOI: 10.3390/metabo3020484), and
  MetFrag's first CASMI entry (Ruttkies, Gerlich & Neumann 2013, *Tackling CASMI 2012:
  Solutions from MetFrag and MetFusion*, DOI: 10.3390/metabo3030623).
- **CASMI 2013** (2nd edition): MetFrag/MetFusion/MOLGEN-MS/MS again (Schymanski, Gerlich,
  Ruttkies & Neumann 2014, DOI: 10.5702/massspectrometry.s0036), plus a database/
  literature-mining approach (Newsome & Nikolic 2014, DOI: 10.5702/massspectrometry.s0034).
- **CASMI 2014** (3rd edition): results/winners announced 2015; no dedicated methods
  paper surfaced in this search pass (flagged below).
- **CASMI 2016** (4th edition): Emma Schymanski and Steffen Neumann formally joined the
  organizing team; the contest added **Category 2+3** (broader, more automated structure
  database search). Fiehn-group work directly benchmarked in-silico fragmentation tools
  (MetFragCL, CFM-ID, MAGMa+, MS-FINDER) on this edition's data and found that, while
  routine untargeted metabolomics rarely identifies >30% of compounds, "database
  boosting" (using metadata/weighting to combine tools) pushed accuracy to 93% on the
  CASMI 2016 set (Blaženović et al. 2017, *Comprehensive comparison of in silico MS/MS
  fragmentation tools of the CASMI contest*, Journal of Cheminformatics 9:32, DOI:
  10.1186/s13321-017-0219-x) — a concrete ceiling/reference number for what rule-based
  in-silico fragmentation (our Channel 3 territory) can achieve. MS-FINDER's CASMI 2016
  natural-product results are also documented directly by the Fiehn group (Vaniya, Samra,
  Palazoglu, Tsugawa & Fiehn 2017, DOI: 10.1016/j.phytol.2016.12.008; Nikolić 2017, DOI:
  10.1016/j.phytol.2017.01.006).
- **CASMI 2017** (5th edition): explicitly pivoted to **natural-product chemistry**
  identification — 45 Category-1 + up to 243 Category-2/3 natural-product challenges —
  making this the edition structurally closest to our own competition's chemistry
  (natural products, not generic drug-like screening compounds), and added a new
  **Category 4**.
- **CASMI 2022**: organized by Oliver Fiehn's team (UC Davis); 500 compounds with raw
  LC-HRMS MS/MS data in both +ESI/-ESI mode, explicitly chosen to be **absent from public
  spectral libraries** (metabolites + exposome chemicals) — i.e., the same "no reference
  spectrum" difficulty this project's Class 2/3 targets. This is the exact CASMI 2022
  dataset MS2Mol used as one of its three evaluation sets ([[project-casmi2026-top-solution]]
  cross-reference: see the "Problem framing" section above) — CSI:FingerID beat MS2Mol on
  exact match (13% vs. 9%) but MS2Mol won on meaningful-similarity accuracy, since
  CASMI 2022's compounds are known-but-unlibraried rather than fully novel.

**Organizer retrospective on reusability (directly relevant to whether we should pull in
historical CASMI data as extra external validation):** McEachran et al. 2020, *Revisiting
Five Years of CASMI Contests with EPA Identification Tools*, Metabolites 10(6):260, DOI:
10.3390/metabo10060260 — the US EPA benchmarked its own CompTox Chemicals Dashboard
identification tool against **all five** CASMI datasets then available (2012-2017) as a
standardized external test set, which is itself an existence proof that the historical
CASMI challenge data (spectra + solutions, publicly archived on `casmi-contest.org`) is
treated by the field as reusable, standardized validation data outside the original
contest — a candidate source for an extra held-out validation slice beyond our own
`train.parquet` split, worth a closer look before the Channel 1-3 validation plan is
finalized.

**Open/uncertain, flagged for later:** no dedicated CASMI 2014 methods/winners paper
turned up in this Europe PMC pass (only the announcement text on the organizers' site) —
worth a second, more targeted search before treating 2014 as fully covered. The
organizers' own "Proceedings" and "Results" pages for each edition
(`casmi-contest.org/<year>/proceedings.shtml` etc.) were not individually crawled in this
pass and may hold additional per-challenge winner detail worth pulling if a specific
edition's data ends up used as external validation.

## Comparable projects
- 0.339 Top-1 solution (`discussion/SOLUTIONS/`) — architecture reference; hyperparameters
  re-validated, not inherited.
- CASMI community EDA notebooks (`discussion/EDA/`) — split strategy, collision-energy
  units, Tier-1 baseline MRR@25 ~0.907 via plain library search. Independently re-derived
  against our own downloaded data in `notebooks/01_eda.ipynb` (Task 8): precursor-peak
  presence (56.0% measured vs. ~56% claimed), intensity-floor peak-count sensitivity
  (230/52/18 measured, exact match), negative-mode collision-energy sign flip (confirmed),
  and multi-adduct neutral-mass ppm consensus (matches the claimed 1.3/3.1 ppm once
  restricted to molecules with genuinely >1 distinct adduct — the literal grouping in the
  notebook's code cell, which doesn't make that distinction, diverges to 0.0 ppm median;
  see the notebook's Finding 5 for the full diagnosis) all reproduced. The
  inchikey14-grouping claim was qualitative and is confirmed only directionally (median 6
  spectra/structure, 10.2% of structures span >1 library).

- **Top-1 public CASMI 2026 solution, "Mass-Shifted Analog Propagation"** (`discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`, cells CONFIG / Evidence Channels / rank_features)
  Why: source of Channel 2's candidate pool (COCONUT + train), ±8.5 ppm window, ±200 Da analog window, 100 analogs, `Tanimoto × sim^4` propagation and max(plain, shifted) entropy match — reproduced in `src/pool.py`, `src/analogs.py`, `src/channel2.py`, every value re-validated on our tuning cohort.

## Papers (read before implementing the corresponding channel)
- Li et al. 2021 — spectral entropy similarity (Channel 1)
- **Channel 1 open question ANSWERED, 2026-09-22** (`notebooks/02_channel1_library_match.ipynb`,
  Task 9): *does entropy weighting actually beat plain cosine on our own harness?* **Yes, and
  the spec Section 4.4 paired gate passes** — but the margin is small. On 1,146
  near-duplicate-corrected tier1_sim molecules from a 3,000-structure fold-0 cohort
  ({riken, massbank, mona, msdial}), MRR@25 was **0.6995 (entropy) vs 0.6778 (cosine)**;
  paired per-molecule delta **+0.0218, 95% CI [0.0128, 0.0307]** (t-interval), bootstrap CI
  [0.0130, 0.0307]. Above the measured 0.0118 cohort noise floor, so the verdict is real
  rather than resampling noise. Adopted on our own measurement, not inherited from the
  top-1 solution's self-report. Caveat for later channels: 0.70 vs 0.68 means the
  similarity metric is **not** where Channel 1's remaining headroom is.
- **Near-duplicate inflation, measured (same run):** 52.8% of this cohort's tier1_sim
  molecules had a reserved cross-library reference spectrum that is a re-upload of their own
  query spectrum under `src/dedup.py`'s metric-free rule (70.7% under a cosine >= 0.99
  sensitivity check), dropping usable tier1_sim from 80.97% to 38.2%. Any published or
  self-measured "library search recovers X% of Class 1" number built on multi-library
  overlap should be read with this in mind.
- Watrous et al. 2012 — molecular networking / mass-shift propagation (Channel 2)
- Huber et al. 2023 (MS2Query) — analog/molecular-networking search beyond GNPS cosine,
  directly comparable to Channel 2's mass-shift propagation (Track C)
- Ruttkies et al. 2016 — MetFrag (Channel 3)
- Dührkop et al. — CSI:FingerID (Channel 4)
- Goldman et al. 2023 (MIST / MIST-CF) — chemical formula transformer, fingerprint and
  formula prediction (Channel 4, Track C)
- Young et al. 2024 (MassFormer) — graph-transformer structure→spectrum prediction, for
  candidate scoring via synthetic spectra (Channel 3/4, Track C)
- MS2Mol (Butler, Frandsen et al. 2023) — de novo transformer, read in full (Track A)
- DiffMS (2025) — graph-diffusion de novo generation, formula-restricted (Channel 4,
  Track C)
- FLARE (2026) — fine-grained contrastive spectrum-molecule alignment (Channel 4, Track C)
- Bushuiev et al. (DreaMS / GeMS) — repository-scale self-supervised MS/MS pretraining on
  unannotated spectra (Channel 4, primary improvement bet — see Track C for full details)
- MassSpecGym (Bushuiev et al. 2024) — the field's standard benchmark; not
  natural-product-specific (Track C)

- **Watrous et al. 2012, "Mass spectral molecular networking of living microbial colonies", PNAS 109(26)** (https://doi.org/10.1073/pnas.1203689109; metadata checked on Crossref 2026-09-23)
  Why: the molecular-networking premise behind Channel 2 — structurally related molecules give similar (often mass-shifted) MS/MS spectra, so a spectral neighbour's structure is evidence about an unknown's structure.

## Pretrained models & external data
- **COCONUT 2.0** (natural-products structure database) — https://coconut.naturalproducts.net,
  file `data/raw/coconut/coconut_csv_lite-09-2026.csv` (738,827 rows, 479,721 unique
  `inchikey14`). License: CC0 (public domain dedication), so commercial use and
  redistribution are allowed and it is publicly free. Used by: `notebooks/01_eda.ipynb`
  sections 6 and 10 and `scripts/pubchem_candidate_windows.py`; not yet used by any
  `src/` channel. Bundling: none yet -- a Channel 2 candidate pool would ship it as a
  Kaggle dataset. Disclose in the write-up.
- **PubChem** (`CID-InChI-Key.gz`, `CID-Mass.gz` from the PubChem FTP extras) --
  https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/. NCBI states PubChem data carry no use restrictions of its own (individual depositors may attach terms); a
  formula-filtered subset packaged as a public Kaggle dataset is host-confirmed
  prize-eligible (see Rules clarifications). Used by `scripts/pubchem_membership.py` and
  `scripts/pubchem_candidate_windows.py`; not bundled yet.
- **Public FPNet weights** -- Kaggle dataset `prvsiyan/casmi26-fp-models-v2`
  (`fp_single_s2.pt`, `fp_merged_m1.pt`), license **CC0-1.0**; the weights behind the public
  0.339 notebook. Their bit selection `fp_bits.npy` (6,930 bits; ours 6,929, 6,911 shared)
  comes from `prvsiyan/coconut-casmi26-candidates`, license **CC BY 4.0** (attribute
  @prvsiyan). Training data unknown (forum: public libraries), so used only as an LB
  reference (FPNet spec Section 5), never measured offline. Loaded weights-only
  (`fpnet.load_checkpoint`), so the third-party file cannot run code. Local copy:
  `models/fpnet/public/`.
  **Update 2026-09-26:** now **shipped** (s2 at v=4, LB 0.303) and measured offline on report A
  (np-examples, which their author says the trunk held out; they trained on most other train
  structures, so report B / tuning comparisons with them leak). Checkpoints carry `step` (s2
  20,000; m1 24,000).
- **Public FPNet training recipe** -- the training script embedded (`TRAIN_SCRIPT_SRC`) in the
  public notebook `prvsiyan/analog-propagation-casmi-2026-baseline` (Kaggle notebook, Apache
  2.0 by default; read-only pull, used as a **reference only**, not copied into the repo): BCE +
  window-contrastive loss (1 positive vs 63 decoys from the pool's ±10 ppm window, fp32, centred,
  /sqrt(nbits), lam 1), augmentation (peak dropout U(0,0.3), intensity x exp N(0,0.25), m/z 5 ppm),
  merge augmentation (merge_p 0.6, 2-4 spectra, fuse < 0.005), AdamW betas (0.9, 0.98), cosine to
  a 2% floor, validation every 2,000 steps by hard-negative top-1, best-only saving. Our port:
  `src/fpnet_train.py` (plan 2026-09-26 Phase 3); runs R1/R2 (`kaggle/fpnet_train_{s,m}_ctr_aug`).
- DreaMS pretrained weights — license to be confirmed before use
- 139K-spectrum harmonized MassBank reference library + precomputed Morgan/MACCS
  fingerprints (`discussion/DATASET/[Dataset + Notebook] 139K harmonized MassBank...txt`)
  — candidate off-the-shelf Channel 1 reference library (includes 648 spectra from the
  actual CASMI 2012/2016 subsets); license/provenance to be confirmed before use, same as
  any other external dataset.

## Rules clarifications (host-confirmed, `discussion/CLARIFICATIONS/`)
- Private external cloud compute for training/inference is allowed (data stays within the
  participant's own Kaggle team).
- A formula-filtered PubChem subset, packaged as a public Kaggle Dataset for offline
  candidate retrieval, **is** prize-eligible — resolves the Section 8 open risk on PubChem
  redistribution. Confirms the Section 5 candidate-pool table can use PubChem directly,
  not just COCONUT/ChEBI/LipidMaps.
- Pretrained model weights are usable even if the original training data had non-commercial
  restrictions, as long as that data's license permits redistributing derivatives (i.e. the
  checkpoint itself) — relevant when confirming the DreaMS/GeMS license below.
- Host confirmed part of the hidden test set is genuinely absent from all public databases,
  including PubChem (`discussion/DATASET/Question on test set known vs novel molecules.txt`)
  — corroborates Class 3's existence and that pure retrieval has a real ceiling, independent
  of the top-1 author's own tier estimate.

## Validation-design evidence for the cohort/split decision (added 2026-09-21)

Question asked: is there published guidance for choosing the validation cohort and split? **No paper found
defines the right libraries for this competition**; the literature constrains *how* to validate. Each source is
labelled with how much of it was read: **[full]** = full text/PDF read directly, **[abstract]** = abstract only.

- **Structure-disjoint (InChIKey) splits are not enough — Bushuiev et al. 2024, *MassSpecGym*, NeurIPS D&B,
  DOI 10.52202/079017-3491 [full, arXiv 2410.23326].** Splitting by 2D InChIKey "can be compromised by minor
  structural modifications": near-duplicate test molecules (Tanimoto > 0.85) leak. Their split clusters molecules by
  MCES distance (single-linkage, threshold 10; 65% of molecules fall in one cluster) and stratifies by instrument
  type, collision energy, adduct and molecule frequency. Built from MoNA, MassBank and GNPS after curation: of
  414,049 spectra with proper metadata, 231,104 remain (44% removed) — 135,190 spectra explain < 50% of intensity by
  formula sub-decomposition (only 926 structures), 14,699 share no peak with NIST20 spectra of the same structure,
  9,290 have cosine < 0.2 vs NIST, 11,740 have max cosine < 0.2 to other spectra of the same structure (structures
  with >= 4 spectra). Not natural-product-specific.
- **Evaluate at varying structural similarity — Strobel et al. 2025, *BMC Bioinformatics*, DOI
  10.1186/s12859-025-06194-1 [abstract].** New train/test split "at varying degrees of structural similarity"; stresses
  the role of collision energy in prediction errors; releases the cleaning/splitting pipelines.
- **Library cleaning and its limits — matchms library cleaning pipeline, *J Cheminf* 2024, DOI
  10.1186/s13321-024-00878-1 [full].** On the raw GNPS library (500,569 spectra): without repair functions 83,843
  (16.7%) would be removed (invalid annotation or parent-mass/annotation mismatch); with repair only 31,758 removed
  and 52,084 repaired; 448,485 kept. Derived-SMILES disagreement 1.62%. Explicit limit: wrong annotations that are
  consistent with the measured mass go unnoticed (same limit as our EDA section 7.1).
- **Design to protect against a bad split — Hoffmann et al. 2021, *Nat Biotechnol* 39, DOI
  10.1038/s41587-021-01045-9 [full].** Structure-disjoint evaluation, ten-fold CV on NIST (Orbitrap) **plus independent
  datasets from other labs/instruments** (Agilent QTOF 3,291 compounds; Sciex QTOF 314 standards; CASMI 2016).
  Non-structure-disjoint evaluation gave much better separation ("we attribute this to overlap in structures").
  Queries whose true structure is missing from the database were **kept** (22.70% in CV, 17.29% independent).
  Noise and single-collision-energy libraries were added to mimic real spectra; resulting rates were "substantially
  smaller than previously reported".
- **GNPS library quality — Wang et al. 2016, *Nat Biotechnol* 34:828, DOI 10.1038/nbt.3597 [full].** Community
  library tiers: gold (structurally characterized synthetic/purified compounds, approved users only), silver
  (supported by a publication), bronze (remaining putative annotations). Of 1,746 rated GNPS-Collection/Community
  spectra, 1.7% had average rating < 2.5 stars vs 10.5% (NIST) and 20.1% (MassBank) (2016, small samples, user
  ratings of matches). GNPS also bundles third-party libraries (MassBank, ReSpect, NIST) — overlaps between our
  `gnps`, `massbank` and `riken` may not be independent measurements. Our train has no gnps quality-tier column.
- **Cross-instrument transfer — Oberacher et al. 2009, *J Mass Spectrom*, DOI 10.1002/jms.1545 [abstract]:**
  library built on QqTOF, spectra from 4 instruments/2 manufacturers/3 labs without standardization, correct top hit in
  98.1% (22 test compounds vs 402 library compounds, several collision energies each). **Oberacher et al. 2020,
  *Environ Sci Eur*, DOI 10.1186/s12302-020-00314-9 [abstract]:** experimental data comparable across labs and across
  QqTOF vs ion-trap/Orbitrap; linear ion traps clearly less comparable. **No study found on timsTOF transfer.**
  Also seen, not read: Oberacher et al. 2011, *Anal Bioanal Chem*, DOI 10.1007/s00216-010-4598-3 (quality evaluation of
  tandem MS libraries).
- **RIKEN ReSpect — Sawada et al. 2012, *Phytochemistry*, DOI 10.1016/j.phytochem.2012.07.007 [abstract]:** 3,595
  plant metabolites; 76% derived from 163 literature reports, the rest authentic standards (2012 database; our `riken`
  is larger — 15,892 structures — so the 76% may not apply).
- **Not found / not verified:** EnvedaDark (MS2Mol's natural-product benchmark) is not on Zenodo — availability
  unknown. CASMI 2022 needs `.msp` peak lists requested from the organizers (raw LC-MS/MS only).

**Local external dataset:** CASMI 2017 (natural products, Waters SYNAPT QTOF) is in `data/external/casmi2017/`
(gitignored). 220 of its 243 challenges (90.5%; 170 unique molecules) are already in `train.parquet` by inchikey14, so it
is independent in measurement but not in chemistry — see `[[reference-casmi2017-external-data]]` in project memory.


## Literature review before choosing the next line (added 2026-10-05)

Step 2 of the 2026-10-04 plan (`docs/decision-log.md` section 1). Notebooks 09-12 concluded that what is missing is a
**new ordering signal** (not candidates, weights, a different combination or more of the same network). Every
candidate below is judged with the same four criteria: (1) it adds information we do not have; (2) it has a
documented effect >= 0.02 on a comparable problem; (3) it can be measured on report A and report B before a
submission; (4) its licence is compatible with the host's rulings and it fits in the Kaggle kernel.

**Reading depth:** everything in this section was read through automated page summaries (arXiv HTML, bioRxiv full
text, GitHub READMEs, results pages) on 2026-10-05, not line by line. Numbers are as extracted; each must be
re-checked in the source before it is used to justify compute. PMC and nature.com pages were blocked.

### (a) Forward spectrum simulators that score every candidate

- **ICEBERG 2.x — Wang, Manjrekar et al. 2025, *Neural Spectral Prediction for Structure Elucidation with Tandem
  Mass Spectrometry*, bioRxiv 10.1101/2025.05.28.656653 [full text, summarised].** Two-stage graph model: generate
  the likely fragments, then predict their intensities; conditioned on collision energy, adduct and polarity.
  Retrieval among **all PubChem structures with the query's formula** (thousands of candidates, our PubChem-window
  situation): top-1 on NIST'20 [M+H]+ rises from 25.1% to 40.0% (random split) and from 22.9% to 33.5% (scaffold
  split); 92% of truths in the top 10. Gains attributed to collision energy, negative mode/adducts, charge-migration
  modelling and a contrastive fine-tuning for ranking. Scope: molecules < 1,500 Da, common elements.
- **GLACIER — Wang et al. 2026, *GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem*,
  arXiv 2606.29161 [HTML, summarised].** Same group, single-stage. MassSpecGym retrieval (up to 256 candidates):
  top-1 69.95% (same mass) / 49.88% (same formula) vs 63.95% / 44.35% for ICEBERG 2.0 and 46.64% / 31.93% for
  FraGNNet. NIST'20 random split top-1 0.525 with contrastive fine-tuning vs 0.335 for ICEBERG 2.0. **1.3 ms per
  spectrum on GPU, 7.95x faster than ICEBERG** (10.8 ms). The paper does not state whether checkpoints are public.
- **Code and weights:** both live in `github.com/coleygroup/ms-pred` (MIT). ICEBERG checkpoints trained on
  **MassSpecGym are public**; NIST-trained ones are only handed out with proof of a NIST licence. Needs DGL and is
  documented for Linux/macOS (our 09-30 install failure was on Windows; a Kaggle kernel is Linux). Host ruling
  already on file (project memory, 2026-09-27 and 09-30): MassSpecGym-trained ICEBERG 2.1 checkpoints are eligible,
  NIST-trained ones mean disqualification.
- **FIORA — BAM (`github.com/BAMeScience/fiora`), *Nature Communications* 2025, PMC11889238 [abstract + README
  only].** Predicts
  fragment probabilities from the local neighbourhood of each bond; claims better spectra than ICEBERG and CFM-ID.
  MIT licence, PyTorch-based without DGL, trained on **MSnLib** (open). Limits: single fragmentation events only,
  [M+H]+ / [M-H]- / [M]+ / [M]- precursors. **No retrieval or candidate-ranking number found**, and MSnLib has not
  been put to the host. A fallback if DGL blocks ICEBERG, not a first choice.
- **Caveat that discounts all published retrieval numbers — *MassSpecGym in the Wild*, arXiv 2606.19624 [HTML,
  summarised].** An audit of 26 papers found evaluation problems in at least 17. Relevant figures: a
  spectrum-blind baseline that keeps PubChem's default order reaches 49.98% Hit@1 on the benchmark's candidate sets;
  three methods fell from 64-99% to 7-8% once SMILES were canonicalised; in the corrected table (formula known)
  **ICEBERG as a forward model is 36.18% Hit@1**. So the 64-70% figures above should not be read at face value.
- **The same audit reports the largest effect found in this review:** a spectrum-to-fingerprint encoder (MIST)
  reaches **9.57% retrieval Hit@1 without synthetic data and 53.76% when its training set is augmented with
  ICEBERG-simulated spectra, in the leakage-free setting** (67.75% when the simulator had seen the test data). That
  is the forward model used as a **data generator for the fingerprint network**, not as a scoring term. It is also
  what the forum hint "train a SMILES-to-MS/MS predictor too" points at
  (`discussion/SOLUTIONS/trick train a smiles to MSMS predictor too.txt`).
- **Audit section 4.2, Table 1, Table 3 and appendix A.2 read in the original text (2026-10-05), which confirms the
  figures and adds four things that matter for us:**
  - The 9.57% is **the MIST number originally reported with MassSpecGym, not a controlled rerun**: the augmented
    MIST is a modified implementation (hidden size 640, EMA, cosine schedule, 150 epochs). The jump mixes
    augmentation with a better-trained encoder; the paper has no same-code, no-augmentation row.
  - Scale and mix: 435,072 PubChem structures simulated at several collision energies = 2,333,510 synthetic pairs,
    mixed with 194,119 experimental pairs at **8% experimental / 92% synthetic**. Our ISDB attempt was the opposite
    mix (148k synthetic into 2.31M experimental, about 6% synthetic) with CFM-ID.
  - Same benchmark, formula known, Hit@1 / @5 / @20: **ICEBERG as a scorer 36.18 / 60.70 / 78.83**; **MIST trained
    with ICEBERG spectra 53.76 / 65.32 / 74.71**. The fingerprint route wins at rank 1, the forward scorer at rank
    20: the two uses are complementary, which supports using one set of simulated spectra for both.
  - Cost reported: training ICEBERG about 2 h and each MIST about 12 h on one large GPU.
  - Their "leakage" setting 2 (simulating the test molecules too, 63.85%) is legitimate in this competition for
    Class 2: the answer is a pool candidate and we may simulate every pool candidate.
- **Evidence inside this competition (forum and public notebooks, not literature):**
  - As a scoring term the effect is small: public pipeline 0.354 -> 0.366 with PubChem + ICEBERG together (not
    separable); ICEBERG/GLACIER weight 0.5 -> 1.0 gave +0.007; our ISDB (CFM-ID) term gave +0.010. All below one
    submission's noise (~0.013).
  - `discussion/SOLUTIONS/Lessons from ~30 submissions where the MRR actually goes.txt`: fragmentation evidence is
    "where we found gains", but offline gains below ~0.03 were invisible on the LB; a +0.065 gain tuned on the
    evaluation panel was +0.023 on held-out panels and nothing on the LB (0.341 -> 0.336); only about a third of
    molecules are decided among same-formula isomers, so a panel gain is worth about a third of itself overall.
  - Our own negative: FPNet R2 trained with 148k ISDB (CFM-ID) spectra, +0.0004 (notebook 10). It differs from the
    audit's setting in simulator quality and in scale, so it does not settle the question.
- **Verdict against the four criteria:** (1) yes: structure-dependent evidence for every candidate, where ISDB only
  covers 149k structures with an older simulator; (2) **as a scoring term no** (+0.007 to +0.012 documented here);
  **as training data for FPNet the literature effect is large but there is no measurement in this competition**;
  (3) yes, on both cohorts with the old R1+R2; (4) licence yes for MassSpecGym checkpoints; kernel fit must be
  shown (simulate offline on Kaggle GPU, ship the spectra as a dataset, as with ISDB).

### (b) Models that generate the molecule from the spectrum (Class 3)

- **Corrected state of the art (same audit):** MIST + MolForge is **10.73% top-1 / 14.48% top-10** on MassSpecGym
  with the formula given; the 28-31% reported in *One Small Step with Fingerprints* (arXiv 2508.04180) came from a
  padding-mask bug in batched MIST inference. With perfect fingerprints that decoder reaches 46% top-1: the
  bottleneck is predicting the fingerprint, i.e. the same network we already have.
- **DiffMS 2.30% and MADGEN 1.31% top-1** (already in this file). **FRIGID** (Bohde et al., ICML 2026,
  `github.com/coleygroup/FRIGID`) reports 18% top-1 using a decoder pretrained on hundreds of millions of structures
  plus a forward model to refine at inference; not independently confirmed in what was read, licence of the weights
  not checked.
- **Leakage finding that matches our own:** decoders score far higher when their pretraining set contains molecules
  with Tanimoto >= 0.7 to the test molecules. Our generation premise check (notebook 12) found the same shape: reach
  53-55% with same-source analogues, 6-11% without.
- **Verdict:** (1) yes, the only route to Class 3; (2) no: about 10% top-1 with the formula known, on a benchmark,
  for an unknown share of the test, and we cannot tell which spectra are Class 3, so generated candidates would enter
  at tail slots like the PubChem channel did; (3) no real Class-3 examples to measure on; (4) heavy models, licences
  unchecked. **Not next.** Reopen if the fingerprint network improves a lot (it is the shared bottleneck).

### (c) What won CASMI 2017 and 2022, and what of it is legal here

- **CASMI 2017 (natural products):** SIRIUS + CSI:FingerID (Dührkop) won categories 1, 2 and 4; in category 4 it
  identified 66 of 198 compounds (33.3%), more than six times the best non-CSI entry (Jena group's results post, via
  search snippet; the page itself returned 503). The method is fragmentation trees -> predicted fingerprint ->
  ranking of database candidates: the same design as our FPNet channel.
- **CASMI 2022** (`fiehnlab.ucdavis.edu/casmi/casmi-2022-results`, 16 participants): best correct 2D structures 38%
  (Nikolic_KUCA; method not described on the page), then 25% (Nothias, Rutz) and 21% (Mehta). Dührkop led formulas
  (94%) and compound classes (69%). No evaluation paper found.
- **Legal status of SIRIUS / CSI:FingerID here:** the web services are for academic use only and need the Jena
  servers (the kernel has no internet); the predictors are trained on data that includes NIST, which the host has
  ruled out. **Not usable.** MSNovelist and CANOPUS are served the same way.
- **Verdict:** nothing new to import. The lesson that transfers is that the winning recipe is the one we already
  run, so the remaining difference is the quality of the fingerprint predictor and of the structure-dependent
  evidence, which points back to (a).

### Conclusion of the review

No candidate meets all four criteria as stated. The closest is **(a), a modern forward simulator over all pool
candidates, used in two ways from one set of simulated spectra**: as a scoring term (documented in this competition
at +0.007 to +0.012, below the bar on its own) and as training data for FPNet (large effect in the literature,
unmeasured here, and our one attempt with a weaker simulator was null). Before any build it needs an experiment
sheet with a cheap premise check: simulate spectra with the MassSpecGym ICEBERG checkpoint for the candidates of
report A and report B only, and compare that term against the ISDB term on both cohorts, without tuning weights on
the cohort that judges.

Open checks before relying on any number above: read arXiv 2606.19624 in full (which MIST / ICEBERG settings the
9.57% -> 53.76% refers to, and how many simulated spectra); confirm GLACIER checkpoints and their training data;
confirm which ICEBERG / GLACIER weights the public Kaggle datasets contain (NIST-trained would be ineligible).
