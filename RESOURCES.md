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

## Business context (Track A)
- Enveda Therapeutics public scientific output — pending search.

## CASMI challenge history 2012-2022 (Track B)
- Past CASMI tracks and winning methods — pending search; SIRIUS/MetFrag/CFM-ID all trace
  back to this series per `dataset.txt`.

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

## Papers (read before implementing the corresponding channel)
- Li et al. 2021 — spectral entropy similarity (Channel 1)
- Watrous et al. 2012 — molecular networking / mass-shift propagation (Channel 2)
- Ruttkies et al. 2016 — MetFrag (Channel 3)
- Dührkop et al. — CSI:FingerID (Channel 4)
- DreaMS / GeMS — repository-scale MS/MS pretraining (Channel 4, primary improvement bet)
- (Track C, pending) 2023-2026 spectrum-to-structure deep learning literature

## Pretrained models & external data
- COCONUT 2.0 (`discussion/DATASET/`) — license to be confirmed before use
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
