# Class 3 enabling components: (A) formula determination from MS/MS without a database, (B) ranking same-formula isomers against a spectrum

Scope note: this covers 2023–2026 tools. Every number comes with its test setting. "MS2-only" means no MS1 isotope pattern, which is our situation: we have MS2 peaks plus the precursor m/z, and we assume no isotope pattern.

## (A) Which tools determine the molecular formula from MS2 + precursor m/z (no isotope pattern), and how accurate are they?

### Takeaway
FIDDLE (Nature Communications 2025) is the most accurate published MS2-based formula predictor. It reaches about 75% top-5 on external positive-mode sets on its own, and 80% when combined with SIRIUS and BUDDY. Its weights, however, are trained on NIST20/23 and its license is CC BY-NC-SA, so under our rules (NIST-trained weights likely disallowed) it would have to be retrained on public data only. The practical public-data options are MIST-CF (pretrained on public NPLIB1, retrainable, and retraining on in-domain data helps a lot), BUDDY/msbuddy (MIT, pip, rule/ML-based bottom-up) and SIRIUS fragmentation trees (AGPL, JVM). Accuracy drops sharply above roughly 400–800 Da and for less common adducts. Water-loss adducts ([M+H-H2O]+) are a specific failure mode for learned models, while SIRIUS handles them well.

### Cited Findings
**FIDDLE (Hong et al., Nat. Commun. 2025; bioRxiv 2024.11.25.625316)**
- Inputs: binned MS/MS (0–1500 m/z, 0.2 Da bins), precursor m/z and experimental conditions. The paper does not describe using an MS1 isotope pattern. Two-stage design: TCN prediction, then a Siamese rescoring model. Supports 14 precursor types, including [M+H]+, [M+Na]+, water/ammonia losses, [M-H]-, [M-H-H2O]- and [M+2H]2+. Elements C,H,O,N,F,S,Cl,P,B,I,Br,Na,K; ≤300 atoms; precursor tolerance 10 ppm (QTOF) / 5 ppm (Orbitrap) — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full)
- NIST23-only held-out compounds (absent from NIST20 and other libraries): top-1 88.3%, top-5 93.6% — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full)
- QTOF, compounds >800 Da: top-1 FIDDLE 0.642 vs BUDDY 0.427 vs SIRIUS 0.187. Top-5: 0.754 / 0.489 / 0.178. Orbitrap >800 Da: top-1 0.813 / 0.684 / SIRIUS timed out with no output. QTOF small compounds, top-1: 0.906 / 0.844 / 0.583 — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full)
- External sets (CASMI 2016, CASMI 2017, EMBL-MCF 2.0, overlaps removed from training), positive-mode average top-5: FIDDLE 75.1% alone, 80.0% combined with SIRIUS+BUDDY. BUDDY 69.9%, SIRIUS 69.3%, MIST-CF 66.5%. Negative mode: FIDDLE 66.2% (73.8% combined), BUDDY 61.4%, SIRIUS 67.6%. The paper is inconsistent on whether these are top-3 or top-5 (the abstract says top-5, the Discussion says top-3) — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full)
- Speed: about 10x faster than BUDDY and about 100x faster than SIRIUS (cumulative runtime). Inference needs ≥500 MB GPU memory — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full)
- Training data: NIST20, NIST23, MoNA, GNPS, Agilent PCDL and a private Waters set; >1M spectra, 38k molecules. Code at github.com/JosieHong/FIDDLE under **CC BY-NC-SA 4.0**. Pip package `msfiddle`, with pretrained QTOF/Orbitrap models in the GitHub releases. NIST requires a license — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full); [msfiddle docs](https://msfiddle.readthedocs.io/)

**SIRIUS vs MIST-CF, MS2-only, adduct-stratified (Che, Du, Xu, arXiv 2601.00941, Jan 2026)**
- Setting: positive mode, HCD, singly charged, elements CHNOPSF, six adducts. SIRIUS run without the MS1 isotope component, "for fair comparison". MIST-CF either pretrained on NPLIB1 or retrained in-domain — [arXiv 2601.00941](https://arxiv.org/pdf/2601.00941)
- NIST23 test, top-1/top-5/top-10: SIRIUS 0.284/0.758/0.825; MIST-CF pretrained 0.296/0.685/0.727; MIST-CF retrained on NIST 0.378/0.503/0.622. MoNA test: SIRIUS 0.193/0.435/0.500; MIST-CF pretrained 0.402/0.655/0.744; MIST-CF retrained on MoNA **0.744/0.892/0.915** — [arXiv 2601.00941](https://arxiv.org/pdf/2601.00941)
- Top-5 by adduct (NIST / MoNA):
  - [M+H]+: SIRIUS 0.94/0.73; MIST-CF retrained 0.99/0.87.
  - [M+Na]+: SIRIUS 0.75/0.52; MIST-CF retrained 0.95/0.93.
  - [M+H-H2O]+: SIRIUS 0.95/0.73; MIST-CF retrained **0.16/0.36**. The learned model collapses on this adduct.
  - [M+K]+: SIRIUS 0.67/0.16; MIST-CF retrained 0.80/0.99.
  - [M-H+2Na]+: about 0 for all methods.
  
  The authors attribute this to rare adducts in training and to water-loss mass shifts — [arXiv 2601.00941](https://arxiv.org/pdf/2601.00941)
- The same paper says trained models reach >86% formula accuracy for [M+H]+, with severe drops for rare adducts — [arXiv 2601.00941](https://arxiv.org/pdf/2601.00941)

**MIST-CF (Goldman et al., JCIM 2023, arXiv 2307.08240)**
- An energy-based Transformer that jointly ranks (formula, adduct) candidates from MS/MS without building fragmentation trees. Reports +10% absolute top-1 over other neural architectures on a large open-access database. On CASMI 2022 positive mode it is "nearly equivalent" to the winning entry without manual curation — [arXiv](https://arxiv.org/abs/2307.08240); [PapersWithCode summary](https://astro.paperswithcode.com/paper/mist-cf-chemical-formula-inference-from)
- Pretrained on NPLIB1, which is public and GNPS-derived — [arXiv 2601.00941](https://arxiv.org/pdf/2601.00941)
- Formula leakage matters downstream. On MassSpecGym mass-based retrieval, MIST Hit@1 is 26.6% with data-safe MIST-CF top-1 formulas, 51.5% with ground-truth formulas, and 12.98% for random selection within ground-truth-formula candidates. A wrong formula therefore roughly halves structure retrieval — [MassSpecGym in the Wild, arXiv 2606.19624](https://arxiv.org/html/2606.19624v1)

**BUDDY / msbuddy (Xing et al., Nat. Methods 2023)**
- Bottom-up approach: it explains MS/MS fragments and neutral losses first, which shrinks the candidate space, then applies ML-based formula scoring and FDR estimation. It works with or without an MS1 isotope pattern, and with or without MS/MS — [msbuddy docs](https://msbuddy.readthedocs.io/en/stable/)
- Beats SIRIUS on all four tested libraries (MassBank, GNPS, Fiehn HILIC, VF-NPL), by +30.1% top-1 on average and +68.7% on VF-NPL (natural products, Orbitrap positive). Accuracy is 93.0% for m/z <400 and 63.8% for m/z ≥400. Candidate space is 12.2x smaller at m/z 600. SIRIUS ran with 50 s/tree and 200 s/spectrum timeouts. Code is MIT-licensed — [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2022.08.03.502704.full)
- Python package `msbuddy` on PyPI — [PyPI](https://pypi.org/project/msbuddy/0.2.2)

**SIRIUS / ZODIAC**
- AGPL-3.0 since v4.4.27, and commercial redistribution of the methods is prohibited. Linux x86-64/arm64 CLI zip (JVM). Web services (CSI:FingerID, CANOPUS, MSNovelist) need an account. ZODIAC (Ludwig et al., NMI 2020) does database-independent formula annotation by Gibbs sampling over a whole dataset's network of spectra — [GitHub sirius-ms/sirius](https://github.com/sirius-ms/sirius)
- MSNovelist's formula comes from SIRIUS: MSNovelist relies on SIRIUS fragmentation trees for the formula, and its generation runs through the SIRIUS web service — [GitHub sirius-ms/sirius](https://github.com/sirius-ms/sirius); [arXiv 2601.00941](https://arxiv.org/pdf/2601.00941) (describes SIRIUS supplying the formula/fragmentation input to MSNovelist)

### Inferences
- With an exact precursor m/z and a known adduct (CASMI gives the adduct), the formula problem shrinks to ranking candidate formulas for one neutral mass. Knowing the adduct removes the joint adduct-formula search that MIST-CF and FIDDLE also solve, which should push accuracy up versus the published numbers. Water-loss adducts are an exception: the precursor is [M+H-H2O]+, so the formula of M has to add H2O back, and learned models trained mostly on [M+H]+ fail there (MIST-CF retrained top-5 0.16).
- The best public-data path is probably an ensemble: msbuddy (MIT, pip, CPU) plus a MIST-CF retrained on our train set (in-domain retraining gave MoNA top-1 0.40 → 0.74), plus optionally SIRIUS trees if the JVM is acceptable. FIDDLE's own result shows that combining tools adds about 5–8 points of top-5. A FIDDLE retrained without NIST is possible in principle, since the code is public, but under CC BY-NC-SA.
- A cheap self-check: our train set gives the true formula for every spectrum. Since test is split by InChIKey14, a GroupKFold over train measures formula top-k on our own timsTOF data before committing.
- Natural products at 600–1000 Da are where every tool degrades (BUDDY 64% for ≥400 m/z; SIRIUS 19% top-1 for >800 Da on QTOF). Feeding a de novo generator the top-3 to top-5 formulas rather than the top-1 is likely necessary.

### Gaps
- No accuracy figures for MS-FINDER formula prediction in 2023–2026 were found in this pass.
- No published numbers specifically on Bruker timsTOF. All benchmarks are QTOF/Orbitrap, mostly NIST/MoNA/GNPS.
- BUDDY's MS2-only versus MS1+MS2 ablation is not in the preprint text retrieved, and its top-5 figures were not found.
- MIST-CF's own NPLIB1/CASMI 2022 top-k numbers could not be extracted (abstract only). Its GitHub license was not checked.
- Not verified whether the SIRIUS CLI's local fragmentation-tree and ZODIAC computation runs fully offline without a login (SIRIUS 5/6 introduced accounts). Must be tested on Kaggle.

## (B) Which tools rank many isomers of one formula against an observed spectrum best (MassSpecGym formula-bonus retrieval)? Training data, code, speed

### Takeaway
The MassSpecGym "bonus" retrieval challenge (≤256 candidates sharing the true formula; MCES-distance split; public data) is the closest benchmark to our isomer-ranking problem. On it, forward spectrum simulators from the Coley group lead: **GLACIER (w/ contrastive fine-tuning) top-1 49.9% / top-5 78.1% / top-20 90.8%**, then ICEBERG 2.0 (44.4/73.6/89.5), MARASON (34.0/64.0/85.4) and FraGNNet (31.9/63.2/82.7). Contrastive spectrum-to-structure embedders are far weaker on same-formula candidates: MVP 13.96%, JESTR about 11.85% and MIST about 9.6% top-1. All the top simulators live in one MIT-licensed repo (coleygroup/ms-pred) with **MassSpecGym-trained (public) weights** for ICEBERG and GLACIER. GLACIER scores about 1.3 ms per candidate spectrum on an A5000, so 1000 candidates take about 1–3 s per query on a T4.

### Cited Findings
**MassSpecGym formula-restricted retrieval (benchmark definition)**
- Bonus challenge: candidates restricted to the query's formula, capped at 256. 66% of queries hit the 256 cap (87% for the mass challenge) — [MassSpecGym paper](https://arxiv.org/html/2410.23326v1)
- The formula challenge is harder than the mass challenge, because mass-challenge candidates include other formulas that are easy to reject — [GLACIER, arXiv 2606.29161](https://arxiv.org/html/2606.29161v1)

**Results table, MassSpecGym formula challenge (top-1 / top-5 / top-20, %), from GLACIER paper Table 1**
- NEIMS FFN 7.62/22.70/44.12; NEIMS GNN 3.63/13.55/33.77; FraGNNet 31.93/63.20/82.70; MARASON 34.03/64.04/85.39; ICEBERG 2.0 44.35/73.57/89.45; GLACIER w/o CF 48.49/76.56/90.60; **GLACIER w/ CF 49.88/78.13/90.75** — [GLACIER](https://arxiv.org/html/2606.29161v1)
- Mass challenge for comparison: FraGNNet 46.64; MolSpecFlow 55.32 (not open source, 0.1 Da bins); ICEBERG 2.0 63.95; GLACIER 69.95 top-1 — [GLACIER](https://arxiv.org/html/2606.29161v1)
- "CF" is contrastive fine-tuning used "to further distinguish isomers". Harsher CF lowers spectral cosine but raises distinguishability. The paper has no dedicated positional-isomer evaluation — [GLACIER](https://arxiv.org/html/2606.29161v1)
- Speed, NIST20 scaffold split, 2.7M spectra including decoys, 2x A5000: ICEBERG 2.0 10.8 ms/spectrum (46 spectra/s/GPU); GLACIER 1.3 ms/spectrum (369 spectra/s/GPU), a 7.95x speedup — [GLACIER](https://arxiv.org/html/2606.29161v1)

**MARASON (Wang, Wang, Manjrekar, Coley, arXiv 2502.17874, ICML 2025)**
- ICEBERG plus retrieval augmentation: it fetches a reference spectrum of a structurally similar library molecule and uses neural graph matching to transfer peaks — [MARASON PDF](https://arxiv.org/pdf/2502.17874)
- NIST20, random InChIKey split, positive adducts, **50 candidates = 49 isomeric decoys with the highest Tanimoto to the target + the true structure**, top-1 accuracy: 3DMolMS 0.055, GRAFF-MS (FixedVocab) 0.172, NEIMS-FFN 0.105, NEIMS-GNN 0.175, MassFormer 0.191, SCARF 0.187, ICEBERG 0.189, ICEBERG with collision energy 0.202, **MARASON 0.278**. Top-10: MARASON 0.827, ICEBERG+CE 0.793 — [MARASON PDF](https://arxiv.org/pdf/2502.17874)
- NIST20 scaffold split, top-1: GRAFF-MS 0.142, MassFormer 0.178, ICEBERG 0.206, MARASON 0.283 — [MARASON PDF](https://arxiv.org/pdf/2502.17874)
- [M+H]+ only, NIST20 random split, top-1: GRAFF-MS 0.211, FraGNNet 0.238, MassFormer 0.252, ICEBERG 0.251, ICEBERG+CE 0.270, MARASON 0.331. Re-evaluated, ICEBERG beats FraGNNet despite FraGNNet's own claims — [MARASON PDF](https://arxiv.org/pdf/2502.17874)
- Adding collision energy improves ICEBERG (0.189 → 0.202 top-1, all adducts) — [MARASON PDF](https://arxiv.org/pdf/2502.17874)
- Retrieval augmentation gains depend on how similar the reference is to the target (Table 4 groups pairs by Tanimoto) — [MARASON PDF](https://arxiv.org/pdf/2502.17874)

**Contrastive spectrum-structure scorers on same-formula candidates (MassSpecGym)**
- MVP (Chen & Hassoun, Anal. Chem. 2026): formula candidates, rank@1 13.96% with the consensus-spectrum view, 11.10% with individual spectra. Mass candidates: 35.99%. Reported baselines: MIST 9.57%, JESTR 11.85% (formula) — [PMC MVP](https://pmc.ncbi.nlm.nih.gov/articles/PMC12980492/); [Anal. Chem.](https://pubs.acs.org/ancham/article/98/9/6598/5075615/Learning-from-All-Views-A-Multiview-Contrastive) (the JESTR/MIST formula numbers were seen via a search summary, not checked against the paper table)
- The 2026 audit "MassSpecGym in the Wild" found evaluation problems in ≥17 of 26 MassSpecGym papers:
  - Shortcut learning: ground-truth SMILES keep their original formatting while decoys are RDKit-canonical.
  - PubChem-ranking bias: spectrum-blind PubChem default ranking gives 49.98% Hit@1.
  - A MIST batching padding bug.
  - Formula leakage.
  
  Corrected shortcut models fall from 82–99% to 6.7–8.2%. Listed Hit@1 entries (not corrected): JESTR 11.82%, MVP 13.96%, FLARE 22.66%, ICEBERG 36.18% (with imputed collision energies), MIST-vFRIGID 53.76% (flagged) — [arXiv 2606.19624](https://arxiv.org/html/2606.19624v1)

**Code, licensing, weights**
- coleygroup/ms-pred is **MIT-licensed**. It contains GLACIER, ICEBERG 2.1, MARASON and SCARF, plus baselines (NEIMS, MassFormer, 3DMolMS, GrAFF-MS, CFM-ID run scripts). Public **MassSpecGym-trained weights** exist for ICEBERG (`msg_all`, `msg_simulation`) and GLACIER. NIST20/23 weights are sent only to NIST licensees. MARASON and SCARF must be trained from scripts. Install with `uv sync --extra cu118|cu124|cpu` (about 10 min). CPU inference is supported. Training needs 2 GPUs with ≥24 GB each — [ms-pred GitHub](https://github.com/coleygroup/ms-pred)
- ICEBERG predicts fragment DAGs and then intensities, with ±6 H shifts allowed for rearrangements. Atlas of 91M PubChem structures at iceberg-ms.mit.edu — [ICEBERG atlas](https://iceberg-ms.mit.edu/); [MARASON PDF](https://arxiv.org/pdf/2502.17874)

**Evidence on positional/regio-isomer discrimination**
- CFM-ID 2.0/3.0 (Mass Spectrometry Letters 2019): MoNA spectra against their most common PubChem isomers. True positive rate 46–48 ±10% when experimental spectra were searched against an in-silico isomer library, 58 ±10% with roles swapped. No difference across similarity metrics or CFM-ID versions — [MS Letters 10(3):93](https://www.accesson.kr/msletters/v.10/3/93/1727?lang=en)
- Experimental chemistry shows flavonoid-glycoside regioisomers can be told apart by specific fragment-ion ratios. Examples: [Y1]+/[Y0]+ ratios specific to the interglycosidic linkage, and hydrolysis susceptibility and ESI(−) response for 5-O-glycosides. So the information is in the spectrum, but in subtle intensity ratios — [Molecules review, PMC6273528](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6273528/)
- Ion mobility (cIMS CCS) separated 47 of 50 glycosylated/prenylated (iso)flavonoid isomer pairs, a 2026 preprint — [de Bruin et al. 2026](https://orbi.umons.ac.be/bitstream/20.500.12907/56146/1/de%20Bruin%20et%20al_2026_ID%20of%20glycosylated%20and%20prenylated%20%28iso%29flavonoids%20using%20cIMS-MS_manuscript.docx)

### Inferences
- For our problem (a generator or analog-edit enumerator produces about 70 positional isomers per molecule, and the fingerprint scorer can't separate them), the strongest documented lever is a forward simulator scoring each candidate by cosine to the observed spectrum: GLACIER, or ICEBERG with collision energy. Published same-formula top-1 is about 45–50% and top-20 about 90% on a scaffold-disjoint split (MassSpecGym MCES split, public data). Contrastive embedders, including fingerprint-style scorers like ours, are about 10–14% top-1 on the same task, consistent with what we observe.
- MARASON-style retrieval augmentation fits the Class 3 "analog" setting well. The nearest library analog, often the molecule our analog-edit enumerator started from, gives a reference spectrum whose peaks can be transferred. Its gain is largest when the reference is structurally similar. However, MARASON has no public weights, and its MassSpecGym formula top-1 (34%) is below ICEBERG 2.0 and GLACIER.
- Compute: GLACIER at 1.3 ms per candidate on an A5000 is roughly 3–5 ms on a T4 (my estimate, not measured). 1000 candidates × 1000 queries would then take about 1–1.5 GPU hours, comfortably inside 9 h. ICEBERG 2.0 at about 8x slower would need about 8–12 h for the same load, so it fits only with fewer candidates or queries.
- Licensing fits the rules: MIT code with weights trained on MassSpecGym (public, with training code). We should still check that MassSpecGym molecules don't leak into our validation and that the competition accepts MassSpecGym-derived weights. Domain shift to timsTOF is a real risk: MIST dropped from 0.527 on MSG to 0.248 on enveda-180 in our own FRIGID test. Fine-tuning GLACIER on our train set with the ms-pred training scripts is the likely remedy, but training needs about 2×24 GB GPUs, so this would be a Kaggle-scale job.
- No benchmark isolates positional-isomer discrimination for any modern simulator. The Tanimoto-hardest 49-isomer decoy setting (MARASON/ICEBERG NIST20 benchmark, top-1 about 20–33%) is the closest proxy. We should build our own: take train molecules, enumerate positional isomers with our analog-edit enumerator, and measure top-1 / MRR of each scorer. A score fusion of simulator cosine and our fingerprint score is likely better than either alone, but that is untested.

### Gaps
- No 2023–2026 numbers for CFM-ID 4.0, ESP, CMSSP, 3DMolMS or MassFormer on the MassSpecGym formula challenge were found, apart from the NIST20 49-decoy results above.
- No official, maintained MassSpecGym retrieval leaderboard for the formula bonus was found. The numbers come from individual papers and may differ in candidate handling. The 2026 audit flags such issues, though not for GLACIER or ICEBERG specifically.
- Measured T4/P100 speeds for GLACIER/ICEBERG are not published. The A5000 figures above are the only measurements found.
- GLACIER's MassSpecGym-weight results on negative-mode adducts ([M-H]-) and on [M+NH4]+ / [M+H-H2O]+ were not checked. MassSpecGym is mostly [M+H]+ and [M+Na]+, so adduct coverage for our 10 types needs to be verified in the ms-pred configs.
- No published benchmark measures modern simulators on hydroxyl/methoxy/glycoside position isomers specifically.
