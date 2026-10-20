# Analog- and modification-based routes to exact structures of unknown natural products (MS/MS)

Scope: going from a known related compound (an "anchor" or "analog") to the exact unknown structure. Context: CASMI 2026 Class 3 (not in PubChem or COCONUT). Our own measurement is 61 hand-written edits, up to 2 chained, applied to the 10 nearest known molecules chosen with the answer. Exact-structure reach is about 53% with same-source siblings and 6-11% with analogs from a different source. When the truth is reached, it sits among about 70 positional isomers.

Researched 2026-10-18 with about 20 search/fetch calls. The ModiFinder preprint was read in full (pdftotext). Other sources were read via their abstract or full-text summaries.

## Q1. Modification-site localization: ModiFinder and follow-ups, accuracy, code, other site predictors

### Takeaway
ModiFinder is the reference method. It aligns known and unknown MS/MS, treats shifted peaks as substructures that contain the site, and scores each atom. It beats random and CFM-ID baselines, but only by a modest margin (evaluation score about 0.18 above random), and it outputs an atom-likelihood landscape, not a single site. The extension to several collision energies and adducts mainly reduces the number of unanswerable pairs. The ICEBERG-based variant narrows sites to 3-8 candidates in case studies. Neither gives a top-1 exact-structure number that transfers to our setting.

### Cited Findings
- **ModiFinder method.** It compares the MS/MS of an unknown with that of the unmodified known structure. Peaks that shift by the modification mass "putatively represent substructures that contain the site"; unshifted peaks lower an atom's likelihood. Each peak gets candidate substructures through combinatorial fragmentation, and per-atom likelihood scores are accumulated from these. — [ModiFinder bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1); published as JASMS 2024, 35:2564-2578, doi 10.1021/jasms.4c00061 — [ACS](https://pubs.acs.org/jamsef/article-abstract/35/11/2564/167063/ModiFinder-Tandem-Mass-Spectral-Alignment-Enables?redirectedFrom=fulltext)
- **Benchmark.** 12,909 [M+H]+ pairs from 4 public libraries: GNPS-MSMLS, GNPS NIH Natural Products Library round 2, GNPS NIH Pharmacologically Active, and BERKELEY-LAB. Pairs had to differ at exactly one modification site, tested by RDKit substructure match with one cut edge. They also had to have precursor <2000 Da, a mass difference under 50% of the smaller compound's mass, and the same adduct. Only 62% (8,033 pairs) had at least one shifted peak explainable by a substructure. — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1)
- **Accuracy.** The main metric is "average distance", a 0-1 evaluation score that balances proximity to the true site against ambiguity (entropy). The variants scored:
  - MF-N (no refinement): 0.603
  - MF-R (refined with formula plus "helper" spectra of other single-site analogs of the known compound): 0.625
  - MF-O (oracle that removes wrong substructure assignments): 0.652
  
  MF-R beats random choice and random distribution by +0.181 and +0.180 on average, and beats them on 81% and 80% of pairs. It beats a CFM-ID approach, which simulates all regio-isomers and compares them, by +0.266. The CFM-ID approach was *worse than random*. — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1)
- **Why the CFM-ID approach fails (directly relevant to our ~70-isomer problem).** "When simulating all regio-isomers, the resulting simulated MS/MS spectra were highly similar", which gave a "nearly uniform likelihood distribution across all atoms". — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1)
- **Stated limits.** Performance is capped by the number of shifted peaks: the oracle cannot reach a perfect score even when it knows the true site. It is also capped by substructure-annotation ambiguity. It struggles on 2D-symmetric molecules. Greater fragmentation depth annotated 19% more shifted peaks but *lowered* MF-R performance because ambiguity rose. Most failures come from no shifted peaks or incomplete substructure explanation. — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1)
- **Code.** github.com/mshahneh/SmallMol_Mod_Site_Localization, ModiFinder-dash (web UI), and ModiFinder_Analysis — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1). A packaged library is at [github.com/ahmad00m/ModiFinder_base](https://github.com/ahmad00m/ModiFinder_base), described as under active development with an academic-use license — [search summary of repo](https://github.com/ahmad00m/ModiFinder_base).
- **Multispectrum ModiFinder** (Zare Shahneh, Pyke, Rennie, Wang; JASMS 2025, 36(5):999, doi 10.1021/jasms.4c00464):
  - Data: 2,150 Agilent compounds (1,203 Metlin, 947 Applied Markets) with [M+H]+ and [M-H]- spectra at 10/20/40 V.
  - Pairs: 539 + 170 single-site pairs. The figure caption says 683 total, which is inconsistent with that sum.
  - Average distance: 20 V was best of the single energies, and merging energies gave no clear gain.
  - Is-Max (top-scored atom is the true site): merged spectra improved up to 60% over 20 V, and an ensemble up to 75% over individual energies. These are relative improvements; absolute top-1 site accuracy is not reported.
  - Pairs with a reliable prediction: 599 for positive mode only, 588 for negative mode only, 632 merged. Unanswered pairs fell by about 15%.
  - 165 compounds not localizable at 10 V were localizable at 40 V.
  - No code repository is mentioned, and the Agilent data is available only on request.
  
  — [PMC12227169](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227169); [ACS abstract](https://pubs.acs.org/jamsef/article-abstract/36/5/999/3647516/Multispectrum-ModiFinder-Site-Localization?redirectedFrom=fulltext)
- **ICEBERG plus ModiFinder** (Coley group, bioRxiv 2025, "Neural Spectral Prediction for Structure Elucidation"):
  - Method: ICEBERG-predicted fragments replace combinatorial fragmentation, with intensity weighting when several substructures share one m/z. Peaks shifted by +O are matched, peaks above m/z 200 are ignored, and atoms scoring >0.8 are proposed.
  - Evaluation: only a *Withania somnifera* pathway case study (6 intermediates against their precursors). Sites were narrowed to 3-8 candidates per case with "perfect recall".
  - No top-1 number and no pair benchmark.
  - ICEBERG code: github.com/coleygroup/ms-pred.
  
  — [bioRxiv 2025.05.28.656653](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1.full)
- **Same paper, retrieval among isomers.** ICEBERG top-1 [M+H]+ retrieval on NIST20 rose from 25.1% to 40.0% (random split) and from 22.9% to 33.5% (scaffold split), with about 92% in the top 10. In case studies it ranked the true structure first among PubChem isomers:
  - hercynine among 8,413 candidates
  - GABA-Arg among 61
  - carbendazim among 4,790
  
  — [bioRxiv 2025.05.28.656653](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1.full)

### Inferences
- ModiFinder's best variant needs "helper" spectra, meaning other measured single-site analogs of the same known compound. For Class 3 we have at most library or train spectra of analogs, so MF-N (about 0.60) is the realistic version.
- ModiFinder ranks *atoms on the known structure*. It does not rank our candidate SMILES, but it maps directly onto them: each derived candidate gets the score of the atom where the edit was applied. That makes it a cheap re-ranker for our ~70 positional isomers. It needs a measured MS/MS of the anchor at a comparable collision energy and adduct, which in our setting exists only for train or library anchors.
- The evidence that CFM-ID cannot separate regio-isomers is a warning that forward-spectrum simulation with a weak model will not break the ~70-isomer ties. ICEBERG-class models are better but were shown on only a few cases.
- With 10 adducts and several collision energies on timsTOF, the multispectrum result suggests that merging spectra helps the top-1 site (Is-Max) even if it does not help average distance.

### Gaps
- No paper reports exact-structure top-1 for "anchor + site localization + edit" on truly novel compounds. ModiFinder metrics are site-level only.
- Absolute Is-Max (top-1 site) numbers for ModiFinder were not found in the main text; they are in SI Figure SI-2, which was not read.
- The UC Riverside dissertation describing the multi-collision-energy and adduct extension (escholarship 57j8j38k) could not be fetched.

## Q2. Analog search tools and their structure-proposal capabilities

### Takeaway
Most tools (MS2Query, SNAP-MS, NAP, MolNetEnhancer, MS2LDA) *retrieve or classify* analogs or families and do not propose exact new structures. The tools that do propose structures are the following:
- BAM: RetroRules applied to a spectral anchor, then ranked by a site-of-metabolism GNN.
- MetDNA2/3: reaction-pair network propagation.
- MADGEN: scaffold-conditioned generation.
- AIMe/MS2KOSMOSMapper: combinatorial building blocks scored by spectrum prediction.

BAM is the closest published analog of our derivation experiment. It reaches the exact structure in 24.2% of anchor-suspect cases with single-step rules, and 37.7% when the anchor is very similar (Tanimoto >0.9).

### Cited Findings
- **BAM** (Martin, Bittremieux, Hassoun; Anal. Chem. 2025, doi 10.1021/acs.analchem.4c01565):
  - Rules: 351,704 RetroRules rules (84,614 reactant-product pairs) processed with PROXIMAL2 gave 42,307 unique rules. 17,254 (about 41%) matched by precursor mass difference at unit resolution.
  - Benchmark: anchor-suspect pairs from a global molecular network of 521M spectra in 1,335 public projects, with edges at modified cosine >0.8. This gave 30,184 structurally unique annotated pairs, or 60,368 directed pairs.
  - Candidates: 17,271 queries produced at least one derivative, averaging 3.65 ± 4.29 unique derivatives.
  - Exact-structure recall: 24.2% (4,171 correct), rising to 37.7% when anchor-suspect Tanimoto is >0.9.
  - Ranking: candidates are ranked by GNN-SOM (atom site-of-metabolism likelihood), *not using MS/MS*. The correct structure averaged rank 2.1 and was rank 1 in 57.7% of cases (denominator unclear).
  - In 74.0% of cases the candidate was at least as similar to the suspect as the anchor was.
  - Against SIRIUS on the bioDB subset: SIRIUS was correct for 4,560 queries and BAM for 3,719, mostly non-overlapping. Top-1: BAM 1,478, SIRIUS 2,758.
  - Limits: single step only, single anchor, no MS/MS in scoring.
  - Code: MIT license at github.com/HassounLab/BAM.
  
  — [PMC11841678](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841678/); [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.04.578795.full.pdf)
- **PROXIMAL2** (npj Syst Biol Appl 2024). It extracts reaction-site and type look-up tables from reactant-product pairs without depending on KEGG, handles multi-step reactions and charge tracking, and improves accuracy over PROXIMAL at recovering KEGG products. — [DOAJ record](https://doaj.org/article/12a1fe82d23649e98d1239b6b04e9614)
- **MS2Query** (Nat Commun 2023). MS2Deepscore preselection is followed by random-forest re-ranking. With exact matches removed, at 35% recall the analogs found have average Tanimoto 0.63, against 0.45 for modified cosine. The preprint reported 0.67. It returns analogs, not modified structures. — [PMC10060387](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10060387/)
- **MADGEN** (ICLR 2025): Murcko-scaffold retrieval followed by scaffold-conditioned generation. Scaffold retrieval accuracy is 57.8% (NIST23), 37.9% (CANOPUS) and 34.8% (MassSpecGym). Exact top-1/top-10:

  | Dataset | Oracle scaffold | Predicted scaffold |
  |---|---|---|
  | NIST23 | 49.0% / 65.5% | 10.3% / 14.5% |
  | CANOPUS | 8.9% / 14.7% | 1.0% / 1.0% |
  | MassSpecGym | 18.8% / 38.6% | 0.8% / 1.6% |

  Code: HassounLab/MADGEN. — [arXiv 2501.01950](https://arxiv.org/html/2501.01950v1)
- **MetDNA2 (KGMN).** A knowledge-based metabolic reaction network including in silico reactions, combined with an MS2 similarity network and a peak-correlation network. Known-metabolite accuracy is above 95%. It annotates about 100-300 putative unknowns per dataset, of which more than 80% are "corroborated" by in silico MS/MS tools. That is agreement between tools, not validated accuracy. Only 5 were confirmed with standards. MetDNA3 reports more than 12,000 putative annotations. — [PMC9636193](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9636193/); [GitHub MetDNA2](https://github.com/ZhuMetLab/MetDNA2)
- **The generator decides correctness.** The MetDNA2 authors state that "the accuracy of chemical structures of unknowns is largely dependent on the in silico biotransformation algorithms" (MINE, BioTransformer). — [Nat Commun 2022](https://www.nature.com/articles/s41467-022-34537-6)
- **NetID** (Nat Methods 2021). Integer-linear-programming global annotation of a mass-difference network (MS1 differences plus MS2 similarity), with a target-decoy FDR. It discovered 5 previously unrecognized metabolites (thiamine derivatives, N-glucosyl-taurine). Accuracy numbers were not retrieved. — [PMC8733904](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733904)
- **BioTransformer / CFM-ID.** BioTransformer links predicted metabolites to CFM-ID or MetFrag scoring; for example, it correctly identified 39 reported epicatechin metabolites. CFM-ID 4.0 is correct at top-1 for 48.1% (positive mode) with an HMDB candidate list, but only about 7.0% with a PubChem candidate list. — [BioTransformer J Cheminf 2019](https://link.springer.com/article/10.1186/s13321-018-0324-5); [CFM-ID 4.0 PMC9252813](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9252813/)
- **AIMe / MS2KOSMOSMapper** (bioRxiv 2026-08). It retrieves "molecular neighborhoods" that share fragment formulas, combinatorially assembles candidates from building blocks (6 and 18 candidates for two mouse unknowns), and scores them by predicted MS2. Two macrocyclic polyamines were confirmed by synthesis. It annotated or found likely analogs for about a third of previously unannotated GNPS clusters. CASMI isomer retrieval against all PubChem isomers: top-1 35.6%, top-10 64.4%, top-50 79.8%. Code availability was not confirmed. — [bioRxiv 2026.08.05.743095](https://www.biorxiv.org/content/10.64898/2026.08.05.743095v1.full)
- **SNAP-MS** assigns compound *families* to molecular-network subnetworks without reference spectra. It does not propose exact structures. — [Nat Commun 2023, PMC9852437](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9852437/)
- **NAP** re-ranks in silico candidate lists using network topology and neighbor structural similarity. It runs on GNPS. — [PLOS Comput Biol 2018, PMC5927460](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5927460/)
- **MFSA** (Sci Adv 2025): modular fragmentation-based structure assembly for daphnane diterpenoids. It beat SIRIUS, MS-FINDER and MetFrag at top-1 on an in-house library and uses retention-time patterns to separate positional isomers. It is class-specific. — [Science Advances](https://www.science.org/doi/10.1126/sciadv.adw4693)

### Inferences
- BAM's 24.2% (or 37.7% when Tanimoto >0.9) comes from network pairs at cosine >0.8, which are mostly near-siblings from the same libraries. That sits between our "same-source siblings" ceiling (53%) and our "different source" result (6-11%), which is consistent with our numbers. A much larger rule vocabulary (42k RetroRules rules against our 61 edits) yields only 3.65 candidates per query on average. That suggests rules filtered by mass difference keep candidate lists short, unlike our "all positions" enumeration that produces about 70 isomers.
- BAM's GNN-SOM ranking (rank 1 in about 58%) is a *biochemical site prior* that does not use MS/MS. It is a direct candidate for our positional-isomer ranking problem, and it could be combined with a ModiFinder-type shifted-peak score.
- MADGEN shows that the bottleneck is retrieving the right core (scaffold), not elaborating it. Oracle-scaffold accuracy (18.8% top-1 on MassSpecGym) collapses to 0.8% with predicted scaffolds. This mirrors our 53% vs 6-11%.

### Gaps
- No published top-1 number for NAP or MolNetEnhancer was retrieved.
- Not researched in this pass: MolDiscovery, COSMIC, ZODIAC, MINEs and DeepMet (these appear to be general retrieval/confidence tools, not analog-plus-edit tools).
- No head-to-head comparison of MINE vs BioTransformer candidate sets was found.

## Q3. Most common edits between natural-product siblings; data-driven edit vocabularies

### Takeaway
No published statistic of mass differences or edit frequencies computed from COCONUT/LOTUS sibling pairs was found. The closest data-driven vocabularies are RetroRules (reaction-mined, processed by PROXIMAL2 into 42,307 rules in BAM) and the mass differences observed in large molecular networks.

### Cited Findings
- **Rule coverage in BAM.** At unit resolution, 60,320 of 60,368 network anchor-suspect pairs matched at least one RetroRules rule by mass difference. Only 48 were unexplained, attributed to unknown biotransformations or non-biochemical relationships. Mass-difference matching is very permissive, so this is not structural coverage: actual exact recall was 24.2%. — [PMC11841678](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841678/)
- **Where to compute the statistics ourselves.**
  - LOTUS: more than 750,000 referenced structure-organism pairs over more than 290,000 unique structures — [eLife LOTUS](https://elifesciences.org/articles/70780)
  - COCONUT 2.0 ships a CSV with formulae and monoisotopic masses from 63 sources — [NAR 2025](https://academic.oup.com/nar/article/53/D1/D634/7908792)
- **Applicability of in silico rules.** The MetDNA2 authors note that in silico rules determine the correctness of unknown structures. — [Nat Commun 2022](https://www.nature.com/articles/s41467-022-34537-6)

### Inferences
- Learning an edit vocabulary from same-genus or same-organism LOTUS pairs is feasible and unpublished. The method: maximum-common-substructure diffs between structures co-occurring in the same taxon, then counting edit types and sites. It would give both an edit prior and a *site prior*: which atom types carry OH, glycoside or prenyl in a given scaffold class. This is a possible differentiator.
- Our 61 hand-written edits likely miss rarer but taxon-specific edits, such as specific acyl groups or sugar types. Equally, "all positions" ignores the strong site regularity of biosynthesis, for example glycosylation at phenolic or 3-OH positions.

### Gaps
- No paper quantifies the top-k edit frequencies between NP siblings in COCONUT or LOTUS. This needs our own computation.

## Q4. Reported exact-structure success rates for truly novel compounds using analog+edit

### Takeaway
Only BAM gives a large-scale exact-structure rate (24.2% recall, 37.7% when Tanimoto >0.9, single step, library-known pairs). MADGEN gives the oracle-vs-predicted core contrast. All other "novel compound" successes are case studies with a few structures validated by standards or synthesis. No benchmark of truly novel (not-in-any-database) compounds exists for analog+edit routes.

### Cited Findings
- **BAM:** 24.2% exact-structure recall, 37.7% at anchor Tanimoto >0.9, and correct structure at rank 1 in 57.7% of hits. Its pairs are library-annotated, so "novel" is simulated by holding out the suspect. — [PMC11841678](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841678/)
- **MADGEN:** with an oracle scaffold, top-1 is 18.8% on MassSpecGym and 49.0% on NIST23; with a predicted scaffold, 0.8% and 10.3%. — [arXiv 2501.01950](https://arxiv.org/html/2501.01950v1)
- **MetDNA2:** only 5 unknowns confirmed with standards. — [PMC9636193](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9636193/)
- **NetID:** 5 new metabolites validated. — [PMC8733904](https://pmc.ncbi.nlm.nih.gov/articles/PMC8733904)
- **AIMe:** 2 synthesized confirmations. — [bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.08.05.743095v1.full)
- **ICEBERG+ModiFinder:** site recall on 6 pathway intermediates. — [bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1.full)
- **Enumeration explosion.** MSNovelist notes that exhaustive structure enumeration "fails in practice" because of combinatorial explosion even for simple formulas. — [Nat Methods 2022](https://www.nature.com/articles/s41592-022-01486-3)

### Inferences
- Our 6-11% different-source reach is in line with the literature. Nobody reports much better without near-sibling anchors. The public Kaggle observation that derivation added nothing is consistent with BAM's top-1 being well below SIRIUS's (1,478 vs 2,758).
- To push beyond 6-11%, the levers suggested by the evidence are:
  1. Better anchors. Retrieval is the bottleneck (MADGEN, BAM at Tanimoto >0.9). Use anchors from the *test set itself* or train spectra, as a molecular network across test spectra, so that siblings measured in the same study serve as anchors and helpers.
  2. A taxon-learned edit vocabulary instead of hand edits.
  3. Multi-step edits only when guided by site priors.

### Gaps
- No study on held-out "not in PubChem/COCONUT" NP compounds measures analog+edit exact top-k. This is our own measurement niche.

## Q5. How positional isomers were ranked

### Takeaway
Four families appear in the literature:
1. Shifted-peak site localization (ModiFinder).
2. Forward spectrum simulation (CFM-ID was useless, worse than random; ICEBERG and AIMe are much better but validated only on few cases or on generic isomer retrieval).
3. Biochemical site-of-metabolism priors (BAM's GNN-SOM, rank 1 in about 58% of hits without any MS/MS).
4. Orthogonal data (retention-time patterns in MFSA; CCS cut candidates by 74% in another study).

The literature suggests combining a site prior with a shifted-peak score. That combination has not been published.

### Cited Findings
- **CFM-ID regio-isomer simulation** gave near-identical spectra and a uniform likelihood, worse than random. — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1)
- **ModiFinder MF-R** scores 0.625 against about 0.44 for random, outperforming random on about 80% of pairs. With multispectrum merging, Is-Max improves up to 60-75%. — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849v1); [PMC12227169](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227169)
- **ICEBERG** highlights +O sites (3-8 candidate atoms) and "has sufficient structural sensitivity to distinguish between subtly different isomers" in case studies. — [bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1.full)
- **GNN-SOM site prior in BAM:** correct structure average rank 2.1, rank 1 in 57.7%, among about 3.65 candidates. — [PMC11841678](https://pmc.ncbi.nlm.nih.gov/articles/PMC11841678/)
- **AIMe** against all PubChem isomers on CASMI: top-1 35.6%, top-10 64.4%. — [bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.08.05.743095v1.full)
- **MFSA** uses retention-time patterns to separate positional isomers of daphnane diterpenoids. — [Sci Adv 2025](https://www.science.org/doi/10.1126/sciadv.adw4693)
- **CCS matching** cut the average candidate count from 553 to 144 (74%) and improved ranks when combined with CFM-ID, MetFrag or MS-FINDER. — [Nat Commun 2020 CCS atlas](https://www.nature.com/articles/s41467-020-18171-8)

### Inferences
- For our ~70 near-identical positional isomers, a practical ranking stack is:
  - (a) A ModiFinder-style score using the anchor's *measured* spectrum when it is in train. The edit-site atom gets weight from the shifted peaks, merged across the 10 adducts and collision energies.
  - (b) A biosynthetic or site-of-metabolism prior, learned either from GNN-SOM/BAM or, better, from LOTUS taxon pairs: given scaffold plus edit, which atom.
  - (c) The ICEBERG forward-spectrum score, which we may already have in the ranker.
  
  The collision cross section (CCS) from timsTOF ion mobility, if it is in the data, is an orthogonal isomer filter.
- Expected payoff is bounded. Even a perfect isomer ranker cannot exceed the 6-11% reach in the realistic case. Reach (anchor retrieval plus edit vocabulary) is the larger lever.

### Gaps
- No published accuracy for combining site priors with shifted-peak scores.
- No positional-isomer ranking benchmark specific to natural products, beyond class-specific MFSA, was found.
