# De novo molecular structure generation from MS/MS: comparative survey (as of 2026-10-18)

Scope note: all numbers are exact 2D-structure match (InChIKey first block) unless stated. "Known formula" = ground-truth formula given to the model (the MassSpecGym "bonus chemical formulae" setting); "predicted formula" = formula inferred (e.g., MIST-CF). Most published numbers are known-formula. MassSpecGym (MSG) uses an MCES-based scaffold-disjoint split (no train molecule within MCES < 10 of any test molecule), so MSG is the "novel compounds" benchmark; NPLIB1 (CANOPUS/GNPS natural products) is the natural-product benchmark but is NOT scaffold-disjoint in the same strict way. Several numbers below come from comparison tables in later papers (secondary sources); this is noted where it applies.

## Q1. Method-by-method comparison: accuracy, setting, availability, compute

### Takeaway
As of October 2026 the field went from ~2-4% top-10 on MSG (DiffMS, early 2025) to 22-29% top-10 (FRIGID, MS-GPT, mid-2026), almost entirely through one recipe: MIST spectrum-to-fingerprint encoder + a decoder pretrained on 100M-1B unlabeled molecules, with the true formula given. Nobody reports evaluation on truly novel natural products from a different instrument, and the fingerprint encoder (MIST) is the bottleneck everyone names.

### Cited Findings

**Master table: known-formula setting, from MS-GPT Table 1 (secondary source for every row except MS-GPT; the MIST+MolForge row uses FRIGID's corrected reproduction)** — [MS-GPT arXiv 2607.23607](https://arxiv.org/html/2607.23607)

| Model | MSG top-1 | MSG top-10 | NPLIB1 top-1 | NPLIB1 top-10 |
|---|---|---|---|---|
| Spec2Mol | 0.00 | 0.00 | 0.00 | 0.00 |
| MIST+MSNovelist | 0.00 | 0.00 | 5.40 | 11.04 |
| MIST+Neuraldecipher | 0.00 | 0.00 | 2.32 | 6.11 |
| MS-BART | 1.07 | 1.11 | 7.45 | 10.99 |
| MADGEN (predicted scaffold) | 1.31 | 1.54 | 2.10 | 2.39 |
| DiffMS | 2.30 | 4.25 | 8.34 | 15.44 |
| MSAnchor | 2.68 | 4.67 | 8.51 | 16.90 |
| MBGen | 7.58 | 12.54 | 12.20 | 22.29 |
| MIST+MolForge (corrected) | 10.73 | 14.48 | 2.24 | 5.11 |
| FRIGID | 18.29 | 22.00 | 25.03 | 33.37 |
| MS-GPT | 23.91 | 28.65 | 29.76 | 41.07 |

- MS-GPT notes that MCES values are computed with inconsistent evaluator configurations across papers and are not directly comparable — [MS-GPT](https://arxiv.org/html/2607.23607)

**Per method (chronological)**

- **MSNovelist** (Stravs et al., Nature Methods 2022): CSI:FingerID fingerprint + formula-conditioned LSTM SMILES decoder. Reported 25% correct at rank 1 and 45% retrieved overall on a GNPS evaluation set, with known formula — [ETH research collection / search summary](https://www.research-collection.ethz.ch/items/65441cd8-1196-4bbf-8e48-02c92926b2cf). A 2026 review says these figures are "likely inflated by leakage" on the original GNPS splits — [Schneider et al., Molecules 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/). Re-evaluated as MIST+MSNovelist: 0% on MSG, 5.4/11.0% on NPLIB1 — [MS-GPT](https://arxiv.org/html/2607.23607).
- **Spec2Mol**: 0% top-1 and top-10 on both MSG and NPLIB1 in modern re-evaluations — [MS-GPT](https://arxiv.org/html/2607.23607); [MARLIN](https://arxiv.org/html/2607.04774).
- **MS2Mol (Enveda, ChemRxiv 2023)**: seq2seq transformer. On EnvedaDark (226 natural products not in major databases), 21% of structures reached a "close match" threshold and 62% "meaningful similarity". Both beat the closest database match. A confidence scorer raised this to 63% / 98% on the 10% most confident predictions. These are similarity thresholds, NOT exact-match — [ChemRxiv](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc). The review says the oracle formula raised close-match accuracy "by several percentage points" — [Schneider et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/). No public repo found (github enveda/ms2mol returns 404) — own check via GitHub API.
- **MADGEN** (ICLR 2025): contrastive scaffold retrieval, then scaffold-conditioned generation. Top-10 on MSG is 12.4% with the oracle scaffold but only 1.54% with the predicted scaffold — [Schneider et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/); [MADGEN ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/369b98cf81d9ee544f64f1784049e44f-Abstract-Conference.html).
- **DiffMS** (Bohde et al., Coley group, ICML 2025, arXiv 2502.09571): MIST formula-transformer encoder + discrete graph diffusion, decoder pretrained on ~2.8M structures (DSSTox, HMDB, COCONUT, MOSES). MSG top-1 2.30%, top-10 4.25% (oracle formula) vs 4.1% top-10 (MIST-CF predicted formula). NPLIB1 top-1 8.34% — [Schneider et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/); dataset composition per [Neo et al.](https://arxiv.org/html/2508.04180). 131.2 s per spectrum on an RTX 6000 Ada — [FRIGID](https://arxiv.org/html/2604.16648). Code: github.com/coleygroup/DiffMS, MIT license (GitHub API). MIST weights on Zenodo 15122968 — [Neo et al.](https://arxiv.org/html/2508.04180).
- **MIST + MolForge** (Neo et al., arXiv 2508.04180, Aug 2025, AI4Mat-NeurIPS 2025 workshop): MIST fingerprint, binarized with a prior-adjusted threshold of 0.172, then the MolForge fingerprint-to-SMILES decoder trained on ~2.8M compounds. Originally reported 30.97% top-1 / 40.04% top-10 on MSG with known formula (MIST uses peak subformula annotations). Oracle fingerprint: 46.00% / 59.28%. Trained on MSG's ~17k compounds only: 0% — [Neo et al.](https://arxiv.org/html/2508.04180). **Caveat:** FRIGID found a batched-inference padding bug in MIST that inflated this baseline; the corrected numbers are 10.73% / 14.48% on MSG — [FRIGID](https://arxiv.org/html/2604.16648); [MS-GPT](https://arxiv.org/html/2607.23607). Training took ~3 days on one A40. Code: MIST (MIT), MolForge (no license asserted) — [Neo et al.](https://arxiv.org/html/2508.04180); GitHub API.
- **MS-BART** (NeurIPS 2025, arXiv 2510.20615): MIST fingerprints and SELFIES in a shared vocabulary; pretrain, finetune, then align. Reported ~10x faster than diffusion. MSG 1.07/1.11%, NPLIB1 7.45/10.99% — [arXiv](https://arxiv.org/pdf/2510.20615); [MS-GPT table](https://arxiv.org/html/2607.23607). Code: github.com/OpenDFM/MS-BART (license not verified).
- **Test-time-tuned LM** (Mismetti, Alberts, Krause, Graziani; arXiv 2510.23746, Oct 2025, v2 Jan 2026): ~150M-parameter end-to-end spectrum+formula to SMILES transformer. Pretrained on ~4M simulated spectra (CFM-ID 4.0, ICEBERG, SCARF; **[M+H]+ only**) for 789k SMILES. At test time it clusters predicted test fingerprints, retrieves similar labeled training spectra, and takes gradient steps on them. MSG: zero-shot 1.89/4.39%, fine-tuned 1.13/2.93%, TTT 3.16/6.07%. NPLIB1: TTT 12.88/31.32%, and 17.28/31.74% with MSG added to the pool. Fine-tuning hurts on the scaffold-split MSG while TTT helps. Gains shrink when the pool has no structurally relevant spectra. Formula is an input; GT vs predicted is not stated. Code is MIT at rxn4chemistry/MultimodalAnalytical (ttt-msms branch); weights not mentioned — [arXiv HTML](https://arxiv.org/html/2510.23746).
- **MSAnchor** (AAAI 2026): anchor-extended scaffold representation + diffusion completion. MSG 2.68/4.67%, NPLIB1 8.51/16.90% — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37064); numbers from [MS-GPT table](https://arxiv.org/html/2607.23607).
- **MBGen** (arXiv 2602.01643, Feb 2026, AAAI): many-body attention graph diffusion. MSG 7.58/12.54%, NPLIB1 12.20/22.29% — [arXiv](https://arxiv.org/html/2602.01643v1); [MS-GPT table](https://arxiv.org/html/2607.23607). Code: github.com/biomed-AI/MBGen (no license, last push Nov 2025; GitHub API).
- **FOAM** (Manjrekar, Wang, Goldman, Fromer, Coley; arXiv 2602.07709, Feb 2026): formula-constrained graph genetic algorithm scored by the ICEBERG forward simulator, **seeded with PubChem formula-matches** (true structure excluded). On NIST'20 it reaches 11% top-1 and 31% top-10, and meets the true structure during search in 68% of cases. On MSG, FOAM seeded with DiffMS + PubChem gets 1.50% top-1 / 10.28% top-10, vs DiffMS 2.30/4.25. Formula is known. Code: github.com/coleygroup/foam — [arXiv HTML](https://arxiv.org/html/2602.07709).
- **MSFlow** (Mqawass, Le, Theis, Clevert; arXiv 2602.19912, Feb 2026): claimed "up to 45%" accuracy. **v2 withdrawn on 12 Mar 2026 for "potential data leakage"**, so the result is unverified — [arXiv](https://arxiv.org/abs/2602.19912).
- **FlowMS** (Nie & Gao, arXiv 2603.18397, Mar 2026): discrete flow matching with a formula constraint, MIST-style encoder. NPLIB1 top-1 9.15% (+9.7% relative over DiffMS). No MSG exact-match on the abstract page. No code link — [arXiv](https://arxiv.org/abs/2603.18397).
- **FRIGID** (Bohde et al., Coley group, ICML 2026, arXiv 2604.16648): MIST fingerprint (binarized at 0.187) + formula, decoded by a SAFE diffusion LM pretrained on up to 1B structures (SAFE-GPT corpus; 2,777 GPU-h for the 1B model). It adds ICEBERG-guided remask/refine at inference. Known formula: MSG 18.29/22.00% (base 16.09/18.19%), NPLIB1 25.03/33.37% (base 19.80/24.41%). With the top-5 MIST-CF formulas: MSG 14.28/17.43%, NPLIB1 21.79/30.14%. Speed: FRIGID-base 6.58 s/spectrum, full FRIGID 86.49 s/spectrum on an RTX 6000 Ada. Accuracy scales log-linearly with refinement compute — [arXiv HTML](https://arxiv.org/html/2604.16648); [ICML](https://proceedings.mlr.press/v306/bohde26a.html). Code: github.com/coleygroup/FRIGID (no license file per GitHub API).
- **CoRe-Gen** (Liu et al., HKU; arXiv 2605.12980, May 2026, v2 Sep 2026): synthetic-spectrum pretraining of the fingerprint stage, frequency-aware fingerprint corruption during training, and a differentiable soft-fingerprint bridge for joint finetuning. NPLIB1 21.49/35.42%, MSG 20.02/22.45% ("encoder-aligned evaluation"). Formula setting not stated. No code — [arXiv](https://arxiv.org/abs/2605.12980).
- **MARLIN** (Che, Du, Xu; arXiv 2607.04774, Jul 2026): **no ground-truth formula.** Self-supervised encoder (DreaMS or MIST) predicts a fingerprint; a block-diffusion LM generates under a precursor-mass-shell constraint with ppm acceptance. NPLIB1 without formula: MARLIN(MIST) 19.18/26.65%, MARLIN(DreaMS) 16.94/23.54%, FRIGID without formula 13.95/23.29%. Top-1 has the right formula in 76.7% of all spectra (DreaMS), vs 82.3% for MIST-CF. 34.1 s/spectrum on an L40S (384 decodes), vs 55.8 s for FRIGID's decoder. Not evaluated on MSG. Code "upon publication" — [arXiv HTML](https://arxiv.org/html/2607.04774).
- **MS-GPT** (Zhao et al., SJTU; arXiv 2607.23607, Jul 2026): SAFE-GPT-derived molecule LM pretrained conditionally (fingerprint + formula) on ~100M molecules. The MIST fingerprint posterior becomes a band of calibrated queries (M=20 groups × N=5 samples, pool B=100), ranked by generation-frequency consensus. A per-benchmark LoRA is trained on the benchmark's train pairs using FRIGID's dataset-specific MIST checkpoints. Known formula: MSG 23.91/28.65%, NPLIB1 29.76/41.07% (current SOTA). 0.93 s/spectrum at B=100 and 9-16 s at B=1500 on an RTX 6000 Ada. Code + checkpoints: github.com/VIKI623/MS-GPT, Apache-2.0 per GitHub API — [arXiv HTML](https://arxiv.org/html/2607.23607).
- **MassSpecGym leaderboard** (massspecgym.onrender.com) returned HTTP 503. The repo is MIT and points to the leaderboard and a `results` folder — [GitHub](https://github.com/pluskal-lab/MassSpecGym).

### Inferences
- The SOTA family (MolForge, FRIGID, MS-GPT, MARLIN, CoRe-Gen) shares the same MIST encoder, usually FRIGID's per-benchmark checkpoints. Their gains come from the decoder side, so all inherit MIST's domain sensitivity.
- Pre-2026 papers' self-reported numbers are unreliable (MSNovelist leakage, the MolForge padding bug, MSFlow withdrawn). Prefer the re-evaluated tables in FRIGID and MS-GPT.

### Gaps
- MADGEN, MS-BART, MBGen and FRIGID code licenses were not verified (FRIGID and MBGen repos show no license via the GitHub API, which legally means "all rights reserved" unless stated elsewhere).
- Live MSG leaderboard contents could not be retrieved (site down).
- MS-GPT runtime on T4/P100 is not reported. MS-GPT and CoRe-Gen predicted-formula numbers are not reported.

## Q2. Which methods reach non-trivial exact top-10 WITHOUT the true formula? Best realistic number

### Takeaway
Only three methods report formula-free exact match. FRIGID with the top-5 MIST-CF formulas gets 17.4% top-10 on MSG and 30.1% on NPLIB1. MARLIN (no formula at all) gets 26.7% top-10 on NPLIB1. DiffMS with a predicted formula is 4.1% on MSG. The best realistic figure on scaffold-novel MSG without a formula is therefore ~14% top-1 / ~17% top-10 (FRIGID). On natural products (NPLIB1, in-domain instrument mix) it is ~19-22% top-1 / ~27-30% top-10.

### Cited Findings
- FRIGID known → unknown formula (top-5 MIST-CF, same budget): MSG top-10 22.00 → 17.43%, NPLIB1 33.37 → 30.14% — [FRIGID A.4.1](https://arxiv.org/html/2604.16648)
- MARLIN, no formula, NPLIB1: 19.18% top-1 / 26.65% top-10 (MIST encoder) — [MARLIN](https://arxiv.org/html/2607.04774)
- DiffMS on MSG: top-10 4.1% (MIST-CF formula) vs 4.25% (oracle formula); the review concludes formula prediction is "becoming a less critical error source" — [Schneider et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/)
- MARLIN reports FRIGID run without the formula recovers the right formula at top-1 in only 32.6% of NPLIB1 spectra — [MARLIN](https://arxiv.org/html/2607.04774)

### Inferences
- The formula costs roughly 3-5 absolute points of top-10 for FRIGID. Formula errors are a secondary loss; the fingerprint is the main one.
- MSG and NPLIB1 come mostly from Orbitrap/QTOF public libraries. CASMI 2026 timsTOF natural products not in PubChem/COCONUT are harder than both, so expect well below these numbers.

### Gaps
- No formula-free numbers on MSG for MARLIN or MS-GPT.
- No published method reports results on a timsTOF / Bruker test set or on compounds absent from PubChem/COCONUT.

## Q3. What causes failures on novel scaffolds?

### Takeaway
Consistent across papers: (1) spectrum-to-fingerprint error is the binding constraint, and accuracy is ~0% when the predicted fingerprint is far from the truth; (2) isomer ambiguity the spectrum cannot resolve; (3) formula error is minor; (4) retrieved-scaffold or seed relevance dominates for scaffold- and analog-conditioned methods; (5) forward-simulator decoys for refinement and search methods. The decoder's pull toward known chemistry is rarely measured directly.

### Cited Findings
- FRIGID: on NPLIB1, top-1 is **0.0% when the MIST fingerprint Tanimoto to the truth is < 0.25**, and 6.09% at 0.25-0.5. On MSG: 0.2% and 3.00% — [FRIGID Table 9](https://arxiv.org/html/2604.16648)
- Neo et al.: oracle fingerprint gives 46/59% top-1/top-10 vs 31/40% predicted (pre-bug-fix numbers). The main bottleneck is MIST's fingerprint prediction. Removing peak formula annotations drops MIST fingerprint Tanimoto from 0.731 to 0.627 — [Neo et al.](https://arxiv.org/html/2508.04180)
- MARLIN calls encoder fingerprint quality "the binding constraint". Near-misses are isomers differing in lactone position, ring regiochemistry, double-bond position or residue order. Top-1 falls to 6.7-11.4% for molecules ≥ 500 Da — [MARLIN](https://arxiv.org/html/2607.04774)
- MS-GPT: accuracy rises from low- to high-posterior-fidelity bins and the low-fidelity bin "remains difficult". The LoRA exists to correct "domain-specific posterior bias" — [MS-GPT](https://arxiv.org/html/2607.23607)
- CoRe-Gen: predicted fingerprints carry structured errors that propagate into generation — [CoRe-Gen](https://arxiv.org/abs/2605.12980)
- FRIGID: direct spectrum conditioning (no fingerprint) underperforms the two-stage pipeline, especially on MSG. Refinement can turn a correct top-1 into a decoy — [FRIGID](https://arxiv.org/html/2604.16648)
- Review: decoupled pipelines set an "impassable performance ceiling" through fingerprint or formula errors. Scaffold retrieval is "a primary limiting factor" for scaffold-conditioned models. Isomeric ambiguity is now the main challenge. Training on synthetic spectra leaves a sim-to-real gap. Cross-instrument generalization is poor — [Schneider et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/)
- Test-time-tuned LM: plain fine-tuning hurts on scaffold-split MSG, and TTT gains vanish when no structurally relevant labeled spectra exist — [arXiv 2510.23746](https://arxiv.org/html/2510.23746)
- FOAM: decoys outscoring the truth appear in 95.2% of searches. Top-10 success is 53.4% when the simulator's accuracy on the true molecule is ≥ 0.8. With the nearest seed at Tanimoto 0.4-0.6, top-10 is 31.5% vs 8.1% at 0.2-0.4 — [FOAM](https://arxiv.org/html/2602.07709)
- Internal project evidence (from the task brief, not a web source): FRIGID got 0/97 top-25 hits on held-out Enveda natural products. MIST fingerprint quality was 0.248 on Enveda data vs 0.527 on the MSG test.

### Inferences
- **Our FRIGID 0/97 is exactly what FRIGID's own Table 9 predicts.** At a mean MIST fingerprint Tanimoto of ~0.25, FRIGID's top-1 is ~0-6% even in-domain. Any decoder that sits on MIST (MolForge, MS-GPT, MARLIN-MIST, CoRe-Gen) will fail the same way on our data unless the encoder is fixed. Swapping decoders without fixing the encoder for timsTOF is unlikely to help.
- The levers worth testing are therefore on the encoder and domain side: retrain or LoRA the fingerprint encoder on the Enveda train set (MS-GPT's LoRA and the TTT method both adapt to the target domain), or switch to an encoder robust to the instrument (MARLIN-DreaMS is only slightly worse than MIST on NPLIB1).

### Gaps
- No paper quantifies "decoder bias toward known chemistry" directly, e.g., the fraction of generated molecules that are in PubChem.
- No paper measures accuracy versus distance to the training set on natural products from a different instrument.

## Q4. Combining generation with retrieval (confidence gating, analog- or scaffold-conditioned generation)

### Takeaway
There is no published "generate only when retrieval confidence is low" system. The closest evidence: MADGEN (retrieved scaffold, then generate: works only with the oracle scaffold), FOAM (a GA seeded with PubChem analogs, scored by ICEBERG: 10.3% top-10 on MSG combined with DiffMS, strongly dependent on seed similarity), test-time tuning (retrieves similar labeled spectra to adapt the model), and MS2Mol's confidence scorer (a selective-prediction precedent).

### Cited Findings
- MADGEN on MSG: 12.4% top-10 with the oracle scaffold vs 1.54% with the predicted scaffold — [Schneider et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12985711/)
- FOAM seeds the GA with PubChem formula-matches, and the search can leave the seed scaffold (e.g., reaching a new angular furanocoumarin scaffold). Seed similarity 0.4-0.6 → 31.5% top-10 vs 8.1% at 0.2-0.4 (NIST'20). Adding DiffMS seeds lowered top-1 because of decoys — [FOAM](https://arxiv.org/html/2602.07709)
- TTT retrieves labeled train spectra nearest to clustered test fingerprints and fine-tunes on them per cluster. NPLIB1 top-1 rises from 3.84% (zero-shot) to 12.21% — [arXiv 2510.23746](https://arxiv.org/html/2510.23746)
- MS2Mol's confidence scorer: close-match rises from 21% to 63% on the 10% most confident predictions — [ChemRxiv](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc)
- FRIGID and ICEBERG refinement applied to DiffMS outputs raised NPLIB1 top-1 from 8.34% to 13.33%, at 1,423 s per sample — [FRIGID](https://arxiv.org/html/2604.16648)

### Inferences
- For CASMI, an analog-seeded edit/search (FOAM-style: start from our top retrieval hits, mutate within formula, score with ICEBERG/GLACIER, which the pipeline already uses) fits better than pure de novo. Class 3 molecules are likely close analogs of known natural products, and FOAM shows success depends on seed similarity, which our retrieval already provides.
- Gate it: append generated candidates at the low ranks (e.g., positions 15-25) or only when the top retrieval score is low, so Class 1/2 hits are not displaced.

### Gaps
- No published hybrid retrieve-then-generate system evaluated with an MRR-style metric.
- No evidence on analog-conditioned generation specifically for natural products.

## Q5. Practical runnability offline, ≤9 h on a Kaggle T4/P100, for ~400-1,000 spectra

### Takeaway
Feasible on speed: MS-GPT (0.93 s/spectrum on an RTX 6000 Ada at B=100, Apache-2.0, checkpoints released), FRIGID-base (6.6 s/spectrum), MolForge (beam 10), TTT-LM (150M parameters, MIT). Infeasible: full FRIGID (86 s/spectrum, ~24 h per 1,000 spectra on Ada), DiffMS (131 s), FOAM at full budget. MARLIN has no code. All MIST-based methods also need peak subformula annotation and a formula (MIST-CF) as preprocessing, and MIST checkpoints trained on our domain.

### Cited Findings
- MS-GPT: 0.93 s/spectrum (B=100), 9.35-16.21 s (B=1500), RTX 6000 Ada; Apache-2.0 code + checkpoints — [MS-GPT](https://arxiv.org/html/2607.23607); GitHub API
- FRIGID-base 6.58 s/spectrum; FRIGID 86.49 s/spectrum; DiffMS 131.2 s/spectrum (RTX 6000 Ada) — [FRIGID](https://arxiv.org/html/2604.16648)
- MARLIN 34.1 s/spectrum on an L40S, excluding MIST-CF and subformula assignment; code not released — [MARLIN](https://arxiv.org/html/2607.04774)
- MolForge: beam size 10; training ~3 days on an A40 — [Neo et al.](https://arxiv.org/html/2508.04180)
- TTT-LM: ~150M parameters, MIT code, simulated pretraining is [M+H]+ only — [arXiv 2510.23746](https://arxiv.org/html/2510.23746)
- Data and weights provenance: FRIGID and MS-GPT pretrain on the SAFE-GPT molecule corpus (no spectra). MIST checkpoints are trained per benchmark (NPLIB1 / MSG, public data). FOAM's NIST'20 ICEBERG is trained on commercial NIST, but FOAM also retrains ICEBERG on MSG — [FRIGID](https://arxiv.org/html/2604.16648); [MS-GPT](https://arxiv.org/html/2607.23607); [FOAM](https://arxiv.org/html/2602.07709)

### Inferences
- A T4 is roughly 5-10x slower than an RTX 6000 Ada (estimate, not measured). MS-GPT at B=100 would take ~5-10 s/spectrum, or ~1.5-3 h for 1,000 spectra. FRIGID-base would take ~1-2 h per 1,000. Both fit the 9 h budget alongside retrieval. MS-GPT is the obvious cheap next probe, but given Q3, expect near-zero hits unless the MIST encoder (or its LoRA) is retrained on Enveda timsTOF train data first.
- Rules risk: SAFE-GPT corpus pretraining has public code, and MS-GPT, DiffMS and MIST have public training code, so the "training code must be public" rule looks satisfied. Avoid any NIST-trained ICEBERG checkpoint (use the MSG-trained ICEBERG or our own).

### Gaps
- No measured T4/P100 runtimes for any method.
- Unknown whether MS-GPT's released checkpoints include FRIGID's MIST encoders, or whether those encoders handle non-[M+H]+ adducts (Na+, negative mode). The MIST/FRIGID benchmark setups are largely [M+H]+.
