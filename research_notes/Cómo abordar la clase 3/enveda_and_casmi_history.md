# Enveda's published work on novel ("dark") natural products, and de novo / novel-structure tasks in past CASMI contests

Research date: 2026-10-18. Source types are labelled [peer-reviewed], [preprint], [press/blog], [code repo], [Kaggle forum, local export], [official contest site].
Access limits: chemrxiv.org, ResearchGate, businesswire and the Kaggle competition page all returned 403/404 to automated fetches. So the MS2Mol full text (tables, threshold definitions, methods) could **not** be read. MS2Mol figures below come from the Crossref abstract record and from secondary coverage.

## 1. Enveda's ML work on dark / novel compounds (MS2Mol, EnvedaDark, PRISM, other papers, repos, weights)

### Takeaway
Enveda's only published de novo spectrum-to-structure work is MS2Mol (chemRxiv preprint, June 2023, never peer-reviewed as far as found). It is a BART-style encoder-decoder. Beam search proposes 25 formula+SMILES candidates, which a separate model reranks. On EnvedaDark (226 natural products absent from major databases) it reaches 21% "close match" and 62% "meaningful similarity". Exact matches were "very rare", and no exact-match figure is given in the abstract. No MS2Mol code or weights are public (there is no MS2Mol repo in the enveda GitHub org, and Enveda's Hugging Face org has only krissbert and plant-phenotype). PRISM (2024) is a self-supervised spectral encoder that is also unreleased. The host's own best published de novo model therefore almost never recovered exact structures of novel natural products.

### Cited Findings
- MS2Mol preprint: "MS2Mol: A transformer model for illuminating dark chemical space from mass spectra". DOI 10.26434/chemrxiv-2023-vsmpx; v1 2023-06-20, v2/v3 2023-06-21/22, a v4 exists. Authors: Butler, Frandsen, Lightheart, Bargh, (Taylor), Bollerman, Kerby, West, Voronov, Moon, **Kind**, **Dorrestein**, Allen, Colluru, **Healey**. [preprint] — [Crossref record](https://api.crossref.org/works?query=MS2Mol+transformer+dark+chemical+space); [chemRxiv v4](https://chemrxiv.org/doi/full/10.26434/chemrxiv-2023-vsmpx-v4)
- Abstract: EnvedaDark is "a first-of-its-kind data set for benchmarking identification performance on unknown metabolites" with "experimental mass spectra from 226 natural products not currently found in major databases". MS2Mol predicts "21% of molecular structures to within a close-match accuracy threshold and 62% to within meaningful similarity, both of which are significant improvements over the closest match retrieved using standard database methods". On the top 10% most confident predictions, a confidence scorer raises these to 98% (meaningful) and 63% (close match). — [Crossref abstract](https://api.crossref.org/works?query=MS2Mol+transformer+dark+chemical+space); [chemRxiv](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc)
- Architecture as described by secondary coverage:
  - BART-based encoder-decoder trained end-to-end on spectrum-structure pairs.
  - Peaks are converted to integer fragment tokens and embedded.
  - The output is SMILES with byte-pair encoding.
  - Beam search produces 25 candidate **formula and structure** predictions, so the formula is predicted, not given.
  - Invalid structures are discarded, a smaller model reranks the rest, and a separate confidence model flags reliable outputs.
  - "Close" and "meaningful" labels come from mapping standard similarity metrics to expert chemist annotations.
  - "Very few results were exact matches to the ground truth structure."
  - [press/blog] — [Century of Bio, "Enveda Biosciences: Unlocking Our Planet's Chemistry"](https://centuryofbio.com/p/enveda-biosciences)
- Enveda press release (2023-06-21) presents MS2Mol as a "foundational AI model" and claims "<1% of naturally-occurring metabolites are known to science". [press] — [BioSpace](https://www.biospace.com/enveda-biosciences-unveils-new-ai-algorithm-to-unlock-nature-s-chemical-code); [BusinessWire](https://www.businesswire.com/news/home/20230621191398/en)
- Enveda's own blog post on MS2Mol (formerly envedabio.com/posts/ms2mol-...) now redirects to enveda.com and returns 404. — [old URL](https://www.envedabio.com/posts/ms2mol-a-transformer-encoder-decoder-model-for-exploring-the-dark-chemical-space-of-nature)
- PRISM ("Pretrained Representations Informed by Spectral Masking"), announced 2024-05-29 with a Microsoft/Azure collaboration:
  - Self-supervised; about 20% of peak masses are masked and predicted.
  - Trained on about 1.2 billion small-molecule MS/MS spectra, roughly half public (GNPS, MetaboLights, Metabolomics Workbench) and half internal.
  - Claimed downstream gains: 7-16% relative on property prediction and about 23% on retrieving close matches from reference libraries. De novo prediction is listed as a downstream application, with no number.
  - No paper or weights found. [press/blog] — [BusinessWire 2024-05-29](https://www.businesswire.com/news/home/20240529298878/en/terrashield-Announces-Microsoft-Collaboration-and-Reveals-Foundation-Model-to-%E2%80%9CRead-and-Translate%E2%80%9D-Chemistry); [Enveda Notion blog "PRISM: A foundation model for life's chemistry"](https://structure-function.notion.site/PRISM-A-foundation-model-for-life-s-chemistry-Enveda-Biosciences-8a3b58b127df4e728978f3e5350e7df5); [SynBioBeta](https://www.synbiobeta.com/read/enveda-biosciences-collaborates-with-microsoft-to-unveil-prism-revolutionizing-drug-discovery-with-ai)
- The CASMI 2026 press release (2026-09-15) says Enveda built "PRISM and this benchmark" to tell "a real advance from a model that has quietly seen the answers". [press] — [Yahoo Finance copy of BusinessWire release](https://finance.yahoo.com/healthcare/articles/enveda-launching-next-alphafold-contest-120700676.html)
- **Enveda-180** is a library of drug-like **synthetic molecules from Enamine REAL space**, not natural products.
  - Bruker timsTOF MS/MS plus ion mobility.
  - Adduct list: [M+H]+, [M+Na]+, [M+NH4]+, [M+K]+, [2M+Na]+, [2M+H]+, [M-H2O+H]+, [M-H4O2+H]+, [M-H]-, [M+Cl]-, [M+FA-H]-, [M+Br]-, [M+Hac-H]-, [2M-H]-, ... [M]+.
  - Preprint: Krettler, **Kind**, DeBloois, ... Domingo-Fernández, Allen, Colluru, Healey (2026), ChemRxiv 10.26434/chemrxiv.15004319/v1. Code is MIT-licensed; data on Zenodo 10.5281/zenodo.20436851.
  - [code repo + preprint] — [github.com/enveda/enveda-180](https://github.com/enveda/enveda-180)
- The press release gives about 1.16M spectra from 184,330 synthetic small molecules for Enveda-180, and a total training pool of about 2.5M spectra from 275k molecules. — [Yahoo Finance copy](https://finance.yahoo.com/healthcare/articles/enveda-launching-next-alphafold-contest-120700676.html)
- Other Enveda code (enveda GitHub org, checked 2026-10-18):
  - DreaMS-Enveda, a fork of DreaMS (Nat Biotechnol).
  - weighting-spectral-similarity.
  - tims-bench.
  - ccs-prediction.
  - NMR-Networking (HSQC molecular networking).
  - nmr-dept-similarity (DEPT-135 dereplication, Digital Discovery 2026).
  - plant-chemical-space.
  - chemical-space-estimation (GigaScience 2025).
  - acanthaceae-chemotaxonomy (J Nat Prod 2026).
  - computational-metabolomics-review.
  - **There is no MS2Mol, PRISM or EnvedaDark repository.** [code repo] — [GitHub API listing of enveda org](https://api.github.com/orgs/enveda/repos)
- Hugging Face org "envedabio" has one model (krissbert, a biomedical NLP model) and one dataset (plant-phenotype). There are no spectra or MS models; "enveda" datasets on HF are third-party uploads. — [huggingface.co/envedabio](https://huggingface.co/envedabio)
- Enveda co-authored perspective (Domingo-Fernández, Healey, **Kind**, Allen, Colluru, Misra, 2026-05): the dominant annotation strategy shifted "from library matching (2021) to spectrum prediction (2024) and, more recently, to de novo structure generation (2025)". [peer-reviewed, per Europe PMC MED record] — [Europe PMC 42218686](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=MS2Mol%20dark%20chemical%20space&format=json&resultType=core); [repo](https://github.com/enveda/computational-metabolomics-review)
- Independent context: a 2026 review reports that state-of-the-art de novo models reach "only 4.1% top-10 accuracy on rigorously leakage-controlled benchmarks like MassSpecGym". Explicit molecular-formula conditioning "significantly improves exact-match accuracy". Earlier optimistic reports are attributed to data leakage. [peer-reviewed] — Schneider et al. 2026, "De Novo Structure Prediction from Tandem Mass Spectra: Algorithms, Benchmarks, and Limitations", [Europe PMC 41828754](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=MS2Mol%20dark%20chemical%20space&format=json&resultType=core)

### Inferences
- The host's own 2023 model, trained on its own data, rarely produced exact matches on dark natural products. Exact-InChIKey14 recovery of Class 3 is very hard for anyone, and even a small Class 3 hit rate (a few %) could separate teams.
- MS2Mol's design matches the competition format: 25 beam candidates of formula+structure, plus reranking. "Up to 25 SMILES" in CASMI 2026 likely mirrors this.
- MS2Mol's headline metrics are similarity-based ("close"/"meaningful"), not exact. The host knows exact match is rare, so Class 3 was probably included as an open challenge rather than calibrated to be solvable.
- Enveda-180 is synthetic Enamine chemistry. It teaches spectrum-to-structure physics on timsTOF but is chemically far from natural-product Class 3. Any de novo model trained mainly on it will be biased toward drug-like, N-rich structures.
- Tobias Kind (MS-FINDER co-developer, winner of CASMI 2016 Category 3 and CASMI 2017 Category 3) is an Enveda co-author on MS2Mol, Enveda-180, the DEPT paper and the review. The organisers have deep CASMI expertise in formula-first, fragment-annotation methods (MS-FINDER), which hints that formula and substructure reasoning are valued.

### Gaps
- MS2Mol full text could not be accessed (chemRxiv 403). Still unknown:
  - the exact similarity thresholds (for example Tanimoto cut-offs for "close" and "meaningful");
  - the training set size and composition;
  - the exact top-1/top-10 exact-match rate;
  - formula accuracy;
  - baselines (SIRIUS/MSNovelist?).
  - Recommended: the user downloads the PDF manually from chemRxiv.
- Whether EnvedaDark spectra and structures were ever publicly released: no download location was found (no GitHub or HF repo). Unconfirmed.
- No PRISM paper or weights were found. Whether PRISM was used to build or check the CASMI 2026 test is unknown.

## 2. How Enveda defines and finds "novel" compounds; dominant compound classes and plant sources

### Takeaway
Enveda's platform runs LC-MS/MS on plant extracts. Features with no library match are treated as "dark" chemistry. The CASMI 2026 test (about 400 molecules, about 2,500 previously unpublished spectra) comes from Enveda's own "isolation and profiling platforms" and is described as "real or potential natural molecules and their analogs", including compounds "difficult to obtain or never isolated or characterized". No public source says how the Class 3 structures were confirmed (NMR vs synthesis vs annotation). Enveda's recent natural-product papers focus on plant terpenoids (labdane diterpenoids in Acanthaceae, andrographolide) and use NMR (HSQC networking, DEPT-135) for dereplication.

### Cited Findings
- CASMI 2026 test set:
  - About 400 molecules, about 2,500 spectra, none previously published.
  - "Real or potential natural molecules and their analogs", generated on Enveda's isolation and profiling platforms.
  - Includes compounds difficult to obtain or never isolated/characterised.
  - The test will become a persistent benchmark.
  - Lead organiser David Healey; supported by CASMI founders Emma Schymanski and Steffen Neumann.
  - [press] — [Yahoo Finance copy of BusinessWire 2026-09-15](https://finance.yahoo.com/healthcare/articles/enveda-launching-next-alphafold-contest-120700676.html)
- Host answer on Kaggle: "Some of the test molecules are completely novel and not in any public database (not even in PubChem). So pure library search will definitely hit a ceiling at some point, and we'll need some de novo / generative approach to catch the rest." [Kaggle forum, local export] — `/Users/gustavohernandezbecerra/Projects/Enveda_CASMI/discussion/DATASET/Question on test set known vs novel molecules.txt`
- Third-party summary of the class definitions: 1 = in public spectral libraries; 2 = known structure in PubChem/COCONUT with no public spectra; 3 = novel, needs de novo generation. Also: about 400 molecules / about 1,500 spectra (this conflicts with the press release's about 2,500); InChIKey14 after RDKit tautomer canonicalisation (RDKit 2026.03.3); offline notebook ≤ 9 h. [code repo, unofficial] — [github.com/corentinlaudicina/enveda-casmi-2026](https://github.com/corentinlaudicina/enveda-casmi-2026)
- Enveda workflow as described by Century of Bio:
  - plant samples go through LC-MS/MS;
  - features without a library match are "dark" chemistry;
  - MS2Mol predicts their structures;
  - a knowledge graph prioritises candidates for in vitro/in vivo screening;
  - therapeutic focus is pain, itch, inflammation and dermatology.
  - [press/blog] — [Century of Bio](https://centuryofbio.com/p/enveda-biosciences)
- Enveda natural-product chemistry papers:
  - "The chemotaxonomic map of labdane diterpenoids in Acanthaceae" (J Nat Prod 2026; Domingo-Fernández ... Katz). LC-MS profiling with library IDs and NPClassifier classes; andrographolide distribution. — [repo](https://github.com/enveda/acanthaceae-chemotaxonomy)
  - "Automated natural product dereplication via DEPT-135 spectral matching" (Digital Discovery 2026; Gadiya, ..., Kind, ..., Misra, Domingo-Fernández). — [repo](https://github.com/enveda/nmr-dept-similarity)
  - HSQC molecular networking code. — [repo](https://github.com/enveda/NMR-Networking)
  - "Defining the limits of plant chemical space" (Engler Hart et al., GigaScience 2025; uses ENPKG data, chemical-class distribution, spectral clustering). — [repo](https://github.com/enveda/chemical-space-estimation)

### Inferences
- The NMR tooling (DEPT-135, HSQC networking) suggests that Enveda confirms isolated compound structures by NMR. Novel test molecules are therefore probably isolated plant natural products with NMR-elucidated structures, plus "analogs", which could be semi-synthetic or derivatised. This is an inference, not a stated fact.
- Enveda's published chemistry focus (plant diterpenoids and terpenoids, with andrographolide as an example) suggests Class 3 is enriched in oxygen-rich, N-poor terpenoid and glycoside scaffolds. Natural products have "more oxygen and less nitrogen" per Century of Bio. Generative models should be biased toward NP chemistry (COCONUT-like), not drug-like.
- "Analogs" of known natural products suggests Class 3 molecules may sit one or two modifications from known PubChem/COCONUT scaffolds. Edit-based generation (adding or removing glycosyl, methyl, hydroxyl or acyl groups on a retrieved neighbour, constrained by formula) is a plausible strategy consistent with the host's description.

### Gaps
- No source states the Class 3 fraction, the dominant classes in the test, plant species, or how structures were confirmed. The class breakdown and counts on the official Kaggle page could not be fetched (404 for automated fetch).
- The spectra count conflicts: about 2,500 (press release) vs about 1,500 (third-party README).

## 3. CASMI 2016, 2017 and 2022: categories with unknown/novel structures, winners' methods, accuracy

### Takeaway
Past CASMI contests never really tested de novo generation of structures absent from all structure databases. Participants ranked candidates from PubChem/ChemSpider, or from organiser-supplied candidate lists. Best top-1 rates:
- CASMI 2016: about 30-41% (in-silico only) and about 70% (full information, MS-FINDER, T. Kind).
- CASMI 2017: CSI:FingerID won the natural-products category with 11/45 top-1 (about 24%).
- CASMI 2022: 500 compounds "not in public spectral libraries" (but present in structure databases); best 2D-structure rates were only 15% (priority set) and 29% (bonus set, Dührkop/SIRIUS team).

De novo tools appeared only retrospectively: MSNovelist (2022) is reported to recover 26% of CASMI 2016 structures.

### Cited Findings
- CASMI 2016 (Schymanski et al., J Cheminform 9:22, March 2017) [peer-reviewed]:
  - Category 2 (in-silico fragmentation only) was won by Team Brouard with CSI:IOKR (41% of challenge wins); Team Dührkop (CSI:FingerID) was second.
  - Category 3 (full information) was won by Team Kind with MS-FINDER (76% of challenge wins).
  - Best top-1 was >30% in Category 2 and about 70% in Category 3.
  - [PMC5368104](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5368104/); [Aalto news](https://aalto.fi/en/news/success-for-aalto-teams-on-the-casmi-contest-for-metabolite-identification); [Aalto research portal](https://research.aalto.fi/fi/datasets/critical-assessment-of-small-molecule-identification-2016-automat/)
- CASMI 2017 official results [official contest site]:
  - **Category 1 "Best Structure Identification on Natural Products"**, N = 45. Top-1 counts:
    - kai (CSI:FingerID): 11/45 (Top3 19, Top10 28)
    - kai112: 12
    - CStacey: 7
    - SamuelB: 6
    - Rakesh: 6
  - Category 2 (in-silico only, N = 243): kai_iso 77 top-1 (about 32%).
  - **Category 3 (full information, N = 238): tkind1 (Tobias Kind) 91 top-1 (about 38%)**, 148 Top3, 193 Top10; TsugawaYamamoto 28.
  - Category 4 (candidate ranking with given lists, N = 198): kai_iso 66 (33%); IOKR 36; MetFrag 6-7.
  - [casmi-contest.org 2017 results](http://www.casmi-contest.org/2017/results.shtml)
- The Jena group's account: SIRIUS/CSI:FingerID won CASMI 2017 Categories 1, 2 and 4, more than 6x the best non-CSI:FingerID entrant in Category 4. With no isotope patterns provided, SIRIUS often missed the correct formula. [blog, self-report] — [bio.informatik.uni-jena.de, "CASMI 2017 results are out"](https://bio.informatik.uni-jena.de/2017/11/casmi-2017-results-are-out)
- CASMI 2022 (Fiehn lab) [official contest site]:
  - 500 compounds with raw LC-MS/MS (+/-ESI), "not included in public libraries", spanning metabolites and exposome chemicals.
  - Framed mainly as a community survey of methods.
  - Four categories: adducts, formulas, ClassyFire classes, 2D structures; 16 groups.
  - 2D structures, priority set: Xing (UBC) 15% (37/246), Tsugawa 12%, Namini/Mosley (US EPA) 11%; Nikolic 38% but on only 55 attempts.
  - Bonus set: Dührkop (Jena) 29% (64/219), Rutz and Nothias 28%.
  - Method details sit only in linked abstracts.
  - [CASMI 2022 results](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results); [CASMI 2022 overview](https://fiehnlab.ucdavis.edu/casmi)
- MSNovelist (Stravs et al., Nat Methods 2022; de novo, formula-conditioned, fingerprint-to-SMILES RNN using SIRIUS formula + CSI:FingerID fingerprint) "correctly predicted 26% and retrieved 57% of structures" on CASMI 2016, as a retrospective evaluation. [peer-reviewed; figure taken from a search snippet of the PMC article, not read in full] — [PMC9262714](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9262714/)
- The CASMI 2026 press release calls the contest a revival of the challenge founded in 2012 and the first since 2022. [press] — [Yahoo Finance copy](https://finance.yahoo.com/healthcare/articles/enveda-launching-next-alphafold-contest-120700676.html)

### Inferences
- No prior CASMI measured accuracy on compounds absent from PubChem. CASMI 2026 Class 3 is the first such contest category, so there is no historical winning recipe. The closest analogues are retrospective de novo evaluations: MSNovelist at 26% top-1 on CASMI 2016, whose compounds are in PubChem and may overlap the training set; and leakage-controlled MassSpecGym at about 4% top-10 per the 2026 review.
- Historical winners combined (a) a molecular formula determined first (SIRIUS isotope/fragmentation trees, MS-FINDER), (b) fingerprint prediction (CSI:FingerID/IOKR), and (c) metadata priors such as citation counts, reference-database membership and retention time in "full information" categories. Formula-first plus fingerprint scoring is the established backbone. For Class 3 it would have to feed a generator (MSNovelist-style) or an analog-editing step instead of a database lookup.
- Natural products were the hardest CASMI 2017 category (about 24% top-1 even with database candidates). This is consistent with Classes 2 and 3 being where the score differential lies.

### Gaps
- No CASMI 2012-2014 data were reviewed (out of time budget). Early contests had a formula category and are less relevant.
- CASMI 2022 per-team methods (Xing, Dührkop, Tsugawa) were not retrieved; they are in linked abstracts and a workshop presentation.
- No published CASMI paper reports accuracy specifically on database-absent structures; none was found.

## 4. Kaggle host statements regarding Class 3

### Takeaway
The only host statement found (from the local forum export) confirms that some test molecules are absent even from PubChem and need de novo/generative methods. The official overview and data pages could not be fetched (404 to automated access). Class definitions are available only via third-party READMEs and our own notes.

### Cited Findings
- Host reply: "Some of the test molecules are completely novel and not in any public database (not even in PubChem)... we'll need some de novo / generative approach to catch the rest." — `/Users/gustavohernandezbecerra/Projects/Enveda_CASMI/discussion/DATASET/Question on test set known vs novel molecules.txt`
- Competition URL: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/ (per search results). Opened 2026-09-14, closes 2026-12-14, entry deadline 2026-12-07, $50k prize pool ($16k for first), and winning methods to be open-sourced. — [Yahoo Finance copy](https://finance.yahoo.com/healthcare/articles/enveda-launching-next-alphafold-contest-120700676.html); [Kaggle on X](https://x.com/kaggle/status/2099840045330948535)
- Class taxonomy (1 library / 2 PubChem-COCONUT without spectra / 3 novel de novo) as summarised by a competitor repo. — [corentinlaudicina/enveda-casmi-2026](https://github.com/corentinlaudicina/enveda-casmi-2026)

### Inferences
- The host explicitly expects generative methods to be needed. The press-release phrase "real or potential natural molecules and their analogs" suggests that some Class 3 items may be plausible NP analogs rather than exotic new scaffolds. Formula-constrained analog generation around retrieved neighbours is the most aligned approach.

### Gaps
- The official Kaggle overview and data-description text (including any stated class shares) could not be fetched automatically. Class-share estimates (25-52%) come from forum and LB fitting (see project memory), not from the host.
