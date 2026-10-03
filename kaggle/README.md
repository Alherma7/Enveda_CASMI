# Kaggle submission

The competition is a code competition (offline notebook, <= 9 h, writes
`submission.csv`). The notebook is a thin wrapper; the pipeline is
`src/submission.py`.

1. Upload / refresh the `src` package as a private dataset (copies `src/*.py`
   into a staging folder next to `src_dataset/dataset-metadata.json`):

   ```bash
   STAGE=$(mktemp -d) && cp src/*.py kaggle/src_dataset/dataset-metadata.json "$STAGE"
   kaggle datasets create -p "$STAGE"                              # first time
   kaggle datasets version -p "$STAGE" -m "update src"            # afterwards
   ```

2. Push and run the notebook: `kaggle kernels push -p kaggle/channel1_submission`,
   then check `kaggle kernels status alherma7/casmi2026-channel1-submission`.

3. Submit its output:
   `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k alherma7/casmi2026-channel1-submission -f submission.csv -v <version> -m "<message>"`.

## Channel 1 + 2 (`channel2_submission/`)

Needs a second private dataset with the candidate pool built by
`scripts/build_pool.py`. It contains train-derived structures (competition data), so it
stays **private** (license "other"), never public.

```bash
STAGE=pool_stage   # run from the parent folder of the staging dir: the Kaggle CLI breaks on absolute Windows paths
mkdir -p "$STAGE" && cp data/processed/pool/pool.parquet data/processed/pool/fingerprints.npy kaggle/pool_dataset/dataset-metadata.json "$STAGE"
kaggle datasets create -p "$STAGE"
kaggle kernels push -p kaggle/channel2_submission
```

The src dataset must be re-versioned first so it contains `channel2.py`, `pool.py`,
`analogs.py`, `fastsim.py` (see step 1 above).

## Channel 1 + 2 + FPNet (`fpnet_submission/`, sub-project B)

`SHIPPED_PARAMS` has v=4 with the public weights (LB-selected 0.303, plan 2026-09-26 Task
0.3, although FPNet failed the local report gate). Every caller of
`build_channel2_submission` therefore needs FPNet weights, or an explicit `params` with v=0
(the old `channel2_submission/` kernel now fails with `FileNotFoundError` on purpose). The
kernel sets `RUN` and `V_PROBE` (None = shipped v; a number only for a pre-registered LB
probe) at the top and passes `params`, the checkpoint and the matching pool
fingerprint file: `all` = our weights + `fp_fpnet.npy`, `public` = the public reference
weights (`prvsiyan/casmi26-fp-models-v2`, CC0, attached directly) + `fp_public.npy` (built by
`scripts/build_fpnet_fingerprints.py --bits models/fpnet/public/fp_bits.npy --out-name
fp_public.npy`; bits from `prvsiyan/coconut-casmi26-candidates`, CC BY 4.0). Our weights are
trained on competition data, so `casmi2026-fpnet` stays **private** (license "other"). Run
from the repo root with relative staging dirs (the Kaggle CLI breaks on absolute Windows
paths, and skips folders -- stage files flat):

```bash
# 1. src (also ships the SMILES fix 39723e6)
mkdir -p src_stage && cp src/*.py kaggle/src_dataset/dataset-metadata.json src_stage
kaggle datasets version -p src_stage -m "src with FPNet"
# 2. pool, now with both FPNet fingerprint files
mkdir -p pool_stage && cp data/processed/pool/pool.parquet data/processed/pool/fingerprints.npy   data/processed/pool/fp_fpnet.npy data/processed/pool/fp_public.npy kaggle/pool_dataset/dataset-metadata.json pool_stage
kaggle datasets version -p pool_stage -m "add fp_fpnet.npy and fp_public.npy"
# 3. our weights, flat name
mkdir -p fpnet_stage && cp models/fpnet/all/best.pt fpnet_stage/fpnet_all_best.pt && cp kaggle/fpnet_dataset/dataset-metadata.json fpnet_stage
kaggle datasets create -p fpnet_stage
# 4. notebook (GPU): one version per RUN (edit RUN at the top, push again)
kaggle kernels push -p kaggle/fpnet_submission
```

A missing `best.pt` makes the notebook fail with `FileNotFoundError` on purpose.


## FPNet training on Kaggle (`fpnet_train_all/`, `fpnet_train_no_enveda180/`)

Committed GPU sessions (up to 12 h; the kernels budget 11.3 h and fit the number of steps
to the measured speed). They rebuild the spectra store from the competition's
`train.parquet` and need a private inputs dataset built locally by
`scripts/define_fpnet_cohorts.py` + `scripts/build_fpnet_fingerprints.py`:

```bash
mkdir -p src_stage && cp src/*.py kaggle/src_dataset/dataset-metadata.json src_stage
kaggle datasets version -p src_stage -m "src with FPNet training"
mkdir -p fpnet_inputs_stage && cp data/processed/fpnet/cohorts.json data/processed/fpnet/bits.npy \
  data/processed/pool/fp_fpnet.npy kaggle/fpnet_inputs_dataset/dataset-metadata.json fpnet_inputs_stage
kaggle datasets create -p fpnet_inputs_stage
kaggle kernels push -p kaggle/fpnet_train_all
kaggle kernels push -p kaggle/fpnet_train_no_enveda180
kaggle kernels output alherma7/casmi2026-fpnet-train-all -p models/fpnet/all   # when complete
```


## MIST view (`fpnet_submission/`, `MIST = True`)

Private dataset `alherma7/casmi2026-mist` (license "other": the checkpoint is CC BY-NC 4.0 and the pool
assets are train-derived). Staged flat, from the repo root with a relative staging dir:

```bash
python scripts/build_mist_check.py            # models/mist/mist_check.npz (self-check, run locally)
mkdir -p mist_stage && cp models/mist/mist_msg.pt models/mist/mist_check.npz   models/mist/wheels/rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl   data/processed/pool/fp_morgan4096.npy data/processed/pool/mist_formula.npy   kaggle/mist_dataset/dataset-metadata.json mist_stage
kaggle datasets create -p mist_stage
mkdir -p src_stage && cp src/*.py kaggle/src_dataset/dataset-metadata.json src_stage   # now with mist_model.py, mist_view.py
kaggle datasets version -p src_stage -m "src with MIST view"
kaggle kernels push -p kaggle/fpnet_submission
```

The Kaggle image has no RDKit: the kernel installs the wheel from the dataset offline (`--no-index`), then
recomputes the stored predictions of `mist_check.npz` and stops if they differ by more than 1e-5.

## PubChem-only channel and full-train FPNet (2026-10-03, `docs/research/2026-10-03-reach-experiment-sheet.md`)

Nothing here is pushed automatically. Run from the repo root (Git Bash, `export PATH="$HOME/anaconda3/Scripts:$PATH"`).

```bash
# 0. src with pubchem_channel.py and --full-train
mkdir -p src_stage && cp src/*.py kaggle/src_dataset/dataset-metadata.json src_stage
kaggle datasets version -p src_stage -m "src with PubChem channel and FPNet --full-train"

# 1. PubChem tier (public-domain PubChem structures outside the pool; built by scripts/build_pubchem_tier.py)
mkdir -p pubchem_stage && cp data/external/pubchem/tier/pc_mass.npy data/external/pubchem/tier/pc_off.npy \
  data/external/pubchem/tier/pc_smiles.bin kaggle/pubchem_dataset/dataset-metadata.json pubchem_stage
kaggle datasets create -p pubchem_stage          # first time; https://www.kaggle.com/datasets/alherma7/casmi2026-pubchem
#    then add "alherma7/casmi2026-pubchem" to dataset_sources in kaggle/fpnet_submission/kernel-metadata.json
#    and set PUBCHEM_SLOTS in kaggle/fpnet_submission/fpnet_submission.py

# 2. full-train FPNet (GPU: ~2.2-2.5 h R1 + ~3.0-3.1 h R2), one after the other
kaggle kernels push -p kaggle/fpnet_train_s_ctr_aug_full
kaggle kernels push -p kaggle/fpnet_train_m_ctr_aug_full
kaggle kernels output alherma7/casmi2026-fpnet-train-s-ctr-aug-full -p models/fpnet/s_ctr_aug_full
kaggle kernels output alherma7/casmi2026-fpnet-train-m-ctr-aug-full -p models/fpnet/m_ctr_aug_full
#    copy each last.pt to fpnet_stage/ as fpnet_s_ctr_aug_full.pt / fpnet_m_ctr_aug_full.pt, re-version
#    casmi2026-fpnet, and set RUN = "r1r2_full" in the submission kernel
```
