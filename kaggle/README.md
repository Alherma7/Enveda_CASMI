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

Needs `channel2.SHIPPED_PARAMS.v > 0` (set only after the FPNet gates pass) and three
private datasets. The weights are trained on competition data, so `casmi2026-fpnet` stays
**private** (license "other"). Run from the repo root with relative staging dirs (the
Kaggle CLI breaks on absolute Windows paths):

```bash
# 1. src (also ships the SMILES fix 39723e6)
mkdir -p src_stage && cp src/*.py kaggle/src_dataset/dataset-metadata.json src_stage
kaggle datasets version -p src_stage -m "src with FPNet"
# 2. pool, now with the FPNet fingerprints
mkdir -p pool_stage && cp data/processed/pool/pool.parquet data/processed/pool/fingerprints.npy   data/processed/pool/fp_fpnet.npy kaggle/pool_dataset/dataset-metadata.json pool_stage
kaggle datasets version -p pool_stage -m "add fp_fpnet.npy"
# 3. weights (the winning run's best.pt)
mkdir -p fpnet_stage && cp models/fpnet/<run>/best.pt kaggle/fpnet_dataset/dataset-metadata.json fpnet_stage
kaggle datasets create -p fpnet_stage
# 4. notebook (GPU)
kaggle kernels push -p kaggle/fpnet_submission
```

A missing `best.pt` makes the notebook fail with `FileNotFoundError` on purpose.

