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
