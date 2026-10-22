# FRIGID submission kernel (feasibility sheet 2026-10-22, step 2)

Same code as `kaggle/fpnet_submission/fpnet_submission.py` (v43) on a GPU, plus the offline FRIGID environment
(kernel `alherma7/casmi2026-frigid-env`) and FRIGID's checkpoints / token model (kernels `casmi2026-frigid-setup`,
`casmi2026-frigid-np-setup`). The FRIGID stage switches on by itself when `frigid_env_marker.txt` is mounted.
The script is not duplicated in git: copy it in before pushing.

```bash
cp kaggle/fpnet_submission/fpnet_submission.py kaggle/frigid_submission/
kaggle kernels push -p kaggle/frigid_submission   # needs the src dataset re-versioned with frigid_stage.py + frigid_driver.py
```
