# Harness diagnosis, validation policy and FPNet retrain (B2) — Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Notebook tasks follow the
> user's collaborative pattern (Claude writes cells, smoke-tests on a reduced copy in the scratchpad, the
> **user** runs the real notebook, Claude fills findings in Spanish, four-part format) — never a subagent
> running a notebook, never a script over the real `train.parquet`. Every `kaggle ... push / version /
> create / submit` is **asked first**, with the web URL shared. Steps use checkbox (`- [ ]`) syntax.

**Goal:** understand why the local harness predicted FPNet at -0.003..+0.002 on the LB when it scored
+0.024 (ours) and +0.039 (public weights); decide what local numbers are allowed to decide from now on;
ship the best measured configuration (public weights, LB 0.284); and retrain our FPNet with the public
recipe, which is now known in detail.

**Architecture:** four phases. Phase 0 = LB controls + shipping (cheap, independent of the rest).
Phase 1 = diagnosis in a new `notebooks/05_harness_diagnosis.ipynb` (user runs). Phase 2 = a written
validation policy (README + ledger) and a pre-registered submission schedule. Phase 3 = retrain on Kaggle
with a contrastive loss, augmentation and a merged-spectra view (`src/fpnet_train.py`, TDD), then LB.

**Tech Stack:** as before (Python 3.11, numpy, pandas, PyTorch, Kaggle CLI). Python is always
`C:\Users\alher\anaconda3\envs\casmi2026\python.exe`.

**Spec / context:** `docs/superpowers/specs/2026-09-24-subproject-b-fpnet-design.md`,
`docs/superpowers/plans/2026-09-24-subproject-b-fpnet.md`, ledger
`.superpowers/sdd/2026-09-24-subproject-b-fpnet/progress.md`, README "Progress log" (FPNet entries).

---

## Resumen en castellano (para leer primero)

**Dónde estamos.** El sistema de búsqueda (Canal 1 + Canal 2) saca 0.245 en el leaderboard. Al añadir
FPNet (un modelo que "lee" el espectro y adivina qué piezas químicas tiene la molécula) con **nuestros**
pesos sube a **0.269**; con los pesos **públicos** de otro participante, a **0.284**. Nuestro banco de
pruebas local había dicho que FPNet no cambiaría casi nada (-0.003 a +0.002). Se equivocó por mucho, y no
solo por la parte de "moléculas ya conocidas" (clase 1): también infravalora la parte de "moléculas
conocidas pero sin espectro" (clase 2).

**Qué hemos averiguado hoy (verificado en ficheros, no supuesto).** El autor de los pesos públicos
publicó su script de entrenamiento completo (notebook `prvsiyan/analog-propagation-casmi-2026-baseline`,
descargado en modo lectura). Su receta difiere de la nuestra en cosas concretas: (1) además del error por
bit, entrena a **distinguir la molécula correcta de 63 "impostoras" de la misma masa**, que es justo el
examen que hace en el test; (2) **"ensucia" los espectros** a propósito al entrenar (quita picos, mueve
intensidades) para que no memorice; (3) **se queda con el mejor punto** del entrenamiento (≈ 20.000
pasos; después empeora), mientras nosotros entrenamos 72.000 pasos; (4) tiene un **segundo modelo que lee
todos los espectros de una molécula fundidos en uno**, y usar los dos juntos le dio +0.019 en el
leaderboard. Además, ese autor se encontró el mismo problema que nosotros: sus pruebas locales tampoco
predecían el leaderboard para decidir entre modelos, y concluyó que lo local sirve de **filtro** (detectar
errores, fugas, candidatos perdidos), no de **juez** entre dos versiones que funcionan.

**Qué propone este plan.**
1. **Ya:** dejar como configuración oficial la que mejor puntúa (pesos públicos, v = 1, 0.284) y
   comprobar con un envío "de control" que la subida se debe a FPNet y no a otro cambio.
2. **Diagnóstico barato:** pasar los pesos públicos por nuestro banco local. Si el banco también dice
   "públicos > nuestros", sirve al menos para **ordenar** modelos aunque no acierte el tamaño. Ojo: los
   pesos públicos han visto casi todas nuestras moléculas de prueba al entrenar, salvo (según su autor)
   las 250 de `np-examples`; solo esa comparación es justa.
3. **Regla nueva de validación:** lo local decide lo que puede medir (fugas, recuperación de
   candidatos, errores); las decisiones entre modelos se toman en el leaderboard con **predicción escrita
   antes** y **un solo cambio por envío**. Tenemos 5 envíos al día y hasta el 14 de diciembre.
4. **Reentrenar** nuestro FPNet copiando la receta pública (en Kaggle, varias horas de GPU), y después
   el modelo "fundido".

**Primeras tres acciones (mañana):** (a) descargar los pesos públicos `fp_single_s2.pt` y
`fp_merged_m1.pt` (solo lectura) y mirar qué dice el propio fichero (paso de entrenamiento); (b) enviar a
Kaggle el control con v = 0 y repetir el envío público v = 1 idéntico (para saber si nuestro resultado es
exactamente reproducible); (c) ejecutar la sección 1 del notebook 05: pesos públicos contra los nuestros
en el banco local.

---

## Verified vs hypothesis (read before acting)

Legend: **[V]** verified in a file named here; **[F]** forum/notebook self-report by another team (read in
a file, not reproduced by us); **[H]** our hypothesis, to be tested.

- [V] LB: Channel 1+2 = 0.245 (pre-`39723e6` src); ours `all` v=1 = 0.269 (ref 56553629); public
  `fp_single_s2.pt` v=1 = 0.284 (ref 56554138). README "Progress log".
- [V] Local report (notebook 04 §7, `all` v=1 minus Channel 2): A Class 2 +0.0061 [-0.0144, +0.0264],
  B Class 2 +0.0120 [-0.0032, +0.0270] (483 of 500 scored), A Class 1 -0.0220 [-0.0376, -0.0083].
  Tuning (§6): Class 2 0.1571 → 0.1695, dedup Class 1 +0.0135. Realised spectra/molecule 2.1-2.5 vs the
  test's 3.03.
- [V] Between the 0.245 and 0.269 submissions the only behavioural src change besides FPNet is `39723e6`
  (train SMILES over pool SMILES; expected ~+0.001) — `git diff 19df666 HEAD -- src/channel2.py
  src/pool.py src/submission.py` shows only the optional FPNet term.
- [V] Public training script (extracted from `TRAIN_SCRIPT_SRC` in
  `prvsiyan/analog-propagation-casmi-2026-baseline`, pulled read-only to the scratchpad on 2026-09-26):
  loss = `BCE(z, f_pos) + lam * CE(softmax over (f_c · z - mean_c) / sqrt(nbits))` with 1 positive + K=63
  decoys drawn uniformly from the pool's ±10 ppm window of the positive (`lam=1`); augmentation on every
  training batch: per-spectrum peak dropout rate ~U(0, 0.30), intensity × exp(N(0, 0.25)), m/z × (1 +
  N(0, 5e-6)); `merge_p` (default 0.6): with that probability an input is 2-4 spectra of the same
  structure fused (m/z within 0.005 merged, stronger peak kept, top-`MAX_PEAKS` by intensity);
  AdamW lr 3e-4, betas (0.9, 0.98), wd 0.01, warm-up 2,000, cosine to a 2% floor, bs 256, seed 7,
  default 80,000 steps; validation every 2,000 steps on a fresh random 2,048 validation spectra,
  metric **hard-negative top-1** (positive vs 63 window decoys), **saves only on improvement**; the
  checkpoint dict holds `model, opt, step, nbits, d, layers`.
- [F] Same notebook: the per-spectrum model is "a 20,000-step model"; the first run's held-out
  hard-negative top-1 went 0.446 (9k) → 0.457 (12k) → ~0.30 (40k) → 0.127 (69k) — memorisation;
  augmentation moved the peak to 0.467 at ~20k. `fp_single_*` = trained and fed one spectrum at a time;
  `fp_merged_*` = trained with `merge_p 0.6` and fed one merged peak list per molecule; feeding either the
  other's view costs ~0.02 Class-2 MRR; the pair (s2 + m1@24k, averaged logits) vs merged alone was
  **+0.019 LB** in a single-variable A/B; a third model of the same view gave -0.006.
- [F] Same notebook: "all 250 validation structures sit in the model's held-out half, none in its training
  half" and a cross-encoder section mentions "1,931 trunk-held-out structures". Our reading **[H]**: the
  public trunk did not train on the 250 `enveda-np-examples` structures (our Report A), but did train on
  almost everything else, i.e. on most of our Tuning and Report B molecules.
- [F] Same notebook: its f·z-alone Class-2 MRR on its 250-NP holdout: single model fed per-spectrum
  0.4799, merged model fed merged 0.4896, averaged 0.4904 (pool = train ∪ COCONUT, ±10 ppm).
- [F] Same notebook: its fitted Class-2 LB coefficient `B` drifted 0.20 → 0.233 → 0.271 as the ranker
  improved; "my Class-2 validation split is systematically harder than the hidden test's Class-2 slice, so
  every real improvement lands larger on the leaderboard than validation predicts"; two local holdouts
  ranked two model channels the wrong way round (+0.019 LB against them). Conclusion there: "treat every
  local number as a filter, not a decision."
- [F] Same notebook: analog representatives matched to the test instrument (timsTOF) raised its analog
  channel 0.5213 → 0.5412; our `analogs.representative_rows` picks the richest spectrum per structure [V].
- [V] Other CC0 public model datasets exist (read-only `kaggle datasets files`): `casmi26-fp-models-v2`
  (`fp_single_s2.pt`, `fp_merged_m1.pt`, 144 MB each), `-v4` and `-v6` (432-690 MB files: likely with
  optimizer state; `fp_single_aug.pt`, `fp_single_big.pt`, `fp_merged_m2.pt`, `fp_merged_m1b.pt`).
  No dataset description. Local copy today: only `models/fpnet/public/fp_bits.npy`; the `.pt` files are
  **not** on disk; `data/processed/pool/fp_public.npy` is.
- [V] Our recipe (`src/fpnet_train.py`): BCE only, no augmentation, no merged view, 72,208 steps (8
  epochs), best checkpoint by internal `window_mrr` on 2,000 random internal-val molecules of which 65.5%
  are enveda-180-only (drug-like) — the selection metric is dominated by the wrong chemistry.
- [H] Our pipeline is deterministic run-to-run (no GBM seed; the only nondeterminism is GPU fp16
  inference). If true, the "~0.006 resubmission noise" measured by others does not apply to us.

---

## Global Constraints

- Never run conda operations. Never load the full `train.parquet` in a Claude-run script; notebook runs
  and scripts that scan train are run by the user.
- Notebooks in Spanish, four-part findings: **Qué analizamos / Qué hallazgo buscamos / Qué hallazgo hemos
  encontrado / Qué significa para el proyecto**, plus an "En sencillo" line for the non-chemist reader.
- Every LB submission has a **pre-registered prediction written in README before submitting**, and
  changes **one variable** against a named reference submission.
- Report A (`enveda-np-examples`) has had four looks (Channel 2 ×3, FPNet ×1). In this plan it is used
  **only for diagnosis** (does the harness order models like the LB?), never to pick `v`, a model or a
  threshold. The user approves this at Task 1.0.
- `inchikey14` membership uses Python sets, never `np.isin` on object arrays.
- Kaggle GPU sessions: ≤ 12 h, weekly quota; runs are sequential (user preference), multi-hour training
  on Kaggle, not the laptop.
- Public weights: CC0 (`prvsiyan/casmi26-fp-models-*`); their bits `fp_bits.npy` are CC BY 4.0 — keep the
  RESOURCES.md attribution. Load only through `fpnet.load_checkpoint` (weights-only).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A public checkpoint with extra keys (`opt`, `step`) or without `heads`/`bits` must still load
   weights-only and report its `step`; a v4/v6 file with optimizer state must not be rejected by the
   weights-only unpickler (Task 0.1 checks, Task 3.4 test).
2. The merged view on a molecule with one usable spectrum, or with spectra whose peaks all fall above
   precursor + 1.5, must give the per-spectrum result or `None`, never NaN (Task 3.3 tests).
3. Window-negative sampling must never return the positive when its ±10 ppm window holds other
   structures, and must fall back to random pool rows (as the public script does) when the window holds
   only the positive, without crashing (Task 3.1 test).
4. The contrastive score in fp16 overflows (≈800 on-bits × logits ±5): it must be computed in fp32 and
   centred per example (Task 3.1 test with large logits).
5. Setting `SHIPPED_PARAMS.v = 1` must not make any test or entry point that calls
   `build_channel2_submission` without a checkpoint fail silently or fall back; they must either pass an
   explicit `v=0` or the checkpoint (Task 0.3).

---

## Phase 0 — LB controls and the shipping decision

### Task 0.1: Get the public checkpoints and read their metadata

**Files:** none in git (`models/` is git-ignored).

- [ ] **Step 1: Download (read-only Kaggle command; ask the user anyway since it writes 290 MB)**

```bash
kaggle datasets download prvsiyan/casmi26-fp-models-v2 -f fp_single_s2.pt -p models/fpnet/public
kaggle datasets download prvsiyan/casmi26-fp-models-v2 -f fp_merged_m1.pt -p models/fpnet/public
```
(If the CLI saves `.zip`, unzip in place.)

- [ ] **Step 2: Read the metadata weights-only**

```python
import torch, numpy as np
from src import fpnet
for name in ("fp_single_s2.pt", "fp_merged_m1.pt"):
    with torch.serialization.safe_globals(fpnet._NUMPY_SAFE_GLOBALS):
        ck = torch.load(f"models/fpnet/public/{name}", map_location="cpu", weights_only=True)
    print(name, sorted(ck), {k: ck[k] for k in ("step", "nbits", "d", "layers") if k in ck})
```
Expected: keys ⊇ `model, nbits, d, layers`; `nbits == 6930`; `step` present (records the training step
of the saved best checkpoint — [F] predicts ~20k for s2, 24k for m1). Record in the ledger.

### Task 0.2: Two control submissions (asks the user; pre-register first)

Reference: public s2 v=1 = 0.284 (kernel `alherma7/casmi2026-fpnet-submission` v2).

- [ ] **Step 1: Write in README (Progress log) before submitting:**
  - **P0 (v = 0, same kernel, same datasets):** prediction 0.245-0.247 (0.245 + `39723e6` ~0.001). A
    result outside [0.243, 0.249] means something other than FPNet changed between the two kernels →
    stop and diff the datasets before any other LB reading.
  - **P1 (public s2 v = 1, byte-identical re-run of v2):** prediction exactly 0.284 if the pipeline is
    deterministic [H]. Any difference = our own LB noise band; every later threshold uses
    max(|P1 - 0.284|, 0.002) as the resolution instead of the forum's 0.006.
- [ ] **Step 2:** edit `kaggle/fpnet_submission/fpnet_submission.py` line `RUN, V = "public", 1.0` → `V =
  0.0` for P0, push, submit; then back to `1.0` for P1, push, submit. Share
  `https://www.kaggle.com/code/alherma7/casmi2026-fpnet-submission` and the submissions page.
- [ ] **Step 3:** record both scores in README and the ledger.

### Task 0.3: Ship the public weights at v = 1 (after P0 confirms)

Decision (recommended; the user confirms): the local gate is known not to predict the LB (refuted twice),
and 0.284 is the best measured number. Ship it as **LB-selected, exploratory**, the same status Channel 2
shipped with.

**Files:** Modify `src/channel2.py:36-40`, `kaggle/fpnet_submission/fpnet_submission.py:36-40`,
`kaggle/README.md` (FPNet section), `tests/test_submission.py:97-101` and any test that calls
`build_channel2_submission` without `params`.

- [ ] **Step 1: Failing test** — replace the shipped-params test:

```python
def test_shipped_channel2_params_use_fpnet_at_v1():
    from src import channel2

    assert channel2.SHIPPED_PARAMS == channel2.Channel2Params(
        analog_window_da=200.0, n_analog=100, sim_power=1.0, w=16.0, gate_tau=0.8, v=1.0
    )
```
Run `python -m pytest tests/test_submission.py -q` → FAIL (v is 0.0).

- [ ] **Step 2: Implement**

```python
SHIPPED_PARAMS = Channel2Params(analog_window_da=200.0, n_analog=100, sim_power=1.0, w=16.0, gate_tau=0.8, v=1.0)
"""The configuration sent to Kaggle. Channel 2 part: EXPLORATORY third-run choice (README, Channel 2).
v = 1 with the public FPNet weights (prvsiyan/casmi26-fp-models-v2 fp_single_s2.pt, CC0; bits CC BY 4.0):
LB-selected (0.245 -> 0.284, 2026-09-25/26) although the local report gate failed -- the harness is known
not to predict the LB for this term (plan 2026-09-26). Needs the FPNet checkpoint; see submission.py."""
```
Then `grep -n "build_channel2_submission(" tests/` and give every call that has no `params=` and no
`fpnet_checkpoint=` an explicit `params=dataclasses.replace(channel2.SHIPPED_PARAMS, v=0.0)`.
Kernel: make `RUNS["public"]` the default and `V = channel2.SHIPPED_PARAMS.v` (drop the local `V` constant
so kernel and code cannot disagree).

- [ ] **Step 3:** `python -m pytest tests -q` → all pass. Commit
  `"Ship the public FPNet weights at v=1 (LB 0.284); harness gate overridden by LB"`.
- [ ] **Step 4: Merge.** Use `superpowers:finishing-a-development-branch` to merge `subproject-b-fpnet`
  into `main` (ask the user). Phase 1 and 3 continue on a new branch `harness-diagnosis`.

---

## Phase 1 — Diagnosis (`notebooks/05_harness_diagnosis.ipynb`, user runs)

Target quantity: the local harness said FPNet (`all`, v=1) is worth about +0.006..+0.012 per Class-2
molecule and -0.022 per Class-1 molecule; the LB says +0.024 in total. With ~16% Class 1 and a Class-2
share f2 ≥ 0.27 [F], even zero Class-1 cost needs ≈ +0.024/f2 ≤ +0.09 per Class-2 molecule, i.e. ~8-15×
what the harness measured on Report B. "Calibration" cannot close a gap that size; something in the
condition differs. Hypotheses, ordered by cost / information:

| # | Hypothesis | Cheap check | Cost | Task |
|---|---|---|---|---|
| H0 | The +0.024 is not all FPNet (other change) | P0 control (v=0) | 1 submission | 0.2 |
| H1 | The harness can rank models even if it cannot size them | public vs ours on Report A (leak-free for both) | ~1 h user run | 1.1 |
| H2 | Our FPNet is just weaker as a model (not a harness issue) | f·z-alone window MRR and same-formula MRR on Report A, ours vs public; compare public to its author's 0.48 | minutes (reuses 1.1) | 1.2 |
| H3 | Local analog evidence is stronger than on the test, so FPNet (v=1 vs w=16×analog) is drowned locally but decides on the test | per-molecule FPNet gain vs top analog similarity and analog-score spread; share of timsTOF analog representatives for timsTOF queries | minutes on saved per-molecule tables | 1.3 |
| H4 | Too few spectra per molecule locally (2.1-2.5 vs 3.03; FPNet averages logits, gains grow with n) | FPNet gain by realised n spectra; one extra run of Report B with up to 6 spectra/molecule | ~15 min | 1.4 |
| H5 | Class 1 on the test is not np-examples Class 1 (the -0.022 does not transfer) | local: gain vs best library score; LB: probe P4 (FPNet off when best lib ≥ 0.5) | 1 submission | 1.5, 2.2 |
| H6 | The optimal v on the test is larger than locally (same mechanism as H3, measured on LB) | LB v-probes at 2 and 0.5 with public weights | 2 submissions | 2.2 |
| H7 | Leakage makes public look better locally (trained on Tuning/B structures) | public − ours gap on Tuning/B vs on A; f·z-alone self-recall on Tuning vs A | free with 1.1 | 1.1 |
| H8 | Harness truths are "easy" (well-studied, have close relatives: Report A 169/250 at Tanimoto ≥ 0.7) while test Class 2 molecules have no public spectra | gain by max-Tanimoto stratum (already printed in nb 04 §7) and by analog strength | free with 1.3 | 1.3 |

Not a hypothesis worth a task (checked): padding differs locally (held-out truths removed from the
padding table) but padding never moves the truth's rank when it is in the candidate list; pool is the
same file locally and on Kaggle (`pool.parquet` dated 2026-09-23 in both).

### Task 1.0: Notebook skeleton and the Report A permission

- [ ] Ask the user to approve a **diagnostic-only 5th look** at Report A (nothing is chosen from it). If
  refused, 1.1-1.2 run on Report B only and H1 is read with the leakage caveat (weaker).
- [ ] Create `notebooks/05_harness_diagnosis.ipynb`: title cell (Spanish, what/why in plain language),
  setup cell copied from notebook 04 §1 and the `collect()` function copied **verbatim** from notebook 04
  §5 with one change: `models` maps a name to `(model, fp_packed)` because the public model uses
  `fp_public.npy`:

```python
MODELS = {
    "all": ROOT / "models/fpnet/all/best.pt",
    "public_s2": ROOT / "models/fpnet/public/fp_single_s2.pt",
}
FP_FILES = {"all": "fp_fpnet.npy", "public_s2": "fp_public.npy"}
models, fps = {}, {}
for name, path in MODELS.items():
    model, _bits = fpnet.load_checkpoint(path, "cuda")
    fps[name] = pool_mod.load_fpnet_fingerprints(name=FP_FILES[name])
    fpnet.check_compatible(model, fps[name])
    models[name] = model
```
  and wherever notebook 04 passes `fp_packed` for a model, pass `fps[name]`.
- [ ] Add a helper cell that **persists per-molecule results** so later tasks never recollect:

```python
OUT = ROOT / "data/processed/diagnosis"; OUT.mkdir(parents=True, exist_ok=True)

def per_molecule_table(runs, index, excl, padding, cohort, v_grid=(0.0, 0.5, 1.0, 2.0, 4.0)):
    """One row per (molecule, draw, model, v): rr, n_spectra, n_candidates, best_lib,
    top_analog_sim, analog_spread (sd of 16*analog over candidates), truth_in_candidates."""
    rows = []
    for d, run in enumerate(runs):
        for name in models:
            prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index, excl, run["fp"][name], fps[name])
            for v in v_grid:
                rr = class2eval.channel2_rr(prep, dataclasses.replace(channel2.SHIPPED_PARAMS, v=v))
                for (mol, ev), p, r in zip(run["evidence"].items(), prep, rr):
                    lib = [s for _k, s in run["lib"].get(mol, [])]
                    rows.append({"cohort": cohort, "molecule": mol, "draw": d, "model": name, "v": v, "rr": r,
                                 "n_spectra": run["n_spectra"][mol], "n_candidates": 0 if p is None else len(p.lib),
                                 "best_lib": max(lib, default=0.0),
                                 "top_analog_sim": float(ev.analog_sims.max()) if len(ev.analog_sims) else 0.0,
                                 "truth_in_candidates": p is not None})
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT / f"{cohort}.parquet", index=False)
    return frame
```
  (`collect()` gains `run["n_spectra"] = q.groupby("molecule_id").size().to_dict()`. Note: with the
  shipped v now 1, the "Channel 2 alone" arm is `v=0` explicitly; `channel2_rr` with v=0 equals
  Channel 2 — pinned by `tests/test_class2eval.py`.)
- [ ] Smoke-test the new cells on the scratchpad reduced sample (two dozen molecules), not the real file.
  Commit the skeleton.

### Task 1.1: Public vs ours through the harness (H1, H7)

- [ ] **Markdown (Spanish, before running) — pre-registered readings:**
  - Report A Class 2, v=1, paired bootstrap of `public_s2 − all`: **CI entirely > 0 → the harness orders
    these two models like the LB** (usable for ranking model channels in the A condition, not for sizing).
    **CI includes 0 → the harness cannot resolve a 0.015-LB model difference**; model choice goes to the
    LB. **CI entirely < 0 → the harness mis-orders**; never use it for model choice.
  - Tuning and Report B (public has seen most of these structures [H]): expect `public − all` larger than
    on A. If it is ≥ 2× the A gap, record "public leaks locally" and never compare public on those cohorts.
  - Class 1 (Report A condition): report `public − all` at v=1; no rule, input to H5.
- [ ] Run: `collect()` for Report A Class 2, Report A Class 1, Report B Class 2 and Tuning Class 2 (reuse
  the same 5 seeded draws as notebook 04, so the `all` rows reproduce notebook 04's numbers — assert
  `all` v=1 A-Class-2 mean within 1e-9 of notebook 04's +0.0061 delta arm). `per_molecule_table` for each.
- [ ] Print the table `cohort × model × v → mean rr` and the paired CIs (`evaluate.paired_bootstrap_ci`
  on per-molecule means over draws).
- [ ] Fill findings (four parts). Record the verdict line in the ledger: "harness ranks models on A: yes /
  cannot resolve / no".

### Task 1.2: Model quality independent of the combination (H2)

- [ ] **Markdown — what we look for:** f·z alone, ±8.5 ppm pool window, truth rank (same as
  `fpnet_train.window_mrr`), on Report A molecules with the drawn spectra; and the **same-formula
  isomer-group MRR** (candidates with |mass − truth mass| < 1e-4 Da, the unconfounded measure [F]).
  Public s2 on A is expected near its author's 0.48 [F] (different pool/window, so ±0.05 counts as
  reproduced). If ours is well below public here, the gap is the model (B2 confirmed from a second angle);
  if equal, the gap is in how the logits enter Channel 2.

```python
def fz_alone(runs, cohort_keys, name):
    out = []
    for run in runs:
        z = {k: v for k, v in run["fp"][name].items() if k in cohort_keys}
        out.append(fpnet_train.window_mrr(z, pool, fps[name])["window_mrr"])
    return float(np.mean(out))
```
  plus an isomer-group variant that restricts `cand` to `abs(pool.neutral_mass[cand] -
  pool.neutral_mass[row]) < 1e-4` before ranking. Report for A, B, Tuning × {all, public_s2}; the
  Tuning/A ratio per model is the leakage probe for H7.
- [ ] Findings.

### Task 1.3: Where does FPNet gain? (H3, H8)

- [ ] From the saved parquet tables only (no recollection): per-molecule gain `rr(v=1) − rr(v=0)` for
  each model, binned by `top_analog_sim` quartiles, by `n_candidates` (≤20, 21-60, >60), by max-Tanimoto
  stratum, by `best_lib` (0, (0, 0.5), [0.5, 0.8), ≥0.8).
- [ ] Instrument of the analog representatives: for Report A (timsTOF queries) and Tuning, the share of
  each molecule's top-10 analogs whose representative spectrum is timsTOF (`index` rows →
  `meta.instrument_type`). [F] says a timsTOF query mostly gets Orbitrap/QTOF representatives from the
  richest-spectrum rule.
- [ ] **Pre-registered reading:** if the gain is concentrated in the lowest `top_analog_sim` quartile
  (≥ 2× the cohort mean) → H3 supported: the test, whose Class-2 molecules have no public spectra and whose
  analogs are cross-instrument, sits mostly in that regime, and the harness under-weights FPNet by
  construction. Write the re-weighted estimate: gain on the weakest-analog quartile × f2 (0.27-0.45) +
  Class-1 term, and compare with +0.024 / +0.039 — **post hoc, labelled as such**.
- [ ] Findings.

### Task 1.4: Spectra per molecule (H4)

- [ ] Rerun Report B Class 2 with the draw sizes multiplied (sample up to 6 per molecule instead of the
  test's counts) for both models; tabulate gain vs realised n (1, 2, 3, 4+) from `n_spectra`.
- [ ] Reading: if the v=1 gain at n=3 is ≥ 1.5× the gain at n=2, the 2.1-2.5 realised mean under-states
  the test effect; record the slope. (Known limitation: many molecules do not have more spectra; report
  the realised mean next to the target.)
- [ ] Findings.

### Task 1.5: Class 1 mechanism (H5, local half)

- [ ] On Report A Class 1: count molecules whose rr drops at v=1, split by the truth's library score
  (≥ 0.8 = protected by the gate; < 0.8 = exposed). Compare with Tuning dedup Class 1 (+0.0135).
- [ ] Reading: if ≥ 80% of the loss comes from truths with library score in [0.5, 0.8), the LB probe P4
  (Task 2.2) tests exactly that band on the test.
- [ ] Findings; commit notebook with outputs (user closes it first).

---

## Phase 2 — Validation policy and the submission schedule

### Task 2.1: Write the policy (README "Validation policy" section + ledger)

Draft (finalise with Phase 1 results; each line names the reference definition and the substitute):

1. **Local harness = filter.** It decides: leaks (zero self-matches), candidate recall/retention per
   class, crashes/NaN, gross sign errors, compatibility (bits, shapes). It does **not** decide between two
   working model channels or weights, and it does not predict LB size.
2. **Model ranking locally only if Task 1.1 said "yes"**, and then only on a cohort both models never
   trained on (Report A condition, or a fresh leak-free cohort frozen for the retrain — Task 3.5), and
   only as a pre-filter before an LB A/B.
3. **LB = selector** for anything touching FPNet, `v`, or the combination: one change per submission
   against a named reference, prediction written first (sign and a range), result recorded whatever it
   is. Resolution = our measured noise band from P1.
4. **Harness drift is expected and recorded:** after each LB-scored change, write the ratio LB delta /
   local delta (Report B Class 2) in the ledger — the analogue of the public author's `B` drift.
5. Final-submission selection (2 allowed): the best public-LB configuration and the best configuration
   under this policy that differs from it in one axis, to hedge public/private split noise.

### Task 2.2: Pre-registered LB schedule (5/day; ask before each)

Each row: reference → change → prediction (write the numbers in README before submitting).

| Day | ID | Change (vs reference) | Why | Needs code |
|---|---|---|---|---|
| 1 | P0 | public v=1 → v=0 | H0 control | no |
| 1 | P1 | public v=1 re-run | noise band | no |
| 1 | P2 | public v=1 → v=2 | H6: is the LB optimum above the local one (1)? | no |
| 1 | P3 | public v=1 → v=0.5 | H6, other side | no |
| 2 | P4 | public v=1 → FPNet term off when best lib ≥ 0.5 | H5 on the test | Task 2.3 |
| 2 | P5 | public s2 → s2 + m1 merged (average logits) at the best v | +0.019 [F] | Task 3.3 |
| 3+ | P6.. | our retrained models (Phase 3), one per submission | B2 | Phase 3 |

Predictions to write before P2/P3: local Tuning curve for `all` (0.1695 at v=1, 0.1689 at v=2, 0.1667 at
v=0.5) says both lower than v=1; if H3 is right the LB prefers v=2 (> 0.284).

### Task 2.3: `fp_max_lib` switch for probe P4 (TDD)

**Files:** Modify `src/channel2.py` (`Channel2Params`, `combined_score`), Test: `tests/test_channel2.py`.

- [ ] **Failing test**

```python
def test_fp_term_is_off_when_the_best_library_score_reaches_fp_max_lib():
    lib = np.array([0.6, 0.0, 0.0])
    analog = np.zeros(3)
    fp_z = np.array([-1.0, 5.0, 0.0])
    on = channel2.Channel2Params(w=16.0, gate_tau=0.8, v=1.0)
    off = dataclasses.replace(on, fp_max_lib=0.5)
    assert np.argmax(channel2.combined_score(lib, analog, on, fp_z)) == 1
    assert np.argmax(channel2.combined_score(lib, analog, off, fp_z)) == 0
```
- [ ] **Implement:** `fp_max_lib: float = float("inf")` in `Channel2Params`; in `combined_score`:
  `if fp_z is not None and params.v and (len(lib) == 0 or lib.max() < params.fp_max_lib):`. The fast
  path `class2eval.channel2_rr` calls `combined_score`, so it follows; the existing fast == full test must
  still pass. Run `python -m pytest tests -q`; commit.

---

## Phase 3 — Retrain (B2) with the public recipe

What differs, grounded in the extracted script (§ "Verified vs hypothesis"):

| Axis | Ours (`src/fpnet_train.py`) | Public (script) | Plan |
|---|---|---|---|
| Loss | BCE | BCE + 1.0 × window-contrastive (K=63, ±10 ppm, fp32 centred /√nbits) | add (Task 3.1) |
| Augmentation | none | peak dropout U(0,0.3), intensity ×e^N(0,.25), m/z ±5 ppm | add (Task 3.2) |
| Input view | single spectrum | single (s2) and merged (m1, merge_p 0.6) models, averaged | add merged (Task 3.3) |
| Steps / selection | 72k, best `window_mrr` per epoch on 65% drug-like val | best hard-neg top-1 every 2k steps; peak ~12-24k | validate every 2k on an NP-only val (Task 3.4) |
| LR schedule | cosine to 0, betas default | cosine to 2% floor, betas (0.9, 0.98) | copy |
| Data | all train except 2,250 cohort structures | unknown filtering; held out ~1,931 structures incl. np-examples [F] | keep ours (leak-free) |
| Architecture | identical (public FPNet) | identical | keep |
| Bits | 6,929 from train keys | 6,930 in [0.5%, 99.5%] train frequency | keep (6,911 overlap) |

### Task 3.1: Window negatives and the contrastive loss

**Files:** Modify `src/fpnet_train.py`; Test `tests/test_fpnet_train.py`.

**Interfaces — produces:** `sample_window_negatives(neutral_mass: np.ndarray, pos_rows: np.ndarray, k: int,
ppm: float, rng) -> np.ndarray[int64] (len(pos_rows), k)`; `contrastive_loss(z: Tensor (B, nbits),
cand_fp: Tensor (B, k+1, nbits) float, col 0 = positive) -> Tensor scalar`.

- [ ] **Failing tests**

```python
def test_window_negatives_stay_in_window_and_never_return_the_positive():
    mass = np.array([100.0, 100.0001, 100.0002, 300.0])
    rng = np.random.default_rng(0)
    negs = fpnet_train.sample_window_negatives(mass, np.array([0, 3]), k=8, ppm=10.0, rng=rng)
    assert negs.shape == (2, 8)
    assert set(negs[0]) <= {1, 2}                                  # same window, not the positive
    assert ((negs[1] >= 0) & (negs[1] < len(mass))).all()          # lone structure -> random pool rows


def test_contrastive_loss_is_finite_for_large_logits_and_prefers_the_positive():
    nbits = 800
    pos = torch.ones(nbits); neg = torch.zeros(nbits)
    z = torch.full((1, nbits), 5.0)
    good = fpnet_train.contrastive_loss(z, torch.stack([pos, neg, neg])[None])
    bad = fpnet_train.contrastive_loss(z, torch.stack([neg, pos, neg])[None])
    assert torch.isfinite(good) and good < bad
```
- [ ] **Implement**

```python
def sample_window_negatives(neutral_mass, pos_rows, k, ppm, rng):
    """k decoys per positive from the pool's ±ppm window (pool sorted by mass); random rows when the
    window holds only the positive. Public recipe (plan 2026-09-26, Phase 3)."""
    mass = neutral_mass[pos_rows]
    tol = mass * ppm / 1e6
    lo = np.searchsorted(neutral_mass, mass - tol, "left")
    hi = np.searchsorted(neutral_mass, mass + tol, "right")
    out = np.empty((len(pos_rows), k), dtype=np.int64)
    for r, (a, b, p) in enumerate(zip(lo, hi, pos_rows)):
        if b - a <= 1:
            out[r] = rng.integers(0, len(neutral_mass), k)
            continue
        c = rng.integers(a, b, k)
        same = c == p
        c[same] = np.where(c[same] + 1 < b, c[same] + 1, a)
        out[r] = c
    return out


def contrastive_loss(z, cand_fp):
    raw = torch.bmm(cand_fp.float(), z.float().unsqueeze(-1)).squeeze(-1)
    scores = (raw - raw.mean(dim=1, keepdim=True)) / math.sqrt(z.shape[1])
    return F.cross_entropy(scores, torch.zeros(len(z), dtype=torch.long, device=z.device))
```
  (`pool.neutral_mass` is already sorted — `save_pool` sorts by mass, pinned in `_toy`.)
- [ ] In `train()`: new `TrainConfig` fields `contrastive_k: int = 0`, `contrastive_lam: float = 1.0`,
  `contrastive_ppm: float = 10.0`; when `k > 0`, draw negatives for `target_rows[batch]`, build
  `cand_fp` by unpacking `fp_packed[[pos, *negs]]`, add `lam * contrastive_loss(logits.float(), cand_fp)`
  to the BCE, both **outside** autocast. `main()` gains `--contrastive-k`. Extend
  `test_training_learns_the_toy_problem` with a `contrastive_k=2` variant that must still learn.
- [ ] `python -m pytest tests -q`; commit.

### Task 3.2: Augmentation

**Interfaces — produces:** `augment(mz, it, pad, rng) -> (mz, it, pad)` on numpy batch arrays.

- [ ] **Failing test**

```python
def test_augment_keeps_at_least_one_peak_and_jitters_within_ppm():
    rng = np.random.default_rng(0)
    mz = np.full((64, 3), 300.0, np.float32); it = np.ones((64, 3), np.float32); pad = np.zeros((64, 3), bool)
    m2, i2, p2 = fpnet_train.augment(mz, it, pad, rng)
    assert (~p2).any(axis=1).all()
    assert np.abs(m2 / 300.0 - 1).max() < 5e-5 and (i2 > 0).all()
```
- [ ] **Implement** (public constants): per-row dropout rate `rng.uniform(0, 0.3, (B, 1))`, `pad |= ~keep`;
  `it *= exp(N(0, 0.25))`; `mz *= 1 + N(0, 5e-6)`; rows left all-padded get their first peak back. Apply
  to the numpy arrays before `fpnet.batch_inputs` builds tensors — refactor `batch_inputs` into
  `batch_arrays(enc, rows) -> tuple[np.ndarray, ...]` + tensor conversion so both paths share it; the
  existing `test_fpnet.py` tests pin unchanged outputs. `TrainConfig.augment: bool = False`, `--augment`.
- [ ] Tests; commit.

### Task 3.3: Merged view (train and inference)

**Interfaces — produces:** `spectra_store.merge_peaks(peak_lists: list[tuple[np.ndarray, np.ndarray]],
max_peaks=128) -> tuple[np.ndarray, np.ndarray]` (m/z within 0.005 fused, stronger kept, top-`max_peaks`
by intensity, sorted by m/z, intensities re-normalised to max 1 then sqrt as `prep_peaks`);
`fpnet.predict_molecule_logits_merged(model, df_molecule) -> np.ndarray | None`;
`submission.build_channel2_submission(..., fpnet_views: list[tuple[Path, str]] | None)` where each item is
`(checkpoint, "single" | "merged")`, logits averaged across views (all views must share one bit set).

- [ ] **Failing tests:** merge of two identical spectra returns that spectrum; one usable spectrum →
  equals `prep_peaks` of it; all peaks above precursor + 1.5 → `None`; `fpnet_views` with a single and a
  merged tiny model runs end-to-end on `_channel2_fixture` and a mismatched `nbits` raises `ValueError`.
- [ ] **Implement** merge following the public `_merge_peaks` (normalise each spectrum to its max
  first); metadata for the merged input = median precursor, first row's adduct/instrument, CE 25.0,
  mean polarity — as the public notebook feeds `m1`.
- [ ] Training side: `TrainConfig.merge_p: float = 0.0`; with probability `merge_p` a training row is
  replaced by 2-4 rows of the same structure merged (group index built once from `rows_frame`, set-based,
  seeded). Test on `_toy`: with `merge_p=1.0` a batch's inputs have more peaks than a single spectrum.
- [ ] Tests; commit.

### Task 3.4: Step-based validation on NP chemistry, best-only saving

- [ ] `TrainConfig.val_every: int | None = None` (steps); when set, validate every `val_every` steps and
  save `best.pt` only on improvement of **hard-negative top-1** (positive vs K window decoys, fixed
  seeded decoys so the metric is comparable across checks) **and** report `window_mrr`.
- [ ] Internal validation set for selection = internal-val molecules **not** measured only by
  `enveda-180` (spec: ~34.5% of internal val; ≈4,700 structures). Test: `validation_rows(...,
  exclude_only_libs=("enveda-180",))` drops a molecule whose every row is enveda-180 and keeps a molecule
  with one riken row.
- [ ] Checkpoint keeps `step`; a test loads a checkpoint that also carries `opt` weights-only (Review
  Focus 1). Commit. Re-version `casmi2026-src` (ask).

### Task 3.5: Kaggle training runs (asks; sequential; one variable each)

Pre-registered run list (each ≤ 11.3 h, `--max-hours`; stop earlier via best-only saving):

| Run | Flags | Compare against | Prediction (write before) |
|---|---|---|---|
| R1 `s_ctr_aug` | `--contrastive-k 63 --augment --val-every 2000 --epochs 3` (≈27k steps) | public s2 on LB at the Phase 2 best v | R1 ≥ public − 0.006; if < ours `all` (0.269), stop and diff recipes |
| R2 `m_ctr_aug` | R1 + `--merge-p 0.6` | R1 alone vs R1 + R2 averaged on LB | pair > R1 by ≥ +0.006 [F: +0.019] |
| R3 (only if R1 < public − 0.006) | R1 without `--augment` | R1 | isolates augmentation |

- [ ] Before each LB submission of a retrained model: the local filter must pass (loads, bits match,
  leak check, f·z-alone on Report A within 0.05 of public s2 — a filter, not a gate).
- [ ] New `kaggle/fpnet_train_<run>/` kernels copied from `kaggle/fpnet_train_all/` with `EXTRA_ARGS`;
  download with `kaggle kernels output ... -p models/fpnet/<run>` and flatten.
- [ ] After the axis is settled: a **final fit** including the 2,250 cohort structures (only for the
  shipped model; no longer measurable locally — record it).

### Task 3.6: Record and close

- [ ] README Progress log entries for every LB result with its pre-registered prediction; ledger lines;
  notebook 05 findings; update `RESOURCES.md` with the extracted public recipe (source notebook URL,
  licence of the weights, the script being quoted as reference only).
- [ ] If R1/R2 beat public on LB: ship them (they are leak-audited and ours); otherwise keep the public
  weights shipped and record B2 as "recipe reproduced / not reproduced".

---

## Decision points for the user (morning)

1. Approve Task 0.1 download (290 MB) and the four Day-1 submissions P0-P3 (with the README predictions).
2. Approve shipping public s2 v=1 as `SHIPPED_PARAMS` and merging `subproject-b-fpnet` (Task 0.3).
3. Approve the diagnostic-only 5th look at Report A (Task 1.0).
4. Phase 3 GPU budget: R1 + R2 ≈ 2 × 4-8 h of the weekly Kaggle quota.

## Self-review notes

- Covers the four asked items: diagnosis with ordered cheap checks (Phase 1, first = public through the
  harness, Task 1.1), validation policy and submission use (Phase 2), retrain grounded in the extracted
  public script (Phase 3), shipping/merge (Task 0.3).
- Unknowns kept as unknowns: the public training data filtering and exact held-out set ([F]/[H]); our
  determinism ([H], measured by P1); the public/private LB split size (not stated in `overview.txt`).
