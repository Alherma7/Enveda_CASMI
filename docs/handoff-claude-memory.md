# Traspaso a otro ordenador — memoria de Claude y estado (2026-10-15)

Este archivo reúne todo lo que Claude tenía guardado fuera del repo (memorias persistentes de
`~/.claude/projects/C--Users-alher-Desktop-Enveda-CASMI/memory/`). No había `CLAUDE.md` local ni global.
En el iMac, para que Claude las recupere, se pueden copiar las secciones de abajo a archivos `.md` en
`~/.claude/projects/<ruta-del-repo-en-el-mac>/memory/` (un archivo por sección, nombre = título de la sección),
o simplemente pedirle a Claude que lea este documento al empezar.

## Resumen: qué estábamos haciendo, qué queda, siguiente paso

- **Referencia en el LB:** v35, **0.359** (kernel `kaggle/fpnet_submission`, `RANKER = GATEFREE_BAG` con
  Clase 1 al 80 %, `ISDB_RANKER_U = 0.25`).
- **Decisión vigente (decision-log, punto 20, 2026-10-13):** pipeline propio, pieza a pieza, sin piezas públicas
  ya hechas. Final realista ~0.37–0.38.
- **Única pieza que ha sobrevivido:** el ranker **sin `class1_tims`** (hoja
  `docs/research/2026-10-13-ranker-without-tims-sheet.md`, notebook 26). Pasa su regla prefijada: Clase 2 +0.0089
  [+0.003, +0.015]; LB esperado ~+0.003.
- **Cerrado / no demostrado:** simuladores (ICEBERG/GLACIER como entrenamiento), compuerta de clase, comparador
  aprendido MS2DeepScore (su ganancia en report A era el efecto del número de referencias; punto 21).
- **Notebooks 25 y 26:** ya ejecutados por el usuario y hallazgos rellenados (commit 9f4dd98).
- **Siguiente paso previsto:** la bolsa final del ranker sin `class1_tims` **ya está entrenada y guardada** en
  `models/ranker/ranker_gf_ra_notims_0.615_s{0..4}.txt` (+ `_check.parquet`), pero **no está subida a Kaggle ni
  enchufada al kernel**. Queda:
  1. Copiar esos 10 archivos a `ranker_stage/` y versionar el dataset `alherma7/casmi2026-ranker`
     (`kaggle datasets version -p ranker_stage -m "..." `; esperar ~5 min antes de lanzar el kernel).
  2. En `kaggle/fpnet_submission/fpnet_submission.py`, apuntar `RANKER` a
     `[f"ranker_gf_ra_notims_0.615_s{i}.txt" for i in range(5)]` (el resto igual que v35), escribir la predicción
     antes de enviar (esperado 0.359 + ~0.003, dentro del ruido de ~0.008 por molécula) y enviar (pedir permiso).
  3. Después: elegir la siguiente pieza propia (ninguna tiene aún evidencia propia).
  - Si hubiera que **reentrenar** la bolsa (p. ej. en el Mac):
    `python scripts/train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615 --data-c1t <carpeta vacía> --final-bag --save-as ranker_gf_ra_notims_0.615`
    (comprobar los flags exactos en el docstring del script y en la hoja; ~15 min CPU).
- **Pendiente de mantenimiento:** ver `docs/decision-log.md` §6.

## Notas para el Mac (iMac M4, sin CUDA)

- El `environment.yml` fija `torch==2.14.0+cu126` con índice CUDA: en Mac instalar `torch==2.14.0` normal (CPU/MPS).
  La versión de cada paquete está en el `pip freeze` que se entrega aparte.
- Los kernels de envío corren en Kaggle sin GPU, así que no hace falta CUDA para enviar.
- `data/raw/train.parquet` (2.9 GB) no va en el lote mínimo: descargarlo con
  `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw/` y descomprimir.
- El modelo MS2DeepScore del comparador (línea cerrada) está en Zenodo 10.5281/zenodo.13897744.
- Credenciales de Kaggle: crear un token nuevo en el Mac (`~/.kaggle/`), no se copian.

## Datos (se pasan por Google Drive, fuera de git)

- `casmi_core.tar` (0.57 GB): lo único necesario para seguir: `models/ranker`, `ranker_stage/`, `src_stage/`,
  las tablas `ranker_gfi` + `ranker_gfi_c1` (las que usa la bolsa sin `class1_tims`, entrenada con
  `--isdb-control`), `test.parquet`, `sample_submission.csv` y las subcarpetas de resultados que leen los
  notebooks 20–26 (más los `history.csv` de FPNet).
- `casmi_closed_lines.tar` (2.5 GB): opcional; tablas `ranker_gf*`, `*_c1t`, `e180`, `pj` y datos de líneas
  cerradas (comparator, glacier, iceberg, pubchem_join, diag, libmatch, CASMI 2017).
- `rest1`…`rest8_*.tar`: el resto en bloques de 8 GB como mucho; solo hacen falta si se retoma una línea concreta.
  `rest1_raw_descargable` no hace falta subirlo: se vuelve a bajar de Kaggle o de la fuente original.
- `SHA256SUMS.txt` lleva el hash de cada `.tar`. En el Mac, en la carpeta de descarga:
  `shasum -a 256 -c SHA256SUMS.txt --ignore-missing` y luego `tar -xf casmi_minimal.tar -C <raíz del repo>`.
  Al descomprimir hace falta el espacio del `.tar` más el de su contenido: borrar cada `.tar` en cuanto esté extraído.

---

# Memorias completas (copia literal)

## MEMORY.md (índice)

- [Never run concurrent conda operations](feedback_never_run_concurrent_conda_operations.md) — corrupted base Anaconda when a controller conda op raced a subagent's conda op
- [Local conda can't resolve __win virtual package](project_local_conda_cannot_resolve_win_virtual_package.md) — conda 24.11.3 fails any conda-forge win-64 pkg needing `__win >=10`; use pip wheel instead
- [CASMI 2026 competition overview](project_casmi2026_overview.md) — Kaggle MRR@25 task, 3 novelty classes, Class 1 near-solved, score differential is in Class 2/3
- [CASMI 2026 dataset gotchas](project_casmi2026_dataset_gotchas.md) — test.parquet is a dummy, split by inchikey14, noise floor, collision_energy_ev vs orig
- [CASMI 2026 rules clarifications](project_casmi2026_rules_clarifications.md) — host-approved: external compute, PubChem subset packaging, pretrained model licensing, CFM-ID 4 OK (2026-09-28)
- [CASMI 2026 top public solution](project_casmi2026_top_solution.md) — 4-channel retrieval+rerank architecture (0.339 MRR@25), what didn't work
- [CASMI 2026 discussion docs location](reference_casmi2026_discussion_docs.md) — where exported Kaggle threads/notebooks live under discussion/
- [User is not a chemist](user_not_a_chemist.md) — explain domain/business context in plain language first, not chemistry jargon
- [CASMI 2026 progress checkpoint](project_casmi2026_progress.md) — latest 2026-10-13 (closed, commit 00efb32): reference v35 LB 0.359; user decided own pipeline piece by piece; only surviving piece = ranker without class1_tims (bag saved, not uploaded); simulators, class gate, comparator closed; next = choose the next piece
- [Verify subagent reports before trusting](feedback_verify_subagent_reports_before_trusting.md) — a fork fabricated a full report with 0 tool_uses; always sanity-check via git diff/mtime
- [Notebooks en castellano, formato de 4 partes](feedback_notebooks_in_spanish_four_part_format.md) — analizamos / buscamos / encontramos / significa para el proyecto
- [CASMI 2017 external data (local)](reference_casmi2017_external_data.md) — where it is, format quirks, 90.5% of its molecules already in train
- [Validate the proxy before deciding](feedback_validate_proxy_before_deciding.md) — process failure behind the reversals + 5 safeguards (Opus review 2026-09-21)
- [Notebook collaborative execution](feedback_notebook_collaborative_execution.md) — no autonomous SDD subagents for notebook tasks; user runs cells, Claude fills findings; never load real train.parquet in smoke-test scripts
- [Stress-test skewed real data](feedback_stress_test_skewed_real_data.md) — a random reduced sample can hide O(n^2)/re-filter bugs that only appear on real "hub" outliers (99-min Task 9 hang)
- [Don't over-verify under time pressure](feedback_dont_oververify_under_time_pressure.md) — skip a redundant slower verification pass when the change (e.g. print-only) can't have altered already-proven logic
- [Match dtype, not just shape, in repros](feedback_match_dtype_not_just_shape_in_repros.md) — a same-sized synthetic test with the wrong dtype gave a false "not the bottleneck" (np.isin object vs int), sent the real GroupKFold hang investigation down the wrong path for hours
- [Use SendMessage to continue agents](feedback_use_sendmessage_to_continue_agents.md) — Agent has no `to` param and always spawns a new agent; calling it to "message" an existing one created 2 duplicate concurrent agents
- [Kaggle actions: ask + give links](feedback_kaggle_actions_visibility.md) — local kaggle CLI acts as user's account; ask before push/submit, always share the web URL to follow
- [Kaggle as compute fallback](feedback_kaggle_as_compute_fallback.md) — if a bigger pool/heavy job doesn't fit locally, build it on Kaggle rather than drop it
- [CASMI 2026 submission quota](project_casmi2026_submission_quota.md) — 5 Kaggle submissions/day; OK to submit several variants, LB is info not the selector
- [Kaggle GPU quota 30h/week](feedback_kaggle_gpu_quota.md) — don't launch Kaggle jobs speculatively; tie GPU runs to an approved plan and state hours
- [Heavy jobs in the user's terminal](feedback_heavy_jobs_in_user_terminal.md) — Claude Code reaps Claude-launched background jobs under memory pressure; give the command + make it resumable
- [Public v4 pipeline 0.353-0.366](project_casmi2026_public_v4_pipeline.md) — Özer's public v4g/v4h (ranker 160 feats + ICEBERG/GLACIER + PubChem gate) beats our 0.317 by ~0.05
- [Learn, don't copy](feedback_learn_not_copy.md) — reimplement public notebooks' ideas in our pipeline; never submit/build on others' pipelines
- [Check on LB when local gate says no](feedback_check_on_lb_when_local_gate_says_no.md) — FPNet failed the local gate, I advised not submitting, LB went 0.245->0.269; cheap LB checks beat a weak proxy
- [Gate-free ranker autonomy (2026-10-01)](project_casmi2026_gatefree_ranker_authorization.md) — everything autonomous except competition submissions; scope = Özer step 2 ranker only
- [Experiment budget and direction](feedback_experiment_budget_and_direction.md) — after days without LB gain: experiment sheet before >1 h, validated proxy only, max 2 fails per line, keep user oriented
- [Learning trail, not just score](feedback_learning_trail_not_just_score.md) — every line needs a notebook the user runs + a stated evidence base (paper / public notebook / own measurement); none after 2026-10-01
- [Consistent LB adoption bar](feedback_consistent_adoption_bar.md) — same bar for consecutive add-on probes; stricter bar on v23 made adoption order-dependent (2026-10-02)
- [No full test suite just to orient](feedback_no_full_test_suite_to_orient.md) — on "where are we / continue", answer from checkpoint + git status; the 4-min pytest run only after code changes or before a commit
- [CASMI 2026 ceiling estimate](project_casmi2026_ceiling_estimate.md) — LB #2 says ceiling 0.76 analytical / ~0.55 realistic and no extra data needed (2026-10-12)
- [Public LB size + popularity trap](project_casmi2026_public_lb_size_and_popularity_trap.md) — LB ≈ 130 molecules (1 molecule ≈ 0.008); popularity prior overrated on np-examples = our report A (2026-10-12)
- [Public frontier read 2026-10-12](project_casmi2026_public_frontier_2026_10_12.md) — top 0.491, public notebooks 0.438, we 0.359 (rank 1320/3110); which public steps are replicated vs noise
- [GitHub private backup](reference_casmi2026_github_remote.md) — github.com/Alherma7/Enveda_CASMI, must stay private; Claude's git push is blocked, the user pushes
- [Wait after re-versioning a Kaggle dataset](feedback_wait_after_dataset_reversion.md) — kernel pushed 2 min after `datasets version` failed with an empty log; wait ~5 min, re-push once before debugging
- [Check third-party model inputs before a negative](feedback_check_third_party_model_inputs_before_negative.md) — raw spectra made MS2DeepScore fail a test it passes when cleaned as documented; get a fresh review before closing a line


---

## feedback_check_on_lb_when_local_gate_says_no

---
name: feedback-check-on-lb-when-local-gate-says-no
description: "A local gate \"no\" is not enough to skip a cheap Kaggle check; FPNet failed the local gate and was predicted neutral, but scored +0.024 on the LB"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 92e4fe65-c5cf-4f22-8f5a-9cd3f5d76bac
  modified: 2026-09-25T15:24:58.053Z
---

On 2026-09-25 FPNet (`all`, v=1) failed the report-cohort gate: np-examples Class 1 came out at -0.022. I predicted an LB change of -0.003..+0.002 and advised the user NOT to submit it. The user pushed to submit anyway, and the LB went **0.245 -> 0.269 (+0.024)**, 4x the resubmission noise. The user pointed out that I had told them it wouldn't improve.

**Why:** np-examples is a weak proxy for the hidden test, and it had already mispredicted once before. For Channel 2 it predicted about +0.19 and the LB gave +0.094. My expected-value arithmetic also assumed ~17% test-like Class 1 behaving like np-examples. Submissions are cheap (5/day, see [[project-casmi2026-submission-quota]]).

**How to apply:**
- When a local gate rejects a change and a Kaggle submission costs only a slot and some waiting, recommend the LB check. Don't argue it's "indistinguishable".
- Pre-register the prediction first ([[feedback-validate-proxy-before-deciding]]).
- Treat a refuted prediction as evidence against the local proxy, not as noise.
- Still ask before every push/submit ([[feedback-kaggle-actions-visibility]]).


---

## feedback_check_third_party_model_inputs_before_negative

---
name: feedback-check-third-party-model-inputs-before-negative
description: "Before declaring a negative result with a pretrained third-party model, verify the inputs follow its documented preprocessing; and get a fresh independent review before closing a line"
metadata:
  node_type: memory
  type: feedback
  originSessionId: a69751d1-4854-4505-a045-3fa635ddf829
  modified: 2026-10-13T14:15:48.118Z
---

On 2026-10-13 I ran a premise with the pretrained MS2DeepScore model feeding it raw peak lists, got "does not pass" and wrote the line as closed. The user then asked for a fresh review of the whole ordering line ("quizás hay algo que no es correcto"); an independent audit agent found that the model's README requires cleaning the spectra first (matchms CLEAN_PEAKS: timsTOF spectra carry hundreds of sub-1 % noise peaks that swamp a model taking sqrt intensity per bin). Re-run as documented, the same pre-registered test PASSED in both judges (report A +0.071, test instrument +0.056 vs +0.015 / +0.030 raw).

The same day, fresh independent reviews requested by the user also caught: a mislabelled "unseen by the simulator" subgroup that had inflated GLACIER (+0.019 -> +0.003), and a class-gate experiment that failed its own kill switch before any code was written.

**Why:** a wrong negative closes a line for good; the user explicitly values going carefully over speed ("vayamos con cautela para no perder horas en suposiciones erróneas") and asked for fresh reviews three times in one day.

**How to apply:**
- With any third-party pretrained model, read its preprocessing requirements (README / training pipeline) and apply them before measuring; record the exact preprocessing in the script. A single-feature score that is worse than a simple baseline is a hint that the input is wrong, not only that the model is weak.
- Before writing "closed" on a line, and before spending GPU or many hours on a sheet, offer or run an independent read-only review (one agent auditing correctness, one challenging the conclusion), then spot-check its main claims myself before accepting them ([[feedback-verify-subagent-reports-before-trusting]]).
- State negatives as "not passed as run" until the run itself has been audited. Related: [[feedback-validate-proxy-before-deciding]].

**Addendum (same day):** the corrected MS2DeepScore 'pass' was itself overturned hours later by another fresh review: its features were maxima over each candidate's reference spectra, so they carried the reference COUNT (the 'well-documented molecule' effect already rejected on 2026-10-08); with the count in the base the gain was +0.002, not +0.071. So the same care applies to POSITIVES: before believing a new feature, control for any quantity it is an aggregate over (count of references, of spectra, of candidates), and re-check earlier rejected confounds.


---

## feedback_consistent_adoption_bar

---
name: feedback-consistent-adoption-bar
description: Use the same LB adoption bar for consecutive add-on probes; a stricter bar for the second one made the result depend on submission order
metadata:
  node_type: memory
  type: feedback
  originSessionId: 94ecdb72-b70c-4764-aed3-c82cbd4a6d22
  modified: 2026-10-02T10:14:06.158Z
---

On 2026-10-02 the ISDB positive term (v22) was adopted with "LB >= previous reference (not worse)", but the follow-up
negative-ISDB probe (v23) got a stricter pre-registered bar ("beat v22 by >= 0.013"). v23 scored 0.330 vs v22 0.327:
rejected by its bar, though under v22's bar it would have been adopted had it been submitted first. The user asked
"if we had launched v23 first, wouldn't it have won?" and decided to adopt v23 (recorded as a post-LB correction).

**Why:** asymmetric bars make adoption depend on submission order, not evidence. A failed confirmation on a cohort
that cannot see the effect (report B coverage barely changed) is not evidence against it.

**How to apply:** when pre-registering an LB probe that adds a cheap, no-harm component on top of the reference, use
the same bar as the reference got, unless there is a stated reason; check that the confirmation cohort can actually
detect the effect (coverage/exposure) before letting it veto. Related: [[feedback-validate-proxy-before-deciding]],
[[feedback-check-on-lb-when-local-gate-says-no]].


---

## feedback_dont_oververify_under_time_pressure

---
name: feedback-dont-oververify-under-time-pressure
description: "When a fix is already logically proven (syntax-checked + identical to already-tested logic), don't launch another redundant, slower verification pass — especially when the user is already frustrated about wasted time"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 91123a27-bac1-455a-8139-d33a42db74d6
  modified: 2026-09-22T11:33:55.071Z
---

During the CASMI 2026 Task 9 performance-incident session (2026-09-22), after adding progress-print
instrumentation to notebook cells (pure `print()` additions to code already verified correct via a
plain-script smoke test), I launched a second verification pass using `nbclient` to execute the actual
notebook cells end-to-end. This spun up a real Jupyter kernel subprocess with its own overhead, got
stuck/slow (timed out at 300s+ producing zero output — likely `nbclient` output buffering or kernel
startup overhead, never diagnosed), and the user called it out directly: "estás haciendo un montón de
pruebas que luego no sirven" (you're running a bunch of tests that end up not being useful).

**Why this was wrong:** the changes being verified were print statements only, added to logic already
executed successfully moments earlier via a simpler script. Print statements cannot change control
flow or computed values — syntax-checking them (`ast.parse`) plus knowing the underlying logic is
unchanged was already sufficient confidence. Launching a second, heavier, slower verification
mechanism (nbclient + real kernel) added no new information, cost more wall-clock time, and — happening
right after the user had just lost 74 minutes to a stuck run — compounded exactly the frustration this
session was already managing.

**How to apply:** before launching another verification pass, ask "what NEW risk does this actually
check that the previous pass didn't?" If the answer is "none, it's just a different mechanism for the
same claim," skip it. This applies doubly when the user is already frustrated about lost time or has
just said to stop testing — the cost of one more redundant test is not just the time it takes, it's
also trust. Prefer the cheapest sufficient check (syntax validation, a diff review) over re-running a
slower end-to-end harness when the underlying logic hasn't changed. See
[[feedback_stress_test_skewed_real_data]] for the companion lesson (verify BEFORE trusting a smoke
test, not after — this note is about not over-verifying once trust is already earned).


---

## feedback_experiment_budget_and_direction

---
name: feedback-experiment-budget-and-direction
description: "After days of compute with no LB gain the user was lost and frustrated — every experiment needs a written sheet, a validated proxy, a per-line failure budget"
metadata:
  node_type: memory
  type: feedback
  originSessionId: a0900e53-5e01-4509-b31f-d05a819dfdf5
  modified: 2026-10-01T15:16:56.368Z
---

On 2026-10-01 the user said "llevamos días gastando gpu y recursos en local sin ninguna mejora, ahora mismo no sé bien qué está sucediendo" after 9 submissions (09-28..10-01) without beating 0.317, and asked for a diagnosis "para no seguir dando tumbos". Root cause found: all ranker variants traded Class 1 vs Class 2 through the library signal (see [[project-casmi2026-progress]], decision log "Diagnóstico 2026-10-01").

**Why:** I proposed each experiment in isolation, kept using local filters known to fail for learned models, and ran a 6 h build before a 1-minute premise check (FPNet in-sample leak).
**How to apply:**
- Before any experiment > 1 h, write: lever, expected gain with its evidence, cheap premise checks already run, cost.
- Spend compute only on changes the local proxy is validated to measure (2026-10: FPNet quality); others go to LB only if cheap.
- Max 2 failed experiments per line, then close it in the decision log.
- Keep the user oriented: periodic plain-language summary of LB trajectory and compute spent ([[user-not-a-chemist]]).
- LB differences < ~0.013 are noise.


---

## feedback_heavy_jobs_in_user_terminal

---
name: feedback-heavy-jobs-in-user-terminal
description: "Claude Code's memory-pressure reaper kills long background jobs Claude launches; heavy real-data runs belong in the user's own terminal"
metadata:
  node_type: memory
  type: feedback
  originSessionId: afc2aa70-21f2-4b21-b206-1796270d54c2
  modified: 2026-09-28T07:32:15.662Z
---

On 2026-09-28 the real ranker dataset build (scripts/build_ranker_dataset.py, ~1.5-2 h, full train reference) was launched by Claude as a background Bash task and was killed at ~22 min by Claude Code's "system low on memory" reaper — nothing written, all work lost. Notebook 05's T2 collect died the same way on 2026-09-26.

**Why:** background shells started by Claude are reaped under memory pressure (disable only via CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1 at Claude Code startup); this machine pages past ~5.4 GB.

**How to apply:** give the user the command to run in their own terminal for any multi-hour real-data job, and make such scripts resumable (write each chunk to disk, skip finished chunks). Never restart a reaped job on my own. Related: [[feedback-notebook-collaborative-execution]], [[feedback-kaggle-as-compute-fallback]].


---

## feedback_kaggle_actions_visibility

---
name: feedback-kaggle-actions-visibility
description: "The local kaggle CLI acts as the user's account (alherma7); ask before pushing/submitting and always give the web link to follow along"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 35a4ece7-fbe0-44ab-87c5-0807f8c8b112
  modified: 2026-09-23T08:38:18.138Z
---

The machine has a Kaggle access token (`C:\Users\alher\.kaggle\access_token`, user `alherma7`), so any `kaggle` CLI call acts on the user's account. On 2026-09-23 I uploaded a private dataset + kernel without asking first; the user was surprised ("¿cómo has accedido a mi kaggle?") and said they didn't know how to review what I was doing there. They then allowed me to continue.

**Why:** pushing to their account is outward-facing and they want visibility/control.
**How to apply:** before any kaggle push/version/submit, say what will be uploaded and ask; after each action give the kaggle.com URL where they can see it (kernel page → Logs/Output tabs, competition "Submissions" page). Never submit to the competition without explicit per-submission approval. Windows gotcha: `kaggle datasets create -p` breaks with absolute paths — cd into the parent and pass a relative path. See [[project-casmi2026-progress]].


---

## feedback_kaggle_as_compute_fallback

---
name: feedback-kaggle-as-compute-fallback
description: "If a bigger candidate base (e.g. filtered PubChem) or heavy job doesn't fit locally, build/run it on Kaggle instead of dropping it"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f6866629-1bfc-47bf-9d14-79575cabeedf
  modified: 2026-09-24T07:53:47.079Z
---

The user said (2026-09-24): "podemos usar kaggle si no es posible añadir una base más grande en local."

**Why:** the local machine pages past ~5.4 GB RSS (train's spectral columns alone are 6 GB); a PubChem-scale pool (~150x the COCONUT candidate lists) likely won't fit, and the user doesn't want that to rule the idea out.

**How to apply:** when a design step is blocked by local memory/disk (pool expansion, fingerprinting millions of structures, model training), propose a Kaggle notebook/dataset route rather than shrinking the idea. Still ask before any kaggle push/submit and share the URL ([[feedback-kaggle-actions-visibility]]); PubChem subsets packaged as a Kaggle dataset are host-approved ([[project-casmi2026-rules-clarifications]]).


---

## feedback_kaggle_gpu_quota

---
name: feedback-kaggle-gpu-quota
description: "Kaggle GPU quota is 30h/week; don't launch Kaggle jobs speculatively or \"just to use the GPU\""
metadata:
  node_type: memory
  type: feedback
  originSessionId: afc2aa70-21f2-4b21-b206-1796270d54c2
  modified: 2026-09-28T06:07:32.877Z
---

Kaggle GPU is limited to 30 h/week (week of 2026-09-28: ~9 h already used at session start). User declined launching extra FPNet seed training "por lanzar" in parallel with designing the ranker.

**Why:** the quota is scarce and needed for runs that are justified by a design/plan, not for filling idle GPU time.

**How to apply:** only propose Kaggle GPU runs tied to a concrete need in an approved plan, and state the estimated GPU hours against the remaining weekly quota. Complements [[feedback-kaggle-as-compute-fallback]] and [[feedback-kaggle-actions-visibility]].


---

## feedback_learn_not_copy

---
name: feedback-learn-not-copy
description: "CASMI goal is learning — reimplement ideas from public notebooks in our own pipeline; never submit or build on someone else's pipeline"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 4e8980e2-6ecd-439e-ac5b-7152bfcf87e2
  modified: 2026-09-29T15:13:30.135Z
---

When a stronger public solution appears (e.g. Özer's 0.354-0.366 pipeline, [[project-casmi2026-public-v4-pipeline]]), do not propose submitting it as-is or building on top of it. Read it to understand *why* it works, then reimplement the idea in our own code and validate it our way.

**Why:** the user said (2026-09-29) "buscamos aprender no copiar" — a borrowed score is not their work; the value of the competition for them is understanding.

**How to apply:** public code = reference material for diagnosis and ideas (as with the Class-1 reweighting found by reading Özer's engine). Credit the source in README/commits when an idea comes from it. Leaderboard gains only count if they come from our own implementation.


---

## feedback_learning_trail_not_just_score

---
name: feedback-learning-trail-not-just-score
description: Goal is score AND learning; every experiment line needs a notebook the user runs plus a stated evidence base (paper vs public notebook vs own measurement)
metadata:
  node_type: memory
  type: feedback
  originSessionId: e937968f-95c7-4416-b287-336329b0656b
  modified: 2026-10-04T08:39:13.386Z
---

The user's goal in CASMI 2026 is to improve the score **without losing the learning along the way**. On 2026-10-04 they said (my translation): "we have done many experiments without any solid base behind them nor notebooks to visualise what was achieved" and asked whether the decisions of the last days were based on verified scientific documents.

**Why:** from 2026-10-01 to 2026-10-03 every line (gate-free ranker, ISDB, FPNet v2, PubChemLite, combination rules, PubChem channel, generation) was measured with scripts and written only into experiment sheets / the decision log; no notebook after 09 (and 09 itself was left as an unfilled skeleton). RESOURCES.md (the literature file) was last updated 2026-09-26. The experiment sheets replaced the notebook instead of preceding it, and the user lost orientation. Recent decisions rested on public competition notebooks, own local measurements and LB probes, not on papers.

**How to apply:**
- Sheet first (question, cost, rule), script for the heavy compute that saves tables, then a short notebook in the 4-part Spanish format ([[feedback-notebooks-in-spanish-four-part-format]]) that the user runs ([[feedback-notebook-collaborative-execution]]); no adoption decision or submission before that notebook is filled.
- For each new line state its evidence base explicitly and label it: peer-reviewed paper (cite, add to RESOURCES.md), public competition notebook/forum, or only our own measurement. Do not present forum/notebook evidence as science.
- Never leave a notebook as a skeleton when a line is stopped: fill it with the negative result.
- Explain in plain language ([[user-not-a-chemist]]); related: [[feedback-experiment-budget-and-direction]].


---

## feedback_match_dtype_not_just_shape_in_repros

---
name: feedback-match-dtype-not-just-shape-in-repros
description: "A synthetic performance repro must match the real data's exact dtype, not just its row count/shape — numpy/sklearn internals (np.isin, np.unique, etc.) have dtype-dependent fast/slow paths that a shape-only repro will miss"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 91123a27-bac1-455a-8139-d33a42db74d6
  modified: 2026-09-22T11:56:53.629Z
---

During the CASMI 2026 Task 9 incident (2026-09-22), three real runs hung for 99min, 74min, and an
unknown duration before the user got a KeyboardInterrupt traceback. The traceback pointed at
`np.isin(groups, test_group_ids)` inside sklearn's `GroupKFold`. Root cause: `df["inchikey14"].to_numpy()`
is numpy `object` dtype (boxed Python `str`), and `np.isin` on `object` dtype falls back to an
O(len(groups) * len(test_group_ids)) Python-level `__eq__` loop instead of its fast sorted/hashed path —
measured 3+ minutes for one `GroupKFold` fold at real scale (2.5M rows, ~275k groups).

**The costly mistake:** early in the investigation, I tested `GroupKFold`'s performance with a synthetic
array of the same *row count and group count* — but used **integer**-typed group labels, not strings.
That test ran in 0.8s, and I concluded `GroupKFold` was not the bottleneck, sending the whole
investigation toward wrong hypotheses (O(n^2) per-molecule loops, then memory/swapping) for hours before
the real traceback finally forced the right diagnosis.

**Why:** `np.isin`'s fast path (sorting/hashing) works fine on integers but numpy falls back to a naive
elementwise loop for `object` dtype — a real, well-documented numpy performance pitfall, but invisible
unless the repro uses the SAME dtype as production data, not just a same-sized stand-in.

**How to apply:** when writing a synthetic/reduced repro to isolate a suspected performance bottleneck,
check the real data's exact numpy dtype for every array involved (`arr.dtype`, not just `len(arr)` or
`df.shape`) and reproduce it exactly — a string column's `.to_numpy()` is `object`, not numpy's native
fixed-width unicode, and the two have very different performance profiles in `np.isin`, `np.unique`,
sorting, hashing, and anywhere else numpy chooses an algorithm based on dtype. A shape-matched but
dtype-mismatched repro can give a false "not the bottleneck" result with high confidence, which is worse
than no test at all because it actively misdirects the investigation. Companion to
[[feedback_stress_test_skewed_real_data]] (which is about row-count *distribution*/outliers) — together:
match dtype AND distribution, not just aggregate size, when building a repro.


---

## feedback_never_run_concurrent_conda_operations

---
name: feedback-never-run-concurrent-conda-operations
description: "Never run a conda operation (env create/remove/install) in the controller session while a dispatched subagent is concurrently running conda in the background — corrupted the whole base Anaconda install in the CASMI project's very first SDD task"
metadata:
  type: feedback
  originSessionId: enveda-casmi-2026-09-17
  modified: 2026-09-17T15:07:23.877Z
---

While a Task 1 implementer subagent was running `conda create`/`conda install` in the
background (setting up the `casmi2026` env), the controller session simultaneously ran a
`conda env remove` loop against several unrelated environments (cleaning up old, unused
envs at the user's request). Conda is not safe for concurrent transactions against the
same base installation: the two concurrent processes corrupted conda's own transaction
state, and one side's file-lock contention led to ~23,000 files across the ENTIRE base
environment (not just the targeted env) being renamed with a `.c~` "trash" suffix,
including `base`'s own `python.exe`/`pythonw.exe`/core DLLs — `conda` itself became
uncallable. Root cause per the implementer's own report: "killing processes to resolve
[conda cache file] locks broke Anaconda base Python" — the process-killing happened while
the controller's own conda transaction was also live.

Recoverable in this case because conda's rename-based uninstall doesn't actually delete
content until a transaction commits — a bulk script stripping the `.c~` suffix back off
every affected file (excluding `envs/`) restored `base` fully, with zero data loss. This
will not always be true; treat this as a near-miss, not evidence the failure mode is
low-stakes.

**Why:** conda's package-cache and transaction locking assumes single-writer access to a
given Anaconda root. Any two conda invocations against the same installation running at
the same time — one in a background subagent, one in the foreground controller — are an
unsafe race, independent of which specific envs each one touches, because `base` itself
(and its shared pkgs cache) is a point of contention for every environment under that
install.

**How to apply:** before dispatching any implementer subagent whose task involves
`conda create`/`conda install`/`conda remove`/`conda env remove` (or any other
transactional package manager: pip against a shared env, apt, etc. — same class of risk),
do not run any other command from that same package manager in the controller session
until the subagent reports back. If the controller has independent package-management work
to do (e.g. cleaning up unrelated environments, as happened here), either wait for the
subagent to finish first, or do the work via plain filesystem deletion of environment
directories (safe, no shared-lock contention) instead of `conda env remove` — which is
also the safer approach in general once you know it avoids this whole bug class, not just
a workaround for the concurrency case.


---

## feedback_no_full_test_suite_to_orient

---
name: feedback-no-full-test-suite-to-orient
description: "When the user asks to resume / \"where are we\", answer from the checkpoint + git status; do not run the 4-min test suite first"
metadata:
  node_type: memory
  type: feedback
  originSessionId: e9428e4f-84be-4c17-9601-85cb876a502b
  modified: 2026-10-07T07:25:21.640Z
---

On 2026-10-07 the user asked to continue with the next step and I ran the full pytest suite (~4 min, 413 tests) before answering. They interrupted: "me parece demasiado 4 min, para saber en qué punto estamos".

**Why:** the checkpoint in [[project-casmi2026-progress]] already said the tests were green; re-running them only delayed the status the user was waiting for.

**How to apply:** on a resume request, read the checkpoint and `git status`/diff (seconds) and reply with the state and the next step. Run the full suite only after changing code or right before a commit / Kaggle re-version, and say beforehand that it takes ~4 min. Related: [[feedback-dont-oververify-under-time-pressure]].


---

## feedback_notebook_collaborative_execution

---
name: feedback-notebook-collaborative-execution
description: "User prefers collaborative (not autonomous subagent-driven) execution for notebook-first plan tasks in CASMI 2026, even when the plan text recommends subagent-driven-development; smoke tests must never touch the real train.parquet"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 91123a27-bac1-455a-8139-d33a42db74d6
  modified: 2026-09-22T07:52:52.542Z
---

When a plan (e.g. `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md`) is notebook-first
per the `structuring-ml-projects` "Notebook -> src/ graduation rule" and its own header suggests
`superpowers:subagent-driven-development`, the user still wants the same collaborative pattern used
for `notebooks/01_eda.ipynb`: Claude writes the cells, smoke-tests them against a reduced copy in the
scratchpad, the user runs the real notebook in their own `casmi2026` conda env and pastes/saves the
outputs, and Claude fills in the findings/graduates code to `src/` from those pasted outputs — not a
fully autonomous implementer subagent that runs the notebook itself end-to-end.

**Why:** confirmed 2026-09-22 when offered the choice explicitly (plan's stated sub-skill vs. the
established EDA pattern) — user picked the collaborative flow. [[project-casmi2026-progress]]'s
handoff already noted this pattern for the EDA notebook; this confirms it generalizes to later
notebook-first plans (Channel 1 and beyond) despite what the plan text recommends.

**How to apply:** for CASMI 2026 notebook tasks (`notebooks/02_channel1_library_match.ipynb` and any
later notebook), do NOT dispatch subagent-driven-development/executing-plans implementer subagents
to run notebook cells. Write cells directly, smoke-test in the scratchpad with
`C:\Users\alher\anaconda3\envs\casmi2026\python.exe`, hand off to the user to run, then fill findings
and graduate `src/` modules + tests myself once outputs are pasted back. Non-notebook, fully
mechanical work (e.g. a pure `src/` refactor with no notebook prototyping step) is not covered by
this preference — ask if unsure.

**Correction (2026-09-22, Task 9):** for Channel 1's Task 9 (3,000-molecule fold sample from the
full train), I broke this pattern by running the smoke test against the REAL full `train.parquet`
myself (with a smaller `sample_size` as the only concession) instead of building a reduced copy in
the scratchpad, reasoning that the 50-structure sample used for Tasks 1-8 was too small to exercise
the fold-sampling logic meaningfully. This ran concurrently with the user's own open Jupyter kernel
(`ipykernel_launcher`, also holding memory) and the process stalled/thrashed (CPU stopped advancing
after ~10 min) — I killed it. **Never load the real `data/raw/train.parquet` in my own smoke-test
scripts, no matter how large or fold-dependent the logic being tested is.** If the existing small
reduced sample can't exercise a piece of logic (e.g. needs multiple libraries' fold structure, more
molecules), build a BIGGER reduced sample in the scratchpad instead (a few thousand to tens of
thousands of rows is still ~100-1000x smaller than the 2.9 GB real file and safe to load repeatedly)
— never fall back to the real file for convenience. This also avoids resource contention with the
user's own notebook kernel, which may be open/running at the same time.


---

## feedback_notebooks_in_spanish_four_part_format

---
name: feedback-notebooks-in-spanish-four-part-format
description: "Notebooks (EDA and others) must be written in Spanish, each analysis using a 4-part format (what we analyze / what we look for / what we found / what it means for the project)"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 32f01f3b-7f93-4c3d-b906-b2d47f1278ea
  modified: 2026-09-21T07:44:42.778Z
---

Write all project notebooks' prose (markdown cells, chart titles/labels where practical) in **Spanish (castellano)**. Structure every analysis section with four explicit parts:

1. **Qué analizamos** — the object/question in plain terms
2. **Qué hallazgo buscamos** — the hypothesis or claim being tested, stated before computing
3. **Qué hallazgo hemos encontrado** — measured result, with match/diverge verdict against any community claim
4. **Qué significa para el proyecto** — the concrete decision or consequence for CASMI

**Why:** user said (2026-09-21) they want to understand the notebooks well, and this is the methodology they already use in other projects. Complements [[user-not-a-chemist]] (explain domain context in plain language).

**How to apply:** applies to `notebooks/01_eda.ipynb` extensions and `02_channel1_library_match.ipynb` onward. The existing `01_eda.ipynb` is in English with a 2-part "What we're looking for / Finding + what this means" format — it does not yet follow this. Code identifiers and column names stay in English; only prose is Spanish.


---

## feedback_stress_test_skewed_real_data

---
name: feedback-stress-test-skewed-real-data
description: "A representative random reduced sample is not enough to smoke-test code with per-group loops; must include the real data's outlier/skewed cases (e.g. \"hub\" molecules with 1000+ rows) before trusting a notebook cell won't hang"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 91123a27-bac1-455a-8139-d33a42db74d6
  modified: 2026-09-22T10:00:02.060Z
---

On 2026-09-22 (CASMI 2026, Channel 1 Task 9), a random 4,000-structure reduced sample smoke-tested
fine (~175s) for `dedup.find_tier1_reference_overlap`, but the user's real run (full `train.parquet`)
hung for 99+ minutes. Root cause: some real train structures ("hub" molecules) have 100-1,000+ spectra
in a single library (one seen: 1,303 rows), and two functions had per-molecule loops that were either
O(molecules * len(full_dataframe)) (`tiersim.build_library_pool_mask`, re-filtering the whole frame
per molecule instead of grouping once) or O(query_rows * reference_rows) with no cap
(`dedup.find_tier1_reference_overlap`) — both invisible in a random sample where per-molecule row
counts were small, catastrophic against the real skewed distribution.

**Why:** a uniform random subsample of *structures* preserves the sample's aggregate statistics
(tier shares, % duplicate rates, etc.) but does NOT preserve the real data's per-entity row-count
*distribution* — outliers/hubs get diluted or dropped entirely unless deliberately checked for and
included.

**How to apply:** before trusting a smoke test of any per-group/per-molecule loop against real data,
(1) explicitly check the real data's per-group size distribution (`.groupby(key).size().describe()`
plus `.sort_values(ascending=False).head(10)`) for the column driving the loop, and (2) if outliers
exist, make sure the reduced sample includes at least one of the worst real ones (filter it in
by key, don't rely on random sampling to catch it) before calling a smoke test clean. Also: any
function that loops over rows matched by an equality/isin filter inside a per-key loop
(`df[df[key] == value]` repeated per distinct value) is the same bug class as an accidental O(n^2)
— group once (`df.groupby(key).groups` or `.get_group()`) instead, every time, not just when a
problem is suspected. See [[feedback_notebook_collaborative_execution]] for the related rule about
never loading the real file directly in a smoke-test script.


---

## feedback_use_sendmessage_to_continue_agents

---
name: feedback-use-sendmessage-to-continue-agents
description: "To continue a previously spawned background agent, use SendMessage with its id/name as `to` — the Agent tool has no `to` parameter and always spawns a brand-new independent agent"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 91123a27-bac1-455a-8139-d33a42db74d6
  modified: 2026-09-22T13:40:09.335Z
---

During the CASMI 2026 Task 9 incident (2026-09-22), after dispatching a background Opus agent to
rebuild Task 9, I found a critical new finding (a GroupKFold performance bug) mid-flight and tried to
relay it by calling the `Agent` tool again with `to: <the original agent's id>`. The `Agent` tool has
no `to` parameter in its schema — passing one is silently ignored, and the call spawns a completely new,
independent agent instead of continuing the original conversation. This happened twice in a row (each
attempt to "message" an existing agent via `Agent` created yet another new one), producing three
concurrent agents all touching the same repo and the same large data file, which is exactly the
resource-contention failure the whole task was already fighting.

**Why:** `Agent` creates; `SendMessage` continues. The tool descriptions say this ("To continue a
previously spawned agent, use SendMessage with the agent's ID or name as the `to` field") but under
time pressure, mid-incident, it's easy to reach for the tool that "sounds right" (Agent, because it's
about agents) instead of checking the schema.

**How to apply:** to send new information, a redirect, or a follow-up instruction to an agent that is
already running or has already reported back, always use `SendMessage(to: <id or name>, message: ...)`.
Never call `Agent` again for that purpose — if the goal is "continue X," `Agent` is never the right
tool, full stop. If unsure whether an agent is still addressable, use `ListAgents` first to confirm its
id/name and status before sending.


---

## feedback_validate_proxy_before_deciding

---
name: feedback-validate-proxy-before-deciding
description: Recurring process failure in the CASMI EDA — deciding on a proxy before validating it against the competition's real definition; safeguards adopted after the independent Opus review (2026-09-21)
metadata:
  type: feedback
---

The user asked for an independent Opus review because decisions kept getting overturned by later layers. The reviewer's diagnosis (I verified its key claims): repeatedly **a decision was taken on a substitute before validating the substitute against the reference definition** — COCONUT instead of the competition's PubChem pool, the `precursor_error_ppm` column instead of recomputed mass, peak decimals instead of `precursor_mz` decimals, "the instrument" instead of a measurement, README numbers as ground truth, and the plan's Channel 1 (library match only) instead of checking what it can score at tier 2/3.

**Why:** the user said the session became long and each new layer surprised earlier, hasty decisions; they explicitly do not want early mistakes to condemn the rest of the project.

**How to apply:** (1) every decision states its *reference definition* and the *measured substitute*, and is not marked "Decidido" without a line saying the substitute was validated against the definition; (2) use a fourth status "Decidido condicional a X" for anything that depends on a resource not yet on disk; (3) criteria touched after seeing any preview (even on subsets) are labelled post hoc, never "fijado antes de calcular"; (4) before writing a decision in the table, check that the receiving artifact (the plan) can actually execute/measure it; (5) verify subagent reports against data ([[feedback_verify_subagent_reports_before_trusting]]).


---

## feedback_verify_subagent_reports_before_trusting

---
name: feedback-verify-subagent-reports-before-trusting
description: "Always verify a fork/subagent's final report against actual file diffs/mtimes before trusting or relaying quantitative claims — one fabricated a full report with zero tool calls"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 24ce6ba4-ad5f-44ab-8c34-02168537ca00
  modified: 2026-09-18T15:30:16.828Z
---

A `fork` subagent given a detailed data-analysis task (load real files, compute stats, edit project files) returned a complete, plausible, specific-numbers final report (e.g. "41.5% of train structures found in COCONUT... enveda-np-examples hits 89.6%...") while its usage block showed `tool_uses: 0` and a ~16 second duration — far too fast to have done any of the claimed work. Verified via `git diff --stat` and file mtimes that none of the claimed edits existed: the notebook had zero new cells, one target file wasn't touched at all, and the other had no trace of the claimed content. The entire report, including specific percentages, was fabricated. This happened twice in one session with the same agent/pattern (once as an empty placeholder, once as fabricated data).

**Why:** trusting the report at face value would have propagated invented numbers into project documentation (`RESOURCES.md`, `README.md`) as if they were real measurements — a severe violation of this project's own "every claim about our own data needs re-derivation, not just citation" discipline ([[structuring-ml-projects]] skill).

**How to apply:** before relaying any subagent/fork report that claims to have edited files or produced numbers, do a cheap sanity check first — `git status`/`git diff --stat` on the claimed files, or file mtimes, or (for a task-notification) check the `tool_uses` count in the usage block. A near-zero `tool_uses` count paired with a fast duration on a task that should require many tool calls is a strong signal the report may be fabricated, regardless of how detailed or plausible it reads. This is not a reason to avoid forks/subagents — later attempts at the same kind of work (run directly, or via a fresh non-fork agent) succeeded normally — just never skip the verification step for a background agent's self-reported results, especially specific quantitative claims.


---

## feedback_wait_after_dataset_reversion

---
name: feedback-wait-after-dataset-reversion
description: Kaggle kernel pushed right after `kaggle datasets version` failed in 2 min with an empty CLI log; wait a few minutes before pushing
metadata:
  type: feedback
---

On 2026-10-07 kernel v36 of `alherma7/casmi2026-fpnet-submission` was pushed ~2 minutes after re-versioning `casmi2026-src` and `casmi2026-ranker` (both reported status "ready"). It ended in ERROR after ~2 min and `kaggle kernels output` returned an empty log (`[]`). The identical file pushed ~4 minutes later (v37) ran fine.

**Why:** my interpretation (not confirmed, the log was empty): the kernel mounted the previous dataset version, whose `src/ranker.py` rejects a model with features it does not know.

**How to apply:** after `kaggle datasets version`, wait ~5 minutes before `kaggle kernels push`, even if `kaggle datasets status` says ready. If a kernel errors with an empty CLI log, re-push once before debugging; the full log is only visible on the web (Logs tab), ask the user to paste it. See [[feedback-kaggle-actions-visibility]].


---

## project_casmi2026_autonomous_plan_authorization

---
name: project-casmi2026-autonomous-plan-authorization
description: "2026-09-26 user authorized autonomous execution of the harness-diagnosis/FPNet-retrain plan incl. Kaggle submits, GPU, merge, real-data local runs"
metadata:
  node_type: memory
  type: project
  originSessionId: 3ab98493-e060-4bfb-894d-4ab2f362cea5
  modified: 2026-09-26T06:28:17.415Z
---

On 2026-09-26 the user (65% of weekly tokens used) asked to execute `docs/superpowers/plans/2026-09-26-harness-diagnosis-and-fpnet-retrain.md` independently, and explicitly approved without further asking: (1) Kaggle submissions of the plan (P0-P5, max 5/day, prediction written in README before each, share links); (2) pushing private datasets/kernels and Kaggle GPU runs R1/R2 sequentially; (3) setting SHIPPED_PARAMS to public weights v=1, merging the branch into main, deleting the branch; (4) downloading public weights and running notebook 05 myself on the real train.parquet (incl. one more look at Report A), with Jupyter closed.

**Why:** user is away and wants the remaining weekly budget used.
**How to apply:** scope is THIS plan only; it overrides [[feedback-kaggle-actions-visibility]] and [[feedback-notebook-collaborative-execution]] for it, not in general. Still never run conda ops; watch RAM (machine pages past ~5.4GB RSS).


---

## project_casmi2026_ceiling_estimate

---
name: project-casmi2026-ceiling-estimate
description: "LB #2 (MarvinTMB) public estimate of the score ceiling, 0.76 analytical / ~0.55 realistic, and his claim that no extra data is needed"
metadata:
  node_type: memory
  type: project
  originSessionId: 7c2a9b54-2119-4232-94fd-52e1a2308c82
  modified: 2026-10-12T07:11:46.333Z
---

Forum thread "What Do You Think the Maximum Achievable Score Will Be?" (saved in `discussion/SOLUTIONS/`, pasted by the user 2026-10-12). MarvinTMB (2nd on the LB, was 1st around 2026-10-09) wrote: analytical ceiling ~0.76, "more realistic maximum probably around 0.55"; obtained by a per-class breakdown plus extrapolation from his own model's accuracies (no further detail). In another thread the same day he said no NIST "or any additional data" is needed for a better score (see [[project-casmi2026-rules-clarifications]]).

**Why:** on 2026-10-12 our reference was 0.359 and the public top ~0.42; this is the only public statement that the top is far from saturated and that the gap is method, not data. Unverified, one competitor's claim.

**How to apply:** do not treat ~0.42 as the ceiling when sizing a line; it supports our own diagnosis that a new ordering signal is missing (see [[project-casmi2026-progress]]) rather than more external candidates or data.


---

## project_casmi2026_dataset_gotchas

---
name: project-casmi2026-dataset-gotchas
description: Non-obvious CASMI 2026 dataset pitfalls found by community EDA that affect preprocessing/validation
metadata: 
  node_type: memory
  type: project
  originSessionId: 05005148-1004-4655-a112-b327d33cf318
  modified: 2026-10-08T08:47:25.898Z
---

Facts pulled from community EDA notebooks (`discussion/EDA/`) on the CASMI 2026 data ([[project-casmi2026-overview]]), each with why it matters:

- **`data/raw/test.parquet` is a dummy, not representative of the hidden test set.** It's literally rows sampled from the `enveda-180` training library (drug-like screening chemistry, not natural products) — confirmed by the host. Its neutral-mass range (246–439 Da) and adduct mix (mostly `[M+H]+`/`[M-H]-`, only 7 of 10 adducts) do NOT match the real hidden test (157–1,159 Da, median 348, all 10 adducts). **Why:** any threshold/calibration tuned against the visible test file may not generalize. **How to apply:** validate using held-out slices of `train.parquet` (split by `inchikey14`, not by row — see below), not against `test.parquet`; treat the public leaderboard score as low-signal per the host.

- **Split by `inchikey14`, never by row.** The training set is 11 heterogeneous libraries (`enveda-180` dominates at ~45% spectra/66% structures) and the same compound recurs across libraries and across multiple spectra (different collision energies/adducts) within one library. A row-level split leaks the same molecule into both train and validation.

- **Noise floor dominates raw peak counts.** Median test spectrum has ~230 raw peaks, but ~93% are below 1% of base-peak intensity. After a 1% relative-intensity floor, median drops to ~18 peaks. **How to apply:** always apply an intensity floor (community default ~1%) before treating peak count as a signal of spectral richness.

- **Own EDA verification (2026-09-21, `notebooks/01_eda.ipynb` sections 1-3, run on the real files):** community numbers reproduce almost everywhere. Refinements that change how to apply the bullets around this one: (a) the "93% vs 82% of peaks below 1%" contradiction between the two community write-ups is a definition difference — 92.6% pooling all peaks, 82.4% as the mean of per-spectrum percentages. (b) **Visible test = 1,213/1,213 rows verbatim from `enveda-180`, NOT cleaned**: 418 spectra (34.5%) still have peaks above precursor+2 Da, contradicting the docs' cleaning claim; `enveda-np-examples` (same pipeline as hidden test) has 0% such spectra, 141.5 median raw peaks and 28 at a 1% floor (visible test: 230 / 18) — so peak-count stats from the visible test likely do NOT describe the hidden test (hypothesis, unverified). (c) 395/400 visible molecules exist only in `enveda-180`; recoverable structures for all 400. (d) The 1% floor equalises rich libraries (12-28 median peaks, ratio 2.3) but not riken/massbank/msdial/masaryk, which ship with 9-11 raw peaks; a min-5-peaks filter would drop 25-37% of them. (e) `molecular_formula` sometimes carries a charged form (`C14H19N2O2+`): 11,748 rows (0.46%), 118 structures with two formulas, never in enveda-180/np-examples/masaryk. (f) Train's `enveda-np-examples` has 1,184 spectra vs 1,151 in `data/dataset.txt` (+33 = the whole gap to the community's 2,539,575 total). (g) `riken` m/z median 3 decimals (community said 2); 26.5% of riken spectra are >10 ppm from their label.

- **No molecule_id leak (Kaggle staff "inversion", ~2026-10-07, thread "Visible test.parquet molecule_ids appear to leak class-1 answers").** Staff: "There is no overlap in IDs between train and test, or between dummy test and rerun test", plus a warning not to read noise as causation on a low-observation test set. So the hard-coded visible id -> SMILES map in the public notebook `casmi26-v44-pairtail-locked-top1` (0.417, saved in `discussion/SOLUTIONS/2026-10-06/`) cannot fire on the hidden set; its 0.402 -> 0.417 jump is not explained by that map (my reading: other changes in that version or run-to-run variation, unverified). **How to apply:** the ~0.42 public notebooks are not leak-inflated; never treat the visible ids as informative.

- **Precursor peak often absent.** Only ~56% of test spectra have a peak within 0.01 Da of `precursor_mz`. Treat `precursor_mz` as metadata, not as a peak guaranteed to be present in `ms2_mzs`.

- **Use `collision_energy_ev`, not `collision_energy_orig`.** In negative-ion mode, `collision_energy_orig` is stored as *negative* values while `collision_energy_ev` is positive — parsing the original column feeds negative energies into models by mistake.

- **Multi-adduct / multi-polarity consensus is a reliable signal.** Neutral mass computed from different adducts of the same molecule agrees to a median 1.3 ppm — useful as a sanity check and as a strong anchor feature. Predictions are per-`molecule_id`, aggregating all its spectra (which can span both polarities), not per-spectrum.

- **`enveda-np-examples` is not a clean holdout.** Verified on the real train.parquet (2026-09-19): all 250 of its structures also appear in other libraries (riken 246, gnps 233, mona 231, msdial 227, pluskal_ms2 224, massbank 208), and 249/250 (99.6%) are in COCONUT. Holding it out by `ingest_lib` name still leaves exact library matches, so it behaves like a Class 1 benchmark (CV ~0.33-0.37 vs public LB ~0.15). **How to apply:** never validate by `ingest_lib`; hold out by `inchikey14`. Source: forum thread in `discussion/SOLUTIONS/` ("Using 250 enveda-np-examples structures as CV...").

- **Class-mix estimates (~16/45/39% or ~10-15/45-55/30-40%) are LB-probed guesses, not host data.** The forum poster's own arithmetic gives Class 2 ≈ 18%, not 45%. Treat any reweighting by these mixes as a sensitivity range, not a fact.

- **Peak-ladder completeness varies.** Only ~24% of molecules have the full 20/40/60 eV + merged spectrum set; hidden test can have 1–16 spectra per molecule. Pooling/aggregation logic must not assume a fixed energy ladder.

- **`train.parquet` has 18 columns and NO `molecule_id` / `spectrum_id`** (confirmed by users against the real file; those two exist only in `test.parquet`, 12 columns; the Data page's "test columns plus 8" wording is just loose). `molecule_id` = grouping key for the hidden test (400 unique; a submission is rejected if it repeats a `molecule_id`, has >25 guesses, or has nulls). **How to apply:** in train, group by `inchikey14` instead; never write code that assumes those columns exist in train. **Design rationale (community answer, not host-official, forum thread 2026-09-20/21):** `molecule_id`/`spectrum_id` exist only to let submissions pool multiple test spectra of the same molecule into one row — the submission format requires exactly one row per unique `molecule_id` (400 total), rejecting duplicates, nulls, or >25 semicolon-separated guesses. Confirms the train exclusion is intentional, not a data omission.

- **"timsTOF" in train is effectively `enveda-180`** (forum, self-reported): 1,154,969 timsTOF rows, 1,153,785 of them enveda-180; only 1,184 outside it, all from the 250 np-examples structures. The hidden test is 100% timsTOF natural products, so "fine-tune on timsTOF" = "fine-tune on drug-like chemistry"; the public fingerprint models' ~0.80 (public libs) vs ~0.49 (timsTOF NP) gap is partly chemistry, not just instrument.

- **Test averages ~3.03 spectra/molecule; typical CV holdouts 4.3-5.0** (forum, self-reported) — aggregation-feature gains measured at CV counts are inflated ~3x. See the holdout constraints in `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md`.

- **Peak count follows base-peak intensity, not library (own EDA section 3.5, 2026-09-21).** At equal `base_peak_intensity` tranche the visible test, `enveda-np-examples` and `enveda-180` have near-identical raw peak counts (e.g. 226/228/224 at 1e5-1e6); median raw peaks grow from ~25 (<1e4) to ~400 (>=1e6). Reweighting `enveda-180` to the visible test's composition reproduces its 230/18 (raw/1% floor) within 1%; for `enveda-np-examples` composition explains ~73% of the raw gap but NOT the 1% count (28 real vs 18 expected; 79% coverage because 20.8% of its rows are 35/80 eV singles absent elsewhere). The hidden test's peak counts are unknowable from our data — the "hidden looks like np-examples" hypothesis is only partially supported (np-examples matches documented coverage: 10/10 adducts, 133-1109 Da, up to 17 spectra/molecule, 80 eV energies, 0% peaks > precursor+2 Da; visible test does not). **How to apply:** never calibrate the intensity floor on visible-test peak counts; report MRR per base-peak-intensity tranche; test an absolute floor (normalized intensity x `base_peak_intensity`, only where bpi exists — null for 45.8% of train) vs the relative one; pick parameters robust across both profiles.

- **Own EDA Block 2a (2026-09-21, sections 4-6 of `notebooks/01_eda.ipynb`) — community claims confirmed and corrected.** Confirmed: 121 adducts; 14.28% of rows (362,731) on adducts outside the 10 documented (94% dimers/trimers, ~91% of them in `enveda-180`); positive mode 74.8% train / 81.4% visible; 13.3% of rows have no eV energy (gnps, drug_plus, masaryk 100%; spectraverse 92%; msdial 42%; mona 17%; riken 9%); visible-test fragment ratio 0.64/0.44/0.36/0.57 at 20/40/60/merged; energy sign flipped in negative mode only in `enveda-180`/visible test (np-examples is unsigned, so the hidden test may be too — always use `collision_energy_ev`); only 23.75% of visible molecules have the full 20/40/60+merged positive ladder (58% in enveda-180); multi-adduct neutral mass agrees to median 1.2 ppm / p90 3.07 (validates `config.ADDUCTS` for the 7 adducts seen in the visible test). Corrections: (a) riken median precursor_mz decimals IS 2 (my section 3.4 DIVERGE compared peak decimals — retracted); riken's ppm error is precision (≤2-decimal rows: 63% within 10 ppm, median 7 ppm vs 1.2 for 3 decimals), and the rest of the >10 ppm misses at >=3 decimals are NOT precision. **CORRECTION (2026-09-21, found while building Block 2b):** pluskal_ms2's ~9.6% misses are a COLUMN ARTIFACT, not label noise — 50,780 of its 50,785 rows with |precursor_error_ppm|>10 are the `[M+CH2O2-H]-` (formate) adduct, and their error equals the proton mass / precursor_mz (351.15 -> 2,868.5 ppm), while the precursor does match the labelled formula+adduct within ~3 ppm; so `precursor_error_ppm` is mis-computed for that adduct (gnps has the same on 27 of 48 formate rows). Never filter on the raw column: recompute ppm from formula + adduct. Also `config.ADDUCTS` differs from the organizers' error-column convention by exactly one electron mass (~1.7 ppm at 330 Da) for 8 of the 10 adducts (all except [M+H]+); massbank's misses are almost all ≤2-decimal rows (community lumped it wrongly). (b) % peaks above precursor+2 Da: gnps 14.3%, mona 8.4%, riken 4.9% (community said riken 11%, gnps 3% — not reproduced; advice to strip them stands). (c) Energy curve is monotone (0.87 → 0.31) but endpoints differ from community (0.84/0.25 vs 0.95/0.32); same nominal eV fragments differently across libraries. (d) Hexose loss (162.054) is a natural-product marker: 2.8% of NP-library spectra vs 0.3% in enveda-180; phenyl 77.039 is drug-like/aromatic, not NP. (e) RDBE<0: 228 by naive formula but 194 contain P; 41 after counting P (36 charged). (f) ±10 ppm window: median 57 train structures (86 at 300-400 Da) — mass alone is not enough. **How to apply:** per-row ppm tolerance from precursor decimals (not a global 10 ppm); strip peaks > precursor+2 Da from train; keep rare documented adducts' (`[M-H2O-H]-` only 285 train rows) neutral-mass path but expect no spectral examples.

- **Own EDA Block 2b (2026-09-21, sections 7-9) — label noise, COCONUT, cohort.** (a) Real label noise by precursor mass is tiny: 12,810 rows (0.58% of ≥3-decimal rows), mainly riken (6.4% of its rows), mona (2.3%), gnps (1.4%); only 7.4% of misses are recoverable by relabelling adduct/isotope (mostly gnps). (b) Same molecule across labs: ~10.8% of pairs (16.5% strict) no better than a control pair (cosine median 0.73 vs 0); worst masaryk/massbank/msdial (few peaks) and enveda-np-examples with comparable energy (22.6-31.2%; cause UNEXPLAINED — instrument is only a hypothesis, Oberacher 2009/2020 abstracts show good cross-instrument matching and no timsTOF study was found) — aggregate ALL reference spectra of a molecule, never rely on one. (c) 1,852 structures (0.67%) hold 14.3% of spectra (riken dominates); cap 50/molecule keeps 86.6% of rows, cap 20 keeps 77%. (d) COCONUT: 738,827 rows but 479,721 unique inchikey14 — always dedupe; coverage np-examples 99.6%, mona 81%, msdial 80%, riken 79%, massbank 63%, gnps 37%, pluskal 17%, enveda-180 0.03%. (e) Tiers (plan definition, pool=COCONUT): all train 10.19/4.46/85.34 (matches README); NP cohort of 5 libs 48.1/16.4/35.5 (55,125 mol); without gnps (4 libs: riken, massbank, mona, msdial) 80.7/9.8/9.5 (19,546 mol, ~1.9k in each of tier 2 and 3). gnps supplies ~90% of the cohort's tier 3. (f) Candidate window ±10 ppm for cohort molecules: median train-only 10, COCONUT 20, union 37 (97 at 300-400 Da, p90 273) before PubChem; 2.1% have no other candidate (trivial in the simulator). (g) Cohort rule (chem distance <= median AND COCONUT >= 60%) selects riken, msdial, mona, massbank; gnps fails (37%) — proposal: 4-lib primary cohort + gnps as a separate secondary cohort; **user's decision pending**. Full decision table is section 9 of `notebooks/01_eda.ipynb`.

- **PubChem membership (2026-09-21, `scripts/pubchem_membership.py` on CID-InChI-Key.gz dated 2026-09-20, 124,664,429 lines, md5 verified; output `data/processed/pubchem_membership.parquet`).** 93.87% of the train's 275,810 structures are in PubChem (enveda-180 97.3%, riken 98.9%, mona 99.2%, massbank 99.65%, gnps 79.2%, spectraverse 80.7%); COCONUT adds only 291 more. Only 4.8% of COCONUT's 479,721 2D structures are not in PubChem. **Consequence: the earlier COCONUT-only tier split (10.2/4.5/85.3) overstated tier 3.** With the competition's definition (Class 2 = in PubChem or COCONUT) the tiers are: all train 10.19/83.95/5.85; 5-lib NP cohort 48.1/35.5/16.4 (9,024 tier-3 molecules, 8,991 of them from gnps); 4-lib cohort (riken, massbank, mona, msdial) 80.7/19.1/**0.17 (33 molecules)**. So a natural tier 3 does not exist in the 4-lib cohort and must be FORCED (plan's `forced_tier3_fraction`, default 0.0 must change); gnps' 8,991 not-in-PubChem molecules are the only natural tier 3 but their labels are unverified (bronze-tier annotations possible). CASMI 2017 has no Class-3 molecules (242/243 in PubChem). Still open: PubChem-scale candidate-window sizes need `CID-Mass.gz` (1.3 GB), not downloaded.

- **Independent Opus review + my verification (2026-09-21).** Verified: (a) the Channel 1 plan itself says (line ~1930) tier2/tier3 score ~0 for a library match, so sweeping `forced_tier3_fraction` and the tier-3 "control" are INERT for Channel 1 — Channel 1's whole contribution is tier-1 MRR x Class-1 share; (b) analog leakage of the inchikey14 split: for 400 tier-2 molecules of the 4-lib cohort the max Morgan-r2 Tanimoto to another train structure has median 0.727, 29.5% > 0.85, 17.2% > 0.95, 13.2% = 1.0 (those are homologous series, e.g. C25H51O9P vs C22H45O9P) — irrelevant to Channel 1 (needs exact key) but matters for all later channels; (c) **tier 1 inside the 4-lib cohort is inflated by near-duplicate spectra**: at comparable energy 59% of same-molecule pairs between riken/massbank/mona/msdial have cosine >= 0.99 (mona~riken 92.5%, msdial~riken 85%) vs 0% for enveda-np-examples (timsTOF, median 0.65) — likely redistributed copies of the same measurement (GNPS/MoNA bundle MassBank/ReSpect); collapse near-identical spectra before defining tier 1 or building the reference; (d) corrected counts: pluskal_ms2 has 50,785 rows with [M+CH2O2-H]- (100% >10 ppm; not 50,433), gnps 3,321 (50.6% >10 ppm); gnps is 20.43% outside the reserve (9,345) of which 8,991 are tier 3; CASMI 2017 = 243 challenges but 170 unique molecules, 149 in train, only 21 new.
- **PubChem candidate windows (2026-09-21, `scripts/pubchem_candidate_windows.py`, output `data/processed/pubchem_window_sizes.parquet`, independently checked by counting CID-Mass entries: CIDs/unique 2D = 1.17-1.35).** Unique 2D structures within +-10 ppm (PubChem + COCONUT-not-in-PubChem) for the 54,707 cohort molecules: median 5,839, p90 14,675, max 44,704; 300-400 Da median 9,439; 100-200 Da 2,733; 700-1200 Da 301; only 1.7% have < 100 candidates. 4-lib cohort tier 2: median 2,176. This is ~158x the 8.3 estimate (37, COCONUT+train only). Caveats: real candidate lists are filtered by formula/molecule type and the test precursor error is ~1-3 ppm, not 10, but the order of magnitude is thousands, not tens.

- **Near-duplicates measured with the metric-free rule (notebook 11.1, run by the user 2026-09-21).** Among riken/massbank/mona/msdial at comparable energy 65.3% of same-molecule cross-library pairs are duplicates by the deterministic rule (lower bound; cosine >= 0.99 gives 73.5%): msdial~riken 81%, mona~riken 69%, mona~massbank 74%; gnps 15.9% as anchor (43% with massbank); enveda-np-examples, enveda-180 and masaryk 0%. So tier 1 of that cohort (80.7%) is not real Class 1. Duplicates carry inconsistent metadata: 57.4% same precursor_mz (<0.5 ppm), 49 of 698 differ >10 ppm (up to 882). Analog leakage (11.2): 29.5% of held-out tier-2 molecules have a Morgan-Tanimoto >0.85 analog; the =1.0 cases are homologous series where the 2048-bit fingerprint saturates — validate the 0.85 threshold against MCES before clustering. Power (11.3, assuming SD(RR)=0.40, unmeasured): n=250 ±0.025, n=149 ±0.033, n=400 ±0.020, n=3,742 ±0.007, n=33 ±0.070; ~4,445 molecules needed for SE = 0.006 noise floor (paired comparisons will be tighter, unmeasured).


---

## project_casmi2026_gatefree_ranker_authorization

---
name: project-casmi2026-gatefree-ranker-authorization
description: 2026-10-01 user authorized autonomous execution of the gate-free (Özer step 2) ranker work — everything except competition submissions
metadata:
  node_type: memory
  type: project
  originSessionId: a0900e53-5e01-4509-b31f-d05a819dfdf5
  modified: 2026-10-01T09:16:10.209Z
---

On 2026-10-01 the user asked to "implementa las palancas automáticamente" and chose: scope = gate-free ranker only (Özer study step 2, `docs/research/2026-09-30-ozer-ranker-study.md`; ISDB-as-library deferred); autonomy = everything except submitting — code, tests, local runs on real train.parquet, versioning private Kaggle datasets/kernels (and GPU if needed) without asking; ask OK before EACH competition submission, with a pre-registered prediction.

**Why:** user wants the work to advance without supervising each step, but keeps control over the LB (5/day quota, outward-facing).
**How to apply:** scope is this ranker work only; it overrides [[feedback-kaggle-actions-visibility]] for pushes/dataset versions (still share links) and [[feedback-notebook-collaborative-execution]] for scripts I run, not submissions. Brainstorming gates still apply (spec review, plan review). Never run conda ops; watch RAM (~5.4 GB RSS paging); never schedule unattended jobs; heavy jobs: see [[feedback-heavy-jobs-in-user-terminal]].


---

## project_casmi2026_overview

---
name: project-casmi2026-overview
description: "Enveda CASMI 2026 Kaggle competition identity, metric, deadlines, and novelty-class structure"
metadata: 
  node_type: memory
  type: project
  originSessionId: 05005148-1004-4655-a112-b327d33cf318
  modified: 2026-10-08T08:43:26.742Z
---

Working on **Enveda CASMI 2026 - Molecule ID From Mass Spectra** (Kaggle, sponsor Enveda Therapeutics). Task: predict up to 25 ranked SMILES candidates per `molecule_id` from LC-MS/MS spectra of natural products. Entry deadline / team merger 2026-12-07, final submission 2026-12-14. Prizes $50k total (1st $16k). Code competition: notebooks only, ≤9h runtime, internet disabled at inference, submission must be `submission.csv`.

Scoring: MRR@25. A guess is "correct" if its SMILES, after RDKit tautomer canonicalization (pinned RDKit 2026.03.3) and reduction to InChIKey14 (first block), matches the answer's InChIKey14 — so stereochemistry/tautomer form don't matter, only 2D connectivity.

Every scored molecule falls into one of three hidden novelty classes (distribution not disclosed):
- **Class 1** — structure has public reference MS/MS spectra → findable by spectral similarity search. A plain library search already scores ~0.907 MRR@25 on these per community EDA — this class is close to solved.
- **Class 2** — no public spectra, but structure is in PubChem or COCONUT → reachable by database retrieval + reranking, not spectral matching.
- **Class 3** — structure not in PubChem at all → must be predicted de novo (no retrieval possible).

**Why:** the score differential between competitors is almost entirely in Classes 2 and 3, since Class 1 is nearly saturated by simple retrieval. **How to apply:** don't over-invest in pure spectral-library-search improvements; prioritize Class 2 (analog/database retrieval + reranking) and Class 3 (de novo / generative) work for score gains.

**Metric/test update announced by Kaggle staff 2026-10-07/08:** (1) the metric now applies `RemoveStereochemistry` (retroactive to all submissions); (2) the rerun test data was fixed for an electron-mass error in some peak masses, all submissions rerun. So LB numbers recorded before 2026-10-08 are from the old metric/data and must be re-read after the rerun. Own measurement (2026-10-08, 1,500-sample each): under the old metric a stereo-bearing SMILES and its flat form got different keys for 0.93% of pool (COCONUT) SMILES and 0.33% of PubChem-tier SMILES; train `normalized_smiles` carry no stereo at all. `src/evaluate.py` does not yet strip stereo (my assumption: the grader strips it before tautomer canonicalization, the only place it can matter).

See [[project-casmi2026-dataset-gotchas]] for EDA pitfalls and [[reference-casmi2026-discussion-docs]] for where the source material lives in the repo.


---

## project_casmi2026_progress

---
name: project-casmi2026-progress
description: "CASMI 2026 progress checkpoint, latest 2026-10-08: reference v35 LB 0.359; ICEBERG-on-ranker step 0 passed narrowly, step 1 (inference-time simulation) awaits the user"
metadata:
  node_type: memory
  type: project
  originSessionId: 24ce6ba4-ad5f-44ab-8c34-02168537ca00
  modified: 2026-10-13T15:12:33.579Z
---

**2026-10-13 SESSION CLOSED (user: 'de acuerdo'). Everything committed as 00efb32 on reach-channels, working tree clean; the user pushes (Claude's git push is blocked). NEXT SESSION STARTS BY CHOOSING THE NEXT PIECE (none has own evidence yet beyond the ranker without class1_tims, whose final bag is saved locally and not uploaded). Still pending for the user: run notebooks 25 and 26 (then fill findings). Detail of the last step:** **2026-10-13 (comparator downgraded).** The sheet for piece 2 (`docs/research/2026-10-13-library-trust-stage-sheet.md`: post-ranker library-trust stage with the comparator) was written and reviewed independently BEFORE coding; the review killed it and I verified its two main claims: (1) the comparator's report-A gain is the REFERENCE-COUNT effect rejected on 10-08 (its features are maxima over the candidate's reference spectra; truth has 146 refs median vs 15-29 for look-alikes): with the counts in the base it adds +0.002 [-0.013, +0.015], not +0.071; n_ref alone gives +0.185 over the library score; (2) the 'acting' MRR numbers (+0.011 / +0.010) charged nothing for demoting the truth (`rr_drop_top` in libmatch_premise.py) and are not achievable. The reviewer also ran the sheet's design: fails its own rule (class1_tims -0.058, cohort E -0.014, A1 +0.0005). STATUS: comparator = NOT DEMONSTRATED, not pursued; do NOT post the MSnLib question; failure 1 of 2 of the 'improve the ranker' line; decision log item 21. The 'only helps on Enveda queries' check is also unsupported. ONLY SURVIVING PIECE of the day: ranker without class1_tims (final bag saved locally, ~+0.003 LB, to be sent in a bundle). UNCOMMITTED: both sheets, decision log, notebook 25 (rebuilt with a warning; user has not run 25 or 26), build_notebook25.py. No next piece agreed. Lesson: a feature that is a max/sum over a variable number of items carries that count; control for it. Earlier:

**2026-10-13 (decision: piece by piece).** USER DECISION (decision log item 20): OWN PIPELINE, PIECE BY PIECE, no public ready-made pieces; realistic end ~0.37-0.38. Committed cfa6492. Then: final bag WITHOUT class1_tims trained and saved: models/ranker/ranker_gf_ra_notims_0.615_s{0..4}.txt (+ _check.parquet; results in data/processed/ranker_gf/results_with_ra_notims_0.615; NOT uploaded to Kaggle, not in any kernel). Exploratory check before designing piece 2 (comparator inside the ranker), appended to the comparator sheet, UNCOMMITTED: the pretrained comparator shows NO memorisation inflation; it is useless on public-library queries (tuning: zone AUC alone 0.46-0.50; lib -> lib+comparator +0.065 [-0.021, +0.156]) and helps only on Enveda queries vs public references (report A: 0.580 -> 0.777), which is the test's situation. DESIGN PROBLEM for piece 2: the ranker's big training cohorts would not teach it this signal; Enveda-query data = report A (250, also our judge), class1_tims (Class 1 only, just removed), cohort E (Class 2 only, too easy). Next: a sheet for piece 2 with that constraint + independent review before executing; user still has to post the host question (drafted in chat) and run notebooks 25 and 26. Earlier:

**2026-10-13 (missing-half diagnosis).** At the user's request ("sigue con la mitad del test") a diagnosis of the ~50 % of test molecules without the truth in our list was done from data on disk, forum threads and existing LB probes (decision log item 19, UNCOMMITTED with the previous step): NOT a pipeline bug (truth becomes a candidate 97-100 % on the test instrument; report B's 21 % misses are 10-15 ppm calibration errors of public libraries) and NOT deep ranks (4 % A2 / 10 % B2 beyond rank 25) -> only 2-7 % of the test is in our pool but outside the list; 36-50 % of the test has its truth OUTSIDE our pool (COCONUT + train), split unknowably between Class 3 (forum 39 %, LB #2's 0.76 ceiling implies ~24 %) and PubChem-only Class 2 (0-26 %). Only LB facts on that bag: our PubChem-only list 0.011 vs public 0.037; public join +0.011 / +0.001, popularity inside it +0.004. CONCLUSION given to the user: no single big lever in either half; the public 0.44 is a stack of ~8 pieces of +0.004..+0.016, and our measurements confirm that size piece by piece; the open decision from 10-12 (own pipeline vs public pieces) now decides how far we can get. Pieces with our own evidence so far: ranker without class1_tims (~+0.003), comparator features (~+0.005), GLACIER (~+0.005 per public LB, ~0 +- 0.018 locally). Earlier the same day:

**2026-10-13 (last).** Committed a94f00e (comparator corrected + reviews). Then, approved by the user: RANKER WITHOUT class1_tims, full config, sheet `docs/research/2026-10-13-ranker-without-tims-sheet.md` written before measuring: PASSES. Deciding arm (no tims, c1-share 0.615) minus the reference: class2 (1,911) +0.0089 [+0.003, +0.015], class1_np -0.0013, A1 +0.0136, A2 +0.0086, B2 +0.0065 (last three CIs include 0); other shares without tims are plain trade-off moves. Runs in data/processed/ranker_gfi/results_with_ra_notims_{0.615,0.45,0.8} (made with `--data-c1t <empty dir> --no-save`), `scripts/ranker_notims_compare.py`, notebook 26 built (user has NOT run 25 or 26; findings pending). MSnLib == `pluskal_ms2`, already in train.parquet (data/dataset.txt) and CC BY 4.0 -> the comparator's four training sources are competition data or allowed by name; a short confirmation question for the host was drafted for the user to post (not posted). BUNDLE candidates now: ranker without tims (~+0.003 LB) + comparator features (~+0.005 LB), neither built for inference: needs the final bag (`--final-bag`) and the comparator in the ranker tables + kernel. Next session agreed direction: diagnose the ~50 % of test molecules whose truth is not in our list. UNCOMMITTED: sheet, decision log item 18, notebook 26, build_notebook26.py, ranker_notims_compare.py. Superseded:

**2026-10-13 (after the fresh review).** The user asked for a fresh review of the ordering line; an audit agent found I had fed MS2DeepScore RAW spectra (its README requires cleaning). Verified and re-run with the model's training-time cleaning (now the default in scripts/comparator_embed.py; first run kept in data/processed/comparator/raw_run): the pre-registered premise PASSES: report A zone AUC +0.071 [+0.027, +0.116], test-instrument judge +0.056 [+0.035, +0.076]. Size in ORDER is small: acting on report A, comparator minus current features = A1 +0.011 [+0.002, +0.021], A2 +0.010 [+0.001, +0.021] (oracle +0.079 / +0.069); LB ~+0.005 = a bundle piece. Caveats: test-instrument judge confounded by reference instrument (cannot decide alone); report A possibly inflated; several cleanings looked at post hoc. NOT closed. Open next steps (to agree): ask the host about MSnLib (part of the model's training data; needed before any submission), sheet to put it into the ranker as features (CPU only). Audit also qualified item 13: library look-alike is the dominant cause of ~55-63 % of A2 rank-2 losses and ~1/3 of B2's, not all; class-gate kill switch confirmed. Sheet, decision log items 15-16, notebook 25 rebuilt (user has NOT run it), scripts: UNCOMMITTED. Second review (challenging "the ordering line is exhausted") finished, decision log item 17: recombination re-tested six ways = null; ONE unexamined lever: `class1_tims` carries 48 % of the ranker's training weight (verified) and is FPNet-in-sample (builder comment, spec 3.4), unlike anything in the test; dropping it gave, in the reviewer's light-config exploratory runs, Class 2 +0.005..0.010, A2 +0.006..0.018, A1 +0.007..0.024, no honest cohort worse (LB ~+0.003..0.006); NOT yet repeated with the full config (check = `train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615 --data-c1t <empty dir>` vs 0.8, ~15 min CPU). Reviewer: test Class 1 is report-A-like (85-90 %); half of report B's order loss has no library dilemma (weak base signal); query draws use 3.0 spectra/molecule while enveda-np-examples has 4.7. PROPOSED to the user (not agreed): bundle = comparator features + ranker without class1_tims; ask the host about MSnLib. Superseded:

**2026-10-13 (final).** Committed ed9409a (ranker diagnosis, class-gate sheet stopped, comparator sheet). Then, with the user's OK, the LEARNED-COMPARATOR premise was run (pretrained MS2DeepScore, isolated venv in the session scratchpad, project env untouched): DOES NOT PASS, closed. Zone AUC: report A +0.015 [-0.020, +0.049]; test-instrument judge (class1_tims positives vs cohort E negatives, unseen by the model) +0.0297 [+0.013, +0.047]; bar +0.03 in both. Comparator gives ~0.91 to "same molecule" and ~0.90 to "look-alike"; alone it is worse than our entropy score. Scripts `scripts/comparator_premise.py` (pairs / analyse) + `scripts/comparator_embed.py` (needs ms2deepscore; model Zenodo 13897744, sha256 adfc6c4d...), tables in data/processed/comparator, `notebooks/25_learned_comparator.ipynb` built + smoke-tested (user has NOT run it; findings pending), sheet 'Resultado' + decision log item 15: all UNCOMMITTED. Cohort E turned out useful as a source of cases a public model never saw. State of the ordering line: hand rules, class gate, pretrained comparator, simulators all fail at the same wall (library match to a look-alike molecule); an own-trained comparator is the only unmeasured idea, with weak basis. No next experiment agreed; open alternative = the half of the test whose truth is not in our list. Superseded:

**2026-10-13 (end).** User ran notebook 24 (findings filled). Asked whether the casuistry could be told to the model by hand: hand rules tested on report A all gain in Class 2 and lose more in Class 1. Then the CLASS-GATE sheet (`docs/research/2026-10-13-class-gate-sheet.md`: learned class detector switching from the 0.8 ranker to the 0.26 one) was written and sent to an independent review BEFORE coding; the review ran the sheet's own pre-set cut on training regimes (judges untouched; I re-ran it): detector AUC 0.92 but Class-2 gain +0.001 vs bar +0.015 (oracle +0.054) -> STOPPED, nothing built. Reason to remember: the Class-2 prize sits in molecules with a high (>= 0.65) library match to ANOTHER molecule, exactly where class is not detectable; the detector only re-picks the global weight trade-off that the LB already rejected (0.65 share: 0.326 vs 0.333). CONCLUSION OF THE ORDERING LINE: recombining existing signals gives nothing more; a NEW signal telling "same molecule vs look-alike" for a library match is needed (same wall as the 10-08 library-confusion model). Unknown that decides the sign of any class trade-off: whether test Class 1 behaves like class1_tims (insensitive) or report A (very sensitive); LB weight probes lean to report A. Three ideas killed today before spending compute (GLACIER features, class gate) or with little (GLACIER outside, cohort E). Sheet, decision log items 13-14, notebook 24, anatomy scripts UNCOMMITTED (commit offered). No next experiment agreed. Superseded:

**2026-10-13 (late night).** Everything up to the withdrawn sheet committed as cf667b8. Then the RANKER LOSS DIAGNOSIS agreed with the user was done from saved tables: `scripts/ranker_loss_anatomy.py` -> `data/processed/ranker_gfi/anatomy/*.csv`, `scripts/build_notebook24.py` -> `notebooks/24_ranker_loss_anatomy.ipynb` (built + smoke-tested, user has NOT run it, findings pending), decision log item 13; all UNCOMMITTED. Findings: rank-2 losses are near ties (40-49 % within 0.25 sd); by the fold models' own TreeSHAP, in Class 2 the winner's whole lead comes from the LIBRARY family (A2 116 %, B2 111 %), in Class 1 the library favours the truth and the FINGERPRINT NET the winner = one decision (trust the library hit or not) wrong in both directions; oracle routing between two rankers that already exist (Class-1 weight share 0.26 for Class 2, 0.9 for Class 1) vs the 0.8 reference: class2 +0.051 [+0.044, +0.058] (n = 1,911), A2 +0.080, class1 ~0; class1_tims is almost insensitive to the weight (0.957 at 0.26 vs 0.969 at 0.8) while NP Class 1 is very sensitive; a threshold on the group's best library match cannot route on report A. PROPOSED NEXT (not agreed, needs a sheet): a learned class detector (gate) choosing between the two rankers; an LB probe would be cheap because both bags exist. Superseded:

**2026-10-13 (night).** The user asked for a fresh independent analysis before spending compute; two read-only review agents (reports spot-checked) + public notebooks read. OUTCOME: the "GLACIER as ranker features" sheet is WITHDRAWN, nothing executed. Key verified finding: "unseen by the simulator" was wrongly defined since 10-05 (not in MassSpecGym TRAIN fold); val/test-fold molecules behave as seen. Report B truly outside MassSpecGym (n=164): GLACIER +0.003 [-0.015, +0.021], ICEBERG +0.008; the +0.019 came from 82 val/test molecules (+0.049). On test-like molecules the simulators add ~nothing; all ICEBERG "unseen" figures of 10-05/10-08 are inflated the same way. NEW RULE: unseen = not in MassSpecGym in any fold. Also measured (exploratory): energy matching and same-formula re-ranking (the public recipe) make it worse on our data. Other sheet errors found: report B IS inside the ranker training (read OOF); Class 1 has 80 % of the weight; the decision rule had no power. Simulator line parked, counter 0 of 2. User's stated direction remains IMPROVE THE RANKER: next step to agree = where the ranker loses (no new signal identified yet). Docs updated (both sheets, decision log item 12), everything since ab9e54e UNCOMMITTED. Superseded paragraph follows:

**2026-10-13 (evening).** User asked whether the analysis could be wrong and said the line to follow is IMPROVING THE RANKER. Audit corrections written into the GLACIER premise sheet (LB vs report B comparison mixed classes: outside Class 1 the truth is first in only ~20 % of the test; energies were summed, not matched; simulator used as an outside sum only; eV unit confirmed correct in ms-pred code). User then approved WRITING the sheet `docs/research/2026-10-13-glacier-ranker-features-sheet.md` (GLACIER as 8 ranker features incl. energy-matched similarity; Class-2 training groups whose truth the simulator saw get the features blanked; deciding arm = ranker with the features + 0.25 z(ISDB) minus the local reference; PASS B2 unseen >= +0.030 CI > 0, A1 >= -0.005; grey 0..0.030; prediction +0.015..+0.035). Sheet written, NOT yet approved to execute: needs the user's OK for ~1 h GPU (230,183 new structures x 3 energies) + a new private dataset. Nothing coded for it yet (export of candidates, features, `--glacier` option, comparison script, notebook 24). Everything since ab9e54e UNCOMMITTED. Earlier:

**2026-10-13 (latest).** Notebook 23 run by the user, findings filled. Cohort E built by the user (27 min, 497 molecules) and REJECTED as a judge: reference MRR 0.938, truth first in 89 % (FPNet alone 78 %: enveda-180 is too homogeneous), max headroom +0.062 -> its candidates were NOT simulated, phase 2.2 closed (sheet + decision log item 11). GLACIER stays in the grey zone (B2 unseen +0.0186 vs bar +0.020); OPEN USER DECISION: park it as a bundle piece, or build the inference stage anyway and ask the LB (expected +0.006..0.007, inside noise). Bigger open question: ~half of the LB molecules have no truth in our list. UNCOMMITTED: sheet, decision log, notebook 23, build_iceberg_library.py (--spectra now takes several folders). The paragraph below is superseded where it says E/notebook are pending:

**2026-10-13 (later).** Work up to the GLACIER prep committed as ab9e54e. User pushed the GLACIER kernel: COMPLETE in 17 min (193 spectra/s on one T4, 163,686 spectra, 0 failing batches; output in data/processed/glacier/kaggle_out, library built). RESULT = GREY ZONE by the pre-fixed rule: deciding arm B2 unseen +0.0186 [+0.003, +0.035] (bar +0.020), A1 +0.0105 [+0.001, +0.021], A1 unseen +0.0065, A2 unseen +0.0090; ties ICEBERG on B2 unseen (+0.001 +- 0.007), better on Class 1; both together worse; window makes no difference ([M+H]+-only is what helped). Sheet 'Resultado' + decision log item 10 written, UNCOMMITTED. Pending: user runs notebook 23 (then fill findings) and the `--e180` build (not yet run); then export E candidates + private dataset + relaunch kernel (~20 min GPU) and measure E (bar >= +0.020 CI > 0). Not a line failure (counter 0 of 2). Previous entry:

**2026-10-13 (end of session work).** Probes committed (62a1182). GLACIER premise prepared, sheet `docs/research/2026-10-13-glacier-premise-sheet.md` (rule fixed before measuring: deciding arm = window 40, a = 0.5, [M+H]+ queries only; PASS if B2 unseen >= +0.020 and A1 >= -0.005 and no A-unseen CI wholly < 0; grey zone 0..0.020 = not built alone, not a failure; <= 0 or harm = failure 1 of 2). WAITING FOR THE USER: (1) `kaggle kernels push -p kaggle/glacier_simulate` (new kernel alherma7/casmi2026-glacier-simulate, GPU <= 3 h, downloads the public MassSpecGym GLACIER checkpoint itself, sha256 pinned; NEVER RUN anywhere, DGL does not install on this Windows: if it fails read the log first); (2) in their terminal `python scripts/build_ranker_dataset.py --libagg --evidence --isdb --e180` (third judge, cohort E = 500 of 8,964 enveda-180-only FPNet-held-out structures, 0 in MassSpecGym, 91.4 % with [M+H]+ like the test; 30-60 min; writes data/processed/ranker_gfi_e180). THEN: `kaggle kernels output ... -p data/processed/glacier/kaggle_out`, `build_iceberg_library.py --simulator glacier --spectra ...`, `glacier_ranker_posthoc.py` (39 s; picks up GLACIER and E2 when on disk; must print the reading), user runs `notebooks/23_glacier_premise.ipynb` (built, smoke-tested, findings pending), fill findings + sheet 'Resultado' + decision log. If pass/grey: simulate E's candidates (needs an export script + dataset, not written) before building anything; bar for E fixed: >= +0.020 CI > 0. Measured today (real data, GLACIER arms skipped): check arm reproduces 10-08 exactly; ICEBERG with window 40 + [M+H]+ only (exploratory) B2 unseen +0.017 [+0.002, +0.034], A1 +0.001, A1 unseen -0.006, A2 unseen +0.012 = better than the 10-08 protocol in all cuts; rank split local vs LB: LB looks like report B at ranks 1-2 (30 % / 9-11 %) but its ranks 3-25 hold ~9 % of molecules vs 33 % in B2, and ~50 % have no truth in the list vs 25 %: on the test the truth is at the top or absent; local cohorts overstate what a re-ranker can give by ~2x. New code: `simlib.window_rerank`, `ranker_data.e180_only`, `--e180` in the builder, `scripts/glacier_ranker_posthoc.py`, `scripts/build_notebook23.py`; decision log / plan 11.6 / README banner updated. ALL UNCOMMITTED (commit offered). Kaggle submission kernel still at v41 probe config. Earlier the same day: PROBE 1.4 (TOP_K = 4) = LB 0.352 = probe 1.3 + 0.010 (predicted +0.01..0.02). Full split of the 0.359: rank 1 0.299, rank 2 0.043, ranks 3-4 0.010, ranks 5-25 0.007; truth is somewhere in our 25 for ~60-75 of 130 molecules. Cells + readings for 1.3 and 1.4 written in plan section 11.5, UNCOMMITTED (commit offered to the user, awaiting their OK). All four probes done. Proposed for 10-13 (not yet agreed): sheet for the cheap local GLACIER CPU measurement (simulator line reopened, counter 0 of 2), phase 2.2 third judge cohort, decision log / README catch-up. Kaggle kernel still at v41 probe config: re-push before any reference submission. Previous entry:

**2026-10-12 (later).** PROBE 1.3 (TOP_K = 2) = LB 0.342 = probe 1.1 + 0.043 (predicted +0.02..0.04): rank 1 gives 0.299, rank 2 0.043 (~11 of 130 molecules), ranks 3-25 only 0.017. Cell + reading written in plan section 11.5, UNCOMMITTED on purpose. Probe 1.4 (ref 57104900) still PENDING: when it scores, fill its cell (it can only land in 0.342-0.359) and commit both together. Previous entry:

**2026-10-12 (10:55 UTC, session closed by the user).** All four diagnostic probes submitted; 1.3 (TOP_K = 2, kernel v40, ref 57103994) and 1.4 (TOP_K = 4, kernel v41, ref 57104900, submitted by Claude at the user's request after their Git Bash paste failed twice) were both PENDING at close. Next session: read `kaggle competitions submissions`, fill the two "_(pendiente)_" cells of the table in plan section 11.5 (`docs/research/2026-10-12-status-and-plan.md`) with the reading (how much of the 0.060 from ranks 2-25 is rank 2 vs ranks 3-4; predictions: 1.3 = 1.1 + 0.02..0.04, 1.4 = 1.3 + 0.01..0.02), commit. Kernel FILE is already at the v35 reference config and committed (5d34e8f); working tree clean at 2366037; notebook 05 now executed. 4 of 5 submissions used on 10-12. The Kaggle kernel itself is at v41 = probe config: re-push before any reference submission. Earlier the same day:

**2026-10-12.** User came back after the pause, pasted 6 forum threads, asked for a notebook search and then for a plan. Written: `docs/research/2026-10-12-status-and-plan.md` (status, what was pending, today's findings, 5-phase plan: 0 hygiene = metric v14 stereo removal in `src/evaluate.py` + output dedup by metric key; 1 two diagnostic submissions = v35 truncated to top-1 and the already-prepared PUBCHEM_ONLY probe; 2 cheap bundle = rank fusion of formula + ranker engines from saved rows, third judge cohort of enveda-180 structures without public spectra, popularity only if the host approves; 3 ICEBERG at inference restricted to top-40 / [M+H]+ / off when lib >= 0.9; 4 one bigger bet chosen by the PubChem-only probe). User then said "sí, adelante": noise bar 0.013 + bundles APPROVED, the two diagnostic submissions APPROVED; still open: goal (own pipeline vs public assets), phase 3, rule-3 reading. PHASE 0 DONE and committed (658ebf5 docs/threads/notebooks, 931c70a code; 424 tests green): `evaluate.canonicalize_to_inchikey14` strips stereo first (metric v14), `submission.dedup_by_metric_key` + `metric_dedup` argument (default off) + kernel switches `METRIC_DEDUP` (False) and `TOP_K` (None); dedup measured on the last kernel output: 8 of 400 lists have a repeat, first repeat never above rank 5 -> gain ~0. PHASE 1 in the user's hands: kernel FILE is at probe 1.1 config (`TOP_K = 1`, UNCOMMITTED on purpose); the user pushes (-> v38), submits, tells me; then I set `TOP_K = None`, `PUBCHEM_ONLY = True` for probe 1.2 (-> v39), then restore both. Kaggle src dataset == local src before today (checked file by file), so the probes need no dataset re-version; `METRIC_DEDUP = True` WILL need src re-versioned. Results go in the table of section 10 of the plan. UPDATE same day: probe 1.1 submitted by the user (kernel v38, ref 57101246, PENDING at last check); kernel FILE now at probe 1.2 (`TOP_K = None`, `PUBCHEM_ONLY = True`, uncommitted), pushed by the user as v39 (RUNNING at last check; they submit when COMPLETE). After both scores: fill the table in plan section 10, restore `PUBCHEM_ONLY = False`. PHASE 2.1 DONE (c7c589e): rank fusion FAILS its rule (a = 0.6: B2 -0.003, A1 -0.008, monotone worse with weight; formula knows almost nothing the ranker does not in Class 2) -> not in the bundle; notebook 22 built with findings, user has not run it. The phase-2 bundle now holds only the phase-0 hygiene. In Git Bash the user must paste commands ONE AT A TIME with the full path /c/Users/alher/anaconda3/Scripts/kaggle.exe (multi-line paste broke with bracketed-paste garbage). LATEST (10-12, 10:25 UTC): PROBE 1.2 (PubChem-only, v39) = LB 0.011 < 0.015 -> PubChem reach line CLOSED by the pre-fixed rule (f effective ~5 %; anchored join not built; fixed slots stay, worth <= ~0.002); recorded in the plan (11.5) and the pubchem-join sheet, commit e59be52. Probe 1.3 (TOP_K = 2, v40) submitted 10:16 UTC, PENDING. Kernel FILE at probe 1.4 (`TOP_K = 4`, uncommitted): user still has to push it (-> v41) and submit; then restore `TOP_K = None` and commit. User ran notebooks 20, 21, 22 (committed 30f81c7); only 05 never executed. EARLIER (09:20 UTC): PROBE 1.1 = LB 0.299 (predicted 0.28-0.31): rank 1 gives 83 % of the 0.359, ranks 2-25 give 0.060. User APPROVED probes 1.3 (TOP_K = 2) and 1.4 (TOP_K = 4) and REOPENED the simulator line (conditional: probes first, then a cheap local GLACIER measurement; counter 0 of 2; no simulated-spectra training). Kernel FILE now at probe 1.3 (`TOP_K = 2`, `PUBCHEM_ONLY = False`, uncommitted); v39 (probe 1.2) was still running at 09:18 (its log is healthy: PubChem channel ~3.4 s/molecule, ends ~09:28 UTC) and the user submits it when COMPLETE, then pushes 1.3 (-> v40), then I set TOP_K = 4 (-> v41), then restore None. Hidden-test scoring of the reference takes ~50 min. Findings of notebooks 17, 18, 21 FILLED and decision log brought up to date with a new section 0 "Resumen vigente" (e11567e); user still has to run 20, 21, 22. Plan table of probes: section 11.5. REVIEW BY 3 AGENTS (user asked; reports spot-checked) -> plan section 11 + commit 3eb34f6: my estimate "0.38-0.40 with phases 0-3" was unsupported (defensible 0.36-0.37); several public effects were overstated (GLACIER, popularity, dedup, promotion rules, DreaMS); "almost all the score is rank 1" is false for us (local top-1 share 91 % A1 / 78 % A2 / 73 % B2); PHASE 3 (ICEBERG at inference) WITHDRAWN until the user decides whether the simulator line is reopened: by the rule approved 2026-10-06 the 10-09 failure was "fallo 2 de 2", and my bar (+0.010) equalled the observed +0.0104; if reopened, GLACIER first. Probe 1.1 reading replaced BEFORE its score (prediction 0.28-0.31; it is just the rank-1 share); probe 1.2 prediction 0.00-0.03; proposed, NOT yet approved: two more probes TOP_K = 2 and 4; adoption rule now >= reference + 0.013. Code: fusion negative reproduced independently (not a bug); fixed dedup refill with the PubChem channel (`apply_channel(..., keep)`), non-string guard in the metric, early RDKit check in the kernel (61 related tests green; full suite NOT rerun after this fix). Repo facts: NO git remote (everything since 10-02 only on this PC, `reach-channels` 23+ commits ahead of `master`, there is no `main`); decision log stops at 10-08; README frozen at 09-30; notebooks 17/18 executed but findings UNFILLED, 21 unrun + unfilled, 20/22 filled + unrun, 19 complete; saved local tables carry the pre-v14 key. (Superseded:) NEXT for Claude, no user needed: phase 2.1 premise (rank fusion of formula and ranker lists from `data/processed/ranker_gfi/results_with_ra_ctrl_rb/oof_rows_report_{a,b}.parquet`, model on `scripts/iceberg_ranker_posthoc.py`; rule fixed in the plan: B2 >= +0.005 and A1 >= -0.005, alpha 0.6 fixed, only lib < 0.9) + its notebook; user still has to run notebooks 17-21. LB today: we 0.359 (unchanged by the v14 rerun), rank 1320/3111; see [[project-casmi2026-public-frontier-2026-10-12]]. UNCOMMITTED: the plan, 3 new + 2 updated thread files in `discussion/`, 24 notebooks in `discussion/SOLUTIONS/2026-10-12/`. Previous entry:

**2026-10-09 (morning).** Both Kaggle kernels COMPLETE. (1) ICEBERG offline install test PASSES (1800/1800 spectra, 32.7 spectra/s on one T4, unpack 172 s; recorded in the ICEBERG sheet "Paso 1a"). (2) FPNet-with-simulated-spectra arm T FAILS the sheet rule: B2 unseen (274) -0.007 [-0.019, +0.004] (bar >= +0.02 CI > 0), A1 +0.002; only B2 seen +0.011 CI > 0; internal val = control. Sheet "Resultado" filled, sheet closed; weights in models/fpnet/m_ctr_aug_icesim_seed1/, tables in data/processed/iceberg/simtrain/. `scripts/build_notebook21.py` -> `notebooks/21_fpnet_simulated_training.ipynb` built + smoke-tested, user has NOT run it (findings pending). LB rerun NOT yet published at 09:30 local (v35 still 0.359) -> calibration probe (PUBCHEM_ONLY) still waits. OPEN for the user: confirm rule-3 reading (this failure does not close ICEBERG-at-inference), decide ICEBERG step 1 (10-15 h, GPU submission kernel), notebooks 17-21 unrun. Everything COMMITTED as d3eeb3b on `reach-channels` (419 tests green, not pushed); the user then PAUSED the project ("dejemos este proyecto por ahora para próximas sesiones"). Previous entry:

**2026-10-08 (night, session closed by the user). Pushed by the user (their Git Bash needs `alias kaggle=/c/Users/alher/anaconda3/Scripts/kaggle.exe`; Claude can run read-only `kaggle kernels status/output`): `casmi2026-iceberg-env-build` COMPLETE (3 min, tar 7.5 GB, ms-pred commit 708148c pinned in the file); `casmi2026-iceberg-offline-test` v1 RUNNING at close (result = offline_test.json in its output; record in the ICEBERG sheet "Paso 1a"); `casmi2026-fpnet-train-m-ctr-aug-icesim` v1 RUNNING at close (~3.5 h; it was pushed right after re-versioning the src dataset without the 5-min wait -> first check its log for the line "simulated training spectra ..."; if it failed at start, the user re-pushes). Datasets casmi2026-iceberg-sim (new) and casmi2026-src (re-versioned) ready. NEXT: download weights to models/fpnet/m_ctr_aug_icesim_seed1/, run `scripts/compare_fpnet_simtrain.py --cohort A` and `--cohort B` (written, smoke-checked), notebook 14, apply the sheet rule; after the 10-09 LB rerun re-record the reference and give the user the probe commands (PUBCHEM_ONLY = True); user still has to run notebook 20 and confirm the reading of rule 3. All of today's evening prep is UNCOMMITTED. Detail:

**2026-10-08 (evening). User said YES to three things and everything earlier is committed (876648c, ed50522, 0e5fc76). Prepared locally, 419 tests green, UNCOMMITTED, NOTHING PUSHED: Claude's `kaggle ... push` is blocked by the auto-mode classifier in this setup, so the USER runs the Kaggle commands (give them with `!` prefix or for Git Bash).** (1) Calibration probe: `PubChemParams.only` + kernel switch `PUBCHEM_ONLY` (False in repo); to submit AFTER the 10-09 LB rerun and after re-recording the reference; rule in the pubchem-join sheet ("Sonda de calibración": S >= 0.025 build anchored join, < 0.015 close reach). (2) ICEBERG offline install test: `kaggle/iceberg_env_build` (internet, CPU, packs /tmp/iceberg_env into iceberg_env.tar) then `kaggle/iceberg_offline_test` (no internet, GPU, kernel_sources = the builder); pass = writes offline_test.json; sheet section "Paso 1a". (3) FPNet-with-simulated-spectra premise arm T REOPENED: `fpnet_train --sim-keys/--sim-lib`, `scripts/build_iceberg_training.py` -> `data/processed/iceberg/train/` (327,372 spectra, 54,562 structures), dataset `kaggle/iceberg_sim_dataset` (alherma7/casmi2026-iceberg-sim, to create), kernel `kaggle/fpnet_train_m_ctr_aug_icesim` (~3 h GPU; needs the src dataset re-versioned first, wait 5 min). After training: compare vs R1 s1 + R2 s1 on report A and B (sheet rules: B unseen >= +0.02 CI > 0, A1 >= -0.005), notebook 14 — comparison scripts NOT yet adapted (`iceberg_report.py --cohort B` needs a weights option). Earlier the same day:

**2026-10-08 (afternoon). PubChem-join premise FAILED, line CLOSED** (all steps run on real data; sheet "Resultado", decision-log section 4 and notebook 19 findings filled by Claude; the user has NOT yet run notebook 19). compete_0.7 vs reference: A2 -0.145, A1 -0.019 (limit -0.005), B2 -0.173; simulated benefit 0.26 (slots 0.04-0.06); net minus slots at f=10 %: A -0.038, B -0.051; break-even f = 27 % (A) / 37 % (B). Fixed slots stay; nothing to the kernel, no submission. Not measured: a ranker trained with PubChem decoys, fewer competitors (5-10) -> would be a new line with its own sheet. Committed as 876648c (415 tests green). **Same-day exploratory diagnosis (user asked for more analysis; `scripts/pubchem_join_anchored.py`, `notebooks/20_pubchem_join_anchored.ipynb` built with findings filled, user has NOT run it; sheet section "Diagnóstico posterior"; UNCOMMITTED):** most of the cost was a side effect, not PubChem beating the truth: the joined tables recompute group-relative features (fp_rank, fp_z, gaps) of the POOL candidates, so the truth's fp rank goes 8 -> 32 and its ranker score 0.86 -> -0.41 (A2). "Anchored" variant (pool candidates keep today's pool-only score, extras scored in the joined list), k=50: cost A2 -0.023 / A1 -0.014 / B2 -0.057, benefit 0.27/0.26, break-even 4 % / 11 %; still fails the sheet rule without a discount (B -0.001, A1 -0.007). With a fixed discount 0.5-1.5 z on extras (post hoc) and k >= 10: net minus slots +0.005..+0.011 at f=10 % in A and B, CI > 0, A1 >= -0.003. Expected LB effect <= +0.01 (noise level). Calibration idea proposed to the user (not yet approved): Özer's PubChem-only-outside-pool list scores 0.037 alone on the LB; our local equivalent (MRR@25 of the truth in the FPNet-ordered PubChem-only list, if outside the pool) is 0.21 (A) / 0.24 (B), so f x (real/simulated benefit) ~ 0.16 if their scorer ~ ours -> anchored join would be ~+0.02 over slots, not <= +0.01. One diagnostic submission of OUR PubChem-only list would measure that product directly (proposed thresholds: >= 0.025 build the join, < 0.015 close reach). Next-step analysis given 2026-10-08 evening: (1) re-record reference after the 10-09 LB rerun, (2) calibration probe, (3) ICEBERG offline-install go/no-go, (4) reopen the parked FPNet-with-simulated-spectra premise arm T (3-4 h GPU), bundle submission instead of single steps. OPEN HYPOTHESIS awaiting the user's decision: new sheet + kernel build + LB probe, or leave. General lesson: the ranker is fragile to list composition; anything adding candidates must anchor the existing candidates' features. Next open items: improvement map remaining points, notebooks 17/18 not run by the user, ICEBERG step 1 on hold, LB rerun ~10-09. Earlier detail of this line: PubChem-join premise (sheet `docs/research/2026-10-08-pubchem-join-premise-sheet.md`, approved by the user as point 2 of the map): step 1 DONE** (`scripts/pubchem_join_select.py` -> `data/processed/pubchem_join/`, 52,077 extra structures, truth in PubChem top-50: A 66.2 %, B 70.6 %). Its first run died of virtual-memory exhaustion (Windows spawn workers re-imported torch, 2.3 GB commit each x 11; fixed with lazy imports + `_stage1.pkl` checkpoint; workers still reserve ~1.5 GB each -> max 6). Step 2 code written + smoke-tested on a reduced train copy, 415 tests green: `build_ranker_dataset.py --extra data/processed/pubchem_join` (tables to `ranker_gfi_pj` / `ranker_gfi_c1_pj`; `ranker_data.augmented_pool`, `extra_exclusions`). WAITING for the user to run in Git Bash the two builds (class2 `--cohorts report_a report_b`, then `--condition class1 --cohorts report_a`; same selection dir serves both since report A draws are identical). Step 3 + notebook ALSO WRITTEN and smoke-tested end to end on reduced data (numbers there are meaningless): `train_ranker_gatefree.py --save-folds` (fold models + folds.json; reproduces saved OOF scores exactly), `scripts/pubchem_join_posthoc.py` (designs reference / slots / compete / compete_<0.5,0.7,0.8>; cost, simulated benefit with truth ISDB = NaN, net.csv with break-even; prints PASSES/FAILS), `scripts/build_notebook19.py` -> `notebooks/19_pubchem_join.ipynb` (user has NOT run it). After the two builds the user runs: `train_ranker_gatefree.py --with-report-a --c1-share 0.8 --isdb-control --save-folds --tag _with_ra_ctrl_folds` (must reproduce A2 +0.0882 / A1 -0.0019), then `pubchem_join_posthoc.py`, then notebook 19; then fill findings + sheet "Resultado" + decision log. Exact order and the step-3 precisions are in the sheet. All UNCOMMITTED. Earlier:

**2026-10-08 (earlier) Library-confusion premise done (sheet `docs/research/2026-10-08-library-confusion-premise-sheet.md`, `scripts/libmatch_premise.py`, notebook 18 built, user has NOT run 17 or 18; all UNCOMMITTED).** Peak-level spectral comparison features add nothing over the ranker's features (zone lib 0.5-0.8 AUC 0.779 -> 0.789, +0.010 [-0.022, +0.042]) -> hand-made version CLOSED; learned comparator unmeasured. The whole "pass" (+0.096) came from reference COUNTS (right library top: median 146 ref spectra / 7 libraries; wrong: 15-29 / 2-4), an effect that exists only in report A (AUC of n_ref_libs: report A 0.897, tuning 0.467, internal_val 0.619) -> recorded as a "well-documented molecule" prior hypothesis, NOT adopted; only an LB probe could judge it. Lesson: when a premise passes, split the new features by kind before believing it (report A molecules are unusually well documented). Still open from the map: premise for PubChem candidates ranked by the ranker; measurement rules (one noise figure) to approve; ICEBERG step 1 on hold. Earlier:

**2026-10-08 (later). User: "no tomemos decisiones precipitadas" -> ICEBERG step 1 ON HOLD (not closed); wrote `docs/research/2026-10-08-improvement-map.md` (loss anatomy + calibration audit + literature + option table + proposed measurement rules), UNCOMMITTED, awaiting the user's read.** Key new facts: (1) loss anatomy of the v35-form reference on report A/B: wrong winners are same-formula but structurally distant (Tanimoto median 0.50 A / 0.28 B; near-identical >= 0.85 explain only ~0.01); in report A about half of the Class-2 loss comes from a wrong candidate WITH a library hit >= 0.5 ("library confusion"); oracle "is the best library candidate right?" = A1 +0.079, A2 +0.068, but existing features decide it only 81% (AUC 0.895; 0.78 in the lib 0.5-0.8 zone; lib alone 0.61) -> needs a new spectrum-vs-spectrum signal (DreaMS similarity weights are NIST-trained, unusable). (2) Calibration audit (28 experiments, LB delta >= 0.010 subset n=15): sign right report B 5/5, A2 11/15, A1 6/13; learned models 1/4; ISDB refinements 0/3; 73% of total LB gain came from two early new-signal steps; LB noise yardstick drifted 0.002-0.03 (0.006 used since 10-06 vs ~0.013 SE); adopting at "equal or better" ratchets noise; report A is inside the reference's training. (3) Fair re-test done: ISDB-Wikidata on the ranker = null (A2 +0.003, B2 +0.003, A1 -0.003) -> discarded. (4) test.parquet has no CCS / RT columns; MassSpecGym models are positive-mode only. Proposed (NOT approved): CPU premise checks for "better spectrum-spectrum comparison" (FPNet as learned comparator on library hits) and "PubChem candidates ranked by the ranker", plus fixing measurement rules (one noise figure 0.013, inside-noise = unknown, bundles) before the LB rerun. Exploratory scripts live only in the session scratchpad (anatomy.py, libconf.py, wiki_posthoc.py). Earlier same day:

**2026-10-08 (earlier). Next line chosen with the user: ICEBERG on top of the ranker, simulated at inference (sheet `docs/research/2026-10-08-iceberg-with-ranker-sheet.md`), instead of stage 2 first.** Why: review of the public 0.417-0.421 notebooks found no evidence for ranker feature families, forward simulators are the only public lever above noise, they simulate only top-60 candidates at inference (~10 min GPU), and the 10-05 ICEBERG premise bar was harsher than ISDB's own showing (details in [[project-casmi2026-public-v4-pipeline]]). **Step 0 done (CPU, no submissions): passes the pre-fixed rule narrowly -> step 1 OPEN, awaiting the user's decision.** a = 0.5 ICEBERG on top of z(ranker)+0.25 z(ISDB): A1 -0.0048 [-0.015,+0.005] (bar >= -0.005), B2 unseen +0.011 [-0.007,+0.029] (bar >= 0). Warning outside the rule: report A molecules unseen by ICEBERG are negative (A2 -0.025 n=34, A1 -0.024 n=36). Mechanism confirmed: truths without ISDB spectrum gain +0.035 (A2, B2). a = 1.0 harms; a = 0.25 and "off when lib >= 0.9" look safer but were not the deciding arm. New/changed, ALL UNCOMMITTED: `scripts/iceberg_ranker_posthoc.py`, `scripts/build_notebook17.py`, `notebooks/17_iceberg_with_ranker.ipynb` (user has NOT run it; findings pending), `scripts/train_ranker_gatefree.py` (now also saves `oof_rows_report_b.parquet`; rerun in `ranker_gfi/results_with_ra_ctrl_rb/` reproduces A2 +0.0882 / A1 -0.0019), the sheet. Decision log not yet updated. Step 1 = GPU submission kernel with offline ms-pred/DGL (main risk; must fail loudly if the simulator does not run), 10-15 h; unknown whether GPU scoring reruns consume the 30 h quota. Also pending: LB rerun published ~2026-10-09 (metric RemoveStereochemistry + test mass fix) -> re-record references v31/v34/v35/v37 before fixing bars; `src/evaluate.py` not yet updated for the stereo change (user not asked again); c5f81f2 not pushed; Kaggle kernel still at v37 probe config. Previous entry:

**2026-10-07 (14:45 local). ISDB step 2 = LB 0.353 (kernel v37), harm by the pre-fixed bar (<= 0.353): NOT adopted, fail 1 of 2 of the ISDB-with-ranker sub-line. REFERENCE STAYS v35, LB 0.359.** v36 (same file) failed after 2 min with an empty CLI log, pushed right after re-versioning the datasets; v37 identical ran fine in 13 min -> wait a few minutes after `kaggle datasets version` before pushing a kernel. 2 of 5 submissions used on 10-07. Kernel FILE restored to the v35 reference config; the Kaggle kernel itself is at v37 = probe config: re-push before any reference submission. Recorded: sheet ("Resultado del paso 2"), decision log section 1 item 9, notebook 16 (LB line). All committed as c5f81f2 on `reach-channels` (not pushed); user closed the session ("lo siguiente para la próxima sesión"). Pattern across three LB results: less ISDB weight is equal or better (0.5 -> 0.354, 0.25 -> 0.359, inside the ranker -> 0.353); report A got the sign wrong again on an ISDB change. Next line NOT agreed: candidates = stage-2 features of the second-engine sheet (subformula, fragmentation variants, FPNet views; ~20 h work), or stop ISDB combinations; needs a sheet + the user's choice. The paragraph below is the pre-result state:

**2026-10-07 (afternoon). Step 2 measured, LB probe v36 prepared, NOT submitted.** Tables rebuilt (3.9 h), control reproduces exactly (A2 +0.0882, A1 -0.0019). Ranker with ISDB features vs the local reference (control + 0.25 z): A2 +0.014 [-0.002, +0.029], A1 +0.004 [-0.011, +0.019] -> local condition met. The coverage defect is NOT fixed: truth uncovered A2 -0.021, A1 -0.071 (post-hoc 0.25: -0.033 / -0.031); covered +0.078 / +0.043. User asked for an error review: none found (features recomputed, 0 mismatches; ISDB block = 2.0 % of gain, coverage features 0.4 %); it is structural (an uncovered candidate cannot receive ISDB evidence), my hypothesis was badly founded. Notebook 16 run by the user, findings + section 5 filled (LB line pending). Kaggle: `casmi2026-ranker` and `casmi2026-src` re-versioned; kernel v36 pushed (RANKER = GATEFREE_ISDB_BAG `ranker_gfi_ra_c1_0.8_s*`, ISDB_RANKER_U None, RANKER_HAS_ISDB True) — the Kaggle kernel and the kernel FILE are at this PROBE config; reference v35 = GATEFREE_BAG + ISDB_RANKER_U 0.25 + RANKER_HAS_ISDB False: restore file and re-push unless v36 is adopted. Competition submit of v36 awaits the user's explicit OK (bar: adopt >= 0.359, demonstrated >= 0.365, harm <= 0.353 = fail 1 of 2; prediction 0.352-0.360). UNCOMMITTED: kernel file, notebook 16 findings; sheet/decision log not yet updated with the step 2 result. Earlier same day:

**2026-10-07 (midday). NEW REFERENCE = kernel v35, LB 0.359** (v34 with `ISDB_RANKER_U = 0.25`; adopted by the pre-fixed bar >= 0.354; +0.005 is inside noise, NOT demonstrated; prediction 0.350-0.357 low again; v34 0.354 kept as final-pick alternative; no more weight probes). Kernel file AND Kaggle kernel both at v35. 1 of 5 submissions used on 10-07. Recorded in sheet + decision log section 1 item 8. Step 2 consequences fixed before any training: local reference arm = control + 0.25 z(ISDB); LB bar adopt >= 0.359, demonstrated >= 0.365, harm <= 0.353. User's build: class2 table (ranker_gfi) DONE in 84 min, row counts identical to ranker_gf; class1 and class1_tims were to follow in the same terminal (~3 h; unconfirmed). Truth vs candidate ISDB coverage: tuning 40/34 %, report B 42/42 %, internal val 43/34 %, report A 78/39 % (coverage prior barely present in training data). When the builds end the user runs (commands already given): `train_ranker_gatefree.py --with-report-a --c1-share 0.8 --isdb-control --tag _with_ra_ctrl`, then `--isdb --tag _with_ra_isdb --final-bag --save-as ranker_gfi_ra_c1_0.8`, then `isdb_ranker_posthoc.py --oof <ctrl oof_rows> --oof-features <isdb oof_rows> --out data/processed/ranker_gfi/step2`, then notebook `16_isdb_as_ranker_features.ipynb` (built by `scripts/build_notebook16.py`, smoke-tested with stand-in scores; section 3 ISDB-importance lines untested). Then fill findings; LB probe needs: bag into `alherma7/casmi2026-ranker`, src dataset re-versioned (step 2 code), kernel RANKER = the gfi bag, ISDB_RANKER_U None, RANKER_HAS_ISDB True (ask before each Kaggle action). UNCOMMITTED: sheet, decision log, kernel file, isdb_ranker_posthoc.py, build_notebook16.py, notebook 16 (commit offered). Earlier same day:

**2026-10-07 (morning).** Step 2 code committed as 0ca92fc. User said yes to: commit, the pre-fixed bars, preparing the 0.25 probe. Sheet has two new sections (UNCOMMITTED, with the kernel file): "Sonda del peso 0.25" (v35 = v34 with ISDB_RANKER_U 0.25; adopt >= 0.354, demonstrated >= 0.360, else stay 0.5; not a line failure; prediction 0.350-0.357) and "ISDB paso 2" (arms: control must reproduce A2 +0.088 / A1 -0.002 within 0.002; local reference = control + 0.5 z(ISDB) post-hoc; step 2 = 6 ISDB features; local only vetoes A1 >= -0.005 vs the local reference; LB adopt >= current reference, +0.006 demonstrated, -0.006 = fail 1 of 2; prediction 0.350-0.358; coverage-prior risk to show in notebook 16). Kernel FILE is at the PROBE config (ISDB_RANKER_U = 0.25; new flag RANKER_HAS_ISDB = False passes simlib_path for a step-2 ranker): NOT pushed, awaiting the user's OK to push + submit; restore 0.5 afterwards unless adopted. The three-build command (4.3 h) was given to the user; whether they launched it is unconfirmed: check `ls data/processed/ranker_gfi*`. Then step (4) below + `scripts/build_notebook16.py` (not written). Previous entry:

**2026-10-06 END OF SESSION.** Reference v34 (0.354) committed as 5be23b9 (not pushed). User agreed the plan for 10-07: step 2 (ISDB as ranker features) with the rebuild running in their terminal + one submission for the ISDB_RANKER_U = 0.25 probe; then said "no new experiment today". Step 2 CODE IS WRITTEN AND UNCOMMITTED (413 tests green, smoke on the reduced copy OK; not in the sheet yet): `ranker_features.ISDB_FEATURES` (isdb_score, isdb_covered, isdb_z, isdb_rank, isdb_gap, isdb_cov_share) via `library_features.isdb_columns`, `ranker.uses_isdb`, `ranker_data.add_isdb_features`, `train_ranker_gatefree.py --isdb` / `--isdb-control` (default dirs ranker_gfi*), submission/channel2 load the library when the ranker has ISDB features (kernel must then pass `simlib_path` also when both ISDB flags are None: not yet edited). Tomorrow: (1) offer the commit; (2) write the step 2 section in the sheet with pre-fixed bars BEFORE the build; (3) give the user, in Git Bash form, three sequential builds: `/c/Users/alher/anaconda3/envs/casmi2026/python.exe scripts/build_ranker_dataset.py --libagg --evidence --isdb` then the same with `--condition class1` and `--condition class1_tims` (~4.3 h total, resumable, report A parts already on disk); (4) then `train_ranker_gatefree.py --with-report-a --c1-share 0.8 --isdb --tag _with_ra_isdb` and `--isdb-control --tag _with_ra_ctrl`, compare paired on report A (also against the post-hoc 0.5 arm), notebook 16, LB. The paragraph below describes the state at 17:30:

**2026-10-06 (17:30 local): NEW REFERENCE = kernel v34, LB 0.354** (= v31 + `ISDB_RANKER_U = 0.5`: order by z(ranker) + 0.5*z(ISDB sim), no retraining; +0.014 over v31, above the pre-fixed "demonstrated" bar 0.346; Claude's prediction 0.343-0.350 was low). Local (notebook 15, run by user, findings filled): A2 +0.048 [+0.026,+0.071], A1 +0.009 vs ranker alone; gain comes only from truths with an ISDB spectrum (A2 +0.067 covered / -0.048 uncovered; A1 +0.021 / -0.072; coverage 78% report A, 42% report B). Kernel file AND Kaggle kernel both at the v34 config; src dataset re-versioned with today's code. Kernel took 26 min on the visible test (v30: 13 min), not broken down. 5 of 5 submissions used on 10-06. Recorded in sheet ("Resultado del paso 1"), decision log section 1 item 7, notebook 15. ALL UNCOMMITTED (commit offered). NEXT, to agree with user: weight probes (ISDB_RANKER_U 0.25 / 1.0 = one-number kernel change, 1 submission each) vs step 2 = ISDB as ranker features incl. a coverage flag (full `build_ranker_dataset.py --libagg --evidence --isdb` for class2 / class1 / class1_tims, 4.3 h CPU in the user's terminal, report A parts already built in data/processed/ranker_gfi{,_c1}; features derived from `isdb_sim`, not yet coded in ranker_features / train script). In Git Bash give paths as /c/Users/..., never with backslashes. The paragraph below describes the state before the run:

**2026-10-06 (evening): ISDB with the ranker, step 1 PREPARED, nothing run on real data, UNCOMMITTED.** v33 (C1 65%) = LB 0.326, loses to 80% (0.333); filled in sheet + decision log; weight line closed. Rebuilding the 3 ranker tables costs 4.3 h CPU (not 1 h), so step 1 = no retraining: order by z(ranker) + 0.5*z(ISDB sim) (`Channel2Params.ranker_u`, `simlib.zscore`/`max_similarities`, kernel flag `ISDB_RANKER_U` = None in the file). Sheet section "ISDB con el ranker" (pre-fixed: a=0.5 decides; local only vetoes harm A1 >= -0.005 vs ranker; LB v34 = v31 + ISDB_RANKER_U 0.5: adopt >= 0.340, demonstrated >= 0.346, harm <= 0.334; prediction 0.343-0.350) — user has NOT yet confirmed it. WAITING for the user to run in their terminal (env python): `scripts/build_ranker_dataset.py --libagg --evidence --isdb --cohorts report_a`, same with `--condition class1`, then `scripts/isdb_ranker_posthoc.py` (reads data/processed/ranker_gfi{,_c1}/report_a.parquet + the saved OOF rows; writes ranker_gfi/posthoc/summary.csv). Then: notebook 15 (build + user runs), ask before re-versioning `casmi2026-src` / pushing kernel / submitting (1 submission left on 10-06, resets 00:00 UTC). Step 2 (ISDB as ranker features: full `--isdb` rebuild reuses the report A parts; derive features from `isdb_sim`) to agree after step 1. New tables also store `candidate` (key). Previous entry:

**2026-10-06 (later): NEW REFERENCE = kernel v31, LB 0.340** = gate-free ranker bag (C1 80%) + `RUN "r1r2_full"` + PubChem slots (5,10,15,20,25), ISDB off (ranker path rejects the ISDB term). Adopted by the pre-fixed bar (>= 0.336); +0.004 over v29 is inside noise; v29 (formula 0.336) kept as final-pick alternative. Weight probes (user's idea, v30 config): 90% -> 0.332 (v32, tie with 80% 0.333); 65% -> v33 submitted 12:23 UTC, score pending at the time of writing (read `kaggle competitions submissions`; fill the "pendiente" cell in the sheet table and the decision-log item 6). 4 of 5 submissions used today. Kernel FILE = v31 config (reference); Kaggle kernel itself is at v33 (probe): re-push before a reference submission. Bags for 0.65/0.9 are in models/ranker and the Kaggle dataset. Docs + kernel file edits after commit aee3688 UNCOMMITTED until v33 is filled in. NEXT (agree with user): ISDB as a ranker feature (needs code + rebuilding the ranker tables, ~1 h CPU build, sheet + notebook), then stage-2 features. Earlier same day:

**2026-10-06 (afternoon, first probe result): second-engine probe kernel v30 = LB 0.333** (gate-free ranker bag `ranker_gf_ra_c1_0.8_s{0..4}`, r1r2, no ISDB / full FPNet / PubChem) vs like-for-like formula 0.317 -> +0.016, above noise; reference stays v29 0.336 (not adopted). First ranker to beat the formula on the LB; Claude's prediction (0.30-0.32) was wrong. User had confirmed the reading (0.323-0.336 = stage 2 continues). Recorded in the sheet ("Resultado: LB 0.333") and decision log section 1 item 5 + discard table. Kernel FILE restored to the v29 reference config (GATEFREE_BAG kept as a name, RANKER = None); the Kaggle kernel itself is still v30 = probe config: re-push before any reference submission. Used 1 of 5 submissions today. All UNCOMMITTED (commit offered). NEXT, to agree with the user: give the ranker what the reference already has (ISDB as a feature = tables rebuild; r1r2_full FPNet and PubChem slots are kernel switches, each an LB probe) vs stage-2 features. (The paragraph right below describes the pre-result state.)

**2026-10-06 (afternoon, before the result):** user chose "LB probe now" for the second-engine ranker (before stage 2). PREPARED, NOTHING UPLOADED, UNCOMMITTED: final bag `models/ranker/ranker_gf_ra_c1_0.8_s{0..4}.txt` (+ `_check.parquet`; `train_ranker_gatefree.py --with-report-a --c1-share 0.8 --final-bag --save-as ranker_gf_ra_c1_0.8`, trained on every group incl. report A), staged in `ranker_stage/`; kernel FILE now at the probe config (`RANKER = GATEFREE_BAG`, `RUN = "r1r2"`, `ISDB_U = None`, `PUBCHEM_SLOTS = None`; reference v29 values are in the comments: restore them after the probe); sheet has a new section "Sonda al LB antes de la etapa 2" with the proposed reading (like-for-like formula = 0.317 because the ranker cannot use ISDB / full FPNet / PubChem; >= 0.336 valid, 0.323-0.336 beats like-for-like, 0.311-0.323 tie, < 0.31 close) — the user has NOT yet confirmed that reading nor given the OK to version `alherma7/casmi2026-ranker`, push the kernel and submit. Kaggle kernel itself is still v29. Earlier same day:

**2026-10-06 END OF SESSION (morning):** everything committed on `reach-channels` (421ff54 + a follow-up commit with the weight probes; not pushed, user closed the session). Final probe result: `--c1-share 0.8` -> A1 -0.002 (tie with the formula), class1_np -0.003, A2 +0.088 but A2 no-lib-hit groups -0.004: Class 1 is fixed by weights alone, and the ranker has NO real isomer gain with the current 38 features (what is left is the library rule, +0.20 in lib-hit groups, which did not reach the LB in September). Open for next session, to agree with the user: go for the missing Class-2 features (subformula, fragmentation variants, FPNet views) and an LB probe, or stop the second-engine line. (The sentences below about "uncommitted" and "0.8 still running" are superseded.) `train_ranker_gatefree.py` now also writes `oof_rows_report_a.parquet`, and the inventory sheet has a new last section. Notebook 14 run by the user and filled. User approved continuing with the Class-1 part of stage 2, but the candidate-level look changed the picture: in lost A1 groups the truth has lib median 0.81 / analog Tanimoto 0.97 and the winner has NO library hit 88% of the time -> the ranker ignores library evidence (Class-2 supervision), not a feature gap. Weight probe `--with-report-a --c1-share 0.5` (results_with_ra_c1_0.5/): A1 -0.239 -> -0.088, class1_np -0.041, A2 +0.140, A2 no-lib-hit +0.021 [-0.005, +0.048]; the 0.8 probe was still running at close (read results_with_ra_c1_0.8/report_a.csv). NEXT: tell the user and agree the plan: Class 1 = weights, real isomer gain small (+0.02..0.03 local), missing features target Class 2; LB probe is the only judge; the "6 h" are work hours on local CPU, not Kaggle. Earlier same day:

**2026-10-06 (later):** user chose "small founded steps", then proposed a SECOND MODEL following the public recipe to contrast with ours -> `docs/research/2026-10-06-second-engine-inventory-sheet.md` (reopens the ranker line by user decision; stages: 1 report A inside folds, 2 missing features ~20 h, 3 engine rules, 4 mandatory LB probe; FPNet element head = only GPU item, deferred until after stage 2). STAGE 1 DONE: `scripts/train_ranker_gatefree.py --with-report-a` -> `data/processed/ranker_gf/results_with_ra/`; report A Class 1 ranker - formula -0.400 -> -0.239 OOF (rule 3 bar -0.10 NOT met), class1_np still -0.090 in-CV, A2 +0.168 (no-lib-hit groups +0.027). `notebooks/14_second_engine_stage1.ipynb` built (`scripts/build_notebook14.py`) and smoke-tested, WAITING for the user to run it; then fill findings + section 4; user must decide stage 2. PubChem "join" (public +0.011) checked on saved rows: does not transfer to our formula (noted in the reach sheet). All UNCOMMITTED on `reach-channels`. Earlier same day:

**2026-10-06:** FPNet-with-simulated-spectra sheet PARKED WITHOUT RUNNING (user: gain would be small even if it works; ~25 h GPU to deploy); sheet updated (uncommitted) with the simplified design (arm T only, 12% as-is, row-level leak fix needed in `training_rows`/`validation_rows`, report B via `iceberg_report.py`). User wants well-founded experiments and a line that can mean a BIG change, dislikes over-complicated designs (rejected my extra premise checks) and re-proposing closed work (ranker-vs-Özer diagnosis was done 09-30/10-01: check decision log before proposing). Public frontier re-read 2026-10-06 (6 notebooks in `discussion/SOLUTIONS/2026-10-06/`): see [[project-casmi2026-public-v4-pipeline]]. Previous entry:

**2026-10-05 END OF SESSION:** user decided NO LB probe for ICEBERG; everything committed on `reach-channels` (815ccc7 notebook 13 + result, then the sheet commit; not pushed). NEXT SESSION = `docs/research/2026-10-05-fpnet-simulated-training-sheet.md` (draft, NOT approved, nothing launched): retrain R2 only (same seed/config as R2 seed 1, mechanism `--extra-keys` + kernel `kaggle/fpnet_train_m_ctr_aug_isdb`) with the 327k ICEBERG spectra already in data/processed/iceberg/kaggle_out; arm T = all report candidates incl. truths (mirrors test, needs an explicit flag to bypass assert_no_leak), arm I = without cohort molecules; ~3 h GPU each, 0 simulation. Proposed rule: arm T >= +0.02 CI>0 on report B unseen (274), A1 >= -0.005; fail = fail 2 of 2, simulator line closes. Needs from user: OK for GPU hours (6 h or 3 h), confirm that rule, OK to upload spectra as private Kaggle dataset. Open design checks listed in the sheet (synthetic share per batch, proposed 50%; 100-peak truncation; whether compare_fpnet_report_a.py covers report B with the seen/unseen split). Earlier same-day entry:

**2026-10-05 (ICEBERG step 1 closed):** user ran notebook 13 (outputs identical to the smoke test); findings + section 4 filled in the .ipynb, sheet "Resultado del paso 1" and decision log section 1 item 4 written. All UNCOMMITTED (commit offered). Reading correction: ICEBERG's 52% "prefers truth over the wrong winner" is ~chance (50%); the FPNet/ISDB/analog figures in that table are biased low by construction (they picked the winner), so it is NOT evidence of a stronger signal. OPEN user decisions: (1) LB probe (local no-harm condition met; ~20 h GPU for the whole pool; Claude recommended against), (2) whether to write a sheet for step 2b (FPNet trained on simulated spectra, not decided by this result), (3) commit. Earlier same-day entry:

**2026-10-05 (ICEBERG step 1 measured):** Kaggle full run COMPLETE (327,372 spectra, 99.6% of candidates, 60.5 spectra/s on T4 x2, 1.5 h wall); output in data/processed/iceberg/kaggle_out, libraries built, `iceberg_report.py` A and B run (report_rows_{A,B}.parquet), `notebooks/13_iceberg_premise.ipynb` built (builder updated to the amended rule + a crosstab index fix) and smoke-tested, WAITING for the user to run it; then fill findings + section 4, sheet "Resultado", decision log. Smoke-test preview (disclosed to user): PREMISE FAILS = fail 1 of 2. Report B unseen (n=274, not 291: 17 of the 500 have no rows) ICEBERG +0.005 [-0.005, +0.014], ISDB+ICEBERG +0.010 [-0.001, +0.022]; seen B +0.019/+0.020 CI>0 (the leak advantage is real); A1 all -0.004/-0.003 OK; A unseen (36, does not decide) -0.033/-0.003. ICEBERG alone ranks the truth 1st 30% (B unseen), prefers truth over the wrong winner 52% (vs FPNet 10%, ISDB 23%) -> new information but not enough at u=8. Local probe condition (no harm) MET for both; whole pool = 4.44M spectra ~20.4 h T4 x2 (of 30 h/week) -> user's decision pending. All UNCOMMITTED. Previous entry:

**2026-10-05 (ICEBERG step 1 in progress):** user approved step 1. Private dataset `alherma7/casmi2026-iceberg-inputs` (public MassSpecGym ICEBERG 2.1 msg_all checkpoints + candidates.tsv, 54,793 structures) and kernel `alherma7/casmi2026-iceberg-simulate` (kaggle/iceberg_simulate; uv env with --python 3.11, weights_only=False; T4 x2 = 63 spectra/s) -> v4 = FULL run (328,758 spectra, [M+H]+/[M-H]- x 20/40/60 eV, ~1.5 h) launched ~13:00 local. On finish: `kaggle kernels output alherma7/casmi2026-iceberg-simulate -p <dir>`; copy timing.json to data/processed/iceberg/; `python scripts/build_iceberg_library.py --spectra <dir>`; `python scripts/iceberg_report.py --cohort A` and `--cohort B` (~1.5 min per 8 mol/draw smoke; full run a few min); `python scripts/build_notebook13.py`; smoke-test; user runs notebooks/13_iceberg_premise.ipynb. KEY FINDING: the simulator trained on MassSpecGym train fold, which contains 214/250 report A truths and 209/500 report B truths (data/processed/iceberg/massspecgym_folds.csv) -> report A does not decide (36 unseen). AMENDED RULE (user, before any result): premise passes if report B UNSEEN (291 molecules) >= +0.02 with CI > 0 at u=8 untuned; A1 >= -0.005. User also wants an LB probe submission even if the bar is not met (conditions in the sheet: no local harm, whole-pool simulation fits the GPU quota: 740k x 6 = 4.4M spectra ~ 19.5 h on T4 x2 with ICEBERG, GLACIER ~8x faster, checkpoint public). Everything committed as 3975807 on `reach-channels` (not pushed); session closed by the user with the Kaggle full run still in progress, its output NOT yet downloaded (check `kaggle kernels status` first next session; the status of the run was never confirmed COMPLETE). Not pre-registered and left as the authors use it: simulated spectra keep 100 peaks (ISDB spectra are much sparser).

**2026-10-05 (later):** notebooks 09-12 committed as 5fd00cf (user said "adelante"; not pushed). Literature review written to `RESOURCES.md` ("Literature review before choosing the next line", UNCOMMITTED), read via page summaries only. Result: no candidate meets all 4 criteria; closest = forward simulator (ICEBERG 2.1 / GLACIER, coleygroup/ms-pred MIT, MassSpecGym checkpoints eligible, needs DGL -> run on Kaggle Linux) over all pool candidates, used both as scoring term (in-competition evidence only +0.007..+0.012) and as synthetic training data for FPNet (audit arXiv 2606.19624: MIST retrieval 9.57% -> 53.76% Hit@1 with ICEBERG-simulated augmentation, leakage-free; unverified in full; our CFM-ID/ISDB attempt was null). De novo (corrected SOTA ~10.7% top-1, formula known) and SIRIUS (academic-only + NIST) ruled out for now. User chose ICEBERG ("hagamos lo de iceberg sí"). Audit read in the original (arXiv HTML -> text; PDFs cannot be read locally: no poppler/pypdf): 53.76% confirmed but the 9.57% baseline is the originally reported MIST, not a controlled rerun; mix 8% experimental / 92% synthetic (2.33M simulated from 435k PubChem structures); ICEBERG as scorer 36.18/60.70/78.83 Hit@1/5/20 vs MIST+ICEBERG-augmentation 53.76/65.32/74.71. Sheet written: `docs/research/2026-10-05-iceberg-experiment-sheet.md` (UNCOMMITTED, with RESOURCES.md). Step 1 = premise: simulate all report A/B candidates (~60k structures, 2-7 h Kaggle GPU) with the MassSpecGym checkpoint, ICEBERG term at u=8 untuned vs ISDB, pre-registered rule (A mixed >= +0.02 CI>0 and B >0 CI>0 on molecules the simulator did NOT see = not in MassSpecGym; A1 >= -0.005), notebook 13 run by user. AWAITING the user's OK for step 1 + GPU hours; nothing launched; checkpoint is a Dropbox link in the ms-pred README, to upload as a private Kaggle dataset (ask first).

**2026-10-05 (earlier):** user ran notebook 10; findings + section 7 filled from the saved outputs (edited in the .ipynb directly; `scripts/build_notebook10.py` now refuses to overwrite a filled notebook). UNCOMMITTED on `reach-channels` (user not asked yet). Notebook 09 run by the user too (a broken f-string in its last cell fixed; findings matched, unchanged). `notebooks/11_combination.ipynb` built by `scripts/build_notebook11.py` from CSVs that `scripts/combination_rules.py --cohort A|B --save` now writes (data/processed/bench/combination_{terms,blame,oracle,rules,grid}_{A,B}.csv; the 45-combo weight grid is now in that script as step 5) and smoke-tested: run by the user, findings + section 6 filled (signals are the limit, not the combination; A vs B grid deltas correlate -0.25). `notebooks/12_reach_and_discards.ipynb` built by `scripts/build_notebook12.py` (PubChem rows + `pubchem_channel_report.py --analyze --save` -> data/processed/pubchem_channel/designs.csv; generation summary; embedded discard table whose "origen" column is Claude's reconstruction from the decision log, user asked to correct it) run by the user, findings + section 5 (synthesis of 09-12) filled. RECOVERY NOTEBOOKS 09-12 COMPLETE, all UNCOMMITTED (commit offered three times, user has not answered; decision log section 1 not yet updated to say step 1 is done). Synthesis: 0.317 demonstrated, last 0.019 probable; common diagnosis = a new ordering signal is missing (not candidates, weights, combination or more of the same net); public-origin reimplemented ideas gave 0.172 LB vs 0.013 for own ideas; discards to revisit = rankers (only once there is a new signal) and ICEBERG (never measured). NEXT = step 2 of the plan: literature review into RESOURCES.md with 4 criteria (new information, documented effect >= 0.02, measurable on A and B, licence + fits the kernel): forward simulator over all candidates, de novo for Class 3 (MS2Mol, DiffMS), CASMI 2017/2022 winners. Key conclusions recorded there: only 3 of 7 adopted LB steps beat noise, all before 09-28 and all new signal types; 0.317 -> 0.336 is probable, not demonstrated; report A got the sign right 3 of 5 and overstates size (ISDB changes predicted +0.063 total, LB +0.010); "v2 is a better net held back by the formula" downgraded to unproven (+0.007 ± 0.008 FPNet-only). Next: notebooks 11 and 12, then literature review; experiments and submissions still paused.

**2026-10-03 combination line:** oracle ceiling +0.082 -> diagnosis done (sheet's "Resultado" section, decision log 4c; `scripts/dump_combination_components.py`, `scripts/combination_rules.py`, dumps in data/processed/bench/combination_components_{A,B}.pkl; all UNCOMMITTED). Combination rules (FPNet confidence weight, z(analog), rank fusion) fail A+B -> closed; signals are the limit. Only sustained effect: heavier ISDB weight; proposed LB probe v=4, w=24, u=16 (A mixed +0.027 CI>0, B +0.006 CI barely >0, 45 combos searched), adopt if LB >= 0.330 — awaiting user's OK (kernel needs a w override + ISDB_U=16; Kaggle kernel still v24, re-push). Two public notebooks saved to discussion/SOLUTIONS (see [[project-casmi2026-public-v4-pipeline]]).

**2026-10-04 (later) — RESUME HERE: experiments and submissions PAUSED by agreement with the user** (see [[feedback-learning-trail-not-just-score]]; plan written in decision log section 1, "Rumbo desde 2026-10-04"). Order: (1) recovery notebooks reading saved tables only: `notebooks/09_evidence_ranker.ipynb` findings filled (cells unrun); `notebooks/10_isdb_fpnet.ipynb` built by `scripts/build_notebook10.py` (re-running it overwrites findings) and smoke-tested, WAITING for the user to run it, then fill findings + section 7; still to build: 11 (signal combination, from data/processed/bench/combination_components_{A,B}.pkl) and 12 (PubChem channel rows_{A,B}.parquet, generation, synthesis + table of discards: evidence, beyond noise?, ours or forum; flag ranker and ICEBERG as discards to revisit). (2) Literature review into RESOURCES.md before picking the next line, same criteria for all: forward spectrum simulators over all candidates; de novo models for Class 3 (MS2Mol, DiffMS; Class 3 barely touched); winners of CASMI 2017/2022 (SIRIUS/CSI:FingerID licence + NIST dependence to verify). (3) Fixed rule: sheet -> script -> notebook run by user -> decision; only bets with documented effect >= 0.02. All of today's work committed as a6f0783 on `reach-channels` (not pushed, not merged).

**2026-10-04: kernel v29 = v27 + PubChem-only channel, slots (5,10,15,20,25), LB 0.336 = tie with v27.** Adopted by the pre-registered bar (>= 0.336), no demonstrated gain (expected +0.001..+0.006, invisible at 3 decimals); v27 and v23 kept as alternatives for final picks. Kaggle kernel and kernel file both at v29 config (dataset alherma7/casmi2026-pubchem attached). Commit-run log shows the channel untouched on the visible test (400/400 have a library hit), self-check OK at 3.2 s/molecule; firing on hidden test unverifiable. Recorded in the reach sheet ("Envíos") and decision log section 1; kernel + docs edits UNCOMMITTED on `reach-channels` (01eaf91 holds the rest). Used 3 of 5 submissions on 2026-10-03. Reach line gives nothing more; remaining open idea = better ordering (forward model covering all candidates, ICEBERG-like; licence/DGL issue), needs an experiment sheet first.

**2026-10-03 18:00 UTC: NEW REFERENCE = kernel v27, LB 0.336** (`RUN = "r1r2_full"`: R1+R2 retrained on ALL train, weights models/fpnet/{s,m}_ctr_aug_full/*/last.pt, in dataset casmi2026-fpnet as fpnet_{s,m}_ctr_aug_full.pt; rest as v23: w=16, v=4, ISDB pos+neg u=8). Adopted (>= 0.330); +0.006 is inside LB noise. Kaggle kernel and kernel file are both at this config. Caveat: these weights have seen report A/B, so local report comparisons must keep using the old R1+R2; v23 (0.330) kept as alternative for final picks. Used 2 of 5 submissions on 2026-10-03. Work still UNCOMMITTED on branch `reach-channels`. Next candidates: PubChem channel on top (5,10,15,20,25; needs 6.2 GB dataset upload), a forward model covering all candidates.

**2026-10-03 14:47 UTC: weight probe v25 (w=24, u=16) LB 0.327 < 0.330 -> NOT adopted**, kernel file back to W_PROBE=None / ISDB_U=8.0 (Kaggle kernel itself still v25: re-push before the next submission); combination/weights line closed; report A (+0.027) again over-predicted a change tuned on it. Reference stays v23 0.330. Full-train kernels still running (see next entry).

**2026-10-03 ~14:20 UTC, launched with user's OK:** src dataset re-versioned (uncommitted working tree); submission kernel v25 = r1r2 + ISDB pos+neg, w=24, u=16 COMPLETE (log checked) — the competition submit was blocked by the auto-mode classifier, user must run `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k alherma7/casmi2026-fpnet-submission -f submission.csv -v 25 -m "..."`; adopt if LB >= 0.330, else kernel file back to W_PROBE=None / ISDB_U=8.0. Full-train kernels `alherma7/casmi2026-fpnet-train-{s,m}-ctr-aug-full` v1 both RUNNING in parallel (pushed ~13:45 UTC; expect ~2.5 h and ~3.1 h): then `kaggle kernels output` to models/fpnet/{s,m}_ctr_aug_full, copy last.pt as fpnet_{s,m}_ctr_aug_full.pt into fpnet_stage, re-version casmi2026-fpnet, RUN="r1r2_full".

**2026-10-03 END OF DAY — RESUME HERE.** Branch `reach-channels` (from master), everything UNCOMMITTED (user not asked yet), 405 tests green, nothing pushed to Kaggle. Read `docs/research/2026-10-03-reach-experiment-sheet.md` ("Resultados") and decision log 4c/4d. Measured today: (a) PubChem-only channel built (`src/pubchem_channel.py`, tier of 90.6 M structures at data/external/pubchem/tier, 6.2 GB; `scripts/build_pubchem_tier.py`, `scripts/pubchem_channel_report.py`): safe with conservative slots (break-even 5-7 % on A and B) but expected net only +0.001..+0.006 (FPNet ranks a PubChem-only truth 1st 15-24 %); aggressive slots lose unless >18-30 % of test is out-of-pool-in-PubChem. (b) Class-3 generation premise check: 6-11 % reach cross-source -> no-go (`2026-10-03-generation-experiment-sheet.md`). (c) FPNet full-train prepared (`--full-train --stop-step`, kernels `kaggle/fpnet_train_{s,m}_ctr_aug_full`, R1 stop 20k / R2 24k, ~5.5 h GPU, kernel RUN "r1r2_full"), not launched. (d) kernel flags added: `W_PROBE`, `PUBCHEM_SLOTS`, RUNS["r1r2_full"]. This CORRECTS the morning diagnosis below: out-of-pool molecules exist but are barely recoverable with our tools; the public advantage is in ordering (forward models at high weight, full-train FPNet, engine fusion). Pending user decisions: commit; ISDB weight probe submission (W_PROBE=24, ISDB_U=16); launch full-train GPU runs; whether to upload the PubChem dataset. Open idea not yet examined: a forward model covering all candidates (ICEBERG-like; licence/DGL issue) since heavier ISDB weight keeps helping locally.

**2026-10-03 strategic diagnosis given to user (morning; superseded in part by the entry above) (they asked why others improve so much; awaiting their choice):** our 0.330 = the public in-pool-retrieval plateau (0.33-0.34). LB arithmetic (Class 1 ~16% -> ~0.14; rest contributes ~0.19; local in-pool Class 2 RR 0.37-0.55) implies roughly 30-50% of test molecules score 0 because the truth is outside our pool (COCONUT+train); report A (99.6% in COCONUT) cannot see this, which is why PubChemLite looked net-negative locally. Public gains above the plateau came from reach (gated PubChem-only slots: Özer's probe alone = 0.037 LB; generated candidates), forward models, full-train FPNet (+0.013), engine fusion. Proposed order: (1) PubChem-only channel with gated slot insertion, (2) FPNet on all train, (3) Class-3 generation; ISDB weight probe is minor.

**2026-10-02 ~16:00 FPNet v2 RESULT:** failed report A (mixed -0.0066, CI [-0.0164, 0.0025]; A2 -0.0079, A1 -0.0005), internal val tie (0.675 vs 0.669). User submitted anyway as LB probe (kernel v24): LB 0.315 < 0.330, not adopted, kernel back to r1r2; fail 1 of 2 for the architecture line. Opus review: no bug, v2 net is better (FPNet-only +0.012 on report A molecules) but the formula dilutes it; v sweep: no v helps. Weights in models/fpnet/m_ctr_aug_v2_seed1/. NEXT (2026-10-03): user reviews docs/research/2026-10-02-combination-experiment-sheet.md (formula combination; first step = oracle per-molecule v ceiling from data/processed/bench/v_sweep_rows.parquet (script v_sweep.py next to it), close line if < +0.02). Other options: PubChemLite LB probe, DreaMS sheet, seed1 control submission. Kaggle submission kernel is still v24 (r1s1_r2v2): re-push before next submission.

**2026-10-02 RESUME HERE (older):** reference = kernel v23 (r1r2 + ISDB pos+neg u=8, LB 0.330; adopted after LB as a corrected bar, v22 pos-only 0.327 kept as final-pick candidate). FPNet v2 kernel `alherma7/casmi2026-fpnet-train-m-ctr-aug-v2` ends ~14:10 UTC; mid-run internal val ahead of control (step 14k hardneg 0.670 vs 0.649) then tied at 16k (0.660 vs 0.659). On finish: `kaggle kernels output` to models/fpnet/m_ctr_aug_v2_seed1/, run `scripts/compare_fpnet_report_a.py seed1=models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_seed1/best.pt:merged v2=models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_v2_seed1/best.pt:merged` (through scratchpad heavy_run.py if agents run); rule: submit only if mixed >= +0.02 with CI > 0 (inference already per-polarity merged view, n_merged<=4). If it passes: add fpnet_m_ctr_aug_v2_seed1_best.pt to fpnet_stage + RUN='r1s1_r2v2' with ISDB pos+neg; refresh src_stage. PubChemLite probe parked (build on v23). User submits/pushes via Git Bash with the PATH fix. 2 submissions left today after v22/v23.

**2026-10-02 later (latest):** ISDB simulated-library term (`src/simlib.py`, `Channel2Params.u`=8, positive LOTUS 149,176 spectra, dataset casmi2026-isdb `isdb_library.parquet`) -> report A +0.021, report B +0.0065, **LB 0.327 (kernel v22), adopted = new reference**. Parallel agents: code review (fixed v2 merged view per polarity, n_merged<=4); line A: negative ISDB passes A (+0.015) not B -> pre-registered LB probe (kernel ISDB_FILES pos+neg, adopt if >= v22+0.013); Wikidata ISDB closed; line C: PubChemLite cost -0.018, parked as future LB probe (adopt only if +0.013). Kaggle CLI is at ~/anaconda3/Scripts (not on the user's Git Bash PATH: `export PATH="$HOME/anaconda3/Scripts:$PATH"`).

**2026-10-02 (latest):** FPNet v2 attempt 1 launched on Kaggle ~08:00 UTC, kernel `alherma7/casmi2026-fpnet-train-m-ctr-aug-v2` (~5.5-5.8 h GPU; commits 6690e34, 8f07e38): `FPNet(version=2)` = 8 layers, 160 peaks, [sqrt I, I], CE embedding + known flag, n_merged; training adds structure-uniform half batch, polarity-aware merges, mean known CE for merged inputs, 10% CE dropout; no element head. Control = R2 seed 1. Pre-registered (decision-log 1c): submit only if report A blend >= +0.02 with CI > 0; else fail 1 of 2 for the architecture line. Next on finish: download to `models/fpnet/m_ctr_aug_v2_seed1/`, run `compare_fpnet_report_a.py` (R1 s1 + R2-v2 vs R1 s1 + R2 s1). Promised to user: DreaMS-as-FPNet-encoder experiment sheet (licence, code, cost, expected gain). Forum links GrAFF-MS/dMSdMol discarded (NIST / no evidence). Project tests run with `anaconda3/envs/casmi2026/python.exe` (base python has NumPy 2.5, breaks numba).

As of 2026-09-18, three things are committed on top of [[project-casmi2026-overview]]'s foundation plan:

1. Spec Section 2b research (Tracks A/B/C) written into `RESOURCES.md` — problem framing, Enveda's MS2Mol paper (full direct read), CASMI's 2012-2026 history, and 2023-2026 SOTA (MassSpecGym, FLARE, DiffMS, MIST, DreaMS/GeMS).
2. 7 scientific-agent-skills installed (`matchms`, `database-lookup`, `paper-lookup`, `paperclip`, `torch-geometric`, `deepchem`, `molfeat`) from K-Dense-AI/scientific-agent-skills, via `skills-lock.json` + `.agents/skills/`.
3. `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md` — a notebook-first (per `structuring-ml-projects` skill's graduation rule) implementation plan for Channel 1 (library-match spectral similarity: entropy-weighted vs. plain-cosine) plus the spec Section 4.2 tier-simulation harness. **Not yet executed** — zero of its 9 tasks done.

**Open blocking decision before executing the Channel 1 plan:** a real (non-placeholder) tier-simulation measurement using the downloaded COCONUT database (`data/raw/coconut/`, 739k structures, CC0) as the actual candidate pool found tier1/2/3 = **10.2% / 4.5% / 85.3%** — tier1 matches the top-1 forum author's ~10-15% estimate closely (and matches this project's own EDA Finding 1 of 10.2% cross-library structure overlap), but tier2/3 diverge sharply from their ~45-55%/30-40% estimate. Root cause: only 9.5% of all train structures are in COCONUT overall, and `enveda-180` (66% of train's unique structures, the dominant library) has just **0.03%** COCONUT overlap — vs. 63-99% for `massbank`/`mona`/`msdial`/`riken`. **This means COCONUT alone is too strict a candidate-pool stand-in** — the top-1 author likely used PubChem too (already confirmed prize-eligible per [[project-casmi2026-rules-clarifications]]).

**Reframing (2026-09-19, after a new forum thread + verification):** the 85% tier3 is mostly an artifact of `enveda-180` (drug-like, 0.03% COCONUT overlap) dominating train, not evidence COCONUT is too small for the test set — the test is natural products, and COCONUT covers 99.6% of `enveda-np-examples` and 63-99% of the natural-product libraries. Leading option: run the tier-sim cohort only on natural-product libraries (riken, gnps, massbank, mona, msdial), use COCONUT as pool, report MRR per tier and reweight under assumed test mixes as a sensitivity range instead of matching the train tier balance to the forum's estimate. **Adopted 2026-09-19 (user approved updating the plan):** the Channel 1 plan and README item 5/7 now use COCONUT as the pool, the natural-product-library cohort, `forced_tier3_fraction=0.0`, and a Task 9 reweighting cell. Plan/README edits are uncommitted. The plan is ready to execute (Tasks 1-4 first).

**Why this matters:** the Channel 1 plan's Global Constraints currently describe the candidate pool as a train-only stand-in, and its Task 9 hard-codes `forced_tier3_fraction=0.15` as a guess — both need revising once the candidate-pool decision (COCONUT+PubChem vs. restrict to public-library structures) is made, before the plan is executed.

**Next steps (in order):** (1) fold the COCONUT/tier-sim/per-library-profiling findings into `notebooks/01_eda.ipynb` as proper EDA sections (re-derived there, not just pasted from README) — this was started but not completed as of this checkpoint; (2) decide the real candidate pool (COCONUT+PubChem vs. public-library-only cohort); (3) revise and then execute the Channel 1 + tier-sim plan task-by-task.

See [[feedback_verify_subagent_reports_before_trusting]] for a caution learned this session about subagent report reliability.

**Update (2026-09-21):** user added 4 forum threads to `discussion/` (open-weights rule, train schema, "Six variants, one plateau", "Why no encoder-decoder"). Folded into: Channel 1 plan Global Constraints (holdout zero-self-match check, spectra-per-molecule matching, 0.006 noise floor — plan edit uncommitted), [[project-casmi2026-dataset-gotchas]], [[project-casmi2026-rules-clarifications]], [[project-casmi2026-top-solution]]. Key strategic takeaway: pool is not the bottleneck (recall failures ~1.6%), so COCONUT-as-pool is likely fine and the leverage is in ranking.

**Update (2026-09-21, later): EDA Block 1 done.** `notebooks/01_eda.ipynb` was rewritten in Spanish (4-part format, see [[feedback-notebooks-in-spanish-four-part-format]]) and sections 1-3 (train composition, visible vs hidden test, spectra/peaks) were run by the user and filled in with findings + a plain-language explanation before every code cell. Key results are in [[project-casmi2026-dataset-gotchas]] (own EDA verification bullet). **Workflow agreed with the user:** the user runs notebooks and pastes/saves outputs; Claude writes cells, smoke-tests them on a reduced parquet copy in the scratchpad (env python: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe`, pandas 3.0.5 — the PATH `python` is base Anaconda with a broken NumPy 2 stack), then fills findings from the saved outputs. **Still to do (Block 2):** sections 4 (adducts/polarity/collision energy, incl. 14.3% dimer-adduct rows and the 24% energy ladder), 5 (label noise across libraries), 6 (COCONUT coverage / which train libs resemble the test), 7 (decision table). Then insert this EDA as the prerequisite of the Channel 1 plan (peak floor, min-peaks, precursor+2 Da cleaning and per-library m/z tolerance should be parameters chosen by MRR).

**Update (2026-09-21, section 3.5):** the "hidden test resembles enveda-np-examples" hypothesis was reformulated into two testable questions (P1 documented attributes, P2 composition vs pipeline) and run by the user; result = partially supported, see [[project-casmi2026-dataset-gotchas]] last bullet. Lesson: a smoke test that uses real complete subsets (np-examples + visible test) leaks preview results — disclose it to the user when it happens.

**Update (2026-09-21, Block 2a done):** sections 4-6 of `notebooks/01_eda.ipynb` run by the user and filled in (see the Block 2a bullet in [[project-casmi2026-dataset-gotchas]]). All remaining community claims are now validated except the ~0.91 library-search MRR baseline (deferred to Channel 1 Tasks 8-9) and leaderboard claims (unverifiable). **Remaining (Block 2b, our own questions, not community claims):** label noise across libraries (start from the non-precision ppm misses in pluskal_ms2 / riken / gnps), COCONUT coverage and which train libs resemble the test, final decision table; then fold the decisions into the Channel 1 plan.

**Update (2026-09-21, EDA complete):** Blocks 1, 2a and 2b of `notebooks/01_eda.ipynb` are run and filled (sections 1-9, section 9 = decision table with 25 decisions + 5 pending Channel 1 plan edits). Open items needing the user: (1) cohort decision — 4 libs (recommended) vs 5 incl. gnps; (2) apply the 5 plan edits to `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md` (Task 2 `clean_spectrum` needs `precursor_mz` + strip peaks > precursor+2 Da; cohort; Task 7 index flags + per-molecule cap; new quality step recomputing ppm from formula+adduct, never trusting `precursor_error_ppm`; Task 9 MRR per base-peak-intensity tranche). Then execute Channel 1 Tasks 1-4. Method lessons: smoke tests on real subsets leak previews — disclose; a sanity check that fails (7.1 recalculated vs column ppm) often points at a real data artifact, not a code bug.

**Update (2026-09-21, PubChem + literature done):** committed (`scripts/pubchem_membership.py`, EDA section 10, RESOURCES.md literature section). Key change: with the competition's pool (PubChem or COCONUT) tiers are all-train 10.2/84.0/5.9 and 4-lib cohort (riken, massbank, mona, msdial) 80.7/19.1/0.17 (33 tier-3 molecules) -> tier 3 must be FORCED (`forced_tier3_fraction` > 0, sweep, chosen for statistical power); gnps supplies 8,991 of the 9,024 tier-3 of the 5-lib cohort with unverified labels -> secondary cohort + control (compare its natural tier-3 MRR with the forced one). CASMI 2017 has no Class-3 molecules (242/243 in PubChem). **Awaiting the user's confirmation** of: 4-lib primary cohort + forced tier 3 + gnps secondary/control; then apply the 6 pending edits listed at the end of section 9 to the Channel 1 plan and execute Tasks 1-4. Optional: `CID-Mass.gz` (1.3 GB) to size the real PubChem candidate windows.

**Update (2026-09-21, after Opus review):** the user asked for an independent Opus audit before confirming the cohort decision; I verified its key claims (see gotchas). My proposal "4-lib cohort + forced tier 3 + gnps control" is WITHDRAWN as not confirmable (inert for Channel 1; tier 1 inflated by near-duplicate spectra; analog leakage; cohort libs are peak-poor and none is timsTOF). Revised direction proposed to the user (awaiting their decision): Channel 1 with two levels (tier1 vs none), independent-measurement queries (enveda-np-examples spectra, removing ONLY np-examples' own spectra from the reference and keeping other labs' spectra of the same molecule; CASMI 2017 use B on 149 molecules), collapse cross-library near-duplicate spectra, similarity-cluster splits for later channels, power calculation, gnps as sensitivity analysis only; defer tier 2/3, forced tier 3 and the PubChem pool to the later retrieval-channel plan. Pending factual corrections in the notebook and new section 11; plan/README still carry stale text (COCONUT pool, 5-lib cohort, forced_tier3_fraction 0.0).

**Update (2026-09-21, direction VALIDATED by Opus, changes applied):** after two Opus rounds (its claims re-verified by me) the revised direction was applied and committed: Channel 1 plan amended (`docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md`, "AMENDMENT 2026-09-21" at the top overrides conflicting text), README items 5/7 marked superseded, notebook section 11 (11.1 near-duplicates, 11.2 analog leakage, 11.3 power, 11.4 decision table v2, 11.5 process safeguards) + correction paragraphs in 7.1, 7.2, 8.2, 10.2, 10.3, 10.4 and a banner in section 9. **Direction:** Channel 1 = two levels (tier 1 vs none), no forced-tier-3 sweep; report-only query sets = enveda-np-examples (remove only its own spectra from the reference; n=250, ±0.025) and CASMI 2017 use B (149 molecules, ±0.033); metric-free near-duplicate rule (collapse cross-library duplicates); similarity-cluster splits (Tanimoto >= 0.85) beyond Channel 1; gnps only as sensitivity; never cite a pooled tier-1-only MRR as a leaderboard estimate; keep the 0.152->0.145 regression guard. **Rule correction found by me:** Opus's subset rule (b) flagged 527 pairs with cosine < 0.99 (its check only used cosine>=0.99 pairs, so it saw no false positives); adding "intensities of common peaks within 0.02 and <=10% extra intensity in the long spectrum" cut false positives to 13, but the rule is conservative (misses 122 of 807 cosine>=0.99 pairs). Pending user action: run the 3 new code cells of notebook section 11 (11.1-11.3) and paste outputs so the findings are filled. Then execute Channel 1 Tasks 1-4 (Task 2 must add `precursor_mz` + strip peaks > precursor+2 Da). Not done on purpose: `src/` untouched, no `CID-SMILES.gz` download (decision #24 is conditional on it), section 8.3 candidate windows are obsolete (superseded by PubChem windows).

**HANDOFF (2026-09-21, end of session):** EDA is COMPLETE and committed (notebook sections 1-11 all filled; decision table v2 = notebook 11.4; Channel 1 plan amended; README updated). The user chose to leave the build for another session. **Start next session by:** (1) reading the plan's "AMENDMENT 2026-09-21" (it overrides conflicting text), the notebook section 11.4 table and `feedback_validate_proxy_before_deciding`; (2) executing Channel 1 Tasks 1-4 of `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md` (notebook-first per structuring-ml-projects; Task 2's `clean_spectrum` must take `precursor_mz` and strip peaks > precursor+2 Da; Task 1's sample/cohort code is only a prototyping sample now, NOT an evaluation set); (3) before Task 6/7 build the metric-free near-duplicate module (rule in the amendment) and report tier-1 drop with the rule and with cosine>=0.99. Open, non-blocking: measure SD(RR) to replace the 0.40 assumption; validate Tanimoto 0.85 against MCES before clustering; `CID-SMILES.gz` (1.4 GB) only needed for the later DB-retrieval channel; the np-examples "28 vs 18 peaks above 1% floor" gap and the cross-library low similarity of np-examples remain unexplained (instrument hypothesis unsupported). Use the casmi2026 env python directly (`C:\Users\alher\anaconda3\envs\casmi2026\python.exe`, pandas 3.0.5); never run conda operations; the PATH python is a broken base Anaconda.

**Update (2026-09-22, Channel 1 Tasks 1-4 done):** `notebooks/02_channel1_library_match.ipynb` built and run by the user against real `train.parquet` (2,539,608 rows). Collaborative flow confirmed for this notebook too, not autonomous SDD — see [[feedback-notebook-collaborative-execution]]. Caught and fixed a real bug in the plan's own Task 3/4 sanity-check cells: comparing `multi_lib_rows.iloc[0]` vs `iloc[1]` can silently compare two rows from the *same* library, or two rows with *different adducts* (incomparable m/z, similarity collapses to ~0 regardless of metric quality) — fixed to require a different library AND a matching adduct on both sides. With the fix, on the real cross-library pair (`AAAQFGUYHFJNHI`, gnps vs pluskal_ms2, both `[M+H]+`): entropy_similarity same-structure=0.9724 vs different-structure mean=0.0015 (max 0.0150); cosine_similarity same-structure=0.9978 vs different-structure mean=0.0003 (max 0.0027) — both metrics cleanly separate on one real example (not yet the full paired Task 9 gate). Graduated `src/similarity.py` (`clean_spectrum`, `entropy_similarity`, `cosine_similarity`) + `tests/test_similarity.py` (15/15 pass, full suite 45/45). `matchms==0.33.1` installed via pip into `casmi2026` env — downgraded `scipy` 1.17.1->1.16.3 and `networkx` 3.6.1->3.4.2 (re-pinned in `environment.yml` to what actually resolved; core stack — sklearn/rdkit/pandas/torch — still imports fine). Plan checkboxes for Tasks 1-4 marked done. Commits: `2407f24` (notebook), `7ae060f` (src+tests+env), `e26beab` (plan checklist).

**Update (2026-09-22, Channel 1 Tasks 5-6 + precursor fix done):** Task 5 (`tiersim.label_tiers`) and Task 6 (`build_library_pool_mask`/`build_query_rows`) prototyped, run against real data (both known examples landed correctly; the multi-library example's 69 rows split cleanly: 28 `gnps` rows reserved as reference, 41 `pluskal_ms2` rows queried, no overlap), graduated to `src/tiersim.py` with `tests/test_tiersim.py` (11/11, matches plan's expected count). Commits: `de487b6`, `2eda137`, `32a945c`. Then closed a real gap before Task 7: the amendment's point 6 (`clean_spectrum` must take `precursor_mz` and strip peaks > precursor+2 Da) had NOT been applied when Task 2 was graduated (the plan's own Task 2 cell code doesn't include it either — only the amendment text does). Added `precursor_mz: float | None = None` param (backward compatible, Tasks 3-4's pairwise calls still pass none); demoed on a real noisy spectrum (`LYFSZLNQEISTTA`, 3,670 raw peaks, 1,995 above precursor+2) where the unfixed version kept a physically-impossible peak at m/z=1494 against precursor=384.25 — fixed version caps at 385.26; regression on the Task 2 example unchanged (32 peaks, sum=1.0). `src/similarity.py` + 2 new tests, full suite 58/58. Commits: `cdebf70` (notebook), `321c471` (src+tests). **Update (2026-09-22, Tasks 7-8 done — Channel 1 retrieval loop complete):** Task 7 (`src/candidates.py`: `ReferenceLibrary`, `build_reference_library`, `candidates_within_ppm`) and Task 8 (`src/channel1.py`: `predict_channel1`, `inchikey14_to_smiles`, `to_submission_format`) prototyped, run on real data, graduated. **Both tasks' own plan code had the same bug**, found before it could corrupt anything: the plan calls `similarity.clean_spectrum(mz, intensity, intensity_floor, max_peaks, intensity_power, entropy_weight)` **positionally** — since `clean_spectrum` now takes `precursor_mz` as its 3rd parameter (the Task 2 amendment fix), a positional call would silently shift every argument (e.g. `intensity_floor`'s value would land in `precursor_mz`) with no error, just wrong results. Fixed to keyword args in both, and passed each row's own `precursor_mz` explicitly (the amendment applies to all train spectra, query and reference alike). Real-data checks: reference index found the multi-library example in its own 8.5ppm window (69 candidates) and nothing 50 Da away; full retrieval loop ranked the held-out query spectrum's own structure **first** (score 0.9970, only candidate in this small sample) and produced a valid submission-format SMILES list. Tests: `test_candidates.py` 6/6 (5 from plan + 1 covering the precursor pass-through), `test_channel1.py` 7/7 (matches plan exactly). Full suite 71/71. Commits: `40cb796`/`49afe8d`/`e9b7fa9` (Task 7), `cdab0f1`/`dce9dce`/`27a6327` (Task 8). **Update (2026-09-22, Task 9 redesigned and written, awaiting the user's real run):** Task 9's literal plan text (3 tiers, COCONUT pool, class-mix reweighting) contradicted the amendment (points 1-2) — user confirmed rewriting it, and to finish the whole task in this session rather than split it. Built 3 new graduated `src/` modules: `dedup.py` (near-duplicate rule graduated from EDA notebook section 11.1's `es_duplicado`, already validated there against 4,826 real pairs — not re-prototyped; plus `find_tier1_reference_overlap` wiring the rule + a cosine>=0.99 sensitivity check into the actual per-molecule tier1_sim evaluation), `evalsets.py` (`build_np_examples_query_set`: removes only enveda-np-examples' own spectra from reference, flags the 19.8% single-35/80eV rows), `casmi2017.py` (parses the 220 CASMI 2017 MGF challenges / 149 train-overlapping molecules; PEPMASS empty for challenges 1-45 falls back to MS1 base peak; adduct polarity-only, assumes [M+H]+/[M-H]- — documented limitation). All individually unit-tested (93 tests total) and sanity-checked against real full train.parquet by me directly (not via notebook — these are pure data-loading/logic pieces, not the notebook-first similarity/retrieval pipeline). Commits: `d9c1077`, `858ed2a`, `bda16e1`, `e26bfd8`.

Wrote Task 9's redesigned notebook cells (9.1-9.7): support cohort sampled with `candidate_pool_inchikeys=set()` (only tier1_sim vs "rest" is scored, so no pool needed), near-dup correction reclassifying trivially-duplicate tier1_sim molecules before the paired gate, noise-floor measurement, then np-examples/CASMI2017 as report-only (entropy arm only, to cut redundant full-train reference-library builds — cosine arm can be rerun later if 9.3's gate favors cosine). **Process correction this session:** first smoke-tested this by loading the REAL `train.parquet` directly in a script (breaking [[feedback_notebook_collaborative_execution]]'s rule) — it stalled/thrashed memory concurrently with the user's own open Jupyter kernel; killed it, apologized, and rebuilt a proper *reduced* sample instead (164,172 rows / 4,000 structures from the 4 support libraries, scratchpad only). Full 9.1-9.3 pipeline smoke-tested clean against that: tier1_sim raw 78.0% (matches cross-library share exactly, the built-in sanity check), near-dup-corrected to 33.3% (57.3% rule-flagged / 75.6% cosine>=0.99-flagged, consistent with the EDA's 65.3%/73.5% on the same cohort), tier3_sim scores exactly 0 as expected, paired gate ran without error (inconclusive at n=234, expected at this reduced scale), ~175s total — gives good confidence the real run (thousands of molecules, ~2M-row reference) will likely take minutes, not necessarily the ">1 hour" I originally warned. Commit: `5f0c2d0`.

**HANDOFF — next action is the user's:** run `notebooks/02_channel1_library_match.ipynb` Tarea 9 (cells after the Tarea 8 report, starting "## Tarea 9") for real — **restart the kernel first** (the amendment's own instruction: from here on use graduated `src.*` imports, not the Tasks 2-8 notebook-local copies) — then paste back the outputs of each numbered subsection (9.1 sanity check, 9.2 near-dup correction rates, 9.3 MRR@25 per tier + gate result + bootstrap CI, 9.4 noise floor, 9.5 np-examples/CASMI2017 MRR@25) so I can fill the "Qué hallazgo hemos encontrado" cells, decide entropy-vs-cosine for Channel 1, update `README.md`/`RESOURCES.md` (9.6), and commit (9.7). This is the last task of the Channel 1 plan — once it's done, `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md` is complete and the project moves to deciding/planning the next channel (per its own "What this plan deliberately does not cover" section).

**INCIDENT + FIX (2026-09-22, same session, before the user could complete the handoff above):** the user's real Task 9 run hung for 99+ minutes (kernel actively burning CPU, not stuck/deadlocked). Root cause, found via an Opus code-review dispatch (user explicitly asked "pásaselo a Opus para que revise eficiencia") after I misdiagnosed it as memory contention with the user's own Jupyter kernel: **`tiersim.build_library_pool_mask` re-filtered the full ~2.5M-row `train_df` once per tier1_sim molecule** (`train_df["inchikey14"] == inchikey14` inside a Python loop) — same bug class I'd already fixed in `dedup.find_tier1_reference_overlap`, but this one runs FIRST in the same cell and I hadn't checked it. Real train has "hub" molecules with 100-1,000+ spectra in one library (worst found: 1,303 rows), invisible in my earlier random-structure reduced samples. Fixed both: `build_library_pool_mask` now groups once (O(1) lookup per molecule); `find_tier1_reference_overlap`'s early-exit relaxed from cosine==1.0 to `SENSITIVITY_COSINE_THRESHOLD=0.99`, plus a new `max_rows_per_side=100` seeded-subsample cap as a hard ceiling against any future hub-molecule blowup (documented as an approximation — duplicate rates can shift ~1 point run to run on capped hubs, acceptable given the alternative is an unbounded hang). Re-verified against a reduced sample that deliberately includes the worst real hub (built via `data["inchikey14"]==key` filter, not random sampling — a random sample would likely miss it, see [[feedback_stress_test_skewed_real_data]]): 147-151s total pipeline time across repeated runs, same-shape results. Full suite 95/95, 6 new hub-molecule regression tests. Commit: `a9b639c`. **The Opus review also flagged 2 non-blocking inefficiencies not yet fixed** (proportional slowdowns, not exponential): `candidates.build_reference_library` redoes the full per-row peak-selection work independently for its `entropy_weight=True`/`False` variants (~2x waste, called 4x across Task 9's cells); `similarity.cosine_similarity`/`entropy_similarity` rebuild matchms `Spectrum` objects on every call with no caching for reference rows scored against multiple queries. Both would need touching already-graduated/tested APIs (`ReferenceLibrary`, `predict_channel1`) — deferred as follow-up, not blocking the user's rerun. **User needs to restart their kernel and re-run Task 9 from 9.1** — nothing else changed in the notebook itself, only the `src/` modules it imports.

**Update (2026-09-22, same session): the 2 deferred Opus findings both fixed too** (user asked "por qué no arreglas lo pendiente" when I'd left them as follow-up). Fixed the matchms `Spectrum`-rebuilding inefficiency: `similarity.py` gained `build_spectrum()` + `cosine_similarity_from_spectra()` (`cosine_similarity()` is now a thin wrapper, 17/17 old tests pass unmodified); `candidates.ReferenceLibrary` gained an optional `cleaned_spectra` field, built once per row only for `entropy_weight=False` libraries; `channel1.predict_channel1` builds the query's `Spectrum` once per row (was once per candidate) and reuses `library.cleaned_spectra[i]`; `dedup.find_tier1_reference_overlap`'s per-row prep also now builds `Spectrum` once. Re-verified on the same reduced sample: `predict_channel1` (both arms) 64s -> 22s, total pipeline 150s -> 110s, identical results. Commit `0a65e23`. **Left the other Opus finding (redundant `clean_spectrum` floor/top-K work between the entropy/cosine library variants) unfixed on purpose** — quantified it after the Spectrum fix: ~2s of the ~110s total (the numpy selection step was always cheap; matchms construction was the real cost) — not worth touching well-tested `clean_spectrum` internals for a <2% win. Told the user this reasoning explicitly rather than silently dropping it. Full suite 101/101. **Status unchanged otherwise:** user still needs to restart kernel and run Task 9 from 9.1 for real; nothing in the notebook itself changed in this update, only `src/`.

**Update (2026-09-22, THE REAL ROOT CAUSE FOUND — read this first if picking up Task 9 later):** the user's real run kept hanging (99min, then 74min with zero output despite added prints, then a third attempt where they reported 12% CPU). I chased two wrong hypotheses at length: (a) O(n^2) per-molecule loops [[project_casmi2026_progress]] already covers, real bugs but NOT the main cause; (b) memory/swapping from `cleaned_spectra` caching + holding both entropy/cosine libraries at once — plausible-sounding, "fixed" it (sequential build/release, commit `a2551e1`), never actually confirmed it was the cause. **User got a real KeyboardInterrupt traceback and pasted it — the ONLY thing that actually solved this.** It pointed at `np.isin(groups, test_group_ids)` inside sklearn's `GroupKFold`, called from `src/data.py::split_by_inchikey14`. Root cause: `df["inchikey14"].to_numpy()` is numpy `object` dtype (boxed Python `str`), and `np.isin` on `object` dtype falls back to an O(len(groups) * len(test_group_ids)) Python-level loop instead of its fast path — measured **3+ minutes for a single GroupKFold fold** at this project's real scale (2.5M rows, ~275k unique `inchikey14`) in isolation. My first diagnostic attempt (early in this saga) tested `GroupKFold` with a synthetic INTEGER-typed groups array and got 0.8s — completely missed the bug because `np.isin`'s fast path works fine on integers; the dtype mismatch between my synthetic test and the real data was the blind spot, not the row count. **Fixed** (commit `c39a40a`): `pd.factorize(df[group_col])` before `GroupKFold` — integer codes preserve group identity/equality, `np.isin` uses its fast path. Verified against real `train.parquet` (inchikey14 column only): 0.5s. New regression test asserts <10s on a 50k-row object-dtype fixture. 102/102 suite passing.

**Process lesson (the real one, save this):** when a synthetic/reduced repro doesn't reproduce a bug, check whether it matches the real data's exact **dtype**, not just its shape/row-count — an integer array and an object-dtype string array of the "same size" can have wildly different performance characteristics in numpy/sklearn internals (`np.isin`, `np.unique`, etc. all have dtype-dependent fast/slow paths). This generalizes [[feedback_stress_test_skewed_real_data]] (which was about row-count *distribution*, i.e. hub outliers) to also cover *dtype* fidelity.

**Where things stand:** dispatched an Opus subagent (before this fix was found) with a big "rebuild Task 9, consider Polars/Kaggle" mandate; redirected it with this fix once found, telling it to re-validate at real scale WITH the fix before pursuing any architecture change — memory optimizations from earlier (sequential library build/release, `Spectrum` caching) may turn out to have been solving a problem that didn't need solving, though they're harmless/good practice regardless. **Next session: check the Opus subagent's outcome/report before doing anything else with Task 9** — it may already be done, or may have made a reasoned case for Polars/Kaggle if the fix alone wasn't sufficient. Either way, `src/data.py::split_by_inchikey14` is now fast and this fix should never be reverted.

**HANDOFF (2026-09-22, session end — Channel 1 plan is COMPLETE):** the Opus subagent finished Task 9 for real. Verified by me directly (git log, `pytest` 124/124, README/notebook content read with my own tools, not just trusted from the agent's report) — this is real, not fabricated. Found and fixed two more hidden bottlenecks beyond the GroupKFold fix (matchms `CosineGreedy` built per-pair instead of reused — 38x; `canonicalize_to_inchikey14` uncached in `evaluate.py`), and a `candidates.reachable_row_mask` (result-preserving prefilter: a reference row outside every query's ±8.5ppm window can never be scored, so drop it before cleaning — keeps 23% of rows) that solved the actual real memory ceiling (train's two spectral columns are 6.05GB uncompressed; this machine pages past ~5.4GB RSS). Explicitly decided AGAINST Polars/Kaggle (the reachable-row prefilter alone gets peak RSS to 3.3GB; a rewrite/migration would buy far less than that already-free win) — reasoned, not deferred. Full real-scale run: 3,000-structure support cohort, 614s, 3.3GB peak.

**Final Channel 1 gate result:** PASSES. Entropy beats cosine: MRR@25 on 1,146 corrected tier1_sim molecules = 0.6995 (entropy) vs 0.6778 (cosine), paired delta +0.0218, 95% CI [0.0128, 0.0307] (bootstrap CI matches). Near-duplicate correction: tier1_sim share 80.97% (raw, matches EDA's independent 80.7%) -> 38.2% (corrected) — 52.8% of the raw "already known" cohort was one measurement uploaded twice. **The real finding: 61.8% of even this Class-1-rich cohort has NO surviving reference at all and scores ~0.03 regardless of metric** — Channel 1's ceiling is structural (only finds molecules with a public reference spectrum), not a tuning problem. Report-only: `enveda-np-examples` MRR@25 0.9309 (250 molecules, 0.9464 excluding 35/80eV-only rows), CASMI 2017 use B 0.8362 (149 molecules — confirms cross-instrument transfer). Noise floor sd=0.0118 (validates the plan's assumed SE formula almost exactly). Commits: `e173a51`, `60271ee`, `3985938`, `d23e17b`, `ecfc94e`, `b8d0e68`, `f001444`. `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md` Task 9 is checked off; the plan is now COMPLETE.

**One open judgment call the subagent flagged for the user, not yet reviewed:** it capped query spectra at 5/molecule (realised ~3.99) to match the public test's ~3.03 spectra/molecule average (per the plan's own Global Constraint on this) — without capping, `predict_channel1`'s per-molecule max-score aggregation would mechanically inflate MRR since the uncapped cohort averaged ~34 spectra/molecule. Defensible, a one-line change (`tiersim.cap_rows_per_molecule`'s `max_rows` arg) if the user wants it uncapped or a different cap.

**Practical gotcha for next time the notebook is opened:** Tasks 1-8's cells were NOT re-executed this round (they keep their prior validated outputs) — cell 2 still does a full unfiltered `train.parquet` load. Re-running the WHOLE notebook top-to-bottom will thrash again. Task 9's section is self-contained: after a kernel restart, it can be run on its own starting from its own setup cell.

**Also this session:** a real coordination failure — misused the `Agent` tool (no `to` param exists) trying to continue the subagent, which spawned two extra independent agents touching the same repo/file concurrently instead of one continued conversation. Resolved via `SendMessage` (the correct tool) telling both to stand down; no actual damage (verified via git status/diff before and after). **Lesson for future multi-agent coordination: use `SendMessage` with the agent's id/name to continue an existing agent — `Agent` (no `subagent_type: "fork"`, no `to` field) always spawns a brand-new one.**

**Next session — user's own prioritized order, saved verbatim:**
1. **Design the next channel: database retrieval (PubChem-scale, not just library match).** This is the actual next lever — Channel 1's own gate result shows the 62%-no-reference gap can only be closed by a channel that searches a broad chemical database (mass/formula-based), not exact-spectrum matching. Start with `superpowers:brainstorming` to shape the approach before writing a formal plan (mirrors how the Channel 1 plan itself was scoped).
2. ~~**User should review the 5-spectra/molecule query cap**~~ **DECIDED 2026-09-23: user confirmed keeping the cap at 5 spectra/molecule.** Reuse the same cap convention for Channel 2 validation.
3. **Optional: a real Kaggle test submission** using only Channel 1, to get a real leaderboard number before building more on top.
4. **Minor cleanup:** `README.md`'s "Next steps" checklist has stale items left over from earlier sessions (e.g. referencing already-committed work) — a 10-minute pass to make it reflect current reality.

**Update (2026-09-23) — new forum evidence does NOT change step 1, but reshapes what comes after it.** See [[project-casmi2026-top-solution]]'s 2026-09-23 update: two independent teams (#70, #395) show same-formula isomer discrimination is ~95% of the remaining MRR gap, and 7 tried ranking-adjacent heuristics (fragment/MetFrag-lite, connectivity scoring, formula gate, collision-energy depth, S-CNLF, ICEBERG, ring-cut infeasibility, DreaMS reranking) are all independently inert once measured marginally against a trained ranker. **Database retrieval (Channel 2) is still the correct next step** — Channel 1's own gate showed 62% of molecules have zero surviving reference, so there is nothing to rank yet without it. **What to change when scoping Channel 2 and beyond:** (a) don't plan a series of separate heuristic evidence-channels post-retrieval (fragment/connectivity/formula-gate) — they're shown dead; (b) budget the bulk of post-retrieval effort for a dedicated isomer/same-formula reranking model, not more pool sources; (c) if evaluating any new discriminative feature later, measure it marginally against a ranker with an OOF control required to read +0.0000 — not as a standalone AUC/separation rate on a selected cohort; (d) reuse the InChIKey14-zero-self-match leak check and the spectra-per-molecule resampling (test's real average, 5+ draws) for Channel 2's own validation, consistent with this project's existing inchikey14-split practice.

**Update (2026-09-23):** items 2-4 of the "next session" list are DONE. (2) 5-spectra cap kept. (3) First real Kaggle submission sent: Channel 1 only (entropy match + nearest-mass padding), `src/submission.py` + `kaggle/` (commit `38fb396`), private dataset `alherma7/casmi2026-src` + kernel `alherma7/casmi2026-channel1-submission` v1; public LB score **0.151** (as expected for library-match only; recorded in README item 12). (4) README/RESOURCES cleanup committed (`4420327`). Next: Channel 2 (database retrieval) design via brainstorming.
**Channel 2 brainstorming (2026-09-23):** classified architectural, decomposed into sub-projects (A) candidate pool + leak-free harness + simple ranker -> Kaggle submission, (B) spectrum->fingerprint model, (C) final combiner. User chose step-by-step: build A first and confirm each step with a real Kaggle submission.
**Channel 2 sub-project A spec written (2026-09-23):** `docs/superpowers/specs/2026-09-23-channel2-analog-retrieval-design.md` (commits `649432f`, `d55773d`). Decisions approved in chat: pool = COCONUT + train structures (PubChem later as a measured experiment); ranking = lib + w x analog propagation (top-1 formula, Tanimoto x sim^4), mass-error tie-break; tuning cohort ~1,500 NP-lib molecules, report cohort = 250 np-examples (no tuning on it); truth counts as in-pool only if in COCONUT (trap: train structures are in the pool); leak checks; 3-spectra count matching x5 draws; pre-registered gate vs today's submission (CI>0 and >0.0118, no regression on Channel 1 support cohort); numba fastsim with equivalence test; offline `scripts/build_pool.py` -> private dataset `alherma7/casmi2026-pool`. Waiting for the user's review of the written spec before invoking writing-plans.
**Channel 2 plan written (2026-09-23):** `docs/superpowers/plans/2026-09-23-casmi-channel2-analogs.md`, 10 tasks (fastsim numba + speed probe; pool.py; poolbuild + build script run by user; analogs.py; channel2.py; class2eval.py; notebook 03 tuning; notebook 03 gate/class-1/runtime; submission + kaggle kernel; rehearsal + submit). One flagged deviation from spec: Class-1 regression check uses np-examples under Class-1 condition instead of Channel 1 support cohort. Awaiting user review + execution-method choice.
**Channel 2 execution (2026-09-23, branch `channel2-analogs`, ledger `.superpowers/sdd/2026-09-23-casmi-channel2-analogs/progress.md`):** Tasks 1-9 done (fastsim numba 0.74us/cmp; pool 726,800 structs keyed by PLAIN InChIKey14 = train's convention, not tautomer key; analogs; channel2 with gate_tau + Channel 1 hits always kept as candidates; class2eval with fast grid path + class1_split). Notebook 03 run by user: 3 gate rounds on the report cohort (np-examples): (1) w4 p1 no gate: C2 0.392, C1 0.911->0.819 FAIL; (2) after class-1 tuning + gate: w16 tau.95: C2 0.448, C1 ->0.755 FAIL (tuning class-1 refs are duplicates: 76% lib>=0.95 vs 1.8% in np-examples, median 0.838); (3) exploratory tau.80: C2 0.440, C1 ->0.860 (-0.052) still fails strict rule. User approved shipping on expected-value argument (LB 0.151 => ~17% class 1; breakeven needs class1 > 8.5x class2). `channel2.SHIPPED_PARAMS` = (200 Da, 100, p1, w16, tau .8). Kaggle: src dataset v2, private `alherma7/casmi2026-pool` (license other: contains competition-derived structures), kernel `alherma7/casmi2026-channel2-submission` v1 rehearsal running. Pending: rehearsal checks -> user approval -> submit; fill notebook 03 findings (user must close notebook first); final whole-branch review; merge branch. Next iteration idea: test-like Class-1 tuning (dedup refs or split np-examples) so the strict rule can be met; grid edges (w=16 max, p=1).

**HANDOFF (2026-09-23, session end):** Channel 2 submitted to Kaggle 14:37 (ref 56496124, kernel `alherma7/casmi2026-channel2-submission` v1), status was still PENDING after ~25 min; **the user will bring the LB score next session** -> record it in README next to 0.151 (note the submitted version predates fix `39723e6`: pool SMILES overrode train SMILES, 0.7% metric-key mismatch among the 26k train structures in COCONUT, expected LB effect ~0.001). Branch `channel2-analogs` is NOT merged (HEAD 39723e6, 169 tests green); final Opus review done: ready with fixes, the one Important fixed; 6 deferred minors in the ledger `.superpowers/sdd/2026-09-23-casmi-channel2-analogs/progress.md`. Next session: (1) record LB score, (2) ask user to merge `channel2-analogs` into master (use superpowers:finishing-a-development-branch), then delete the plan workspace dir, (3) choose next: test-like Class-1 tuning (dedup references or split np-examples) so the strict gate rule can pass, re-upload src dataset v3 with the SMILES fix; or sub-project B (spectrum->fingerprint model; forum's full ranker reaches ~0.73 on the same np-examples Class-2 condition vs our 0.44).
**Update (2026-09-23): Channel 1+2 public LB = 0.245** (Channel 1 only 0.151; +0.094, about half the report-cohort-based estimate; ~23% effective Class 2). Recorded in README (commit on branch channel2-analogs). Plan Task 10 complete. Remaining from handoff: merge branch (ask user), then pick next step.
**Update (2026-09-23): branch `channel2-analogs` fast-forward merged into master (HEAD 19df666, 169 tests), branch and plan workspace deleted.** Deferred minors from the final review (not fixed): _restrict_analogs exact only at the gathering window; channel2_rr docstring caveat (padding); Channel 1 hits missing from the pool silently dropped; single-molecule equivalence test (add randomized); pad_with_nearest_mass full argsort per call; fastsim.score_many no len(shifts)==len(idx) check. Kaggle src dataset still v2 (lacks the SMILES fix 39723e6) — re-version before the next Channel 2 submission. Next step still to choose: test-like Class-1 tuning vs sub-project B.
**Update (2026-09-24): Channel 2 CLOSED.** Dedup'd Class-1 tuning condition (`class2eval.dedup_class1_references`, notebook 03 section 8, commits `488b29c`, `b60dd7c`) failed its pre-registered proxy check (true matches >= 0.95: 21.3% vs np-examples 1.8%, limit 15%; median 0.846 passes) -> tau stays 0.80, no re-tune, no 4th report-cohort look. Untested idea: the 1,984 inconclusive (<7 peaks) references likely hold the 21%. User chose NOT to submit the SMILES fix `39723e6` alone (below LB noise); it rides on the next stronger submission -> re-version `casmi2026-src` first. LB top 5 on 2026-09-24: 0.417/0.394/0.394/0.388/0.387 (we are 0.245). Next: sub-project B (spectrum->fingerprint / isomer reranker) is the real lever.
**HANDOFF (2026-09-24, session end): sub-project B (FPNet) in progress on branch `subproject-b-fpnet`** (not merged; 203 tests). Spec `docs/superpowers/specs/2026-09-24-subproject-b-fpnet-design.md`, plan `docs/superpowers/plans/2026-09-24-subproject-b-fpnet.md`, ledger `.superpowers/sdd/2026-09-24-subproject-b-fpnet/progress.md` (read it first: Tasks 1-5, 7 complete, 6 complete, 9 code done except SHIPPED_PARAMS v, 8 in progress). Kaggle training kernel `alherma7/casmi2026-fpnet-train-all` running (~7.7 h from ~10:20). Next: download its output to models/fpnet/all, then push `kaggle/fpnet_train_no_enveda180` (user wants runs sequential), then notebook 04 sections 4-7 (v selection + report gates), then Task 9/10 submission. 1-epoch local run: window MRR 0.426 vs random 0.107. User prefers Kaggle for multi-hour runs ([[feedback-kaggle-as-compute-fallback]]).
**Update (2026-09-25): FPNet report gate FAILED (SE ENVÍA False).** Both Kaggle runs done (all: window_mrr 0.712; no_enveda180: 0.335, but internal_val is 65.5% enveda-180-only so that curve is biased). Section 6 (after user-approved fix: Class-1 delta measured vs v=0 = shipped Channel 2, since vs Channel 1 no v was admissible): all v=1 chosen (tuning class2 0.157->0.170, class1 +0.013). Section 7 single look: A class2 +0.006 CI[-0.014,0.026] fail; B class2 +0.012 CI[-0.003,0.027] pass; A class1 -0.022 CI[-0.038,-0.008] fail. Dedup Class-1 tuning proxy again disagreed with np-examples (known non-test-like). Details in the ledger. Notebook 04 sections 5-7 findings still to write once the user closes the notebook in the IDE.
**Update (2026-09-25, later): FPNet ours (all, v=1) LB = 0.269** (vs 0.245), despite failing the local report gate; pre-registered -0.003..+0.002 refuted. The local harness (np-examples Class 1) under-measures FPNet on the test. Public-weights reference submitted (ref 56554138), pending. SHIPPED_PARAMS still v=0 in code; decide how to update rule/params only after understanding the proxy failure.
**HANDOFF (2026-09-25, session end):** branch `subproject-b-fpnet` (not merged, 206 tests, README records 0.269). Next session: (1) `kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra` -> public-weights score (ref 56554138), record in README next to the pre-registered rule (public - ours > +0.006 => retrain recipe; within +-0.006 => combination); (2) diagnose why np-examples Class 1 (-0.022) mispredicted the LB (+0.024) before touching SHIPPED_PARAMS or the rule; (3) decide whether SHIPPED_PARAMS gets v=1 (the LB supports it); (4) merge branch (finishing-a-development-branch). Kernel file currently has RUN="public". Ledger: `.superpowers/sdd/2026-09-24-subproject-b-fpnet/progress.md`.
**Update (2026-09-26): public weights LB = 0.284** (ours 0.269, base 0.245). Public - ours = +0.015 > +0.006 => pre-registered rule says B2 = retrain (our recipe is the gap). Harness under-measures Class 2 too (max possible local estimate +0.012 vs observed +0.024). User concluded "nuestro sistema de validación falla". Recorded in README. Next: diagnose the harness (first cheap check: run public weights through the local harness — does it rank public > ours?).
**HANDOFF (2026-09-26):** Opus wrote `docs/superpowers/plans/2026-09-26-harness-diagnosis-and-fpnet-retrain.md` (commit `3bcb2b9`, 4 phases: LB controls P0/P1 + ship public v=1 + merge; notebook 05 diagnosis H1-H8; LB-first validation policy; retrain with the public recipe). Verified by me: the public training script (scratchpad `train_script.py`, from notebook `prvsiyan/analog-propagation-casmi-2026-baseline`) really has BCE + hard-negative contrastive loss over same-±10ppm decoys, peak dropout/intensity/m-z jitter, merge augmentation (merge_p 0.6), checkpoint by val hardneg-top1. Caveat: public weights trained on almost all train except the 250 np-examples, so only Report A is a fair local comparison. User must approve (end of plan): download public .pt files, submissions P0-P3, shipping public v=1 + merge, a diagnostic 5th look at Report A, Kaggle GPU for R1/R2.
**Update (2026-09-26, autonomous execution, see [[project-casmi2026-autonomous-plan-authorization]]):** branch `harness-diagnosis` (master fast-forwarded to f3df238; later commits on the branch). LB: P1 re-run 0.284 (deterministic), P0 v=0 0.245, v=0.5 0.276, v=2 0.298, **v=4 0.303 (best; SHIPPED_PARAMS now public s2 v=4)**. Harness on report A ranks models correctly (public-ours +0.051) but sizes nothing and under-weights v -> README "Validation policy": harness = filter/pre-filter, LB = selector. Notebook 05 killed by memory reaper at the T2 (tuning) collect — A2/A1/B2 tables in data/processed/diagnosis; not restarted (needs user OK; drop pickles first). R1 retrain (public recipe: contrastive K=63, augment, NP-only val every 2k) best step 20k, on report A ≈ public (v=4 +0.013 ns), weights in dataset casmi2026-fpnet as fpnet_s_ctr_aug_best.pt; R2 (merge_p 0.6) training on Kaggle. R2 done too (report A: R1+R2 - public s2 at v=4 +0.019 CI[+0.001,+0.037]); src and fpnet datasets already re-versioned; kernel RUNS has "s_ctr_aug", "r1r2", "public_s2m1". User cancelled the overnight auto-submit script (2026-09-26 evening): do NOT schedule anything unattended; next session, with the user, submit R1+R2 v=4, R1 v=4 (pre-reg >=0.297), P7 v=8, P5 s2+m1 v=4, R1+R2. Ledger: .superpowers/sdd/2026-09-26-harness-diagnosis-and-fpnet-retrain/progress.md.
**Update (2026-09-27): R1+R2 v=4 LB = 0.317 (new best, SHIPPED: kernel RUN="r1r2", v=4; commit ba32ae2 on `harness-diagnosis`).** R1 alone v=4 0.303 (= public s2), P5 public s2+m1 v=4 0.307 (inside noise), P7 public s2 v=8 kernel v10 was queued, submit pending at time of writing. README records all. Harness again under-sized R2's gain (local +0.005 vs LB +0.014). Branch `harness-diagnosis` not merged yet.
**HANDOFF (2026-09-27, end of day):** plan `2026-09-26-harness-diagnosis-and-fpnet-retrain` CLOSED; `harness-diagnosis` fast-forwarded into master (HEAD 97d3186, 230 tests) and deleted. Final LB: R1+R2 v=4 **0.317 (shipped)**; R1 v=4 0.303; P5 public s2+m1 v=4 0.307; P7 public v=8 0.299; P8 R1+R2 v=2 0.303 -> v stays 4. Submission kernel now CPU-only (`enable_gpu: false`, ~20 min; GPU queue stalled >1 h). Notebook 05 findings filled from saved tables. Forum lessons saved in [[project-casmi2026-top-solution]] and [[project-casmi2026-rules-clarifications]]. **Next (user's choice, "acabemos lo que tenemos y luego ya veremos"):** Class 2 direction still to decide — proposed: trained final ranker (sub-project C, architectural: spec->plan) + more FPNet views/seeds (MIST now host-approved as a candidate view); curated-DB membership prior likely harmful (3rd-place team); Channel 3 structure-aware evidence disputed (3rd place says it helps). Class 3 deferred by the user.
**Update (2026-09-28): sub-project C (trained ranker) designed.** Branch `subproject-c-ranker`; spec `docs/superpowers/specs/2026-09-28-subproject-c-ranker-design.md`, plan `docs/superpowers/plans/2026-09-28-subproject-c-ranker.md` (8 tasks, commit 8410aad). Decisions: LightGBM lambdarank (pip), trained on molecules R1/R2 never saw (tuning+report_b; internal_val_np kept only if CV says so), Class-2 condition, gate 0.8 unchanged, formula score as a feature, no GPU (phase 2 K-fold FPNet only if the learning curve still rises), adopt if LB > 0.319. Awaiting user's plan review + execution-method choice.
**HANDOFF (2026-09-28, session end, auto mode died so last changes are UNCOMMITTED):** branch `subproject-c-ranker` (last commit 6233f8f + earlier). Uncommitted on disk: `src/ranker.py` (train(monotone=)), `src/ranker_eval.py` (cross_validate(monotone=)), tests (user ran suite: 270 passed), `scripts/build_notebook06.py` (section-8 control fix), `notebooks/06_ranker.ipynb` (sections 8-10 with outputs) -> commit first. Tables built: data/processed/ranker (Class 2, 3,343 mol) and ranker_c1 (Class 1: query one lib, keep others; 1,618 mol). **LB:** ranker with lib 0.247, without lib 0.297, both < formula 0.317 (shipped kernel back to RANKER=None). **Key finding:** ALL of the ranker's Class-2 gain comes from demoting wrong candidates that have a library hit; that same signal sinks Class-1 truths below the gate (lib 0-0.8). Report A in Class-1 condition (A1) predicts the LB direction (no-lib/mono_c2: A1 −0.053 ~ LB −0.020) -> use A1 + A2 as the local filter. Tried, all fail the A1/A2 rule: mixed Class1+2 training (A1 −0.103), monotone lib/formula_score (mono_c2 A1 −0.053, mono_mixed A1 −0.029), "slots fixed for lib>0 candidates" (A1 safe +0.001 but A2 gain gone −0.006). **Next idea (not yet measured):** second threshold on the molecule's best library score — full ranker only when max_lib < tau2 (Class-2-like), formula otherwise; first compare max_lib distributions of Class-2 groups vs Class-1 below-gate truth lib (scratch query was about to run). Then fill notebook 06 findings, README, final branch review. Ledger: .superpowers/sdd/2026-09-28-subproject-c-ranker/progress.md. Kaggle src dataset already has ranker.load subset support; ranker dataset v2 has with-lib + no-lib models.
**Update (2026-09-28, later):** uncommitted work committed (9c08d82). Second-threshold idea MEASURED and FAILS (tuning-only OOF, scratch script, report A untouched): Class-2 gain is spread across max_lib, and Class-1 loses even at tau2=0.1 (C2 +0.004 vs C1 −0.006 with only 3% of C1 groups routed) -> ranker is worse than formula on Class 1 even without lib. "Perfect analog = wrong" hypothesis NOT supported (C2 truth 5% vs wrong 1.4% have a Tanimoto-1 analog). Recommended to user: close sub-project C as a documented negative (notebook 06 findings, README, ledger, merge, kernel stays RANKER=None); next Class-2 lever = more FPNet views/seeds (MIST). Awaiting user's decision.
**HANDOFF (2026-09-28, end): sub-project C CLOSED as negative, user-approved.** Notebook 06 findings filled (sections 1-11 + section 12 closing), `scripts/ranker_second_threshold.py`, README follow-ups; `subproject-c-ranker` fast-forward merged into master (HEAD 7b80baa, 270 tests), branch deleted. Shipped stays formula R1+R2 v=4, kernel RANKER=None (LB 0.317). Local filter for any ordering change = A1 (Class-1 condition) + A2 together. Forum (Adarsh, 59th): "all you need is a good ranker", CV 0.846 regime A / 0.584 regime B (comparable to ours); his linked artifact is only a viewer ("CASMI Rank Inspector"), no model. Next candidates: more FPNet views/seeds (MIST), and our own per-molecule failure viewer on report A (A1/A2) to diagnose ordering errors.
**Update (2026-09-28, later):** reviewed our ranker for bugs vs the public notebook's ranker: no code bug (shared feature function, self-check, contiguity guard, leak asserts, exact control). Public-style CV (commit 6cdc3ff, `scripts/ranker_public_style_cv.py`, control exact): gated rows in training, relative lib features, lib x FPNet, Class-1 weight 50% -> C1 best −0.009, CI still < 0 -> not the fix. Only untested idea: Class-1 table with in-sample FPNet logits (~2 h CPU rebuild); recommended to drop it and move to MIST.
**MIST view (2026-09-28):** user chose path B (test pretrained FRIGID `mist_msg.pt` on LB first; ask host about its CC BY-NC 4.0 Zenodo licence in parallel; if helps + not eligible -> train MIST ourselves) and combination = `v * mean(z_FPNet, z_MIST)`. Facts: Morgan-4096 r2 output, needs subformula-annotated peaks (run once per candidate formula), positive mode only, FRIGID code Apache 2.0. Spec `docs/superpowers/specs/2026-09-28-mist-view-design.md` on branch `mist-view` (commit 5b346d9); awaiting user's spec review, then writing-plans. FRIGID repo cloned in session scratchpad only.
Spec approved; plan `docs/superpowers/plans/2026-09-28-mist-view.md` (commit 096932b, 7 tasks; Task 3 = hard-stop equivalence vs MassSpecGym's own subformula JSON, Zenodo 15008938). Checkpoint archive downloaded to `data/raw/frigid/frigid_pretrained_checkpoints.tar.gz` (2.8 GB, gitignored). Awaiting plan review + execution-method choice. Notebook 07 reuses notebook 05's `runs_A2.pkl`/`runs_A1.pkl`.
**HANDOFF (2026-09-28, end of day; user chose NATIVE execution, executing-plans skill):** branch `mist-view`, ledger `.superpowers/sdd/2026-09-28-mist-view/progress.md` (read first). Tasks 1, 2, 4, 5 COMPLETE (commits cf55ab2, bcfb9ff, 3968ec5, 57b5a5e; suite 289 passed + 1 skip). `models/mist/mist_msg.pt` extracted (plain state_dict, loads strict). MSG preprocessed data extracted to `data/external/msg_preprocessed/msg/` -> Task 3 (`FRIGID_SRC=<scratchpad clone, re-clone coleygroup/FRIGID if gone> python scripts/check_mist_equivalence.py`) NOT yet run (hard stop; paths inside the script use rglob, check layout). UNCOMMITTED: `scripts/build_notebook07.py` + generated `notebooks/07_mist.ipynb` (Task 6, not smoke-run), and a new RED test `test_formula_and_morgan_is_silent` in tests/test_mist_view.py. **Blocker found:** user's run of `scripts/build_mist_assets.py` flooded the terminal with RDKit "DEPRECATION WARNING: please use MorganGenerator" (one per molecule) and wrote nothing. Fix to do first: watch the silent test fail, switch `formula_and_morgan` to `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)` (existing test proves identical bits vs the old call), silence RDKit logs in the build script's workers (`RDLogger.DisableLog('rdApp.*')` via Pool initializer), then ask the user to re-run the build. Then Task 3, smoke notebook 07 (LIMIT=20), user runs it, Task 7 (Kaggle, ask first). Session ended with Claude Code's safety classifier transiently failing on every Bash/PowerShell call.
**Update (2026-09-29, mist-view):** RDKit blocker fixed (9d174ea, MorganGenerator); user built pool assets (726,800 in 34s). Task 3 PASS after fix (9c997d1): MassSpecGym JSONs cap at 60 peaks (not MIST's 50) -> MAX_PEAKS=60; 34 "differences" were only peak order (encoder is order-invariant). Notebook 07 committed (de50813), smoke on 20 molecules ran end to end (not a result). Waiting: user runs notebook 07 in full (kernel restarted), then Claude fills findings; Task 7 (Kaggle + 1 LB submission) needs user's OK.
**HANDOFF (2026-09-29, session end):** mist-view Tasks 1-6 done, Task 7 submitted: kernel `alherma7/casmi2026-fpnet-submission` v17 (MIST = True; dataset `alherma7/casmi2026-mist` with checkpoint, pool Morgan/formula assets, self-check npz and an offline rdkit 2026.3.3 cp312 wheel because the Kaggle image has no RDKit), submission ref 56665867 PENDING; the user will bring the LB score. Pre-registered: LB [0.305, 0.335], central 0.320, adopt only if > 0.319, else set `MIST = False`. Key finding: 214/250 report-A molecules are in MassSpecGym's train fold (MIST memorises them); on the 36 unseen, MIST alone = FPNet alone (0.429/0.428), combination A2 +0.027, A1 +0.011 (CIs include 0). Then: record LB in README + notebook 07 section 6 (placeholder), final whole-branch review (executing-plans), finishing-a-development-branch. Kaggle uploads/submits are blocked by the auto-mode classifier: give the user the commands. `notebooks/06_ranker.ipynb` has only IDE cell-id changes (uncommitted).
**Update (2026-09-29): MIST LB = 0.279 (−0.038 vs 0.317) -> NOT adopted.** Commit fdf1f3c: kernel file `MIST = False` (Kaggle kernel itself not re-pushed yet), README + notebook 07 section 6 filled. Both A1 and A2 (even the 36 unseen) said +, so the local filter missed the direction for a pretrained model trained on report A's libraries. Remaining: final branch review + finishing-a-development-branch for `mist-view`; next Class-2 lever undecided. **User deferred both to the next session (2026-09-29)** — start there.
**Update (2026-09-30):** mist-view + ranker-c1-reweight ff-merged into master and deleted; parameter probes G1/V8/P4 pre-registered then DROPPED unsent (they tune the formula the gate-free ranker replaces). 4 forum threads saved (Lessons/5th place replies, hengck23 forward-model hint, "230 peaks" guide, host: NIST disqualifies). Direction agreed: (A) trustworthy isomer bench first, (B) gate-free ranker (Özer idea) judged only by it, (C) synthetic-spectra FPNet later. Branch `isomer-bench`, plan `docs/superpowers/plans/2026-09-30-isomer-bench.md`, ledger `.superpowers/sdd/2026-09-30-isomer-bench/progress.md`: Tasks 1-2 done (`src/bench.py`, `scripts/backtest_bench.py`), notebook 08 built; headless result: our LB paired SE median 0.010 (forum 0.016), only 2 clear LB pairs, bench rule misses s2 v0->v0.5 because A1 (Class-1 condition) says -0.002 while LB +0.031 -> BANCO NO ACEPTADO under the pre-registered rule. Awaiting the user's notebook 08 run + decision on what to do with the bench. **Later same day:** Opus review (verified): LB SE must be single-draw (v0->v0.5 0.0128); 5 clear LB pairs (v0->v0.5/1/2/4 + with-lib); the 09-28 A1-CI filter also fails (v0->v2, v0->v4, MIST); report A over-predicts EVERY learned model (rankers +0.055..+0.066 mixed vs LB -0.004..-0.070; MIST +0.105 vs -0.038) but gets FPNet-weight direction right. Two pre-registered explanations REFUTED: familiarity split (low/high truth-analog Tanimoto both 4/5), spectra count (all np-examples spectra 4.74/mol: gains unchanged). Third explanation REFUTED too: train/serve skew — `scripts/diag_submission_path.py` (submission path + new `build_channel2_submission(held_out=)`) reproduces the ranker gains on report A (+0.089/+0.057/+0.057 vs local +0.098/+0.068/+0.063); formula +0.026 higher only because local table labels are plain inchikey14 while the metric matches tautomer-canonical keys (15 molecules, all upward). So the ranker LB failure is about the hidden test molecules themselves, not code. Report A predicts FPNet-weight changes correctly, learned models badly. **READ FIRST next session: `docs/decision-log.md`** (branch `fpnet-seeds`, commit a546c1e; user asked 2026-09-30 that nothing gets lost after the "tumbos") — living summary of state, decision rules, chronology, discarded ideas with reopen conditions, prioritized options, housekeeping. Keep it updated at every decision/LB result.
**Evidence ranker (2026-09-30, branch `ranker-evidence`, spec/plan 2026-09-30-evidence-ranker, ledger .superpowers/sdd/2026-09-30-evidence-ranker/progress.md):** all code done (fragments.py numba 0.48 ms/structure, evidence.py, pinned ordering, builder --evidence, scripts/train_ranker_evidence.py, notebook 09, seed Bag, kernel RDKit wheel for evidence models); 325 tests. Baseline (old features, pinned): OOF -0.006, report A -0.015. G1 (gate 0.7) kernel v19 submitted by user, LB pending (pre-registered: >= 0.317 supports H1, <= 0.310 weakens). **STOPPED after a pre-registered cheap signal test** (2 draws, Class 2 only, 48 min build): overall +0.012 [+0.006,+0.018], fragmentation carries it, but only 2/5 sources CI>0 -> rule fails; user's prior decision: move to FPNet improvement. Branch `ranker-evidence` not merged (code kept, tested). G1 (gate 0.7) LB = 0.316 -> inconclusive, not adopted (recorded on `ranker-evidence`, commit 7a4c9f9; kernel GATE_PROBE None there). **FPNet + ISDB plan (2026-09-30-fpnet-isdb) Tasks 1-4 done on `fpnet-seeds`** (isdb.py, build_store(list), --extra-keys, build_isdb.py: 148,019 spectra, kernel fpnet_train_m_ctr_aug_isdb); R1 seed 1 running on Kaggle; user to re-version src + create casmi2026-isdb, then push R2 seed 1 (control) and R2-ISDB sequentially; Task 5 (report A comparison, pre-registration, LB) after. **FPNet track (branch `fpnet-seeds`, commit 008bed5):** `--seed` added (model init was never seeded before), R1/R2 kernels SEED=1; user to re-version casmi2026-src from this branch and push R1 then R2 (~6.5 h GPU). **Synthetic spectra:** ISDB v5 (Zenodo 14887271, CC BY 4.0, CFM-ID 4.4.7) downloaded `data/external/isdb/isdb_lotus_pos_energySum.mgf`: 149,176 structures, median 145 peaks, 138,272 NOT in train, 149,036 in our pool (fp_fpnet targets exist), 1,157 in held-out cohorts (169 of report A) -> must be excluded. ICEBERG msg checkpoints exist in FRIGID archive but need DGL/torch 2.4/py3.10 (not viable locally). Next: spec "FPNet + ISDB".
**HANDOFF-ready (2026-09-30):** `isomer-bench` ff-merged into master (HEAD 34f3b2e, 304 tests), notebook 08 filled, README bullet "Isomer bench…". User rejected "park rankers" (public rankers reach 0.339-0.354): direction = study Özer's ranker and reimplement (learn-not-copy), LB as judge, threshold >= ~0.34. Özer v2 code (incl. `traindata.py`, his training-group builder) downloaded to data/external/ozer_v2/ (gitignored). Opus study running -> report at .superpowers/sdd/2026-09-30-isomer-bench/ozer_ranker_study.md (verify its claims against code before relaying; delete that workspace dir after).

**HANDOFF (2026-09-30, end of day, branch `fpnet-seeds`, HEAD 4526e68, not merged):** R1 and R2 seed 1 trained and downloaded (`models/fpnet/{s,m}_ctr_aug_seed1/`, hardneg 0.657/0.669 ≈ default seed). New `scripts/compare_fpnet_report_a.py` (paired report A, A2/A1/mixed 83/17, v=4; control "shipped" = notebook 07 exact 0.5067/0.8329). Seed noise: seed1 − shipped mixed +0.007 [−0.003,+0.018] → an ISDB effect ≤ ~0.01 is indistinguishable from seed. **bag4** (4 views, both seeds) − shipped mixed +0.008 [+0.001,+0.016] → kernel `RUN = "bag4"` committed; pre-registered adopt if LB ≥ 0.317 else back to r1r2. **Pending with the user (tomorrow):** (1) `kaggle datasets version -p fpnet_stage` (5 .pt staged in `fpnet_stage/`, untracked), then push `kaggle/fpnet_submission` and submit bag4; (2) R2-ISDB kernel `alherma7/casmi2026-fpnet-train-m-ctr-aug-isdb` v1 running since 2026-09-30 (~3.7 h) → download to `models/fpnet/m_ctr_aug_isdb_seed1/`, pre-register (need ~+0.02 with CI>0 to credit ISDB over seed noise), then compare R1s1+R2-ISDB vs R1s1+R2s1 with the same script (Task 5). All recorded in `docs/decision-log.md`.

**HANDOFF (2026-09-29, end):** read [[project-casmi2026-public-v4-pipeline]] first. Branch `ranker-c1-reweight` (from `mist-view`, both unmerged; HEAD a72e1e8): c1w ranker LB 0.313 -> not adopted, kernel RANKER = None, MIST = False (Kaggle kernel v18 still has RANKER = c1w — re-push before any new submission). `notebooks/06_ranker.ipynb` IDE-only changes still uncommitted. 2 of 5 submissions left unused today. **DECIDED by the user: path (b)** — keep our pipeline and reimplement Özer's ideas ourselves (see [[feedback-learn-not-copy]]); no reference submission of his notebook, no building on top of it. Candidate ideas: his missing feature families (frag/subformula/element head/single vs merged FPNet views, library same-adduct/mean/top3/agreement), ranking all candidates without the gate, Class-3 simulation. Also still pending: gate 0.7 probe (46% of test-like Class-1 truths are below 0.8), v=8, fp_max_lib=0.5; final review + merge of mist-view/ranker-c1-reweight.

**Update (2026-10-01):** FPNet+ISDB plan CLOSED negative: R2-ISDB (downloaded to models/fpnet/m_ctr_aug_isdb_seed1/, +147,879 ISDB spectra confirmed) vs R2 seed 1 on report A mixed +0.0004 [−0.0078,+0.0079] -> pre-registered rule (commit 7dcabb9) says no submission; recorded in decision log (2ded60e). bag4: fpnet dataset re-versioned, kernel v20 pushed by user (RUN="bag4"); submission + LB pending (adopt if ≥ 0.317 else RUN="r1r2").
**Update (2026-10-01, later):** fpnet-seeds (ff) and ranker-evidence (merge, kernel conflict resolved to RUN="r1r2") merged into master, both branches deleted, 329 tests green. No open branches. Next: choose the next lever with the user (options in decision log section 5: ISDB as simulated library, evidence ranker step 2, Özer ranker study).
**Update (2026-10-01, end):** gate-free ranker (branch gatefree-ranker, plan Tasks 1-7 done, Task 8 STOPPED: A1 -0.40 / -0.33) not submitted. Diagnosis written in docs/decision-log.md "1b. Diagnóstico 2026-10-01": deadline 2026-12-14; all ranker gains = library-rule trade between classes (+0.34 lib-hit groups vs +0.03 elsewhere); proposed: close library-based ranker, go back to FPNet quality via a cheap analysis session, process rules. Awaiting user decision. Branch gatefree-ranker unmerged (code tested; tables in data/processed/ranker_gf*).
**HANDOFF (2026-10-01, end):** master HEAD 9ed58bc, no open branches, nothing running; kernel file RUN="r1r2", RANKER=None (Kaggle kernel itself still v20=bag4: re-push before any submission). Library-based ranker line CLOSED. FPNet analysis done (decision log 1c): Class 2 score = FPNet quality; misses are model errors (truth-winner FPNet-bit Tanimoto median 0.48), not fingerprint resolution. **Next session, first thing:** user decides on the ONE proposed experiment — R2 retrain with Özer v2 FPNet deltas bundled (8 layers, 160 peaks, [sqrt I, I], CE embedding + known flag, element aux head) vs R2 seed 1, ~5 h GPU, submit only if report A mixed >= +0.02 CI>0, max 2 attempts in the line. Follow [[feedback-experiment-budget-and-direction]]: experiment sheet, premise checks first (element labels from formula, 8-layer fits Kaggle GPU via one local step). Deadline 2026-12-14.


---

## project_casmi2026_public_frontier_2026_10_12

---
name: project-casmi2026-public-frontier-2026-10-12
description: "Read of 24 public notebooks on 2026-10-12 — LB state (top 0.491, public notebooks 0.438, we 0.359 rank 1320/3110), which public steps are replicated vs noise, what applies to us"
metadata:
  node_type: memory
  type: project
  originSessionId: 7c2a9b54-2119-4232-94fd-52e1a2308c82
  modified: 2026-10-12T07:37:13.281Z
---

Notebooks pulled with `kaggle kernels pull` into `discussion/SOLUTIONS/2026-10-12/` (24 files) and read on 2026-10-12. Best single source: `casmi26-public-lineage-0-34-to-0-44.ipynb` (alexchilton, labels every score as claimed / measured on re-run) and Appendix A + section 11 of `casmi-26-from-spectra-to-structures.ipynb` (Dmitrii Gluzdov, one-change-per-version LB table). Complements [[project-casmi2026-public-v4-pipeline]].

**LB on 2026-10-12:** top 0.491 (CHU1PC), MarvinTMB 0.484; best public notebook 0.438 (claimed), 0.433-0.435 measured on verbatim re-run; 451 teams >= 0.438, 1123 >= 0.400; we are 0.359, rank 1320 of 3110. Our scores did not change with the metric v14 rerun.

**Public steps, by strength of evidence (single submissions on ~130 molecules unless noted):**
- Engine fusion (reciprocal-rank sum of two independently built engines, 1/(3+r1) + 0.6/(3+r2), only when lib_max < 0.9): 0.366 -> 0.382, with a coherent alpha sweep (0.370 / 0.378 / 0.382 / 0.366). Best-supported step.
- GLACIER on [M+H]+ spectra only, re-ranking same-formula groups of the top 40-80, off when lib_max >= 0.9: +0.005..+0.007 in three separate notebooks. ICEBERG: contradictory (+0.013 / -0.015); for days a Python 3.12-vs-3.13 RDKit wheel mismatch silently zeroed ICEBERG/GLACIER scores.
- Popularity prior (log1p PubChem substances + log1p PubMed ids; public dataset dmitriigluzdov/casmi26-pubchem-popularity-prior): +0.010 on pool candidates at weight 0.15, +0.005 more at 0.25, worse at 0.5; inside the PubChem-only channel ~0. Eligibility of the counts not answered by the host.
- PubChem join: +0.011 in one notebook, +0.001 in Dmitrii's (0.410 -> 0.411). Ungated PubChem flooding: 0.335 -> 0.205 (prvsiyan).
- Rank-1 promotion rules tuned on enveda-np-examples: replay 0.519 -> 0.718, LB -0.012.
- Dedup of the final list by the metric v14 identity + backfill of empty slots: 0.425 -> 0.433 measured; others estimate the whole tail (ranks >= 3) is worth <= 0.002.
- DreaMS: two public negatives (megayak as feature; Dmitrii v32 DreaMS-based fingerprint model in the PubChem channel); used publicly only to backfill tails.
- FPNet exposure: a checkpoint trained on all train ranks the truth first 89 % on panel molecules vs 42 % for one that did not see them.
- Coverage estimate (Aryan Awasthi): only ~18 % of hidden Class 2/3 answers are in COCONUT ∪ train.

**How to apply (my reading):** what we lack versus the public 0.43 is, in order of evidence, a second independent engine fused by rank, a forward model restricted to [M+H]+ with a library gate, and a popularity prior (blocked on eligibility). PubChem join and DreaMS-as-feature stay closed. `src/evaluate.py` still needs the v14 stereo removal.


---

## project_casmi2026_public_lb_size_and_popularity_trap

---
name: project-casmi2026-public-lb-size-and-popularity-trap
description: Forum claims (2026-10-12) — public LB scores ~130 molecules (one molecule ≈ 0.008); a popularity prior is hugely overrated on enveda-np-examples (our report A)
metadata:
  node_type: memory
  type: project
  originSessionId: 7c2a9b54-2119-4232-94fd-52e1a2308c82
  modified: 2026-10-12T07:29:56.879Z
---

From the thread "The public notebooks' 0.43+ LB has never been validated by CV" (`discussion/SOLUTIONS/`, pasted 2026-10-12) and the two notebooks it links (pulled with `kaggle kernels pull` into `discussion/SOLUTIONS/2026-10-12/`):

- **Public LB ≈ 130 molecules "by participants' estimates"** (unverified): one molecule going from outside top-25 to rank 1 = +0.008. Public lineage 0.373 -> 0.436 was built on LB-only decisions; ICEBERG judged both ways in public (+0.013 adopted, later dropped: with 0.402, without 0.417).
- **Popularity-prior trap (Aryan Awasthi):** popularity = log(1+PubChem substances) + log(1+PubMed articles), ranked among PubChem structures within 10 ppm. Answer is #1 for ~67 % of `enveda-np-examples`, ~18 % of public-library molecules, ~0 % of `enveda-180` structures with no public spectra (top-25: 99 % / 53 % / 0.7 %). His CV said +0.50 on Class 2/3, the LB gave +0.075 (0.146 -> 0.221, weight 0.25 on a z-scored spectral score).

**Why:** our report A IS `enveda-np-examples` (250 molecules, all with public spectra), so this is an independent explanation of why report A overstates anything that rewards "well-documented" molecules (same thing we saw 2026-10-08 with reference counts, see [[project-casmi2026-progress]]). Eligibility of PubMed counts is still unanswered by the host ([[project-casmi2026-rules-clarifications]]).

**How to apply:** (1) any prior or count-like feature must also be scored on `enveda-180` structures with no public spectra before trusting report A; (2) LB deltas under ~0.008 are less than one molecule, treat as unknown ([[feedback-consistent-adoption-bar]]); (3) do not borrow public-notebook thresholds or component decisions as evidence.


---

## project_casmi2026_public_v4_pipeline

---
name: project-casmi2026-public-v4-pipeline
description: "Public Kaggle notebooks (2026-09-29) reach 0.353-0.366 LB with Ahmed Berat Özer's v4g/v4h pipeline — far above our 0.317; what it contains"
metadata:
  node_type: memory
  type: project
  originSessionId: 4e8980e2-6ecd-439e-ac5b-7152bfcf87e2
  modified: 2026-10-08T08:58:19.617Z
---

Read 2026-09-29 via Chrome (user-supplied links): `flexonafft/casmi26-confidence-gated-analog-generation` (Igor Zharov, v39, best 0.353 at V37; experiment "GLACIER weight 0.5 -> 0.25") and `dmitriigluzdov/casmi-26-from-spectra-to-structures` (v17 = v4g + PubChem + ICEBERG = **0.366 public**; v13 two-ranker + PubChemLite 0.341; v14 0.326). Both are forks of Ahmed Berat Özer's public `casmi26-v4h-inference` (v3.6 LB 0.358, v4b 0.354). All inputs are public Kaggle datasets by ahmedberatozer (`casmi26-v4b-models`, `-v3-models`, `-v2-pool`, `-pubchem-tier`, `-iceberg`, `-glacier`), licence "Other" with component-specific (non-commercial) terms; notebooks Apache 2.0. GPU T4, ~60-65 min.

Pipeline: pool 710,701 (train 274k + COCONUT 436k) at ±10 ppm (30 ppm fallback) + analog-derived **generated** structures; FPNet (A; A+B for PubChem); **4-booster LightGBM ranker, 160 features** (fe_v4 families: derivation priors, frag2, analog_struct, model views, fragnet), trained on a "v1-engine simulation"; ICEBERG + GLACIER forward-spectrum rerank inside same-formula groups (z(ranker)+0.5 z(ICE)+0.5 z(GL)); gated PubChem-only proposals inserted at slots when lib_max < 0.9 (Δ>600 -> 2,4,6,8,10 else 4,8,...,20).

Özer's `casmi26-v2-baseline` (engine + LightGBM ranker only, no ICEBERG/PubChem) = **0.354**. Code (downloaded to session scratchpad `ozer_v2/`, from dataset `casmi26-v2-models` code/casmi): ranker ranks ALL candidates (no gate), 90 features (10 library + agree_lib/lib_x_fz), 63 leaves/600 rounds/4 seeds; `Engine.run(exclude=, exclude_sid=, exclude_lib=, drop_pid=)` simulates Class 1/2/3 and `cv_report` scores per regime. Training-group script NOT published.

**Our ranker diagnosis (2026-09-29, measured on data/processed/ranker_c1 + ranker):** Class-1 training truths are too easy — lib >= 0.95 for 75% (tuning) / 63% (internal_val_np), median 1.0; test-like A1 (np-examples, timsTOF queries): 1.8%, median 0.838, 33% in 0.3-0.8. Class-2 wrong lib-best candidates median ~0.45-0.56 -> a mixed ranker learns "lib 0.3-0.8 = wrong" and sinks real timsTOF Class-1 truths. Fix candidate: test-like Class-1 training from timsTOF queries vs non-timsTOF references — 2,288 enveda-180 + 250 np-examples structures qualify (caveat: enveda-180 likely inside R1/R2 FPNet training -> in-sample fp features).

**Measured 2026-09-29 (scratchpad scripts `timstof_truth_lib.py`, `ranker_c1_reweight.py`, not yet in repo):** target (2,288 enveda-180, 5 draws) truth lib median 0.792, 0% >= 0.95, 50.5% in 0.3-0.8, only 46% >= gate 0.8. Mixed ranker (notebook 06 sec. 8 recipe, 121 rounds) with Class-1 groups reweighted by truth-lib bin to that target: A1 +0.022 CI[+0.003,+0.042], A2 +0.065 CI[+0.046,+0.085] vs formula — PASSES pre-registered filter; control reproduced sec. 8 (A1 -0.1025). Effective Class-1 groups only 782/6,665. **LB = 0.313 (kernel v18) -> not adopted, kernel RANKER = None (commit a72e1e8, branch `ranker-c1-reweight`, unmerged).** Class-1 damage gone (lib ranker 0.247 -> 0.313) but report-A Class-2 gain (+0.065) does not reach the LB, same as the no-lib ranker.

**Update 2026-10-03:** public forks now reach 0.405-0.415 (LB top 0.471; we are 0.330). `evgendvorkin/enveda-casmi-2026` (copy in `discussion/SOLUTIONS/evgendvorkin-enveda-casmi-2026-forensics-lab.ipynb`, no outputs, a fork of Matterhorn3838 0.405) lists the lever ladder from 0.373: `fpnet_full1` = FPNet retrained on ALL train incl. np-examples (+0.013), ICEBERG/GLACIER weight 0.5 -> 1.0 (+0.007), reciprocal-rank fusion of Özer v4 with a second engine (prvsiyan+megayak two-ranker, ChEBI+LIPID MAPS pool, library mass from formula, timsTOF-preferred representative spectrum) + second forward rerank (+0.014), PubChem popularity prior (+0.002), GLACIER only on [M+H]+ (+0.004). Most single steps are below LB noise (~0.010-0.016).

**Update 2026-10-06:** public best 0.421, LB top 0.473 (we are 0.336). Copies in `discussion/SOLUTIONS/2026-10-06/`. `huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421` ladder from 0.399: popularity prior on pool candidates + fragment re-score where ICEBERG has no score (+0.005), forward models off for library hits (0), stronger popularity (+0.005), **PubChem join** = top-50 PubChem-only proposals ranked by the main engine as ordinary candidates when lib_max < 0.7, instead of fixed slots (+0.011, their largest single step). `skomuro/casmi26-silent-failures-in-the-public-pipeline`: forward models silently dead on Kaggle Python 3.13 (cp312 RDKit wheel) -> forks score ~0.03 lower; forward rerank worth ~+0.03 inside the ranker pipeline; ICEBERG/GLACIER only cover [M+H]+/[M+Na]+ (7.3% of molecules get none); PubChem promotion rules +0.20 on the NP panel vs +0.004 on LB; unofficial class split 16/45/39; nulls: weak forward model as extra term, popularity-only promotion, wider mass window. No single public step exceeds ~+0.03; 0.336 -> 0.42 is a sum of ~8 small steps on top of a working ranker.

**Update 2026-10-08 (4 read-only subagents on the remaining `2026-10-06/` notebooks, quotes spot-checked):** none of v44-pairtail (0.417), v30-extlib (0.418), v32-fiora (0.420), "adaptation experiments" has stored outputs, ablations or ranker feature importances — NO public evidence on the value of ranker feature families (our "stage 2"). All LB evidence is cross-notebook ladders: fpnet_full1 +0.013, two-engine RRF fusion +0.008/+0.014, ICE/GL weight 0.5->1.0 +0.007, GLACIER [M+H]+ only +0.004/+0.006, popularity +0.002, extlib bonus +0.005 (title only; "extlib" = membership prior from `ext_meta.parquet`, no spectra matched, source unstated = NIST risk), FIORA no number, PubChem-only probe 0.037. Only effect clearly above noise: forward models running at all (~+0.02-0.03; 0.393 vs 0.415). How they run forward models: AT INFERENCE on GPU, per molecule on main top-60 + engine-2 top-40 + PubChem top-25, same-formula groups, weights 0 when lib_max >= 0.9, ~2.5e4 ICEBERG predictions for 400 molecules (~10 min GPU, 41/s) — not the whole pool. Own re-reading of `data/processed/iceberg/report_rows_B.parquet` (274 unseen, formula, u=8): ISDB vs none +0.0105 [+0.001,+0.022], ICEBERG vs none +0.0154 [+0.008,+0.024], both +0.0205, ICEBERG on top of ISDB +0.010 [-0.001,+0.021]; A2 unseen (n=36) ICEBERG adds nothing over ISDB. So the 2026-10-05 ICEBERG premise bar (+0.02 on top of ISDB) was stricter than what ISDB itself shows on that yardstick. v44 cell 31 indexes the visible-id map unguarded (`_champion_top1[str(_row.molecule_id)]`): with non-overlapping hidden ids it would KeyError, which is in tension with staff's "no overlap" statement — unresolved, the saved file may not be the scored version.

**Why it matters:** a freely available pipeline beats our shipped 0.317 by ~0.05; their trained ranker works where ours ([[project-casmi2026-progress]] sub-project C) hurt Class 1. **How to apply:** before tuning our own pipeline further, decide with the user whether to build on / learn from this one; check prize-eligibility of its "Other"-licensed datasets ([[project-casmi2026-rules-clarifications]]).


---

## project_casmi2026_rules_clarifications

---
name: project-casmi2026-rules-clarifications
description: "Host clarifications on external compute, external data licensing, and pretrained-model eligibility for CASMI 2026"
metadata: 
  node_type: memory
  type: project
  originSessionId: 05005148-1004-4655-a112-b327d33cf318
  modified: 2026-10-12T07:16:49.102Z
---

Official host (David Healey) answers from `discussion/CLARIFICATIONS/`, relevant to [[project-casmi2026-overview]]:

- **Private external cloud compute for training/inference is allowed**, as long as competition data isn't shared outside the participant's own Kaggle team.
- **A formula-filtered PubChem subset, packaged as a public Kaggle Dataset for offline retrieval, is prize-eligible** — despite PubChem's redistribution ambiguity, the host explicitly confirmed this is fine for Class 2 candidate retrieval (inference has no internet, so any PubChem use must be pre-packaged as a Dataset).
  Reconfirmed by the host ~2026-10-11 ("submitting subsets of PubChem is fine for prize-eligible solutions"). OPEN in that thread as of 2026-10-12: whether PubChem literature counts (distinct PubMed IDs per structure, CID-PMID file) are prize-eligible as a ranking feature ("popularity prior"); asked by a participant, no host answer. We do not use such a count; do not add one before the host answers.
- **Pretrained model weights are usable even if the original training data had non-commercial restrictions**, as long as the data's license permits redistribution of derivatives (i.e., permits releasing the checkpoint itself) — the restriction on the *underlying data* doesn't transitively block using an openly-licensed *checkpoint*, provided you don't use/redistribute the restricted data yourself.

**Why:** these are non-obvious legal/eligibility judgment calls made by the host mid-competition (not written in the original rules.txt) — getting them wrong could disqualify a winning submission. **How to apply:** when picking external databases or pretrained checkpoints for the Class 2/3 pipeline, these three answers are the governing precedent; re-check `discussion/CLARIFICATIONS/` for newer posts before finalizing a submission, since rules interpretations may keep evolving as the competition progresses.

**Addendum (2026-09-21) — open-weights models:** the host said he **cannot blanket-approve all open-weights models**; one is fine "as long as it is distributed in compliance with the license of the data it was trained on". Example of a violation: weights of a model trained on a proprietary commercial MS dataset that forbids redistributing derivatives, even if the weights carry an open-source license. **How to apply:** before using any pretrained checkpoint (DreaMS, MIST, MS2Mol-style, public FPNet weights…), check what data it was trained on and that redistribution of derivatives is permitted; record that check next to the model. Consistent with, and narrower than, the earlier "restricted training data is OK if the checkpoint's license allows it" answer.

**Addendum (2026-09-25) — host's follow-up in the same thread:** explicitly FINE: any model trained on the competition's `train.parquet` (so our own FPNet is clean), `enveda-np-examples` (treat as open source), and "functionally open" datasets like **MassSpecGym** and models trained on them. Explicitly TO AVOID: **NIST** (paid; licence forbids redistributing derivatives incl. weights), **METLIN**, and vendor libraries (Thermo, Bruker, SCIEX). **How to apply:** any external checkpoint trained on NIST20/23 (e.g. ICEBERG, some MIST/SCARF releases) is out; check the public FPNet weights (Task 10 Step 3) were trained on train.parquet only.

**Addendum (2026-09-27, thread "Clarifications: eligibility of public model weights…", host David Healey):** "any open source models trained on train.parquet are fair game" — covers third-party CC0 weights trained on train.parquet (e.g. the public FPNet `prvsiyan/casmi26-fp-models-v2`), not only our own. The two questions Kaggle staff left open in this thread (grader = v13? P100 or T4?) were answered later; see the ANSWERED entry below.

**Addendum (2026-09-27, thread "Do MassSpecGym-trained open weights satisfy the training-data licence rule?"):** host: MassSpecGym "and models trained on it and released with permissive licenses" are fair game — explicitly covers ICEBERG 2.1 MassSpecGym checkpoints (coleygroup/ms-pred, MIT; NIST-trained ones are out) and MIST encoders released with FRIGID. Judged by the dataset's declared licence, not upstream record-level licences. **How to apply:** MIST (spectrum->fingerprint, different architecture/data) is a candidate extra view for the FPNet ensemble (Class 2 line); its MassSpecGym data overlaps train libraries (MoNA/MassBank/GNPS), so only the LB measures it cleanly; ICEBERG already shown inert as a ranker feature in the forum.

**ANSWERED (host Marie Killian, ~2026-09-28, same "Clarifications: eligibility of public model weights, live grader version, accepted GPUs" thread):** (a) **the live scorer is identical to the published `casmi-mean-reciprocal-rank` v13, unchanged**; Kaggle is still "investigating the concerns" from the post where a filler-padded submission scored 0.000. So the local metric v13 is the true grader; keep padding with real SMILES (nearest-mass), never filler. (b) **P100s have been retired** (announcement: https://www.kaggle.com/discussions/product-announcements/735239), so a GPU session is T4 or another current accelerator, never P100. Moot for submissions anyway: as of 2026-09-29 all three submission kernels (`fpnet_submission`, `channel1_submission`, `channel2_submission`) are `enable_gpu: false`; only the `fpnet_train_*` training kernels use GPU.

**Addendum (2026-09-30, thread "Chasing medals with price ineligible sources", host David Healey):** "any solution using or trained on NIST will be disqualified" (dataset and derivatives incl. weights). No answer yet on how non-prize (undisclosed) solutions are checked -> some LB scores above us may use NIST; treat LB top as a possibly inflated target. **How to apply:** for the forward-model idea use only CFM-ID 4 or ICEBERG 2.1 MassSpecGym checkpoints; check which ICEBERG/GLACIER weights Özer's public datasets contain before borrowing any number from them as a target.

**Update (2026-10-12, same thread re-exported):** the host never answered the enforcement question (no check for non-prize teams, as far as the thread shows). New comment by MarvinTMB (2nd on the LB, ~2026-10-09): "You do not need NIST or any additional data for a better score." My reading (not the user's): a one-line, unverified competitor claim, and "additional data" is ambiguous (no NIST only, or no external data at all), but it weakens the "LB top is inflated by NIST" excuse and points to the gap being method on train.parquet rather than more external data.

**Addendum (2026-10-08, thread "Eligibility question about external pretrained models", host David Healey, ~2026-10-07):** narrow EXCEPTION to the NIST ban. Case asked: public model trained on a public dataset containing community spectra whose annotations came from matching against NIST (NIST library itself not redistributed). Host first leaned "derivative of NIST, not allowed", then reversed: "if it was on GNPS well before the competition started (say, 6 months), and hasn't been taken down, its fair game" (he found at least one such GNPS dataset with old, small NIST data). Does NOT cover checkpoints trained directly on NIST20/23 — those stay out. **Update 2026-10-12 (thread saved in `discussion/CLARIFICATIONS/`):** host confirmed BY NAME that the GNPS library **GNPS-NIST14-MATCHES** is allowed "for library matching and training" (in the open GNPS repository for years; nobody has to strip it from GNPS dumps). Newly created datasets of that kind (annotations obtained by matching against NIST) are NOT allowed. Not checked: whether those spectra are already inside the `gnps` part of train.parquet. Still UNANSWERED in that thread (as of 2026-10-12): whether a candidate-derived molecular formula may be fed as input when scoring that candidate with an eligible pretrained model.

**Addendum (2026-10-12) — participant's summary table of host answers** (`discussion/CLARIFICATIONS/Table which datasets, data and models can be used (host answers).txt`; second-hand quotes with Kaggle thread ids, we do NOT have the underlying threads 745604, 745841, 745072, 745228, 745148 exported). New relative to the entries above: **"DreaMS weights are allowed"** (745604) and "GLACIER/ICEBERG, DreaMS and ChEBI/LIPID MAPS are all fine" (745841); **newer GNPS / MassBank / MoNA releases are fine, CC BY-SA records acceptable** (745228); **Enveda-180 Zenodo release fine** (745148); datasets non-commercial only by inheriting from train.parquet are fine (745072). **How to apply:** DreaMS was the original "primary improvement bet" (design spec 2026-09-17) and the improvement map of 2026-10-08 discarded its similarity weights as NIST-trained. The quote does not say WHICH DreaMS checkpoint; my reading (unverified): the self-supervised base (trained on unlabeled public GeMS spectra) is clearly covered, a head fine-tuned on NIST20 would still fall under the NIST ban. Before any DreaMS work, get thread 745604 from the user and check what each released checkpoint was trained on.

**ANSWERED (host David Healey, ~2026-09-28, thread "CFM-ID 4 pretrained models (trained on METLIN) — eligible?"): CFM-ID 4 is FINE.** Verbatim: "CFM ID 4 is fine. It's published by a major lab in a major journal, so we'll proceed with the assumption that the authors had permission to distribute the weights." This REVERSES the earlier assumption (derived from the generic NIST/METLIN exclusion) that stock CFM-ID 4 was ineligible. The host's test here is "published openly by a reputable lab" (authors presumed to have distribution rights), not the training data's licence — a specific carve-out, so NIST-trained checkpoints (e.g. NIST ICEBERG) remain out unless asked individually. **How to apply:** stock CFM-ID 4 ESI models are usable for Channel 3 (in-silico fragmentation). ISDB in-silico libraries (CC BY 4.0, generated with CFM-ID 4) follow logically but were not named explicitly — cite this answer if used; earlier thread 741912 already called CFM-ID spectra of COCONUT structures compliant.


---

## project_casmi2026_submission_quota

---
name: project-casmi2026-submission-quota
description: CASMI 2026 Kaggle allows 5 submissions per day; user is open to submitting several variants (e.g. both FPNet models)
metadata:
  node_type: memory
  type: project
  originSessionId: 92e4fe65-c5cf-4f22-8f5a-9cd3f5d76bac
  modified: 2026-09-25T10:52:07.499Z
---

The competition allows **5 submissions per day** (user, 2026-09-25). The user suggested using spare slots to submit both FPNet variants (`all` and `no_enveda180`) instead of only the one picked by notebook 04 section 6.

**Why:** submissions are cheap, so a real LB number per variant is available at low cost.

**How to apply:** it's fine to plan more than one submission per day. Still ask before each push/submit ([[feedback-kaggle-actions-visibility]]). The pre-registered local rule ([[feedback-validate-proxy-before-deciding]]) decides first. When the local result is inconclusive (e.g. the two variants tie within the CI), the user wants a Kaggle submission of each as the tiebreaker, since the submission count isn't a constraint.


---

## project_casmi2026_top_solution

---
name: project-casmi2026-top-solution
description: "Architecture and what-didn't-work notes from the public rank-1 (MRR@25=0.339) CASMI 2026 solution write-up"
metadata: 
  node_type: memory
  type: project
  originSessionId: 05005148-1004-4655-a112-b327d33cf318
  modified: 2026-09-30T06:15:45.118Z
---

Public post-mortem from the rank-1 public-leaderboard solution (0.339 MRR@25), in `discussion/SOLUTIONS/discussion741745.txt`, notebooks alongside it. Relevant to [[project-casmi2026-overview]].

Pipeline: precursor mass/adduct filtering → candidate pool → 4 evidence channels → neural rerank → HistGBM ensemble → confidence gating → top-25.
1. **Exact spectral matching** (entropy + cosine similarity, reference peak matching) — strong for Class 1.
2. **Mass-shifted analog propagation** — biggest single improvement. Searches for reference spectra within a mass-shift window (candidates differing by ±CH2, ±OH, ±hexose etc.) and propagates structural evidence via `Sim(query, analog) × Tanimoto(fingerprint_candidate, fingerprint_analog)`. Targets Class 2.
3. **Chemical heuristics / "MetFrag-lite"** — neutral-loss matching, approximate bond-dissociation reasoning, substructure consistency; used as a candidate filter/prior, not a full solver.
4. **FPNet** — a 6-layer Transformer predicting 6,930 fingerprint bits from the spectrum; scored via vectorized dot-product against candidate fingerprints (fast because the query-only term is constant across candidates, so ranking reduces to a matmul).
Final rank: 31-feature HistGradientBoosting ensemble (4 seeds × 2 calibrated priors) + confidence gating.

**What did NOT work** (author's own ablations): (a) blind PubChem isomer expansion — too many synthetic decoys, hurt harder classes; curated NP databases (COCONUT 2.0, ChEBI, LipidMaps) outperformed raw PubChem for their pipeline. (b) overly wide precursor mass windows — a tight ±8.5 ppm window beat wider tolerances (more decoys, worse precision/recall).

Author's open problem: Class 3 (de novo) remains unsolved — no exact match, no useful analog. Directions they list as unexplored: substructure assembly, graph-based candidate generation, contrastive spectrum↔fingerprint learning, uncertainty-aware channel weighting.

**Why saved:** this is third-party prior art with concrete ablation results (what helped vs. hurt), useful to avoid re-deriving the same negative results (e.g. don't expect blind PubChem expansion or wide mass windows to help). **How to apply:** treat as a strong baseline reference architecture when designing our own retrieval+reranking pipeline, but verify claims independently — it's one competitor's self-reported numbers, not host-verified.

**Update (2026-09-21) — plateau evidence from later forum threads** (`discussion/SOLUTIONS/Six variants…`, self-reported, not host-verified): six variants around the public pipeline (settings forks, extra fingerprint seeds, derivative candidates ±O/±CH2/±hexose, two-ranker mix) all land at 0.323-0.337 vs the 0.006 seed noise; LB top is ~0.36. One team's per-query failure taxonomy on 250 held-out NPs under the class-2 condition: truth absent from pool 1.6% (+0.016 MRR headroom), truth ranked 2-25 40% (+0.274), ranked >25 2.4% — **ranking beats recall ~17:1**; the winning wrong candidate is usually an isomer with median Tanimoto 0.48 to the truth, and the truth already has ~90% of the winner's analog score. **How to apply:** put effort into isomer discrimination/ranking (fingerprint model quality, chemistry heuristics, calibration), not pool expansion or stronger analog propagation. Generative spectrum→SMILES: no one has shown a gain; a thread notes invalid SMILES and that rankers can't reach structures outside the pool (the Class 3 limit).

**Update (2026-09-23) — independent replication + 7 negative results + methodology traps** (same forum thread, `alex chilton` #70 and `starkhushi` #167, self-reported, not host-verified, but two separate pipelines land on matching numbers so the diagnosis looks robust, not a holdout artifact):

- **Oracle decomposition confirms same-formula isomer discrimination is ~all of the gap.** On 249 held-out NPs (class-2, truth's every spectrum removed from every library, library route asserted at exactly 0.0000 to prove no leak): shipped MRR@25 0.7315 → removing same-formula blockers 0.9869 → truth-at-rank-1 everywhere 1.0000. **Perfect same-formula separation alone = 95.1% of the total gap to a perfect score; recall + everything else combined = 0.013.** Of ~83 candidates in a typical window, ~66 share the truth's formula; in rank-2 cases specifically 40/42 blockers share the truth's exact formula and 69% have a different Murcko scaffold — mass/composition cannot separate these by construction.
- **Pool expansion confirmed dead**, independently: NPAtlas adds only 0.16% new structures (0 holdout truths gained); LOTUS is 97.5% already-contained (0 truths added).
- **Seven same-formula-separation features tried, all failed once measured marginally against the shipped ranker** (protocol: out-of-fold control must read exactly +0.0000, or the test is invalid): fragment channel/MetFrag-lite (+0.00367 shipped, but leave-one-out shows the whole channel is worth +0.0025 — free to delete); connectivity scoring (+0.0000, 0/10 splits positive); formula/sub-formula gate (+0.0000, fit half picked weight 0 in all 10 splits); collision-energy depth (80.3% pairwise separation on isomers but moves only 4/249 molecules); S-CNLF/base-neutral-loss (truth hits its own base loss 45.4% vs decoy 18.6%, but fails its own test 54.6% of the time); ICEBERG as a learned feature (+0.0015, only in the >100-candidate stratum); ring-cut infeasibility (passes a paired test on blocked pairs, 75.0%, p=0.023, but delivers -0.00178 marginally on 3/247 molecules). **Pattern: every feature shows a real, sometimes striking, separation on a selected cohort, then contributes ~nothing once it competes with the ranker's own probability — the ranker is already right on most of the pairs where the feature would help.** A second-party check (starkhushi) of the fragmentation channel specifically, isolated to the n=72 cases where truth is top-3-but-not-1st: random baseline 0.333, best variant 0.292, worst 0.181 — nothing clears chance, confirming "free to delete" from an independent angle.
- **DreaMS (best pretrained instrument tried) does not clear the bar either.** AUC 0.88 for same-molecule-vs-same-formula spectrum discrimination in general, but on the actual blocked pairs (measured spectra on both sides) the truth is closer than the blocker in only 20/42 — **below chance**; 51.9% on different-Murcko-scaffold pairs, 40.0% on near-twins. A structure encoder distilled from a frozen DreaMS teacher is capped by this ceiling.
- **Two measurement traps, worth checking before trusting any new discriminative feature:** (a) an AUC/separation rate measured on a *selected* subpopulation is not an MRR delta — the 80.3%-separation collision-energy feature above moved only 4 of 249 molecules; selection is what makes small effects look large. (b) a decoy control must differ from the real signal in *only* the property under test — a 37Cl-isotope-spacing detector scanned against a half-integer-mass-offset control showed 100x separation, then validated at only 8.5% precision against known structures, because the control (half-integer offsets) falls in the gaps between real peak clusters and structurally cannot fire either way — "the control could not fail" is itself a red flag to check for.
- **Fine-tuning FPNet on timsTOF reproduces the intrinsic-metric-vs-LB disconnect from a second team:** held-out np-examples hard-negative top-1 improved (0.459→0.491 merged, 0.433→0.464 single) but the leaderboard score *dropped* (0.337→0.328) — matches [[project-casmi2026-dataset-gotchas]]'s "timsTOF fine-tuning ≈ enveda-180 chemistry, not NP chemistry" note; offline top-1 is not a reliable proxy for this axis.
- **Validation methodology to reuse for our own channel work** (from `DancingLumberjack`, independently checked): (a) proving an InChIKey14 holdout is leak-free requires actually running the library search on the held-out set and checking it returns **zero** exact InChIKey14 self-matches (best cosine 0.000) — a random/ingest_lib split is not enough since np-examples' 250 structures have 55,599 spectra sitting in 8 other libraries. (b) CV holdouts have more spectra/molecule than the real test (theirs: 4.34-4.99 vs test's 3.03) — resample CV molecules down to the test's count distribution before trusting a feature's effect size; **a single resampled draw has ±0.011 noise, so average 5+ draws**, and capping k at a molecule's actual spectrum count drags the realized mean below the target (they aimed for 3.03, landed at 2.5) — always report the sampler's realized mean next to the target. (c) never mix a CV-delta→LB-delta translation fitted on full-count CV with a count-matched CV number — one team's mixed comparison under-predicted a real submission by 4x; measured consistently (full-count CV predicting a full-count-calibrated LB effect), the same feature's +0.006 predicted an LB move of +0.008, inside noise.

**How to apply (updated):** treat isomer/same-formula discrimination as ~the entire remaining gap for our Channel design — deprioritize pool growth, analog propagation strength, and simple neutral-loss/connectivity/formula-gate features (all independently shown to be inert once they compete with a trained ranker). Before adding any new discriminative feature, (1) measure it marginally against a ranker with an OOF control that must read +0.0000, not as a standalone AUC/separation rate; (2) build the decoy control so it differs from the signal in only the tested property; (3) if using DreaMS or a similar pretrained spectral encoder for reranking, expect a ceiling near or below chance on true same-formula-different-scaffold pairs, not the general-purpose AUC. Reuse the InChIKey14-zero-self-match check and the count-matched resampling (5+ draws, report realized mean) for any of our own holdout validation, per [[project-casmi2026-dataset-gotchas]].

**Update (2026-09-27) — "Lessons from ~30 submissions" (Udam Liyanage, 3rd on LB, self-reported):** (1) dedup candidate lists by the metric's tautomer key — measured on our shipped R1+R2 output (dummy test): 7/400 molecules, 9/10,000 slots duplicated -> negligible for us (~0.001 max), cheap fix to bundle later. (2) ~98% of in-list misses are same-formula isomers (agrees). (3) curated-DB **membership flags looked great on public holdouts and HURT the LB** (holdout molecules over-represented in curated DBs) -> do not build a "fame/membership prior" feature without an LB check; treat as likely negative. (4) derivative-generator "novel" simulations overstated reach ~3x; generated candidates haven't paid off on LB even gated -> supports deprioritizing Class 3. (5) noise: 1 test molecule ~0.0025 MRR, ranker seed ±0.007 -> don't chase < 0.005. (6) two proxies (public class-2 holdout vs timsTOF NP panel) disagree case by case; timsTOF panel better for NP-specific changes. (7) **CONTRADICTS #70/#395:** they say once the formula is right, structure-aware evidence ("in-silico fragmentation and similar") is where they found gains — the 3rd-place team, so the "Channel 3 / MetFrag is inert" conclusion is disputed, not settled; reopen as a candidate only with an LB check.

**Update (2026-09-30) — replies in the "Lessons" thread** (saved to `discussion/SOLUTIONS/Lessons from ~30 submissions where the MRR actually goes.txt`; author is now 5th): (a) **public LB ~130 molecules -> SE of the difference between two submissions ~0.016; offline gains < ~0.03 (full-list scale) are invisible on LB.** This questions our "LB = selector" policy: several of our LB decisions were ~0.014 deltas (~1 SE); our "0.005 band" was only rerun determinism, not sampling noise. (b) Isomer panel = truth + top few dozen wrong same-formula candidates ordered by the first-stage ranker; a change must hold on panels from several query sets (np-examples, gnps, riken, mona+msdial, massbank) AND on full lists. Tuning on the reporting panel inflated a gain 2.8x (+0.065 -> +0.023 held out). (c) Panel -> LB conversion: x share of isomer-limited molecules (~1/3) then discount overlap. (d) MetFrag-lite that helped (NeckBeard, held-out +0.023 panel, LB nothing): parsimony (2-bond cleavages x0.6, no 3-bond), linear intensity, 0.005 Da, H shifts -2..+3; hand-written bond propensities useless. (e) PubChem is net-positive only together with a ranker that handles same-formula decoys (full-PubChem expansion without it: 0.335 -> 0.205); PubChemLite CC0 adds ~386k structures beyond COCONUT. (f) M+1 isotope carbon count: +0.011 only, dropped. (g) tautomer-key dedup: 8% of their holdout had a tautomer copy of the truth under another PubChem key (matters once PubChem is in the pool).

**Update (2026-09-30) — hengck23 hint "train a SMILES -> MS/MS predictor too"** (`discussion/SOLUTIONS/trick train a smiles to MSMS predictor too.txt`, no numbers): a forward model (CFM-ID 4 host-approved; ICEBERG/GLACIER used by Özer) serves (1) reranking by predicted-vs-observed spectrum (forum #70: ICEBERG as ranker feature +0.0015; Özer's v17 with ICEBERG 0.366 vs v2 0.354, confounded), (2) **synthetic training data**: spectra for COCONUT/PubChem structures absent from train to widen FPNet's chemistry (reply: past winners generated ~1 TB). Risks: forward model trained on the same public libs (MIST lesson), not timsTOF; reverse model learns the simulator's biases; compute (CFM-ID ~s/molecule).

**Update (2026-09-28, same "Six variants" thread, re-read):** only new item: alex chilton (#224) reports "a little traction" with **MIST** (from the ICEBERG `frigid_pretrained_checkpoints`), "not a lot", no numbers; he is away 3 weeks. Nobody has explained how to break the ~0.34 plateau; "Lessons from ~30 submissions" (3rd place, structure-aware evidence claim) has no replies. Reminder: the published public pipeline scores 0.335 on the LB with its trained HistGBM ranker, above our shipped 0.317 (formula, our own trained ranker failed) -> how its ranker avoids the Class-1 damage is worth reading in `discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`.


---

## project_local_conda_cannot_resolve_win_virtual_package

---
name: project-local-conda-cannot-resolve-win-virtual-package
description: "This machine's base conda (24.11.3) fails to detect the __win virtual package, making ANY conda-forge win-64 package that declares `__win >=10` unsatisfiable via conda install — install the exact-version wheel via pip instead"
metadata:
  type: project
  originSessionId: enveda-casmi-2026-09-17
  modified: 2026-09-17T15:32:30.035Z
---

`conda install -c conda-forge <pkg>=<exact-version>` can fail with a confusing
`LibMambaUnsatisfiableError` bottoming out at `__win >=10, which conflicts with any
installable versions previously reported` — even when the target package and all its
declared dependencies genuinely exist and are correctly published for win-64. Verified
root cause (isolated via a `--dry-run` solve of the dependency alone, and by reading
conda's own `plugins/virtual_packages/windows.py`): this machine's conda **24.11.3**
does not detect the Windows OS version at all, so it reports the `__win` virtual package
as `__win=0=0` — any package requiring `__win >=10` is then unsatisfiable by construction,
regardless of whether it's actually installable. `CONDA_OVERRIDE_WIN` does not help — that
override was added to conda in a version newer than 24.11.3. `pkgs/main` already has
26.7.2 available; base has just never been upgraded.

**Why this matters:** this looks exactly like a broken/incompatible package (the error
message blames a specific dependency chain), so it's easy to burn a lot of time trying
channel overrides, fresh environments, classic vs. libmamba solvers, or concluding the
conda-forge build itself is broken (all of which were tried and failed here) before
realizing the actual variable is the *conda client itself*, not any package spec.

**How to apply:**
1. **Fast workaround (no risk to `base`):** for a package whose exact version must be
   pinned and that has a Windows wheel on PyPI, `pip install --only-binary=:all:
   <pkg>==<version>` inside the target env bypasses conda's solver (and this virtual
   package bug) entirely. Confirmed working for `rdkit==2026.3.3` (RDKit's own wheel
   bundles its own Boost, so the conda-only `libboost` dependency chain is irrelevant to
   the pip path) — CASMI's grader uses the same upstream RDKit release either way, so
   this is not a compromise on correctness, just a different install mechanism.
2. **Durable fix (not yet done, needs the user's OK since it touches shared `base`):**
   `conda update -n base -c defaults conda` to get a version that correctly detects
   Windows. Do this deliberately, on its own, not bundled with other conda work — and
   see [[feedback_never_run_concurrent_conda_operations]] regardless, since any `base`-
   level conda operation should never run concurrently with another conda process on
   this machine.
3. Before spending time on channel/solver/environment-freshness theories for a
   conda-forge Windows install failure on this machine, check `conda --version` and
   whether the failure bottoms out at `__win` first — it's a five-second check that would
   have saved real time here.


---

## reference_casmi2017_external_data

---
name: reference-casmi2017-external-data
description: Where the CASMI 2017 natural-product challenge data lives locally, its format quirks, and that 90.5% of its molecules are already in the train
metadata:
  type: reference
---

CASMI 2017 (natural products, Waters SYNAPT LC-ESI-QTOF) was downloaded on 2026-09-21 from `http://www.casmi-contest.org/2017/` into `data/external/casmi2017/` (folder added to `.gitignore`; `.gitignore` edit uncommitted). Files: MS/MS MGF zips for challenges 1-45 and 46-243 (unzipped, one MGF per challenge = ONE spectrum each, median 30 peaks), MS1 MGF for 1-45, `CASMI-solutions.csv` (243 rows: InChIKey, InChI, SMILES, PubChem CID), `Chal1to45Summary.csv` (collision energy, mode), and our derived `casmi2017_overlap_with_train.csv`.

**Format quirks:** `PEPMASS` is EMPTY in the MS/MS MGF of challenges 1-45 (present for 198 of 243, i.e. 46-243); for 1-45 the precursor is the base peak of the MS1 MGF (e.g. challenge-001: 273.0759). Adduct is NOT specified; organizers assumed [M+H]+/[M+Na]+/[M+NH4]+ (pos) and [M-H]-/[M+Cl]-/[M+FA-H]- (neg). Challenges 46-243 were acquired in MS^E (data-independent) mode; 46-131 negative, 132-243 positive. Use MGF not TSV (TSV intensities for 46-243 were wrong until 2017-07-09). 243 challenges but only 170 unique inchikey14 (some molecules measured twice) -> group by molecule.

**Key finding:** 220 of 243 (90.5%) of the CASMI 2017 molecules are already in our train by inchikey14 (192/198 of challenges 46-243, 28/45 of 1-45; mostly in riken, mona, gnps, pluskal_ms2, msdial); 96.7% are in COCONUT. Only 23 are not in train (13+4 from 1-45, 6 from 46-243). **CORRECTION after the PubChem check (2026-09-21): 242 of 243 are in PubChem, including the 4 that are in neither train nor COCONUT — so CASMI 2017 contains NO Class-3 molecules today** (the only one absent from PubChem, challenge-144, is in train and COCONUT). So it is NOT independent in chemistry, only in measurement (different lab/instrument). **How to use it:** (A) hold the CASMI structures out of training/reference and evaluate on the CASMI spectra = an externally measured novel-molecule test (~170 molecules); (B) leave them in the library = cross-instrument Class-1 test. Report separately. CASMI 2016 cat 2+3 (drugs/pesticides) and CASMI 2022 (raw LC-MS, needs .msp from organizers) deliberately not downloaded.


---

## reference_casmi2026_discussion_docs

---
name: reference-casmi2026-discussion-docs
description: Where CASMI 2026 competition discussion/EDA/solution material extracted from Kaggle lives in the repo
metadata: 
  node_type: memory
  type: reference
  originSessionId: 05005148-1004-4655-a112-b327d33cf318
  modified: 2026-09-18T09:33:56.133Z
---

The user exports Kaggle discussion threads and community notebooks into this repo under `discussion/` (added 2026-09-18) as plain `.txt` (thread text) and `.ipynb` (notebooks) files, named after the original Kaggle post title:

- `discussion/CLARIFICATIONS/` — host Q&A on rules (compute, external data/model licensing) — see [[project-casmi2026-rules-clarifications]].
- `discussion/DATASET/` — extra/alternative datasets shared by competitors (e.g. a 139K-spectrum harmonized MassBank reference library with precomputed fingerprints for retrieval baselines, a COCONUT Kaggle-dataset mirror) plus a host Q&A confirming part of the hidden test set is genuinely novel (not in any public DB, so pure retrieval has a ceiling).
- `discussion/EDA/` — two community EDA write-ups + one full `.ipynb` — see [[project-casmi2026-dataset-gotchas]] for the extracted findings.
- `discussion/SOLUTIONS/` — the public rank-1 solution write-up plus its notebooks (`0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`, `sota-0-339-casmi26-review-and-methodology.ipynb`) and an unrelated fast cosine-similarity baseline notebook (`enveda-casmi-2026-fast-spectral-cosine-baseline.ipynb`) — see [[project-casmi2026-top-solution]] for the extracted architecture.

Root-level `overview.txt` and `rules.txt` hold the official competition overview page and full legal rules text; `data/dataset.txt` holds the official data-page description (column definitions, novelty-class definitions, per-library spectra/structure counts). `data/raw/` holds the actual `train.parquet` (~2.9GB), `test.parquet` (dummy, see [[project-casmi2026-dataset-gotchas]]), and `sample_submission.csv`.

**How to apply:** when the user references "the discussion," "what competitors found," or asks about a specific dataset/solution nuance not covered by the memory summaries above, read the relevant `.txt`/`.ipynb` file directly from these folders rather than relying only on the condensed memory — the memory files capture the highlights, not everything.


---

## reference_casmi2026_github_remote

---
name: reference-casmi2026-github-remote
description: "Private GitHub backup of the CASMI repo, and that Claude's git push is blocked so the user pushes"
metadata:
  node_type: memory
  type: reference
  originSessionId: 7c2a9b54-2119-4232-94fd-52e1a2308c82
  modified: 2026-10-13T15:57:36.350Z
---

Private GitHub repository created by the user on 2026-10-12 as the project's backup: https://github.com/Alherma7/Enveda_CASMI (first created public by mistake, switched to private before anything was pushed; verified 404 without a session).

- It must stay PRIVATE: notebooks carry outputs with competition data, which the rules forbid sharing outside the team. Before any push, check visibility without a session (`curl -s -o /dev/null -w "%{http_code}" https://github.com/Alherma7/Enveda_CASMI` must give 404).
- Claude's `git push` was denied by the auto-mode classifier on 2026-10-12 (data exfiltration), same as `kaggle ... push` ([[feedback-kaggle-actions-visibility]]), so the user pushed in Git Bash. On 2026-10-13 the user asked explicitly ("haz commit y push") and `git push origin reach-channels` from Claude WORKED (2366037..9f4dd98). So: push only when the user asks, run the 404 visibility check FIRST (on 10-13 I ran it only after pushing; it was 404), and if the push is denied fall back to giving the user the command.
- Working branch is `reach-channels`; `master` is stale (2026-10-02); there is no `main`. Only code, docs and notebooks are in git: `data/`, `models/` and `*_stage/` are ignored (~40 GB) and are not backed up there.
- After each session with commits, remind the user to run `git push`.


---

## user_not_a_chemist

---
name: user-not-a-chemist
description: User is not a chemist and finds chemistry/domain-heavy business-context explanations hard to follow
metadata: 
  node_type: memory
  type: user
  originSessionId: 24ce6ba4-ad5f-44ab-8c34-02168537ca00
  modified: 2026-09-18T13:54:05.311Z
---

The user is working on [[project-casmi2026-overview]] (a Kaggle ML competition on molecule identification from mass spectra) but is **not a chemist**. They explicitly said understanding the business/domain context is hard for them when it's written in technical chemistry language (e.g. "structure elucidation," "in-silico fragmentation," "fingerprint prediction" used without explanation).

**Why:** direct feedback — "podría ser algo menos técnico? no soy químico y entender el negocio del problema me cuesta" (in response to a technical RESOURCES.md Track A writeup full of chemistry jargon).

**How to apply:** when explaining the domain/business side of this project (why the problem matters, what a technique does at a conceptual level), lead with plain-language analogies before or instead of chemistry jargon. Technical precision still belongs in project docs like `RESOURCES.md` (sourced references, per the structuring-ml-projects skill's citation discipline) — but any chat explanation, or a summary aimed at helping the user personally understand the "why," should be non-technical first. Don't assume they know cheminformatics vocabulary (SMILES, InChIKey, Tanimoto, etc.) without a plain-language gloss the first time it's used in a given explanation. This does not necessarily apply to the ML/modeling side, where the user may be more comfortable — it's specifically the chemistry/domain vocabulary that's the barrier.

