# E2 GPU cap raised to four — 20 September 2026

The latest user instruction authorizes full E2 supervision with **up to four simultaneous assistant GPUs** and 30-minute polling. Use ready validated work to fill the additional capacity. This supersedes older two-GPU limits below; all other agents’ jobs remain untouched and the cumulative GPU-hour budget is unchanged.

# Active E2 launch authorization — 20 September 2026

The user has resumed launches for experiment 1 (the first unfinished expansion experiment, E2) and requested monitoring until completion. Full E2 collection, fitting and evaluation are authorized after their per-stage validation gates. Maximum **two simultaneous assistant GPUs total**. Original cached first-seed measurements remain unchanged. E3–E5 are not included in this launch authorization. This supersedes the older pause/preflight-only paragraphs below for E2.

# Active override — 20 September 2026

The user authorizes dataset locking and bounded GPU preflights for every expansion fit. Maximum **two simultaneous assistant GPUs total**. Full generation, training and evaluation launches remain paused. Dependency-blocked evaluation checks may be deferred explicitly. Preserve all other agents’ jobs. This supersedes the older blanket launch pause for preflights only.

# Active launch pause and budget — 19 September 2026

The latest user instruction is **DO NOT LAUNCH ANY JOB**. No expansion job was submitted before this instruction. Continue code/script preparation only; do not submit training, generation, evaluation or GPU preflight jobs until the user resumes launches. Never repeat completed compatible experiments.

The user raised the project allowance to **120 GPU-hours remaining**. At the update this means 745.282909 GPU-hours approved, 625.282909 used, zero reserved. `turing_budget.json` remains authoritative. The budget does not override the launch pause; maximum assistant concurrency remains eight GPUs when launches resume.

# Active training-subset and evaluation policy — 19 September 2026

For the paper expansion, “training seeds” mean seeds selecting different fixed-size subsets from the eligible training pool. They do not mean resampling evaluation questions or merely reshuffling the same complete training cohort.

- Freeze the parent training pool, filtering/source-mixture rules, subset sizes and train/test boundary. Sample without replacement within each subset. Record selected IDs, selection seeds and pairwise overlap. Overlap between training subsets is allowed; overlap with evaluation is not.
- Keep the existing recipe, initialization RNG, minibatch-shuffle RNG, anchor RNG, optimizer settings and update budget fixed. Preserve deterministic per-record MSE token selection. Each architecture compared at a given subset seed must receive the same selected training examples.
- Keep the same existing 128 evaluation prompts per workload across all subset seeds and methods. Keep the evaluation token-sampling contract fixed within each temperature. Dataset membership, training randomness and output sampling must have separately named seeds in manifests.
- Add one fresh shared confirmation cohort after freezing the recipe and comparison protocol. Freeze its selection rule and IDs before inspecting its outputs; exclude all training records and previously used evaluation/selection prompts. Use the same confirmation questions across compared subset seeds and methods. Its final size, method/temperature coverage and cost must be recorded in the expansion plan before release; do not hide additional evaluations inside existing counts.
- Use the original cohort for continuity and label its repeated use during recipe selection honestly. Do not tune against the confirmation cohort, select the best seed, discard unfavorable results or repeatedly resample questions until a preferred result appears. If a genuine defect requires a change after confirmation is inspected, preserve the outputs and disclose the change rather than continuing to call that cohort untouched.
- Report each subset's result and mean/sample standard deviation, with prompt-level uncertainty identified separately. Repeated measurements of the same 128 questions are not 384 independent test questions. Training-subset variability is not a measurement of all initialization or optimizer variability.
- Audit cache coverage before fitting. If the training pool contains only N eligible examples, choosing all N with different seeds does not create different subsets. Reuse matching cached rollouts/features; inventory and budget any missing records before collection. Do not reduce training size or sample with replacement silently.
- Reuse completed evaluations and controls only after matching their saved checkpoint, prompt, temperature, cap, backend, hardware and timing contract. Treat reported completion and independently verified artifacts as distinct statuses.

These are experimental-design commitments, not a promise of acceptance or a claim that ICLR mandates a particular seed count. They do not override the latest budget or launch pause above. The canonical expansion tracker is `expanion_plan.md`.

# Active evaluation output cap and long-context exception — 19 September 2026

Standard evaluations use a maximum of **2,048 new response tokens**, including KiCad, greedy and sampled decoding, and AR/native/adapted methods. Natural EOS stopping remains enabled. The separate **Table 1 long-generation evaluation uses vLLM at 8,192 and 16,384 maximum output tokens, one existing canonical seed/checkpoint, and the same 128 prompts per workload**. These are output caps, not forced lengths or input-context sizes. Preserve historical artifacts with their actual caps; reuse controls only when the full contract matches. Training-rollout caps and existing training caches are unchanged. See `expanion_plan.md`, Section 8, for the E5 protocol. No launch is implied by this planning update.

# Job ownership — explicit user instruction, 14 September 2026

Never stop, cancel, suspend or requeue a job this agent did not launch without explicit user permission for that action. Sharing the same user account, group account, project or GPU budget does not imply ownership. Verify launch provenance before stopping any job; if ownership is uncertain, leave it running.

# Active GPU policy — 2026-09-12

User authorizes up to **8 simultaneous GPUs total across assistant-launched work**, repo-wide. This supersedes older2/4GPU instructions below; independent user jobs are excluded. Scheduler availability may be lower. Current work is GSM8K Transformers AR/native only on node09.

# Speculative-Decoding Research Operating Policy

Effective date: 2026-09-04

## Scope and isolation

- This policy applies only to the independent speculative-decoding research
  stream rooted at `spec_decode`.
- Do not inspect, reuse, modify, or rely on unrelated remote project folders
  unless the user explicitly requests it. The only current exception is the
  read-only reuse check of `/home/yashas.kotre/opsd/.venv`.

## Authoritative working locations

- Master/login-node control root: `/home/yashas.kotre/spec_decode`.
- node12 node-local temporary root: `/tmp/yashas.kotre/spec_decode`.
- Both the user-owned temporary parent and the project directory must have
  Unix mode `700`, so other users cannot list, read, write, or delete their
  contents through those directories.

## Placement rules

- User update, 2026-09-05: expose all experiment source files in the local
  repository/IDE. Preserve Python files, shell scripts, resolved configurations,
  and source manifests under local `experiments/`, with a complete file index.
  This explicit source-preservation request does not move runtime datasets,
  model checkpoints, feature tensors, or caches out of node12 scratch and does
  not authorize a working copy on the Turing master node.

- Default location for model checkpoints, base-model caches, LoRA adapters,
  datasets, environments/caches, source code, run configurations, logs,
  metrics, and intermediate outputs is node12 local temporary scratch.
- Do not download or copy model checkpoints or LoRA adapters into the home
  directory unless the user explicitly authorizes it.
- Do not persist code, logs, or other run artifacts in home by default.
- The master-node root is for minimal control metadata only (for example, this
  policy and explicitly approved preservation manifests), not a working copy.
- `/home/yashas.kotre/opsd/.venv` is an explicitly authorized read-only
  dependency exception: its interpreter and installed packages may be used,
  but this research stream must not modify that environment or place its own
  artifacts in `opsd`.
- At the end of a particular run or experiment, preserve only artifacts the
  user selects explicitly into home. Node-local temporary storage is
  disposable and must be treated as such.
- Temporary local wheelhouse staging is allowed only when the user explicitly
  requests it because Turing is unreachable. It is for transfer-ready package
  wheels only, never model weights, run artifacts, or a local runtime.
- Temporary local model staging is also allowed only when the user explicitly
  requests it because Turing is unreachable. It is limited to the matched
  DFlash baseline target and draft checkpoints and will be transferred only
  when the user later directs it.
- For the DFlash baseline, use the closest available compatible runtime when
  an upstream installation pin is unavailable. Record the selected versions
  and the deviation before the eventual GPU preflight; do not describe that
  stack as an exact paper reproduction.

## Execution and bookkeeping

- Current user policy, recorded 2026-09-07: at most **4 GPUs total across all
  simultaneous jobs and activities launched by this assistant**, including
  pending reservations, training, inference, evaluation, feature capture and
  validation. This is not a per-job allowance. The user explicitly revoked
  the temporary two-GPU override and restored the earlier four-GPU cap.
- Historical policy: the temporary two-GPU override recorded 2026-09-05 is
  superseded by that explicit revocation; it must not constrain new jobs.
- Run GPU work through Slurm on node12, respecting this active four-GPU
  concurrency limit and GPU budget process in `usage_guide.md`. Check assistant-launched
  allocations before submission and constrain job dependencies so
  queued jobs cannot subsequently exceed the total cap.
- Scope clarification, 2026-09-05: independently user-launched jobs do not
  count toward this cap. Track assistant submissions by recorded Slurm job IDs
  and reservations, including pending jobs; do not use account-wide GPU totals
  as the policy gate or cancel user jobs to enforce this cap. Historical
  submitted scripts remain immutable; future submission code must use this
  clarified scope.
- Before creating a new artifact, update local `directory_structure.md` to
  describe it. Keep the document synchronized with both master and node12
  project layouts as folders/files are created or removed.
- Each run must have a unique scratch run directory, immutable submitted
  script/configuration, Slurm job ID, and durable state record. No unrelated
  remote paths are used for experiment discovery.

## Deferred SGLang note

- The scratch SGLang CUDA-core environment is retained for later serving work.
  Its current upstream wheel metadata pins `llguidance>=0.7.11,<0.8.0`, while
  that pinned line is unavailable from the package index at setup time. This
  does not affect the canonical DFlash Transformers baseline, which uses the
  approved read-only opsd environment. Do not treat SGLang as validated until
  its full dependency contract is resolved; do not let this deferred feature
  block the independent Transformers baseline.

## Experiment boundaries and artifact organization

- After an experiment has produced any artifact, every subsequent experiment
  must start in a new, separately named run directory. Never overwrite or
  silently repurpose an artifact-producing run directory.
- Closely related follow-ups may be organized as clearly named subdirectories
  of a shared experiment family and may use an explicit shared `common/`
  directory for immutable common inputs. Each child still has its own code,
  resolved configuration, state, logs, outputs, and identity.
- If a proposed method or code change has not yet been submitted or produced
  artifacts, it may be edited in place in its planned run directory. Once any
  artifact exists, the directory becomes immutable except for state/log
  updates needed to document that run.
- Use descriptive, timestamped directory names and preserve a clear lineage
  from parent/family to child experiment. Do not place unclassified files at
  the project root.

## Local experiment log requirement

- User update, 2026-09-05: never create separate preflight Markdown logs in
  `experiment_logs/`. Conduct required validation and retain reproducibility
  evidence as machine-readable artifacts within the scratch experiment family.
- The planned 4B-to-8B transfer sweep is one experiment with naive and mapped
  pipelines and named ablation children; write one substantive report for it.
- Maintain one separate local Markdown log for every successful, substantive
  experiment, under `/home/yashas/spec_decode/experiment_logs/`.
- A log must cover the core method/hypothesis, training or inference loop,
  exact remote run path, code/configuration identity, Slurm job ID(s), key
  results/metrics, artifact locations, GPU usage, and disposition (preserved,
  temporary, or follow-up). Keep logs concise and limited to successful,
  substantive experiment records.
- Logs must never combine distinct experiments. A related follow-up receives
  its own log and links to the parent log.


### Authorized node migration — 2026-09-08

User authorized moving the current experiment to a different node with the same GPU. Node07 is selected for identical L40S hardware. Its authorized project root is `/tmp/yashas.kotre/spec_decode`; all unrelated directories remain out of scope except the existing read-only opsd environment. Transfer selected dependencies/checkpoints only, retain node12 originals, verify hashes and actual GPU model, and keep the aggregate four-GPU assistant cap across both nodes. Cancel old queued probes before replacements. Fresh timing controls on node07 avoid mixing node-level performance.


2026-09-08 evaluation migration: existing user authorization to move to another node with the same GPUs applies to node06, `/tmp/yashas.kotre/spec_decode`. Node07 became GPU-contended mid-evaluation. Preserve node07 outputs; use fresh node06 timing controls and an aggregate four-GPU allocation. No unrelated paths or user jobs may be touched.


## Scientific report standard (user instruction, 2026-09-08)

Each study report must describe the final experiment concisely enough to reproduce in spirit: model/data revisions and exact prompt contract, split selection, rollout caps and persistence, trainable/frozen parameterization, exact loss and reduction, optimizer/batching/precision/seeds/checkpoint rule, inference/timing protocol, complete valid results and available acceptance/cost metrics. Keep debug/fix/re-evaluation chronology and invalidated measurements out of experiment_logs. Preserve raw outputs and operational/validation provenance separately. Retain scientifically relevant limitations, shared-control identities, and missing-metric disclosures. Group related source files and result tables in canonical study collections and keep directory_structure.md/FILES.txt synchronized.

## LoRA deployment target rule — user instruction 2026-09-08
For LoRA experiments, every generation, capture, AR control and speculative evaluation uses the selected target LoRA active. Never substitute or add an unadapted base-target comparison. Hold that adapted target fixed while comparing original drafter and mapped/adapted drafter. Target task-quality imperfections do not block this inference-optimization comparison. Complete the requested training/evaluation and substantive report.

## GPU identity policy — user instruction, 2026-09-10

Comparisons may use different physical NVIDIA L40S cards. Do not require identical GPU UUIDs or repeat otherwise valid measurements solely because the physical card differs. Preserve hardware metadata and the declared GPU type. The aggregate assistant cap remains four GPUs.

## Rollout generation backend — user instruction, 2026-09-15

Always use vLLM for rollout generation. Standalone evaluation remains Transformers; concurrent serving uses vLLM. This supersedes the final Phase 2 package's Transformers generation choice.

## Baseline reuse — explicit user instruction, 2026-09-15

Never rerun native or AR baselines when compatible saved results already exist. Reuse saved tokens for correctness checks and saved timing for baseline comparisons. Do not launch fresh native controls merely to occupy spare GPUs.
