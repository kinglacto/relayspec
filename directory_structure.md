# spec_decode — end-to-end research directory and artifact map

Audited through 24 September 2026 after completion of E2 and the T1/T2/T4 matched-domain controls. This document maps the local workspace and distinguishes local evidence from remote tensor storage. It is a navigation catalogue, not a replacement for training recipes, scientific reports or live Slurm queries. The concise current handoff is [context.md](context.md).

Repository cleanup and preservation: [audit summary](maintenance/repository_cleanup_20260918/README.md), [experiment coverage](maintenance/repository_cleanup_20260918/coverage.md). That audit records exact removals, source recovery and remote storage checks; it does not infer scientific completeness from filenames.

Scratch cleanup on 21 September: [dependency audit and exact removals](maintenance/cache_cleanup_20260921/README.md). The old LoRA MSE50/MSE100 `paired/{math,nanocoder,kicad}/*.pt` caches on nodes08/09 were removed (1.194 TiB). Token sequences, fitted checkpoints, results, and E2–E5 dependencies remain. Historical directory listings below do not imply that these deleted tensors still exist.

Scratch cleanup on 23 September: [allowlist, inventories, and exact receipts](maintenance/cache_cleanup_20260923/README.md). Seven regenerated E2/T1 matched-domain `features/` directories were removed (2,341,650,653,184 bytes; 240,826 files). Their rollout siblings, fitted artifacts, results, E3 caches, and E4 tokenizer-bridge dependencies remain. Historical directory listings below do not imply that these deleted feature tensors still exist.

## Start here

ICLR 2027 rebuttal (from 6 November 2026): reviews are in [iclr_review.md](iclr_review.md); every reviewer weakness and question is tracked to an answer and its evidence in [rebuttal/tracker.md](rebuttal/tracker.md). New rebuttal runs and drafts live under `rebuttal/`: [plan.md](rebuttal/plan.md) (priced experiment plan), `rebuttal/evidence_inventory.md`, `rebuttal/a1_fusion_spectra/` (A1), `rebuttal/runs/e2a_fresh_transfer_20261106/` (E2a fresh cohorts, evaluation wrapper, jobs, audit, aggregation) `rebuttal/runs/node_stage_20261106/` (node re-staging: hash-verified model download and evaluator code bundle), and one folder per further rebuttal package under `rebuttal/runs/` (e2b, e3 with `specbench/`, l1, l45, t1_objectives, e4, e9, l6, l7, l9, e7; each README holds the pre-registration and amendments). Logs: `experiment_logs/2026-11-07_*.md`. On Turing: `~/spec_decode/rebuttal/` (bundle, jobs, logs); node project root `/tmp/yashas.kotre/spec_decode` on node08.

Paper expansion preparation: [expanion_plan.md](expanion_plan.md) and [code/scripts](experiments/paper_expansion_20260919/README.md). **E2 is complete; revised E3 passed its bounded gate but its full scientific run is unlaunched; E4–E5 remain unlaunched.** Dataset selections, fit/export audits and required timing groups are complete. [timing_matrix.json](experiments/paper_expansion_20260919/timing_matrix.json) is the execution schedule; cached first-seed table values remain single-pass where declared. [render_timing_scripts.py](experiments/paper_expansion_20260919/render_timing_scripts.py) prepares scripts; [aggregate_timing.py](experiments/paper_expansion_20260919/aggregate_timing.py) shares one native reference across training subsets; [import_timing_history.py](experiments/paper_expansion_20260919/import_timing_history.py) imports only explicitly audited historical measurements. Completed expansion results, recipes and per-pass measurements are maintained in [expansion_results.md](expansion_results.md), [the E2 experiment log](experiment_logs/2026-09-21_expansion_e2.md), and `experiments/paper_expansion_20260919/results/completed_pass_metrics.csv`. Result-sync utilities refresh these documents using `validation/ops/update_expansion_reports.py`. `validation/ops/summarize_cross_checkpoints.py` verifies complete cross-transfer timing groups and matched three-checkpoint comparisons. T1 historical greedy native/original measurements are independently reconciled by `validation/ops/import_T1_history.py`; per-workload source manifests and imported results remain under the expansion `validation/` and `results/` directories. `validation/cross_historical_timer_audit.json` records the legacy T2/T4 GPU-input-copy timing distinction requiring explicit qualification. T4 alignment coverage is checked by `validation/ops/audit_t4_cache_coverage.py`; `validation/ops/release_t4_cached_capture.py` preserves collection provenance for the reviewed cache-backed wrapper.

Matched-domain T1 cross-transfer code and evidence are under [experiments/dflash_matched_domain_20260922](experiments/dflash_matched_domain_20260922/README.md). It freezes three 16,384-example fitting cohorts and fixed 4/128/128 warmup/development/confirmation splits for CodeAlpaca-to-CodeAlpaca and UltraFeedback-to-UltraFeedback controls. `setup/data_contract.json` pins source revisions, hashes, prompt contracts, limits and counts. `results/robustness_summary.json` contains the complete three-checkpoint, three-pass metrics; `validation/repeat_fit_preflight_audit.json` and `validation/repeat_evaluation_preflight_audit.json` retain the feature/fit/output gates. The readable final result is [matched_domain_robustness.md](matched_domain_robustness.md), with the scientific log at [2026-09-23_dflash_matched_domain_robustness.md](experiment_logs/2026-09-23_dflash_matched_domain_robustness.md). Generated prompt manifests and raw timing JSON are ignored locally where documented; trained exports and large feature caches remain on Turing scratch.

The completed T2/T4 extension is under [experiments/dflash_matched_domain_t2_t4_20260923](experiments/dflash_matched_domain_t2_t4_20260923/README.md). It reuses the released prompt manifests while generating fresh target-specific rollouts and paired features for T2/T4 Chat and Code. Its collection, alignment, fit and evaluation gates passed; `fit_eval_plan.json` records four complete fits, twelve mapped timing passes and six controls. Aggregate metrics are in `results/summary.json`, with the scientific log at [2026-09-24_dflash_matched_domain_t2_t4.md](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md).

The revised E3 baseline is under [experiments/dflash_matched_domain_closed_form_20260924](experiments/dflash_matched_domain_closed_form_20260924/README.md). It implements deterministic record-balanced weighted least squares for the **same-domain** T1/T2/T4 CodeAlpaca and Chat cohorts. `regression.py` forms FP64 sufficient statistics and exports five maps folded into the frozen fusion; `diagnose.py` measures the feature and omitted frozen-fusion/RMSNorm context terms; `evaluate.py` uses the canonical Transformers BF16 speculative path; `recapture_t1.py` can only recapture deleted T1 features from retained rollouts and has no generation path. `build_manifest.py`, `audit_preflight.py`, `test_cpu.py`, `cases.json`, `execution_policy.json`, `render_jobs.py`, and `submit_preflights.sh` pin the data, dimensions, numerical checks and Slurm graph. `validation/preflight_release.json` records passing CPU tests, six solver/export checks, six objective diagnostics, six eight-prompt decode checks, manual review of all 48 bounded outputs and zero unresolved discrepancies. Full recapture, solves and evaluations remain disabled.

| Research area | Results / interpretation | Code and raw evidence | Paper |
|---|---|---|---|
| Phase 1: target-LoRA adaptation | [phase1_results.md](phase1_results.md), [phase1_probe.md](phase1_probe.md), [wmech.md](wmech.md), [interp.md](interp.md) | `experiments/dflash_auf32_20260912/`, `dflash_transformers_20260912/`, `dflash_fivew_probes_20260912/`; historical per-study directories below | [papers/phase1.pdf](papers/phase1.pdf), source `paper/main.tex` |
| Phase 2: cross-size/family transfer | [phase2.md](phase2.md) plan, [phase2_results.md](phase2_results.md), [phase2_probe.md](phase2_probe.md) | `experiments/dflash_phase2_20260913/`, `dflash_mse25_20260914/`, `dflash_phase2_final_20260915/`, `dflash_phase2_optimized_20260915/` | [papers/phase2.pdf](papers/phase2.pdf), source `paper/phase2/main.tex` |
| T1 matched-domain robustness | [matched_domain_robustness.md](matched_domain_robustness.md), [scientific log](experiment_logs/2026-09-23_dflash_matched_domain_robustness.md) | `experiments/dflash_matched_domain_20260922/`; six fits and 18 mapped timing passes; T1 only | Complete post-E2 evidence; T2/T4 are reported separately below |
| T2/T4 matched-domain controls | [scientific log](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md), [machine summary](experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json) | `experiments/dflash_matched_domain_t2_t4_20260923/`; four fits, 12 mapped timing passes, six controls | Complete post-E2 evidence |
| Original 8B → 4B-drafter study | [experiment_logs/dflash_cross_size.md](experiment_logs/dflash_cross_size.md) | `experiments/dflash_cross_size/` consolidated entry points and results; dated baseline, rollout and ablation directories retain backing assets | Historical cross-size evidence; distinguish from later Phase 2 recipes |
| MLP and EAGLE extensions | [new_phase1.md](new_phase1.md), [new_phase2.md](new_phase2.md) | `experiments/phase1_extensions_20260916/`, `experiments/dflash_extensions_20260916/` | `paper/extensions_new.tex`, `paper/phase2/extensions_new.tex` |
| Later EAGLE AUF rerun | [eagle_auf_results.md](eagle_auf_results.md) | `experiments/phase1_eagle_auf_20260916/` | Use this separate AUF evidence; earlier EAGLE MSE rows are a different recipe |
| Small-data scaling | [small_scaling.md](small_scaling.md) | `experiments/dflash_small_scaling_20260916/` — 20 fits, 35 completed cohorts, sizes 16/128/512/1024/2048; older larger-size studies remain separate | Do not assume later tables automatically entered an already-built PDF |
| KiCad task-quality and precision checks | `experiments/kicad_erc_accuracy_20260918/`; recent precision artifacts detailed below | Existing BF16 128-prompt outputs; fresh FP32 full128 outputs on node08/node09 | Recent diagnostics are not automatically incorporated into the papers |
| Stopped/partial probes | [incomplete.md](incomplete.md) | `experiments/dflash_fivew_probes_20260912/`, `paper/data/stopped/` | Deliberately separate from complete benchmark evidence; no permission to resume |

## Recent expansion packages

### `experiments/paper_expansion_20260919/`

- `README.md`: package entry point and execution/evidence map.
- `matrix.json` and `timing_matrix.json`: frozen scientific cohorts and timing
  schedule.
- `manifests/`: selected training IDs and portable feature bindings.
- `validation/`: release gates, source hashes, historical imports, launch
  receipts, timer-boundary audits, and aggregation checks.
- `fits/`: completed E2 fitting summaries and exported checkpoint metadata.
- `evaluations/`: immutable per-cohort Transformers result JSON.
- `results/completed_pass_metrics.csv`: normalized completed-pass inventory.
- `validation/ops/update_expansion_reports.py`: synchronizes machine results
  into the human reports.

### `experiments/dflash_matched_domain_20260922/`

- `setup/data_contract.json`: dataset revisions, prompt construction, caps,
  counts, hashes, and fixed split contract.
- `manifests/T1_matched_{codealpaca,chat}*.json`: three 16,384-example fitting
  subsets per domain.
- `prepare_datasets.py`, `download_sources.py`: source acquisition and disjoint
  prompt preparation.
- `run_collection.py`, `run_seed_extension.py`: rollout generation and paired
  feature collection.
- `build_fit_manifest.py`, `build_repeat_fit_manifests.py`: exact feature/input
  binding for the canonical T1 MSE trainer.
- `evaluate_matched.py`: fixed-cohort Transformers evaluation.
- `render_*_jobs.py` and `jobs/*.sbatch`: generated collection, fitting,
  validation, and three-pass evaluation jobs.
- `validation/repeat_fit_preflight_audit.json` and
  `validation/repeat_evaluation_preflight_audit.json`: final fit/evaluation
  release evidence.
- `results/robustness_summary.json`: authoritative six-checkpoint aggregate and
  individual timing passes.
- `summarize_robustness.py`: deterministic result aggregation.
- `launch_receipt.json`: scheduler submission and completion provenance.

### `experiments/dflash_matched_domain_t2_t4_20260923/`

- `run_pair_collection.py`: target-specific vLLM rollout generation and paired
  Transformers feature capture for T2/T4 Chat and Code.
- `audit_preflight.py`, `release_preflight.py`: machine and manual release
  gates covering all four pair/domain paths.
- `render_jobs.py`, `jobs/*.sbatch`: reproducible wave-1/wave-2 generation and
  dependency-queued capture jobs.
- `build_fit_manifest.py`, `fit_matched.py`: complete-cache binding and the
  unchanged canonical five-map MSE fitting loop.
- `evaluate_matched.py`: Transformers mapped/AR/native evaluation on the fixed
  Chat/Code heldouts, including the T4 tokenizer bridge.
- `audit_fit_eval_preflight.py`, `release_fit_eval_preflight.py`: separate
  machine and manual gates for follow-on fitting/evaluation.
- `render_fit_eval_jobs.py`, `fit_eval_jobs/*.sbatch`: submitted preflight,
  four full fit, twelve mapped-pass and six control jobs.
- `validation/*.json`: collection/alignment and fit/evaluation machine audits,
  manual-review releases and exact dataset/model contracts.
- `fit_eval_plan.json`: complete scheduler inventory through jobs 36844.
- `results/summary.json`: fit times, per-pass timing, acceptance, controls and
  validation qualifications.
- `launch_receipt.json`: initial collection job IDs and preflight provenance.

### `node_inventory/storage_audit_20260923/`

- `storage_audit_node{08,09}.sbatch` and `node{08,09}.out`: dated project and
  filesystem-size snapshots.
- `dependency_audit_node{08,09}.sbatch` and `dep_audit_node{08,09}.out`:
  feature-cache dependency classification.
- `payload_audit_node{08,09}.sbatch` and `payload_audit_node{08,09}.out`:
  checkpoint/payload inventory used to distinguish removable tensors from
  reproducibility artifacts.

## Evidence flow and measurement conventions

1. Model/adapter selection and download provenance live in `model_staging/`, study `setup/`, manifests and pinned upstream directories.
2. Study setup defines the exact dataset, prompt IDs, train/eval split and chat template. Saved rollouts and paired features are reused by later studies; their presence does not imply a new generation run.
3. Training entry points consume those caches and write factors/maps, summaries and exports. Exported folded fusion weights are distinct from optimizer-state checkpoints.
4. Standalone Transformer evaluations write per-request token IDs, finish reasons, elapsed seconds and acceptance lengths. Concurrent vLLM measurements use separate serving code/configurations and must not be pooled with standalone timing.
5. Collectors/report scripts aggregate raw measurements into JSON/CSV/Markdown; paper builders consume those exports and generate TeX/figures/PDFs. File existence alone is not proof of a completed cohort or current PDF coverage.

TPS has two conventions in this repository: mean of per-request token/s and pooled `sum(output tokens)/sum(request seconds)`. Speedup must use the same convention and matched cohort for numerator/denominator. Acceptance lengths pool verifier-step emissions including the bonus token where recorded by the upstream generator. Exact trajectory agreement means the complete token-ID lists match, including their lengths; positional agreement percentages are a different statistic.

## Recent KiCad FP32/BF16 and ERC artifacts

All precision comparisons use the canonical 128 KiCad prompts, 8,192 maximum output tokens, greedy/nonthinking Transformers+SDPA and the active KiCad LoRA target. The same trained AUF export is loaded in either dtype; FP32 is an inference diagnostic, not new FP32 training. Target LoRA merging also occurs in the selected dtype.

- Target: Qwen3-4B plus `AbijahKaj/qwen3-4b-kicad-netlist`; target adapter directory `experiments/dflash_kicad_mechanism_20260908/adapter/`.
- Trained mapper: `experiments/dflash_auf32_20260912/modules/kicad_maps_full/maps_full/final.pt`; provenance in its `summary.json` and `experiments/dflash_transformers_20260912/assets/manifest.json`.
- Inference asset: `experiments/dflash_transformers_20260912/assets/kicad_maps_full.safetensors` (remote node08/node09 copies rehashed during this audit), SHA-256 `34c59fe19da4385b365e6e6b66466c3328b7eccda27cff0fb392b5681dd372a4`.
- Recipe: five independent full maps, 32,768,000 trainable parameters; AUF, 4,096 examples, 32 anchors/example, one epoch / 512 updates, LR 1e-4, seed 42, final checkpoint. This is distinct from fusion-r56.

| Evidence | Exact project-relative location | Availability / meaning |
|---|---|---|
| BF16 AR/native raw outputs | `experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_rerun_baselines_part0.json` through `part7.json` | Local complete 128-prompt cohort |
| BF16 AUF raw outputs | `experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_rerun_architectures_part0.json` through `part7.json`, method `maps_full` | Local complete cohort; other methods in these files are separate ablations |
| FP32 full cohort | `experiments/dflash_transformers_20260912/measurements/kicad_float32_full_fp32_full128_8k_part0.json` through `part7.json` | Local copies hash-verified against remote parts 0–3 on node08, 4–7 on node09. Each has 16 AR, native and maps_full records with `complete=true`; jobs 35168–35175 |
| Full FP32 launch | `experiments/dflash_transformers_20260912/setup/run_fp32_full128_8k.sh` | Local and staged script; `benchmark.py` and `run.sh` implement the actual evaluation |
| One-prompt FP32 checks | `measurements/kicad_float32_full_fp32_agreement8k_part0.json`, `kicad_float32_full_fp32_auf_agreement8k_part0.json` under the same study | Local copies verified against node09; jobs 35156 and 35165. Not the full128 cohort |
| Stopping-output check | `measurements/kicad_float32_full_fp32_stop_preflight8k_part0.json` | Local copy verified against node08; job 35166. Technical validation, not an additional benchmark cohort |
| BF16 cap2048 comparison | `measurements/kicad_bfloat16_full_auf_cap2048_part0.json` through `part3.json`; corresponding `native_cap2048` files | Local complete 128-prompt results; do not combine with 8192-cap timings |
| Cancelled long-cap work | `setup/kicad_longcontext32*.json`, `setup/kicad_longcontext32.md`, remote `measurements/kicad_bfloat16_full_longcontext32_preflight_part0.json` | Historical 32K attempt; job 35149 cancelled, full follow-on never launched. Filename “32” does not imply 32 evaluated prompts. Latest cap is 8192 |
| ERC scorer | `experiments/kicad_erc_accuracy_20260918/score.py` | Uses publisher validator on saved outputs; inspect CLI cohort/cap assumptions before reuse |
| Publisher ERC implementation | `experiments/kicad_erc_accuracy_20260918/upstream/erc_validator.py` | Pinned publisher validator; our 128-prompt greedy generation protocol is not the publisher's sampled 10-prompt evaluation protocol |
| ERC result | `experiments/kicad_erc_accuracy_20260918/results/erc8192.json` | Existing BF16 answers scored for AR/native/AUF; ERC validity is not exact token agreement or a full circuit-function proof |

Latest verified full-cohort comparison, using pooled TPS and its ratios (BF16 is not FP16):

| Precision | Method | Pooled TPS | Mean acceptance | TPS / AR TPS | TPS / native TPS | Full token agreement with same-precision AR |
|---|---|---:|---:|---:|---:|---:|
| BF16 | AR | 38.3184 | 1.0000 | 1.0000 | 0.2331 | 128/128, reference |
| BF16 | Native DFlash | 164.3630 | 5.9912 | 4.2894 | 1.0000 | 10/128 |
| BF16 | Five-map AUF | 308.1137 | 11.2587 | 8.0409 | 1.8746 | 10/128 |
| FP32 | AR | 22.6200 | 1.0000 | 1.0000 | 0.2349 | 128/128, reference |
| FP32 | Native DFlash | 96.3119 | 5.8674 | 4.2578 | 1.0000 | 128/128 |
| FP32 | Five-map AUF | 179.8690 | 11.1088 | 7.9518 | 1.8676 | 128/128 |

Native and AUF match one another on 128/128 trajectories in each precision. FP32's three methods each emit 620,332 total tokens; BF16 AR emits 635,506 and BF16 speculative methods 645,138. Ratios above are throughput ratios; BF16 AR/speculative outputs differ, so those ratios are not identical-output latency comparisons. FP32 agreement holds for this tested cohort and does not prove agreement for arbitrary future inputs.

## Storage locations and audit boundaries

- Local workspace: `/home/yashas/spec_decode`. A local source, manifest or summary does not mean every referenced tensor shard is present locally.
- Turing runtime project root: `/tmp/yashas.kotre/spec_decode` on each compute node.
- Controller-visible node storage: `/scratch/node08/yashas.kotre/spec_decode` and `/scratch/node09/yashas.kotre/spec_decode`. The latest full FP32 outputs and mapper hashes were checked there on 18 September.
- The read-only 23 September storage audit is in `node_inventory/storage_audit_20260923/`. At that snapshot, node08 used **5.459 TB** for RelaySpec with **9.410 TB free** on its filesystem; node09 used **5.109 TB** with **10.025 TB free**. Combined project usage was **10.568 TB**. These are dated snapshots, not live quota guarantees.
- Revised E3 is same-domain only and does not consume the three original cross-domain feature caches. T2/T4 use their target-specific matched-domain features. T1 matched-domain features were deleted after the iterative study and must be recaptured from retained rollouts before a full solve. The original cross-domain caches remain present pending a separate audit of other consumers.
- The read-only audit identified about **1.916 TB** of completed E2 new-subset feature tensors and **0.426 TB** of completed T1 matched-domain feature tensors as derived cleanup candidates. A subsequent authorized cleanup deleted those seven exact `features/` directories on 23 September. Raw rollouts, manifests, fitted checkpoints, exports, results, and validation evidence remain; see [the deletion receipt](maintenance/cache_cleanup_20260923/README.md).
- node08 currently exposes project `experiments/`, `model_staging/`, caches and IPC directories; node09 also exposes `diagnostics/`. These are existence checks, not complete new remote storage inventories.
- Older node06/node12 inventories are retained at the end of this document with their original dates. They must not be read as current placement, storage totals or running-job evidence.
- Small Slurm logs for the recent jobs were written to shared-home filenames by earlier submissions. The durable scientific evidence is the project measurement JSON; this audit does not enumerate unrelated home files or other users' directories.
- Credentials/account files are intentionally not opened or reproduced. Environments, caches, vendor trees, binary tensor contents and backups are not recursively analyzed as research source. Symlinks are not traversed.

## Root documents: plans, results, interpretation and provenance

| Document | Contents / reading purpose |
|---|---|
| [README.md](<README.md>) | Speculative decoding: adapter and cross-model transfer |
| [ablation.md](<ablation.md>) | Original standalone architecture × loss ablation |
| [aryama.md](<aryama.md>) | Aryama's shared rollout and cache inventory |
| [completed.md](<completed.md>) | Completed experiments and reproduction controls |
| [context.md](<context.md>) | Current end-to-end handoff: methods, completed evidence, pending expansion work, artifacts and scratch dependencies |
| [eagle_auf_results.md](<eagle_auf_results.md>) | EAGLE3 AUF adaptation for three LoRA targets |
| [expanion_plan.md](<expanion_plan.md>) | Canonical paper-expansion plan: sampling, repeated seeds, closed-form reconstruction, tokenizer-bridge profiling and longer generation budgets; planning status and launch gates |
| [expansion_results.md](<expansion_results.md>) | Complete launched expansion inventory, frozen recipes, E2 results, matched-domain controls, fit times, validation-only stages and remaining work |
| [idea.md](<idea.md>) | Supporting document; inspect its scope and provenance before use. |
| [incomplete.md](<incomplete.md>) | Stopped studies: retained measurements |
| [interp.md](<interp.md>) | What the drafter interface learns: evidence and a theoretical foundation |
| [mixture.md](<mixture.md>) | Multi-LoRA mixture and learned target-router deployment |
| [new_phase1.md](<new_phase1.md>) | Phase 1 — new MLP and EAGLE mapper results |
| [new_phase2.md](<new_phase2.md>) | Phase 2 — new MLP and EAGLE mapper results |
| [phase1_probe.md](<phase1_probe.md>) | Phase 1 — mechanistic probes |
| [phase1_results.md](<phase1_results.md>) | Phase 1 — LoRA results |
| [phase2.md](<phase2.md>) | Phase 2 — cross-target transfer with five learned maps |
| [phase2_probe.md](<phase2_probe.md>) | Phase 2 probes: why does MSE transfer the drafter better? |
| [phase2_results.md](<phase2_results.md>) | Phase 2 — complete results |
| [plan.md](<plan.md>) | Current execution policy — Transformers evaluation only |
| [probe.md](<probe.md>) | Mechanistic probes for the selected five-W AUF mapper |
| [research_operating_policy.md](<research_operating_policy.md>) | Active GPU policy — 2026-09-12 |
| [scaling.md](<scaling.md>) | Training-data and anchor scaling |
| [small_scaling.md](<small_scaling.md>) | Small-data scaling extension — 16 September 2026 |
| [todo.md](<todo.md>) | Remaining work |
| [turing_guide.md](<turing_guide.md>) | Current Phase 2 execution policy — 2026-09-13 |
| [usage_guide.md](<usage_guide.md>) | Active GPU policy — 2026-09-12 |
| [wmech.md](<wmech.md>) | What the five-map AUF interventions tell us |

## Scientific experiment reports

Each report below is a distinct source narrative. Consolidated Phase 1/2 reports are the primary navigation points; historical settings and results must not be pooled merely because filenames resemble one another.

| Report | Study |
|---|---|
| [experiment_logs/2026-09-07_dflash_lora_objective.md](<experiment_logs/2026-09-07_dflash_lora_objective.md>) | GSM8K LoRA: token-trained interface versus drafter LoRA |
| [experiment_logs/2026-09-07_dflash_lora_pilot.md](<experiment_logs/2026-09-07_dflash_lora_pilot.md>) | GSM8K LoRA: feature-reconstruction mapper |
| [experiment_logs/2026-09-07_dflash_lora_rank.md](<experiment_logs/2026-09-07_dflash_lora_rank.md>) | LoRA drafter rank and compression study — 2026-09-07 |
| [experiment_logs/2026-09-08_dflash_fusion_mechanism.md](<experiment_logs/2026-09-08_dflash_fusion_mechanism.md>) | Constant and context-dependent components of math fusion adaptation |
| [experiment_logs/2026-09-08_dflash_interface_architecture.md](<experiment_logs/2026-09-08_dflash_interface_architecture.md>) | Fusion updates versus five factorized replacement maps |
| [experiment_logs/2026-09-08_dflash_kicad_mapping.md](<experiment_logs/2026-09-08_dflash_kicad_mapping.md>) | KiCad-LoRA target: original versus adapted DFlash drafter |
| [experiment_logs/2026-09-08_dflash_lora_decisive_controls.md](<experiment_logs/2026-09-08_dflash_lora_decisive_controls.md>) | Matched training-target and direct-rank controls |
| [experiment_logs/2026-09-08_dflash_workload_transfer.md](<experiment_logs/2026-09-08_dflash_workload_transfer.md>) | DFlash interface adaptation across math and subtitle workloads |
| [experiment_logs/2026-09-09_dflash_coding_architectures.md](<experiment_logs/2026-09-09_dflash_coding_architectures.md>) | Rust coding-LoRA: adaptation location and capacity |
| [experiment_logs/2026-09-09_dflash_coding_diagnosis.md](<experiment_logs/2026-09-09_dflash_coding_diagnosis.md>) | Why Rust and CS benefit less from fusion adaptation |
| [experiment_logs/2026-09-09_dflash_coding_lora.md](<experiment_logs/2026-09-09_dflash_coding_lora.md>) | Coding-LoRA target: Rust interface adaptation |
| [experiment_logs/2026-09-09_dflash_cs_awq.md](<experiment_logs/2026-09-09_dflash_cs_awq.md>) | Computer-science INT4 target: standalone DFlash adaptation |
| [experiment_logs/2026-09-09_dflash_cs_moe.md](<experiment_logs/2026-09-09_dflash_cs_moe.md>) | Math + KiCad + CS: fusion MoE with two resident target engines |
| [experiment_logs/2026-09-09_dflash_fusion_interpretability.md](<experiment_logs/2026-09-09_dflash_fusion_interpretability.md>) | What the fusion LoRA learns across four targets |
| [experiment_logs/2026-09-09_dflash_moe_deployment.md](<experiment_logs/2026-09-09_dflash_moe_deployment.md>) | Shared fusion-expert deployment across target LoRAs |
| [experiment_logs/2026-09-09_dflash_multilora_serving.md](<experiment_logs/2026-09-09_dflash_multilora_serving.md>) | Concurrent multi-LoRA serving with request-selected draft fusion adapters |
| [experiment_logs/2026-09-09_dflash_nanocoder.md](<experiment_logs/2026-09-09_dflash_nanocoder.md>) | NanoCoder: fusion-only adaptation |
| [experiment_logs/2026-09-09_dflash_nanocoder_dense.md](<experiment_logs/2026-09-09_dflash_nanocoder_dense.md>) | NanoCoder: dense token supervision for fusion LoRA |
| [experiment_logs/2026-09-09_dflash_nanocoder_diagnosis.md](<experiment_logs/2026-09-09_dflash_nanocoder_diagnosis.md>) | NanoCoder: where fusion adaptation helps and fails |
| [experiment_logs/2026-09-09_dflash_nanocoder_objectives.md](<experiment_logs/2026-09-09_dflash_nanocoder_objectives.md>) | NanoCoder acceptance-aware objective comparison |
| [experiment_logs/2026-09-09_dflash_nanocoder_scaling.md](<experiment_logs/2026-09-09_dflash_nanocoder_scaling.md>) | NanoCoder: continued fusion training with more examples and longer rollouts |
| [experiment_logs/2026-09-09_dflash_serving_traffic.md](<experiment_logs/2026-09-09_dflash_serving_traffic.md>) | Multi-LoRA serving under varied traffic composition |
| [experiment_logs/2026-09-09_dflash_steering.md](<experiment_logs/2026-09-09_dflash_steering.md>) | Learned context steering versus fusion adaptation |
| [experiment_logs/2026-09-09_dflash_steering_causality.md](<experiment_logs/2026-09-09_dflash_steering_causality.md>) | Causal analysis of learned context steering |
| [experiment_logs/2026-09-10_dflash_auf_domains.md](<experiment_logs/2026-09-10_dflash_auf_domains.md>) | GSM8K and KiCad: accept-until-fail fusion adaptation |
| [experiment_logs/2026-09-10_dflash_auf_scale.md](<experiment_logs/2026-09-10_dflash_auf_scale.md>) | GSM8K / KiCad AUF: training-duration checkpoints on 4,096 unique examples |
| [experiment_logs/2026-09-10_dflash_kicad_auf_data_scale.md](<experiment_logs/2026-09-10_dflash_kicad_auf_data_scale.md>) | KiCad AUF: expanded unique training data |
| [experiment_logs/2026-09-10_dflash_nanocoder_direct.md](<experiment_logs/2026-09-10_dflash_nanocoder_direct.md>) | NanoCoder: dense causal next-token and hidden-state objectives |
| [experiment_logs/2026-09-10_dflash_target_router.md](<experiment_logs/2026-09-10_dflash_target_router.md>) | Learned target-LoRA selection with matched DFlash adaptation |
| [experiment_logs/2026-09-11_dflash_auf_live_mechanism.md](<experiment_logs/2026-09-11_dflash_auf_live_mechanism.md>) | AUF mapper: live mechanism interventions |
| [experiment_logs/2026-09-11_dflash_auf_mapper_probes.md](<experiment_logs/2026-09-11_dflash_auf_mapper_probes.md>) | Final AUF fusion mapper mechanism probes |
| [experiment_logs/2026-09-11_dflash_auf_mixture.md](<experiment_logs/2026-09-11_dflash_auf_mixture.md>) | Multi-LoRA mixture with matched sampled-AUF fusion mappers |
| [experiment_logs/2026-09-11_dflash_auf_tail_decay.md](<experiment_logs/2026-09-11_dflash_auf_tail_decay.md>) | AUF prefix with a DFlash exponential tail |
| [experiment_logs/2026-09-11_dflash_auf_target_router.md](<experiment_logs/2026-09-11_dflash_auf_target_router.md>) | Learned target-LoRA router with matched sampled-AUF fusion mappers |
| [experiment_logs/2026-09-11_dflash_body_decay.md](<experiment_logs/2026-09-11_dflash_body_decay.md>) | Body LoRA: DFlash decay CE versus AUF |
| [experiment_logs/2026-09-11_dflash_joint_auf.md](<experiment_logs/2026-09-11_dflash_joint_auf.md>) | Joint fusion mapper and drafter-body AUF |
| [experiment_logs/2026-09-11_dflash_nanocoder_sampled_auf.md](<experiment_logs/2026-09-11_dflash_nanocoder_sampled_auf.md>) | NanoCoder sampled-anchor AUF matched to GSM8K/KiCad |
| [experiment_logs/2026-09-11_dflash_pooled_mixture.md](<experiment_logs/2026-09-11_dflash_pooled_mixture.md>) | Pooled AUF mapper: Explicit-ID mixture |
| [experiment_logs/2026-09-11_dflash_pooled_target_router.md](<experiment_logs/2026-09-11_dflash_pooled_target_router.md>) | Pooled AUF mapper: Learned target router |
| [experiment_logs/2026-09-12_decay32.md](<experiment_logs/2026-09-12_decay32.md>) | Matched decaying-CE architecture comparison |
| [experiment_logs/2026-09-12_dflash_auf_scaling.md](<experiment_logs/2026-09-12_dflash_auf_scaling.md>) | Five-W AUF data-size and anchor study |
| [experiment_logs/2026-09-12_dflash_optimized_baselines.md](<experiment_logs/2026-09-12_dflash_optimized_baselines.md>) | Optimized standalone AR / native DFlash |
| [experiment_logs/2026-09-12_dflash_transformers_ablation.md](<experiment_logs/2026-09-12_dflash_transformers_ablation.md>) | Transformers standalone architecture ablation |
| [experiment_logs/2026-09-12_dflash_transformers_gsm8k.md](<experiment_logs/2026-09-12_dflash_transformers_gsm8k.md>) | GSM8K Transformers BF16 execution comparison |
| [experiment_logs/2026-09-12_jointw32.md](<experiment_logs/2026-09-12_jointw32.md>) | One joint full-W mapper: AUF and decaying CE |
| [experiment_logs/2026-09-13_dflash_eagle3.md](<experiment_logs/2026-09-13_dflash_eagle3.md>) | EAGLE-3 target-LoRA baseline |
| [experiment_logs/2026-09-13_dflash_fivew_mechanism.md](<experiment_logs/2026-09-13_dflash_fivew_mechanism.md>) | Five-W AUF: mechanistic interventions |
| [experiment_logs/2026-09-13_dflash_matched_scaling.md](<experiment_logs/2026-09-13_dflash_matched_scaling.md>) | AUF and decaying-CE data/anchor scaling |
| [experiment_logs/2026-09-13_dflash_phase2.md](<experiment_logs/2026-09-13_dflash_phase2.md>) | Phase 2 results |
| [experiment_logs/2026-09-13_dflash_qwen8b.md](<experiment_logs/2026-09-13_dflash_qwen8b.md>) | Qwen3-8B: AUF five-W adaptation and multi-LoRA serving |
| [experiment_logs/2026-09-13_dflash_reconstruction.md](<experiment_logs/2026-09-13_dflash_reconstruction.md>) | Five-W feature/context reconstruction versus token objectives |
| [experiment_logs/2026-09-13_eagle3_transformers.md](<experiment_logs/2026-09-13_eagle3_transformers.md>) | EAGLE-3 standalone comparison |
| [experiment_logs/2026-09-14_dflash_t1_compatibility.md](<experiment_logs/2026-09-14_dflash_t1_compatibility.md>) | T1 compatibility and objective diagnostics |
| [experiment_logs/2026-09-14_dflash_t1_pruned_sweep.md](<experiment_logs/2026-09-14_dflash_t1_pruned_sweep.md>) | T1: reconstruction coverage, interface capacity and deployment |
| [experiment_logs/README.md](<experiment_logs/README.md>) | Experiment reports |
| [experiment_logs/dflash_cross_size.md](<experiment_logs/dflash_cross_size.md>) | DFlash cross-size drafter transfer |

## Experiment implementation and artifact catalogue

Every local experiment directory is listed below. Code is indexed recursively by its real relative directory, including launch/setup scripts and nested transfer implementations. Artifact collections list actual file counts and examples; directory links expose the complete collection. These counts describe local regular files, not remote storage usage or completed-run counts. Check `complete` fields and cohort IDs in measurements before using a result.

Common layout: `setup/` contains prompts, splits, configurations and launch receipts; `upstream/` contains vendored reference implementations; `modules/`, `checkpoints/`, and `exports/` contain fitted state and deployable weights; `features/`, `capture/`, `rollouts/`, and `data/` contain cached supervision; `measurements/` contains per-request records; `results/` contains derived tables; `validation/` contains technical checks, not scientific benchmark cohorts. Names vary by study; only paths actually present are listed.

### dflash_ablation_20260906

Location: [experiments/dflash_ablation_20260906](<experiments/dflash_ablation_20260906>).

**Code and scripts**

- [experiments/dflash_ablation_20260906](<experiments/dflash_ablation_20260906>): `benchmark.py`, `capture_head.py`, `controller.py`, `data.py`, `estimate.py`, `export.py`, `modules.py`, `report.py`, `runtime.py`, `sampling.py`, `sitecustomize.py`, `specs.py`, `sweep.py`, `train.py`, `transfer_runtime.py`, `validate.py`, `verifier_audit.py`, `worker_metrics_r2.py`.
- [experiments/dflash_ablation_20260906/setup](<experiments/dflash_ablation_20260906/setup>): `probe_head_1024.sh`, `probe_head_2048.sh`, `probe_head_4096.sh`, `probe_head_512.sh`.
- [experiments/dflash_ablation_20260906/tests](<experiments/dflash_ablation_20260906/tests>): `test_core.py`.
- [experiments/dflash_ablation_20260906/upstream_reference](<experiments/dflash_ablation_20260906/upstream_reference>): `dflash.py`, `llm_base_proposer.py`, `qwen3_dflash.py`.

**Artifacts and supporting files**

- [experiments/dflash_ablation_20260906](<experiments/dflash_ablation_20260906>) — 1 local files: `state.json`.
- [experiments/dflash_ablation_20260906/setup](<experiments/dflash_ablation_20260906/setup>) — 128 local files: `contract.json`, `cpu_tests.txt`, `jobs.json`, `prepare_output.json`, `readiness.json`, `source_hashes.json`, `validation_controller.log`, `validation_monitor.json`; 120 additional files in this collection.
- [experiments/dflash_ablation_20260906/upstream_reference](<experiments/dflash_ablation_20260906/upstream_reference>) — 3 local files: `hashes.json`, `resolved_config.json`, `upstream_resolved_hashes.json`.

### dflash_ablation_20260906_r1

Location: [experiments/dflash_ablation_20260906_r1](<experiments/dflash_ablation_20260906_r1>).

**Code and scripts**

- [experiments/dflash_ablation_20260906_r1](<experiments/dflash_ablation_20260906_r1>): `benchmark.py`, `benchmark_r2.py`, `calculate_cost.py`, `capture_head.py`, `controller.py`, `cost_probe.py`, `data.py`, `estimate.py`, `export.py`, `modules.py`, `report.py`, `rpc_tensor.py`, `runtime.py`, `sampling.py`, `sitecustomize.py`, `specs.py`, `sweep.py`, `sweep_r2.py`, `train.py`, `transfer_runtime.py`, `validate.py`, `validate_r2.py`, `verifier_audit.py`, `worker_metrics_r2.py`.
- [experiments/dflash_ablation_20260906_r1/setup](<experiments/dflash_ablation_20260906_r1/setup>): `cost_probe_0.sh`, `cost_probe_1.sh`, `head_1024_dev.sh`, `head_1024_train.sh`, `head_2048_dev.sh`, `head_2048_train.sh`, `head_4096_dev.sh`, `head_4096_train.sh`, `head_512_dev.sh`, `head_512_train.sh`, `probe_fit_C_l512_n4096_added_linear.sh`, `probe_fit_C_l512_n4096_added_post.sh`, `probe_fit_C_l512_n4096_added_pre.sh`, `probe_fit_C_l512_n4096_replacement_linear.sh`, `probe_fit_C_l512_n4096_replacement_post.sh`, `probe_fit_C_l512_n4096_replacement_pre.sh`, `probe_fit_E_l512_n4096_added_linear.sh`, `probe_fit_E_l512_n4096_added_post.sh`, `probe_fit_E_l512_n4096_added_pre.sh`, `probe_fit_H_l512_n4096_added_linear.sh`, `probe_fit_H_l512_n4096_added_post.sh`, `probe_fit_H_l512_n4096_added_pre.sh`, `probe_head_1024.sh`, `probe_head_2048.sh`, `probe_head_4096.sh`, `probe_head_512.sh`, `probe_runtime_C_l512_n4096_added_linear.sh`, `probe_runtime_C_l512_n4096_added_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_C_l512_n4096_added_post.sh`, `probe_runtime_C_l512_n4096_added_post__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_C_l512_n4096_added_pre.sh`, `probe_runtime_C_l512_n4096_added_pre__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_C_l512_n4096_replacement_linear.sh`, `probe_runtime_C_l512_n4096_replacement_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_C_l512_n4096_replacement_post.sh`, `probe_runtime_C_l512_n4096_replacement_post__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_C_l512_n4096_replacement_pre.sh`, `probe_runtime_C_l512_n4096_replacement_pre__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_E_l512_n4096_added_linear.sh`, `probe_runtime_E_l512_n4096_added_post.sh`, `probe_runtime_E_l512_n4096_added_pre.sh`, `probe_runtime_H_l512_n4096_added_linear.sh`, `probe_runtime_H_l512_n4096_added_post.sh`, `probe_runtime_H_l512_n4096_added_pre.sh`, `probe_runtime_r2_C_l512_n4096_added_linear.sh`, `probe_runtime_r2_C_l512_n4096_added_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_r2_C_l512_n4096_added_post.sh`, `probe_runtime_r2_C_l512_n4096_added_post__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_r2_C_l512_n4096_added_pre.sh`, `probe_runtime_r2_C_l512_n4096_added_pre__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_r2_C_l512_n4096_replacement_linear.sh`, `probe_runtime_r2_C_l512_n4096_replacement_linear__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_r2_C_l512_n4096_replacement_post.sh`, `probe_runtime_r2_C_l512_n4096_replacement_post__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_r2_C_l512_n4096_replacement_pre.sh`, `probe_runtime_r2_C_l512_n4096_replacement_pre__E_l512_n4096_added_linear__H_l512_n4096_added_linear.sh`, `probe_runtime_r2_E_l512_n4096_added_linear.sh`, `probe_runtime_r2_E_l512_n4096_added_post.sh`, `probe_runtime_r2_E_l512_n4096_added_pre.sh`, `probe_runtime_r2_H_l512_n4096_added_linear.sh`, `probe_runtime_r2_H_l512_n4096_added_post.sh`, `probe_runtime_r2_H_l512_n4096_added_pre.sh`.
- [experiments/dflash_ablation_20260906_r1/tests](<experiments/dflash_ablation_20260906_r1/tests>): `test_core.py`, `test_rpc_tensor.py`.
- [experiments/dflash_ablation_20260906_r1/upstream_reference](<experiments/dflash_ablation_20260906_r1/upstream_reference>): `dflash.py`, `llm_base_proposer.py`, `qwen3_dflash.py`.

**Artifacts and supporting files**

- [experiments/dflash_ablation_20260906_r1](<experiments/dflash_ablation_20260906_r1>) — 1 local files: `state.json`.
- [experiments/dflash_ablation_20260906_r1/head_features](<experiments/dflash_ablation_20260906_r1/head_features>) — 244 local files: `1024/dev/00000.json`, `1024/dev/00001.json`, `1024/train/00000.json`, `1024/train/00001.json`, `1024/train/00002.json`, `1024/train/00003.json`, `1024/train/00004.json`, `1024/train/00005.json`; 236 additional files in this collection.
- [experiments/dflash_ablation_20260906_r1/setup](<experiments/dflash_ablation_20260906_r1/setup>) — 138 local files: `anchor_length_audit.json`, `audit_access.json`, `contract.json`, `cost_estimate.json`, `cost_inputs.json`, `cost_probe_0.json`, `cost_probe_1.json`, `full_sweep_controller.log`; 130 additional files in this collection.
- [experiments/dflash_ablation_20260906_r1/upstream_reference](<experiments/dflash_ablation_20260906_r1/upstream_reference>) — 3 local files: `hashes.json`, `resolved_config.json`, `upstream_resolved_hashes.json`.
- [experiments/dflash_ablation_20260906_r1/validation](<experiments/dflash_ablation_20260906_r1/validation>) — 3 local files: `audit.json`, `evidence_r2.json`, `gate.json`.

### dflash_ablation_20260906_r2

Location: [experiments/dflash_ablation_20260906_r2](<experiments/dflash_ablation_20260906_r2>).

**Code and scripts**

- [experiments/dflash_ablation_20260906_r2](<experiments/dflash_ablation_20260906_r2>): `audit_equivalence.py`, `benchmark.py`, `benchmark_equivalence_r1.py`, `benchmark_equivalence_r2.py`, `benchmark_r2.py`, `benchmark_revalidate_r1.py`, `calculate_cost.py`, `capture_head.py`, `complete_revalidate_r1.py`, `controller.py`, `cost_probe.py`, `data.py`, `estimate.py`, `export.py`, `modules.py`, `report.py`, `report_revalidate_r1.py`, `report_three_way.py`, `revalidate_r1.py`, `rpc_tensor.py`, `run_ar128.py`, `run_equivalence.py`, `runtime.py`, `runtime_revalidate_r1.py`, `sampling.py`, `sitecustomize.py`, `specs.py`, `sweep.py`, `sweep_r2.py`, `train.py`, `transfer_runtime.py`, `validate.py`, `validate_r2.py`, `validate_reduced.py`, `verifier_audit.py`, `worker_metrics_r2.py`, `worker_revalidate_r1.py`.
- [experiments/dflash_ablation_20260906_r2/setup](<experiments/dflash_ablation_20260906_r2/setup>): `check_fit_C_l4096_n4096_added_linear.sh`, `check_fit_C_l4096_n4096_added_post.sh`, `check_fit_C_l4096_n4096_added_pre.sh`, `check_fit_C_l4096_n4096_replacement_linear.sh`, `check_fit_C_l4096_n4096_replacement_post.sh`, `check_fit_C_l4096_n4096_replacement_pre.sh`, `check_fit_E_l4096_n4096_added_linear.sh`, `check_fit_H_l4096_n4096_added_linear.sh`, `check_runtime_C_l4096_n4096_added_linear__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `check_runtime_C_l4096_n4096_replacement_post.sh`, `eq_ar128_0.sh`, `eq_ar128_1.sh`, `eq_ar128_2.sh`, `eq_ar128_3.sh`, `eq_full_mapped_0.sh`, `eq_full_mapped_1.sh`, `eq_full_native8_0.sh`, `eq_full_native8_1.sh`, `eq_probe_ar8_0.sh`, `eq_probe_ar8_0_eager.sh`, `eq_probe_mapped_0.sh`, `eq_probe_native8_0.sh`, `eval_C_l4096_n1024_added_linear.sh`, `eval_C_l4096_n1024_added_linear__E_l4096_n1024_added_linear__H_l4096_n1024_added_linear.sh`, `eval_C_l4096_n16384_added_linear.sh`, `eval_C_l4096_n16384_added_linear__E_l4096_n16384_added_linear__H_l4096_n16384_added_linear.sh`, `eval_C_l4096_n4096_added_linear.sh`, `eval_C_l4096_n4096_added_linear__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `eval_C_l4096_n4096_added_post.sh`, `eval_C_l4096_n4096_added_post__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `eval_C_l4096_n4096_added_pre.sh`, `eval_C_l4096_n4096_added_pre__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `eval_C_l4096_n4096_replacement_linear.sh`, `eval_C_l4096_n4096_replacement_linear__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `eval_C_l4096_n4096_replacement_post.sh`, `eval_C_l4096_n4096_replacement_post__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `eval_C_l4096_n4096_replacement_pre.sh`, `eval_C_l4096_n4096_replacement_pre__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear.sh`, `eval_C_l4096_n8192_added_linear.sh`, `eval_C_l4096_n8192_added_linear__E_l4096_n8192_added_linear__H_l4096_n8192_added_linear.sh`, `fit_C_l4096_n1024_added_linear.sh`, `fit_C_l4096_n16384_added_linear.sh`, `fit_C_l4096_n4096_added_linear.sh`, `fit_C_l4096_n4096_added_post.sh`, `fit_C_l4096_n4096_added_pre.sh`, `fit_C_l4096_n4096_replacement_linear.sh`, `fit_C_l4096_n4096_replacement_post.sh`, `fit_C_l4096_n4096_replacement_pre.sh`, `fit_C_l4096_n8192_added_linear.sh`, `fit_E_l4096_n1024_added_linear.sh`, `fit_E_l4096_n16384_added_linear.sh`, `fit_E_l4096_n4096_added_linear.sh`, `fit_E_l4096_n8192_added_linear.sh`, `fit_H_l4096_n1024_added_linear.sh`, `fit_H_l4096_n16384_added_linear.sh`, `fit_H_l4096_n4096_added_linear.sh`, `fit_H_l4096_n8192_added_linear.sh`, `head_4096_train.sh`, `revalidate_full_00.sh`, `revalidate_full_01.sh`, `revalidate_full_02.sh`, `revalidate_full_03.sh`, `revalidate_full_04.sh`, `revalidate_full_05.sh`, `revalidate_full_06.sh`, `revalidate_full_07.sh`, `revalidate_full_08.sh`, `revalidate_full_09.sh`, `revalidate_full_10.sh`, `revalidate_full_11.sh`, `revalidate_full_12.sh`, `revalidate_full_13.sh`, `revalidate_full_14.sh`, `revalidate_full_15.sh`, `revalidate_full_16.sh`, `revalidate_full_17.sh`, `revalidate_full_18.sh`, `revalidate_full_19.sh`, `revalidate_gate_00.sh`, `revalidate_gate_01.sh`, `revalidate_gate_02.sh`, `revalidate_gate_03.sh`, `revalidate_gate_04.sh`, `revalidate_gate_05.sh`, `revalidate_gate_06.sh`, `revalidate_gate_07.sh`, `revalidate_gate_08.sh`, `revalidate_gate_09.sh`, `revalidate_gate_10.sh`, `revalidate_gate_11.sh`, `revalidate_gate_12.sh`, `revalidate_gate_13.sh`, `revalidate_gate_14.sh`, `revalidate_gate_15.sh`, `revalidate_gate_16.sh`, `revalidate_gate_17.sh`, `revalidate_gate_18.sh`, `revalidate_gate_19.sh`.
- [experiments/dflash_ablation_20260906_r2/tests](<experiments/dflash_ablation_20260906_r2/tests>): `test_core.py`, `test_rpc_tensor.py`.
- [experiments/dflash_ablation_20260906_r2/upstream_reference](<experiments/dflash_ablation_20260906_r2/upstream_reference>): `dflash.py`, `llm_base_proposer.py`, `qwen3_dflash.py`.

**Artifacts and supporting files**

- [experiments/dflash_ablation_20260906_r2](<experiments/dflash_ablation_20260906_r2>) — 1 local files: `state.json`.
- [experiments/dflash_ablation_20260906_r2/head_features](<experiments/dflash_ablation_20260906_r2/head_features>) — 128 local files: `4096/train/00000.json`, `4096/train/00001.json`, `4096/train/00002.json`, `4096/train/00003.json`, `4096/train/00004.json`, `4096/train/00005.json`, `4096/train/00006.json`, `4096/train/00007.json`; 120 additional files in this collection.
- [experiments/dflash_ablation_20260906_r2/measurements](<experiments/dflash_ablation_20260906_r2/measurements>) — 157 local files: `equivalence_ar128/worker_0/ar8-r0.jsonl`, `equivalence_ar128/worker_0/ar8-r0.summary.json`, `equivalence_ar128/worker_0/ar8-references.json`, `equivalence_ar128/worker_1/ar8-r0.jsonl`, `equivalence_ar128/worker_1/ar8-r0.summary.json`, `equivalence_ar128/worker_1/ar8-references.json`, `equivalence_ar128/worker_2/ar8-r0.jsonl`, `equivalence_ar128/worker_2/ar8-r0.summary.json`; 149 additional files in this collection.
- [experiments/dflash_ablation_20260906_r2/modules](<experiments/dflash_ablation_20260906_r2/modules>) — 17 local files: `C_l4096_n1024_added_linear/summary.json`, `C_l4096_n16384_added_linear/summary.json`, `C_l4096_n4096_added_linear/summary.json`, `C_l4096_n4096_added_post/summary.json`, `C_l4096_n4096_added_pre/summary.json`, `C_l4096_n4096_replacement_linear/summary.json`, `C_l4096_n4096_replacement_post/summary.json`, `C_l4096_n4096_replacement_pre/summary.json`; 9 additional files in this collection.
- [experiments/dflash_ablation_20260906_r2/results](<experiments/dflash_ablation_20260906_r2/results>) — 13 local files: `accounting.json`, `equivalence_full.json`, `equivalence_probe.json`, `equivalence_three_way.json`, `exact_token_audit.json`, `revalidated_mappers.json`, `summary.json`, `token_audit_sources.json`; 5 additional files in this collection.
- [experiments/dflash_ablation_20260906_r2/setup](<experiments/dflash_ablation_20260906_r2/setup>) — 45 local files: `contract.json`, `equivalence_contract.json`, `frozen_variants.json`, `full_sweep_controller.log`, `full_sweep_launch.json`, `jobs.json`, `revalidate_full_contract.json`, `revalidate_full_controller.log`; 37 additional files in this collection.
- [experiments/dflash_ablation_20260906_r2/upstream_reference](<experiments/dflash_ablation_20260906_r2/upstream_reference>) — 3 local files: `hashes.json`, `resolved_config.json`, `upstream_resolved_hashes.json`.
- [experiments/dflash_ablation_20260906_r2/validation](<experiments/dflash_ablation_20260906_r2/validation>) — 9 local files: `equivalence_gate.json`, `gate.json`, `inherited_audit.json`, `reduced_evidence.json`, `revalidate_artifact_manifest.json`, `revalidate_contract_cases.json`, `revalidate_full.json`, `revalidate_gate.json`; 1 additional files in this collection.

### dflash_ar_completion_20260915

Location: [experiments/dflash_ar_completion_20260915](<experiments/dflash_ar_completion_20260915>).

Study guide: [experiments/dflash_ar_completion_20260915/README.md](<experiments/dflash_ar_completion_20260915/README.md>) — Missing AR baseline completion.

**Code and scripts**

- [experiments/dflash_ar_completion_20260915](<experiments/dflash_ar_completion_20260915>): `audit_serving.py`, `collect.py`, `launch_serving.py`, `manage.py`, `release_serving.py`, `serving_T1.sh`, `serving_T2.sh`, `serving_T3.sh`, `serving_T4.sh`, `serving_preflight_T1.sh`, `serving_preflight_T2.sh`, `serving_preflight_T3.sh`, `serving_preflight_T4.sh`, `standalone.py`, `standalone.sh`.

**Artifacts and supporting files**

- [experiments/dflash_ar_completion_20260915](<experiments/dflash_ar_completion_20260915>) — 16 local files: `README.md`, `T1_serving_release.json`, `T1_serving_resume.json`, `T2_serving_release.json`, `T3_serving_release.json`, `T4_serving_release.json`, `launch.json`, `launch_path_fix.json`, `preflight.json`, `release.json`, `serving_launch.json`, `serving_plan.json`, `serving_preflight_resume.json`, `summary.json`, `t4_existing_ar.json`, `t4_reuse_audit.json`.
- [experiments/dflash_ar_completion_20260915/measurements](<experiments/dflash_ar_completion_20260915/measurements>) — 4 local files: `T2_ar_chat_part0.json`, `T2_ar_code_part0.json`, `T2_ar_gsm_part0.json`, `T2_ar_math_part0.json`.

### dflash_auf32_20260912

Location: [experiments/dflash_auf32_20260912](<experiments/dflash_auf32_20260912>).

Study guide: [experiments/dflash_auf32_20260912/README.md](<experiments/dflash_auf32_20260912/README.md>) — GSM8K 32-anchor timing pilot.

**Code and scripts**

- [experiments/dflash_auf32_20260912](<experiments/dflash_auf32_20260912>): `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `eval_pair_cap.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `queue_remaining.py`, `runtime.py`, `train.py`, `validate.py`.
- [experiments/dflash_auf32_20260912/setup](<experiments/dflash_auf32_20260912/setup>): `check32.sh`, `check_body32.sh`, `check_kicad_body_r128.sh`, `check_kicad_fusion_delta.sh`, `check_kicad_maps_full.sh`, `check_math_fusion_delta.sh`, `check_nano_body32.sh`, `check_nano_maps32.sh`, `check_nanocoder_fusion_delta.sh`, `eval_kicad_auf_cap2048.sh`, `eval_kicad_auf_cap2048_preflight.sh`, `fit32.sh`, `fit_body32.sh`, `fit_kicad_body_r128.sh`, `fit_kicad_fusion_delta.sh`, `fit_kicad_maps_full.sh`, `fit_math_fusion_delta.sh`, `fit_nano_body32.sh`, `fit_nano_maps32.sh`, `fit_nanocoder_fusion_delta.sh`.

**Artifacts and supporting files**

- [experiments/dflash_auf32_20260912](<experiments/dflash_auf32_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_auf32_20260912/measurements](<experiments/dflash_auf32_20260912/measurements>) — 36 local files: `kicad_body_r128_adapted/mapped_part0.json`, `kicad_body_r128_adapted/mapped_part1.json`, `kicad_body_r128_final_gate_adapted/mapped.json`, `kicad_body_r128_gate_adapted/mapped.json`, `kicad_fusion_delta_adapted/mapped_part0.json`, `kicad_fusion_delta_adapted/mapped_part1.json`, `kicad_fusion_delta_final_gate_adapted/mapped.json`, `kicad_fusion_delta_gate_adapted/mapped.json`; 28 additional files in this collection.
- [experiments/dflash_auf32_20260912/modules](<experiments/dflash_auf32_20260912/modules>) — 15 local files: `check_kicad_body_r128/body_r128/summary.json`, `check_kicad_maps_full/maps_full/summary.json`, `check_math_body_r128/body_r128/summary.json`, `check_math_maps_full/maps_full/summary.json`, `check_nanocoder_body_r128/body_r128/summary.json`, `check_nanocoder_maps_full/maps_full/summary.json`, `kicad_body_r128/body_r128/summary.json`, `kicad_maps_full/maps_full/final.pt`; 7 additional files in this collection.
- [experiments/dflash_auf32_20260912/results](<experiments/dflash_auf32_20260912/results>) — 5 local files: `all18_partial.json`, `completed_table.json`, `kicad_partial.json`, `math_body_r128.json`, `summary.json`.
- [experiments/dflash_auf32_20260912/setup](<experiments/dflash_auf32_20260912/setup>) — 6 local files: `execution_node.txt`, `jobs.json`, `kicad_references.json`, `math_references.json`, `nanocoder_references.json`, `sweep_tails.json`.
- [experiments/dflash_auf32_20260912/validation](<experiments/dflash_auf32_20260912/validation>) — 1 local files: `recipe_audit.json`.

### dflash_auf512_20260912

Location: [experiments/dflash_auf512_20260912](<experiments/dflash_auf512_20260912>).

Study guide: [experiments/dflash_auf512_20260912/README.md](<experiments/dflash_auf512_20260912/README.md>) — AUF with 512 anchors: three architectures × three target LoRAs.

**Code and scripts**

- [experiments/dflash_auf512_20260912](<experiments/dflash_auf512_20260912>): `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `migrate_queue.py`, `model.py`, `objectives.py`, `prepare.py`, `prepare_cases.py`, `queue_remaining.py`, `recover_queue.py`, `restore_pending.py`, `runtime.py`, `submit.py`, `sync_support.py`, `train.py`, `validate.py`.
- [experiments/dflash_auf512_20260912/setup](<experiments/dflash_auf512_20260912/setup>): `check_kicad_body_r128.sh`, `check_kicad_fusion_delta.sh`, `check_kicad_maps_full.sh`, `check_math_body_r128.sh`, `check_math_fusion_delta.sh`, `check_math_maps_full.sh`, `check_nanocoder_body_r128.sh`, `check_nanocoder_fusion_delta.sh`, `check_nanocoder_maps_full.sh`, `collect.sh`, `continue_collect.sh`, `continue_kicad_body.sh`, `continue_kicad_fusion.sh`, `continue_nanocoder_fusion.sh`, `finish_kicad_maps_eval.sh`, `full_kicad_body_r128.sh`, `full_kicad_fusion_delta.sh`, `full_kicad_maps_full.sh`, `full_math_body_r128.sh`, `full_math_fusion_delta.sh`, `full_math_maps_full.sh`, `full_nanocoder_body_r128.sh`, `full_nanocoder_fusion_delta.sh`, `full_nanocoder_maps_full.sh`, `node06_eval_math_fusion_delta.sh`, `node06_eval_math_maps_full.sh`, `node06_full_math_body_r128.sh`, `node06_migration_gate.sh`, `node06r2_collect.sh`, `node06r2_eval_math_fusion_delta.sh`, `node06r2_eval_math_maps_full.sh`, `node06r2_full_kicad_body_r128.sh`, `node06r2_full_kicad_fusion_delta.sh`, `node06r2_full_kicad_maps_full.sh`, `node06r2_full_math_body_r128.sh`, `node06r2_full_nanocoder_body_r128.sh`, `node06r2_full_nanocoder_fusion_delta.sh`, `node06r2_full_nanocoder_maps_full.sh`, `prepare_cases.sh`, `recover_math_maps_gate.sh`, `recovered_collect.sh`, `recovered_eval_math_fusion_delta.sh`, `recovered_eval_math_maps_full.sh`, `recovered_full_kicad_body_r128.sh`, `recovered_full_kicad_fusion_delta.sh`, `recovered_full_kicad_maps_full.sh`, `recovered_full_math_body_r128.sh`, `recovered_full_nanocoder_body_r128.sh`, `recovered_full_nanocoder_fusion_delta.sh`, `recovered_full_nanocoder_maps_full.sh`, `repaired_gate_math_fusion_delta.sh`, `repaired_gate_math_maps_full.sh`.

**Artifacts and supporting files**

- [experiments/dflash_auf512_20260912](<experiments/dflash_auf512_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_auf512_20260912/results](<experiments/dflash_auf512_20260912/results>) — 1 local files: `recovery_math_partial.json`.
- [experiments/dflash_auf512_20260912/setup](<experiments/dflash_auf512_20260912/setup>) — 6 local files: `continuation_tails.json`, `execution_node.txt`, `jobs.json`, `migration_leases.json`, `node06_tails.json`, `recovery_tails.json`.
- [experiments/dflash_auf512_20260912/validation](<experiments/dflash_auf512_20260912/validation>) — 4 local files: `cache_transfer_verified.json`, `node06_migration_gate_audit.json`, `recovery_gate_audit.json`, `release_audit.json`.

### dflash_auf_domains_20260910

Location: [experiments/dflash_auf_domains_20260910](<experiments/dflash_auf_domains_20260910>).

Study guide: [experiments/dflash_auf_domains_20260910/README.md](<experiments/dflash_auf_domains_20260910/README.md>) — GSM8K and KiCad AUF loss comparison.

**Code and scripts**

- [experiments/dflash_auf_domains_20260910](<experiments/dflash_auf_domains_20260910>): `agreement.py`, `audit_cache.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `fetch.py`, `finalize_remote.py`, `gate.py`, `interface_runtime.py`, `launch.py`, `matched_rows.py`, `model.py`, `objectives.py`, `queue_remaining.py`, `queue_study.py`, `report.py`, `runtime.py`, `support_gate.py`, `sync_support.py`, `train.py`.
- [experiments/dflash_auf_domains_20260910/setup](<experiments/dflash_auf_domains_20260910/setup>): `audit_cache.sh`, `eval_kicad_0.sh`, `eval_kicad_1.sh`, `eval_kicad_n4_0.sh`, `eval_kicad_n4_1.sh`, `eval_kicad_n4_2.sh`, `eval_kicad_n4_3.sh`, `eval_matched_0.sh`, `eval_matched_1.sh`, `eval_matched_2.sh`, `eval_matched_3.sh`, `eval_math_0.sh`, `eval_math_1.sh`, `eval_math_n4_0.sh`, `eval_math_n4_1.sh`, `eval_math_n4_2.sh`, `eval_math_n4_3.sh`, `finalize.sh`, `finalize_matched.sh`, `gate_kicad.sh`, `gate_kicad_cap.sh`, `gate_math.sh`, `train_kicad.sh`, `train_math.sh`.
- [experiments/dflash_auf_domains_20260910/setup/runtime](<experiments/dflash_auf_domains_20260910/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_auf_domains_20260910](<experiments/dflash_auf_domains_20260910>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_auf_domains_20260910/measurements](<experiments/dflash_auf_domains_20260910/measurements>) — 42 local files: `kicad_cap_gate_auf/mapped.json`, `kicad_full_auf/mapped_part0.json`, `kicad_full_auf/mapped_part1.json`, `kicad_full_auf/mapped_part2.json`, `kicad_full_auf/mapped_part3.json`, `kicad_full_native/native_part0.json`, `kicad_full_native/native_part1.json`, `kicad_full_native/native_part2.json`; 34 additional files in this collection.
- [experiments/dflash_auf_domains_20260910/modules](<experiments/dflash_auf_domains_20260910/modules>) — 6 local files: `kicad/fusion_r56/final.pt`, `kicad/fusion_r56/progress.json`, `kicad/fusion_r56/summary.json`, `math/fusion_r56/final.pt`, `math/fusion_r56/progress.json`, `math/fusion_r56/summary.json`.
- [experiments/dflash_auf_domains_20260910/results](<experiments/dflash_auf_domains_20260910/results>) — 7 local files: `COMPLETE.json`, `acceptance_survival.csv`, `agreement.json`, `math_partial.json`, `resources.json`, `summary.json`, `table.csv`.
- [experiments/dflash_auf_domains_20260910/setup](<experiments/dflash_auf_domains_20260910/setup>) — 10 local files: `ar_kicad.json`, `ar_math.json`, `execution_node.txt`, `jobs.json`, `probe_indices.json`, `queue_handoff.json`, `repair_ids.json`, `upstream.json`; 2 additional files in this collection.
- [experiments/dflash_auf_domains_20260910/validation](<experiments/dflash_auf_domains_20260910/validation>) — 7 local files: `cache.json`, `kicad_fusion_r56_check.json`, `kicad_support.json`, `math_fusion_r56_check.json`, `math_support.json`, `ready.json`, `timing_quarantine.json`.

### dflash_auf_followup_20260911

Location: [experiments/dflash_auf_followup_20260911](<experiments/dflash_auf_followup_20260911>).

Study guide: [experiments/dflash_auf_followup_20260911/README.md](<experiments/dflash_auf_followup_20260911/README.md>) — AUF body baseline and mapper mechanism studies.

**Code and scripts**

- [experiments/dflash_auf_followup_20260911](<experiments/dflash_auf_followup_20260911>): `collect_body.py`, `collect_probes.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `prepare.py`, `probe.py`, `probe_model.py`, `queue_remaining.py`, `run_eval.py`, `runtime.py`, `sync_support.py`, `train.py`, `validate_body.py`, `validate_release.py`, `write_reports.py`.
- [experiments/dflash_auf_followup_20260911/setup](<experiments/dflash_auf_followup_20260911/setup>): `body_eval_gate.sh`, `body_train_gate.sh`, `collect_reports.sh`, `evaluate_all_0.sh`, `evaluate_all_1.sh`, `evaluate_all_2.sh`, `evaluate_all_3.sh`, `prepare.sh`, `probe_gate.sh`, `probe_gate_fp32.sh`, `probe_gate_fp64_svd.sh`, `probe_report.sh`, `probes_full.sh`, `train_kicad.sh`, `train_math.sh`, `train_nanocoder.sh`, `trained_eval_gate.sh`, `validate_body.sh`, `validate_body_provenance.sh`, `validate_probe.sh`.

**Artifacts and supporting files**

- [experiments/dflash_auf_followup_20260911](<experiments/dflash_auf_followup_20260911>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_auf_followup_20260911/results](<experiments/dflash_auf_followup_20260911/results>) — 9 local files: `2026-09-11_dflash_auf_mapper_probes.md`, `2026-09-11_dflash_body_auf_baseline.md`, `body_summary.json`, `body_table.csv`, `probe_kicad.json`, `probe_math.json`, `probe_metrics.csv`, `probe_nanocoder.json`; 1 additional files in this collection.
- [experiments/dflash_auf_followup_20260911/setup](<experiments/dflash_auf_followup_20260911/setup>) — 9 local files: `execution_node.txt`, `handoff.json`, `jobs.json`, `kicad_gate_ids.json`, `manual_release.json`, `math_gate_ids.json`, `nanocoder_gate_ids.json`, `protocol.json`; 1 additional files in this collection.
- [experiments/dflash_auf_followup_20260911/validation](<experiments/dflash_auf_followup_20260911/validation>) — 2 local files: `body_release.json`, `manual_probe_sample.json`.

### dflash_auf_live_probes_20260911

Location: [experiments/dflash_auf_live_probes_20260911](<experiments/dflash_auf_live_probes_20260911>).

Study guide: [experiments/dflash_auf_live_probes_20260911/README.md](<experiments/dflash_auf_live_probes_20260911/README.md>) — AUF live mechanism probes.

**Code and scripts**

- [experiments/dflash_auf_live_probes_20260911](<experiments/dflash_auf_live_probes_20260911>): `audit_gates.py`, `collect.py`, `collect_perpendicular.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `evaluate_perpendicular.py`, `intervention_runtime.py`, `launch.py`, `perpendicular_engine.py`, `perpendicular_runtime.py`, `perpendicular_worker.py`, `prepare.py`, `queue_evals.py`, `queue_remaining.py`, `rms_geometry.py`, `runtime.py`, `setup_jobs.py`, `sync_support.py`, `teacher_backend.py`, `validate_perpendicular.py`, `validate_runtime.py`.
- [experiments/dflash_auf_live_probes_20260911/setup](<experiments/dflash_auf_live_probes_20260911/setup>): `collect.sh`, `eval_centered.sh`, `eval_mean.sh`, `eval_radial.sh`, `eval_svd1.sh`, `eval_svd2.sh`, `eval_svd4.sh`, `eval_tangent.sh`, `eval_without_svd2.sh`, `gate_kicad.sh`, `gate_math.sh`, `gate_nanocoder.sh`, `perpendicular_gate.sh`, `perpendicular_math.sh`, `perpendicular_nanocoder.sh`, `prepare.sh`, `rms_geometry.sh`.
- [experiments/dflash_auf_live_probes_20260911/setup/perpendicular_runtime](<experiments/dflash_auf_live_probes_20260911/setup/perpendicular_runtime>): `sitecustomize.py`.
- [experiments/dflash_auf_live_probes_20260911/setup/runtime](<experiments/dflash_auf_live_probes_20260911/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_auf_live_probes_20260911](<experiments/dflash_auf_live_probes_20260911>) — 2 local files: `README.md`, `state.json`.
- [experiments/dflash_auf_live_probes_20260911/measurements](<experiments/dflash_auf_live_probes_20260911/measurements>) — 2 local files: `math_svd1/mapped.json`, `math_svd2/mapped.json`.
- [experiments/dflash_auf_live_probes_20260911/setup](<experiments/dflash_auf_live_probes_20260911/setup>) — 5 local files: `jobs.json`, `kicad_gate_ids.json`, `math_gate_ids.json`, `migration_lease.json`, `nanocoder_gate_ids.json`.
- [experiments/dflash_auf_live_probes_20260911/validation](<experiments/dflash_auf_live_probes_20260911/validation>) — 6 local files: `manual_gate_audit.json`, `node12_transfer.json`, `prepare_kicad.json`, `prepare_math.json`, `prepare_nanocoder.json`, `runtime_algebra.json`.

### dflash_auf_scale_20260910

Location: [experiments/dflash_auf_scale_20260910](<experiments/dflash_auf_scale_20260910>).

Study guide: [experiments/dflash_auf_scale_20260910/README.md](<experiments/dflash_auf_scale_20260910/README.md>) — AUF cumulative-example training study.

**Code and scripts**

- [experiments/dflash_auf_scale_20260910](<experiments/dflash_auf_scale_20260910>): `collect.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `fetch.py`, `finalize_remote.py`, `interface_runtime.py`, `launch.py`, `model.py`, `objectives.py`, `queue_remaining.py`, `queue_study.py`, `report.py`, `runtime.py`, `sync_support.py`, `train.py`, `validate_snapshots.py`.
- [experiments/dflash_auf_scale_20260910/setup](<experiments/dflash_auf_scale_20260910/setup>): `eval_kicad_0.sh`, `eval_kicad_1.sh`, `eval_kicad_2.sh`, `eval_kicad_3.sh`, `eval_math_0.sh`, `eval_math_1.sh`, `eval_math_2.sh`, `eval_math_3.sh`, `finalize.sh`, `gate_kicad.sh`, `gate_math.sh`, `train_kicad.sh`, `train_math.sh`.
- [experiments/dflash_auf_scale_20260910/setup/runtime](<experiments/dflash_auf_scale_20260910/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_auf_scale_20260910](<experiments/dflash_auf_scale_20260910>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_auf_scale_20260910/measurements](<experiments/dflash_auf_scale_20260910/measurements>) — 16 local files: `kicad_full_16000/mapped_part0.json`, `kicad_full_16000/mapped_part1.json`, `kicad_full_16000/mapped_part2.json`, `kicad_full_16000/mapped_part3.json`, `kicad_full_8000/mapped_part0.json`, `kicad_full_8000/mapped_part1.json`, `kicad_full_8000/mapped_part2.json`, `kicad_full_8000/mapped_part3.json`; 8 additional files in this collection.
- [experiments/dflash_auf_scale_20260910/results](<experiments/dflash_auf_scale_20260910/results>) — 6 local files: `COMPLETE.json`, `acceptance_survival.csv`, `agreement.json`, `resources.json`, `summary.json`, `table.csv`.
- [experiments/dflash_auf_scale_20260910/setup](<experiments/dflash_auf_scale_20260910/setup>) — 8 local files: `ar_kicad.json`, `ar_math.json`, `availability.json`, `execution_node.txt`, `jobs.json`, `probe_indices.json`, `queue_handoff.json`, `upstream.json`.
- [experiments/dflash_auf_scale_20260910/validation](<experiments/dflash_auf_scale_20260910/validation>) — 1 local files: `snapshots.json`.

### dflash_auf_scaling_20260912

Location: [experiments/dflash_auf_scaling_20260912](<experiments/dflash_auf_scaling_20260912>).

Study guide: [experiments/dflash_auf_scaling_20260912/README.md](<experiments/dflash_auf_scaling_20260912/README.md>) — AUF five-W data × anchor scaling.

**Code and scripts**

- [experiments/dflash_auf_scaling_20260912](<experiments/dflash_auf_scaling_20260912>): `audit_manifests.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `monitor.py`, `objectives.py`, `prepare.py`, `queue_grid.py`, `queue_remaining.py`, `rescope.py`, `runtime.py`, `train.py`, `validate.py`.
- [experiments/dflash_auf_scaling_20260912/setup](<experiments/dflash_auf_scaling_20260912/setup>): `collect.sh`, `fit_kicad_n12288_a128.sh`, `fit_kicad_n12288_a24.sh`, `fit_kicad_n12288_a32.sh`, `fit_kicad_n12288_a64.sh`, `fit_kicad_n12288_a8.sh`, `fit_kicad_n16384_a128.sh`, `fit_kicad_n16384_a24.sh`, `fit_kicad_n16384_a32.sh`, `fit_kicad_n16384_a64.sh`, `fit_kicad_n16384_a8.sh`, `fit_kicad_n4096_a128.sh`, `fit_kicad_n4096_a24.sh`, `fit_kicad_n4096_a64.sh`, `fit_kicad_n4096_a8.sh`, `fit_kicad_n8192_a128.sh`, `fit_kicad_n8192_a24.sh`, `fit_kicad_n8192_a32.sh`, `fit_kicad_n8192_a64.sh`, `fit_kicad_n8192_a8.sh`, `fit_math_n12288_a128.sh`, `fit_math_n12288_a24.sh`, `fit_math_n12288_a32.sh`, `fit_math_n12288_a64.sh`, `fit_math_n12288_a8.sh`, `fit_math_n16384_a128.sh`, `fit_math_n16384_a24.sh`, `fit_math_n16384_a32.sh`, `fit_math_n16384_a64.sh`, `fit_math_n16384_a8.sh`, `fit_math_n4096_a128.sh`, `fit_math_n4096_a24.sh`, `fit_math_n4096_a64.sh`, `fit_math_n4096_a8.sh`, `fit_math_n8192_a128.sh`, `fit_math_n8192_a24.sh`, `fit_math_n8192_a32.sh`, `fit_math_n8192_a64.sh`, `fit_math_n8192_a8.sh`, `fit_nanocoder_n12288_a128.sh`, `fit_nanocoder_n12288_a24.sh`, `fit_nanocoder_n12288_a32.sh`, `fit_nanocoder_n12288_a64.sh`, `fit_nanocoder_n12288_a8.sh`, `fit_nanocoder_n16384_a128.sh`, `fit_nanocoder_n16384_a24.sh`, `fit_nanocoder_n16384_a32.sh`, `fit_nanocoder_n16384_a64.sh`, `fit_nanocoder_n16384_a8.sh`, `fit_nanocoder_n4096_a128.sh`, `fit_nanocoder_n4096_a24.sh`, `fit_nanocoder_n4096_a64.sh`, `fit_nanocoder_n4096_a8.sh`, `fit_nanocoder_n8192_a128.sh`, `fit_nanocoder_n8192_a24.sh`, `fit_nanocoder_n8192_a32.sh`, `fit_nanocoder_n8192_a64.sh`, `fit_nanocoder_n8192_a8.sh`, `gate_kicad_a128.sh`, `gate_kicad_a24.sh`, `gate_kicad_a32.sh`, `gate_kicad_a64.sh`, `gate_kicad_a8.sh`, `gate_math_a128.sh`, `gate_math_a24.sh`, `gate_math_a32.sh`, `gate_math_a64.sh`, `gate_math_a8.sh`, `gate_nanocoder_a128.sh`, `gate_nanocoder_a24.sh`, `gate_nanocoder_a32.sh`, `gate_nanocoder_a64.sh`, `gate_nanocoder_a8.sh`.

**Artifacts and supporting files**

- [experiments/dflash_auf_scaling_20260912](<experiments/dflash_auf_scaling_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_auf_scaling_20260912/measurements](<experiments/dflash_auf_scaling_20260912/measurements>) — 78 local files: `kicad_gate_a128_gate_adapted/mapped.json`, `kicad_gate_a24_gate_adapted/mapped.json`, `kicad_gate_a32_gate_adapted/mapped.json`, `kicad_gate_a64_gate_adapted/mapped.json`, `kicad_gate_a8_gate_adapted/mapped.json`, `kicad_n12288_a32_adapted/mapped_part0.json`, `kicad_n12288_a32_adapted/mapped_part1.json`, `kicad_n12288_a32_final_gate_adapted/mapped.json`; 70 additional files in this collection.
- [experiments/dflash_auf_scaling_20260912/modules](<experiments/dflash_auf_scaling_20260912/modules>) — 36 local files: `check_kicad_gate_a128/maps_full/summary.json`, `check_kicad_gate_a24/maps_full/summary.json`, `check_kicad_gate_a32/maps_full/summary.json`, `check_kicad_gate_a64/maps_full/summary.json`, `check_kicad_gate_a8/maps_full/summary.json`, `check_math_gate_a128/maps_full/summary.json`, `check_math_gate_a24/maps_full/summary.json`, `check_math_gate_a32/maps_full/summary.json`; 28 additional files in this collection.
- [experiments/dflash_auf_scaling_20260912/results](<experiments/dflash_auf_scaling_20260912/results>) — 5 local files: `COMPLETE.json`, `pareto_training_gpu_hours.pdf`, `pareto_training_seconds.pdf`, `summary.json`, `table.csv`.
- [experiments/dflash_auf_scaling_20260912/setup](<experiments/dflash_auf_scaling_20260912/setup>) — 22 local files: `execution_node.txt`, `grid.json`, `grid_before_reduction.json`, `jobs.json`, `jobs_before_reduction.json`, `kicad_12288.json`, `kicad_16384.json`, `kicad_4096.json`; 14 additional files in this collection.
- [experiments/dflash_auf_scaling_20260912/validation](<experiments/dflash_auf_scaling_20260912/validation>) — 2 local files: `cache_inventory.json`, `manifest_audit.json`.

### dflash_auf_serving_20260911

Location: [experiments/dflash_auf_serving_20260911](<experiments/dflash_auf_serving_20260911>).

Study guide: [experiments/dflash_auf_serving_20260911/README.md](<experiments/dflash_auf_serving_20260911/README.md>) — Supporting document; inspect its scope and provenance before use..

**Code and scripts**

- [experiments/dflash_auf_serving_20260911](<experiments/dflash_auf_serving_20260911>): `bank.py`, `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `build_requests.py`, `collect.py`, `contract.py`, `control.py`, `controller.py`, `counters.py`, `launch.py`, `prepare.py`, `queue_remaining.py`, `queue_run.py`, `references.py`, `release.py`, `router.py`, `server.py`, `snapshot_runtime.py`, `sync_support.py`, `train.py`, `validate_gates.py`.
- [experiments/dflash_auf_serving_20260911/setup](<experiments/dflash_auf_serving_20260911/setup>): `collect.sh`, `collect_v2.sh`, `collect_v3.sh`, `collect_v4.sh`, `gate_release.sh`, `gate_release_v2.sh`, `gate_release_v3.sh`, `gate_release_v4.sh`, `learned_mapped_full_0.sh`, `learned_mapped_full_1.sh`, `learned_mapped_gate_0.sh`, `learned_native_full_0.sh`, `learned_native_full_1.sh`, `learned_native_gate_0.sh`, `learned_repeat0.sh`, `learned_repeat1.sh`, `learned_v2_repeat0.sh`, `learned_v2_repeat1.sh`, `learned_v3_repeat0.sh`, `learned_v3_repeat1.sh`, `learned_v4_repeat0.sh`, `learned_v4_repeat1.sh`, `oracle_mapped_full_0.sh`, `oracle_mapped_full_1.sh`, `oracle_mapped_gate_0.sh`, `oracle_native_full_0.sh`, `oracle_native_full_1.sh`, `oracle_native_gate_0.sh`, `oracle_repeat0.sh`, `oracle_repeat1.sh`, `oracle_v2_repeat0.sh`, `oracle_v2_repeat1.sh`, `oracle_v3_repeat0.sh`, `oracle_v3_repeat1.sh`, `oracle_v4_repeat0.sh`, `oracle_v4_repeat1.sh`, `prepare.sh`, `prepare_v2.sh`, `prepare_v3.sh`, `prepare_v4.sh`, `references.sh`, `references_v2.sh`, `references_v3.sh`, `references_v4.sh`, `v2_learned_mapped_full_0.sh`, `v2_learned_mapped_full_1.sh`, `v2_learned_mapped_gate_0.sh`, `v2_learned_native_full_0.sh`, `v2_learned_native_full_1.sh`, `v2_learned_native_gate_0.sh`, `v2_oracle_mapped_full_0.sh`, `v2_oracle_mapped_full_1.sh`, `v2_oracle_mapped_gate_0.sh`, `v2_oracle_native_full_0.sh`, `v2_oracle_native_full_1.sh`, `v2_oracle_native_gate_0.sh`, `v3_learned_mapped_full_0.sh`, `v3_learned_mapped_full_1.sh`, `v3_learned_mapped_gate_0.sh`, `v3_learned_native_full_0.sh`, `v3_learned_native_full_1.sh`, `v3_learned_native_gate_0.sh`, `v3_oracle_mapped_full_0.sh`, `v3_oracle_mapped_full_1.sh`, `v3_oracle_mapped_gate_0.sh`, `v3_oracle_native_full_0.sh`, `v3_oracle_native_full_1.sh`, `v3_oracle_native_gate_0.sh`, `v4_learned_mapped_full_0.sh`, `v4_learned_mapped_full_1.sh`, `v4_learned_mapped_gate_0.sh`, `v4_learned_native_full_0.sh`, `v4_learned_native_full_1.sh`, `v4_learned_native_gate_0.sh`, `v4_oracle_mapped_full_0.sh`, `v4_oracle_mapped_full_1.sh`, `v4_oracle_mapped_gate_0.sh`, `v4_oracle_native_full_0.sh`, `v4_oracle_native_full_1.sh`, `v4_oracle_native_gate_0.sh`.
- [experiments/dflash_auf_serving_20260911/setup/runtime](<experiments/dflash_auf_serving_20260911/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_auf_serving_20260911](<experiments/dflash_auf_serving_20260911>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_auf_serving_20260911/data](<experiments/dflash_auf_serving_20260911/data>) — 1 local files: `train.json`.
- [experiments/dflash_auf_serving_20260911/modules](<experiments/dflash_auf_serving_20260911/modules>) — 3 local files: `router.npz`, `sklearn.joblib`, `vocabulary.json`.
- [experiments/dflash_auf_serving_20260911/results](<experiments/dflash_auf_serving_20260911/results>) — 6 local files: `2026-09-11_dflash_auf_mixture.md`, `2026-09-11_dflash_auf_target_router.md`, `COMPLETE.json`, `learned.json`, `oracle.json`, `router.json`.
- [experiments/dflash_auf_serving_20260911/setup](<experiments/dflash_auf_serving_20260911/setup>) — 19 local files: `eval.json`, `frozen_manifest.json`, `jobs.json`, `previous_requests.json`, `protocol.json`, `router_fit.json`, `router_fit_stdout.txt`, `runtime_31198.json`; 11 additional files in this collection.
- [experiments/dflash_auf_serving_20260911/validation](<experiments/dflash_auf_serving_20260911/validation>) — 6 local files: `data.json`, `manual_router.json`, `router_gate.json`, `small_fit/router.npz`, `small_fit/sklearn.joblib`, `small_fit/vocabulary.json`.

### dflash_auf_tail_decay_20260911

Location: [experiments/dflash_auf_tail_decay_20260911](<experiments/dflash_auf_tail_decay_20260911>).

Study guide: [experiments/dflash_auf_tail_decay_20260911/README.md](<experiments/dflash_auf_tail_decay_20260911/README.md>) — First-failure-relative DFlash decay.

**Code and scripts**

- [experiments/dflash_auf_tail_decay_20260911](<experiments/dflash_auf_tail_decay_20260911>): `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `eval_worker.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `prepare.py`, `queue_full.py`, `queue_remaining.py`, `runtime.py`, `submit_gate.py`, `sync_support.py`, `train.py`, `validate_export.py`, `validate_loss.py`.
- [experiments/dflash_auf_tail_decay_20260911/setup](<experiments/dflash_auf_tail_decay_20260911/setup>): `bounded_gate.sh`, `collect.sh`, `collect_hybrid_only.sh`, `hybrid_only_kicad.sh`, `hybrid_only_nanocoder.sh`, `run_kicad.sh`, `run_math.sh`, `run_nanocoder.sh`.

**Artifacts and supporting files**

- [experiments/dflash_auf_tail_decay_20260911](<experiments/dflash_auf_tail_decay_20260911>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_auf_tail_decay_20260911/results](<experiments/dflash_auf_tail_decay_20260911/results>) — 1 local files: `math_partial.json`.
- [experiments/dflash_auf_tail_decay_20260911/setup](<experiments/dflash_auf_tail_decay_20260911/setup>) — 7 local files: `execution_node.txt`, `handoff.json`, `jobs.json`, `kicad_gate_ids.json`, `math_gate_ids.json`, `nanocoder_gate_ids.json`, `resume_access.txt`.
- [experiments/dflash_auf_tail_decay_20260911/validation](<experiments/dflash_auf_tail_decay_20260911/validation>) — 2 local files: `loss.json`, `review.json`.

### dflash_body_decay_20260911

Location: [experiments/dflash_body_decay_20260911](<experiments/dflash_body_decay_20260911>).

Study guide: [experiments/dflash_body_decay_20260911/README.md](<experiments/dflash_body_decay_20260911/README.md>) — Body-LoRA DFlash decay CE versus AUF.

**Code and scripts**

- [experiments/dflash_body_decay_20260911](<experiments/dflash_body_decay_20260911>): `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `publish.py`, `queue_remaining.py`, `runtime.py`, `sync_support.py`, `train.py`, `validate_body.py`.
- [experiments/dflash_body_decay_20260911/setup](<experiments/dflash_body_decay_20260911/setup>): `bounded_live.sh`, `bounded_train.sh`, `collect.sh`, `full_kicad.sh`, `full_math.sh`, `full_nanocoder.sh`, `run_kicad.sh`, `run_math.sh`, `run_nanocoder.sh`.

**Artifacts and supporting files**

- [experiments/dflash_body_decay_20260911](<experiments/dflash_body_decay_20260911>) — 1 local files: `README.md`.
- [experiments/dflash_body_decay_20260911/results](<experiments/dflash_body_decay_20260911/results>) — 2 local files: `2026-09-11_dflash_body_decay.md`, `summary.json`.
- [experiments/dflash_body_decay_20260911/setup](<experiments/dflash_body_decay_20260911/setup>) — 12 local files: `current_access.txt`, `execution_node.txt`, `gates.json`, `handoff.json`, `jobs.json`, `kicad_gate_ids.json`, `math_gate_ids.json`, `nanocoder_gate_ids.json`; 4 additional files in this collection.
- [experiments/dflash_body_decay_20260911/validation](<experiments/dflash_body_decay_20260911/validation>) — 2 local files: `manual_release.json`, `release_evidence.json`.

### dflash_body_mixture_20260911

Location: [experiments/dflash_body_mixture_20260911](<experiments/dflash_body_mixture_20260911>).

Study guide: [experiments/dflash_body_mixture_20260911/README.md](<experiments/dflash_body_mixture_20260911/README.md>) — Explicit-ID multi-LoRA serving: body AUF versus fusion mapper.

**Code and scripts**

- [experiments/dflash_body_mixture_20260911](<experiments/dflash_body_mixture_20260911>): `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `body_runtime.py`, `collect.py`, `contract.py`, `control.py`, `controller.py`, `counters.py`, `launch.py`, `prepare.py`, `router.py`, `server.py`, `snapshot_runtime.py`, `sync_support.py`.
- [experiments/dflash_body_mixture_20260911/setup](<experiments/dflash_body_mixture_20260911/setup>): `bounded_body_0.sh`, `bounded_body_1.sh`, `bounded_mapped_0.sh`, `bounded_mapped_1.sh`, `oracle_body_full_0.sh`, `oracle_body_full_1.sh`, `oracle_body_gate_0.sh`, `oracle_body_gate_v2.sh`, `oracle_body_gate_v3.sh`, `oracle_mapped_full_0.sh`, `oracle_mapped_full_1.sh`, `oracle_mapped_gate_0.sh`, `pair_0.sh`, `pair_1.sh`.
- [experiments/dflash_body_mixture_20260911/setup/runtime](<experiments/dflash_body_mixture_20260911/setup/runtime>): `sitecustomize.py`.
- [experiments/dflash_body_mixture_20260911/upstream_reference](<experiments/dflash_body_mixture_20260911/upstream_reference>): `dflash.py`, `llm_base_proposer.py`, `punica_gpu.py`, `qwen3_dflash.py`.

**Artifacts and supporting files**

- [experiments/dflash_body_mixture_20260911](<experiments/dflash_body_mixture_20260911>) — 1 local files: `README.md`.
- [experiments/dflash_body_mixture_20260911/measurements](<experiments/dflash_body_mixture_20260911/measurements>) — 2 local files: `trial0_gate_oracle_body_c12.json`, `trial0_gate_oracle_mapped_c12.json`.
- [experiments/dflash_body_mixture_20260911/results](<experiments/dflash_body_mixture_20260911/results>) — 2 local files: `2026-09-11_dflash_body_mixture.md`, `summary.json`.
- [experiments/dflash_body_mixture_20260911/setup](<experiments/dflash_body_mixture_20260911/setup>) — 13 local files: `access_job.txt`, `execution_node.txt`, `handoff.json`, `jobs.json`, `provenance.json`, `runtime_31368.json`, `runtime_31369.json`, `runtime_31371.json`; 5 additional files in this collection.
- [experiments/dflash_body_mixture_20260911/validation](<experiments/dflash_body_mixture_20260911/validation>) — 3 local files: `kernel_check_last.json`, `kernel_check_oracle.json`, `manual_release.json`.

### dflash_body_r128_20260912

Location: [experiments/dflash_body_r128_20260912](<experiments/dflash_body_r128_20260912>).

Study guide: [experiments/dflash_body_r128_20260912/README.md](<experiments/dflash_body_r128_20260912/README.md>) — Body-r128 AUF baseline.

**Code and scripts**

- [experiments/dflash_body_r128_20260912](<experiments/dflash_body_r128_20260912>): `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `prepare.py`, `queue_remaining.py`, `runtime.py`, `sync_support.py`, `train.py`, `validate_body.py`.

**Artifacts and supporting files**

- [experiments/dflash_body_r128_20260912](<experiments/dflash_body_r128_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_body_r128_20260912/setup](<experiments/dflash_body_r128_20260912/setup>) — 1 local files: `jobs.json`.

### dflash_coding_diagnosis_20260909

Location: [experiments/dflash_coding_diagnosis_20260909](<experiments/dflash_coding_diagnosis_20260909>).

Study guide: [experiments/dflash_coding_diagnosis_20260909/README.md](<experiments/dflash_coding_diagnosis_20260909/README.md>) — Rust/CS diagnosis.

**Code and scripts**

- [experiments/dflash_coding_diagnosis_20260909](<experiments/dflash_coding_diagnosis_20260909>): `analyze_saved.py`, `audit_resources.py`, `capture.py`, `common.py`, `control.py`, `controller.py`, `fetch.py`, `finalize.py`, `launch.py`, `plot.py`, `prepare.py`, `probe.py`, `probe_model.py`, `summarize.py`.
- [experiments/dflash_coding_diagnosis_20260909/setup](<experiments/dflash_coding_diagnosis_20260909/setup>): `causal_gate_cs.sh`, `causal_gate_kicad.sh`, `causal_gate_math.sh`, `causal_gate_rust.sh`, `cs_shape_audit.sh`, `diagnosis_cs.sh`, `diagnosis_kicad.sh`, `diagnosis_math.sh`, `diagnosis_rust.sh`, `gate_cs.sh`, `gate_kicad.sh`, `gate_math.sh`, `gate_rust.sh`.

**Artifacts and supporting files**

- [experiments/dflash_coding_diagnosis_20260909](<experiments/dflash_coding_diagnosis_20260909>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_coding_diagnosis_20260909/results](<experiments/dflash_coding_diagnosis_20260909/results>) — 14 local files: `fixed_prefix_summary.json`, `fixed_prefix_survival.pdf`, `fixed_prefix_survival.png`, `probe_cs.json`, `probe_kicad.json`, `probe_math.json`, `probe_rust.json`, `remote_verification.json`; 6 additional files in this collection.
- [experiments/dflash_coding_diagnosis_20260909/setup](<experiments/dflash_coding_diagnosis_20260909/setup>) — 9 local files: `contract.json`, `cs_eval.json`, `cs_shape_audit-30155.log`, `jobs.json`, `kicad_eval.json`, `math_eval.json`, `provenance.json`, `rust_eval.json`; 1 additional files in this collection.
- [experiments/dflash_coding_diagnosis_20260909/validation](<experiments/dflash_coding_diagnosis_20260909/validation>) — 13 local files: `capture_adapted_cs_32.json`, `capture_adapted_cs_gate_2.json`, `capture_adapted_kicad_32.json`, `capture_adapted_kicad_gate_2.json`, `capture_adapted_math_32.json`, `capture_adapted_math_gate_2.json`, `capture_adapted_rust_32.json`, `capture_adapted_rust_gate_2.json`; 5 additional files in this collection.

### dflash_coding_lora_20260908

Location: [experiments/dflash_coding_lora_20260908](<experiments/dflash_coding_lora_20260908>).

**Code and scripts**

- [experiments/dflash_coding_lora_20260908](<experiments/dflash_coding_lora_20260908>): `architecture_pipeline.py`, `bootstrap.py`, `boundary.py`, `boundary_maps.py`, `build_graph.py`, `capture.py`, `check.py`, `check_maps.py`, `common.py`, `compress.py`, `control.py`, `controller.py`, `evaluate.py`, `evaluate_variants.py`, `finish.py`, `finish_architectures.py`, `generate.py`, `launch.py`, `maps_model.py`, `maps_pipeline.py`, `model.py`, `pipeline.py`, `plot.py`, `prepare_data.py`, `report.py`, `report_architectures.py`, `runtime.py`, `train.py`, `train_maps.py`, `truncate.py`, `validate_collection.py`.
- [experiments/dflash_coding_lora_20260908/backup_architectures](<experiments/dflash_coding_lora_20260908/backup_architectures>): `architecture_pipeline.py`, `bootstrap.py`, `boundary.py`, `boundary_maps.py`, `build_graph.py`, `capture.py`, `check.py`, `check_maps.py`, `common.py`, `compress.py`, `control.py`, `controller.py`, `evaluate.py`, `evaluate_variants.py`, `finish.py`, `finish_architectures.py`, `generate.py`, `launch.py`, `maps_model.py`, `maps_pipeline.py`, `model.py`, `pipeline.py`, `plot.py`, `prepare_data.py`, `report.py`, `report_architectures.py`, `runtime.py`, `train.py`, `train_maps.py`, `truncate.py`, `validate_collection.py`.
- [experiments/dflash_coding_lora_20260908/backup_remote](<experiments/dflash_coding_lora_20260908/backup_remote>): `bootstrap.py`, `boundary.py`, `build_graph.py`, `capture.py`, `check.py`, `common.py`, `compress.py`, `control.py`, `controller.py`, `evaluate.py`, `finish.py`, `generate.py`, `launch.py`, `model.py`, `pipeline.py`, `plot.py`, `prepare_data.py`, `report.py`, `runtime.py`, `train.py`, `truncate.py`, `validate_collection.py`.
- [experiments/dflash_coding_lora_20260908/setup](<experiments/dflash_coding_lora_20260908/setup>): `architecture_check_draft_r12.sh`, `architecture_check_draft_r3.sh`, `architecture_check_fusion_full.sh`, `architecture_check_fusion_r224.sh`, `architecture_check_maps_full.sh`, `architecture_fit_draft_r12.sh`, `architecture_fit_draft_r3.sh`, `architecture_fit_fusion_full.sh`, `architecture_fit_fusion_r224.sh`, `architecture_fit_maps_full.sh`, `architecture_full_draft_r12_0.sh`, `architecture_full_draft_r12_1.sh`, `architecture_full_draft_r12_2.sh`, `architecture_full_draft_r12_3.sh`, `architecture_full_draft_r3_0.sh`, `architecture_full_draft_r3_1.sh`, `architecture_full_draft_r3_2.sh`, `architecture_full_draft_r3_3.sh`, `architecture_full_fusion_full_0.sh`, `architecture_full_fusion_full_1.sh`, `architecture_full_fusion_full_2.sh`, `architecture_full_fusion_full_3.sh`, `architecture_full_fusion_r224_0.sh`, `architecture_full_fusion_r224_1.sh`, `architecture_full_fusion_r224_2.sh`, `architecture_full_fusion_r224_3.sh`, `architecture_full_maps_full_0.sh`, `architecture_full_maps_full_1.sh`, `architecture_full_maps_full_2.sh`, `architecture_full_maps_full_3.sh`, `architecture_probe_draft_r12.sh`, `architecture_probe_draft_r3.sh`, `architecture_probe_fusion_full.sh`, `architecture_probe_fusion_r224.sh`, `architecture_probe_maps_full.sh`, `bootstrap.sh`, `capture_full_0.sh`, `capture_full_1.sh`, `capture_full_2.sh`, `capture_full_3.sh`, `check_cap_ar.sh`, `check_cap_native.sh`, `check_collection.sh`, `check_eval_ar.sh`, `check_eval_native.sh`, `compress_fusion_r2.sh`, `compress_fusion_r2_ready.sh`, `eval_full_ar_0.sh`, `eval_full_ar_1.sh`, `eval_full_ar_2.sh`, `eval_full_ar_3.sh`, `eval_full_fusion_r56_0.sh`, `eval_full_fusion_r56_1.sh`, `eval_full_fusion_r56_2.sh`, `eval_full_fusion_r56_3.sh`, `eval_full_fusion_svd2_0.sh`, `eval_full_fusion_svd2_1.sh`, `eval_full_fusion_svd2_2.sh`, `eval_full_fusion_svd2_3.sh`, `eval_full_native_0.sh`, `eval_full_native_1.sh`, `eval_full_native_2.sh`, `eval_full_native_3.sh`, `fit_fusion_r56.sh`, `generate_full_0.sh`, `generate_full_1.sh`, `generate_full_2.sh`, `generate_full_3.sh`, `probe_fusion_r56.sh`, `probe_fusion_svd2.sh`.

**Artifacts and supporting files**

- [experiments/dflash_coding_lora_20260908](<experiments/dflash_coding_lora_20260908>) — 2 local files: `report_methods.md`, `state.json`.
- [experiments/dflash_coding_lora_20260908/adapter](<experiments/dflash_coding_lora_20260908/adapter>) — 6 local files: `README.md`, `adapter_config.json`, `adapter_model.safetensors`, `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`.
- [experiments/dflash_coding_lora_20260908/backup_architectures](<experiments/dflash_coding_lora_20260908/backup_architectures>) — 30 local files: `modules/full/draft_r12/final.pt`, `modules/full/draft_r12/summary.json`, `modules/full/draft_r3/final.pt`, `modules/full/draft_r3/summary.json`, `modules/full/fusion_full/final.pt`, `modules/full/fusion_full/summary.json`, `modules/full/fusion_r224/final.pt`, `modules/full/fusion_r224/summary.json`; 22 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/backup_remote](<experiments/dflash_coding_lora_20260908/backup_remote>) — 266 local files: `features/check_native/00000.json`, `features/full/00032.json`, `features/full/00064.json`, `features/full/00096.json`, `features/full/00128.json`, `features/full/00160.json`, `features/full/00192.json`, `features/full/00224.json`; 258 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/dataset](<experiments/dflash_coding_lora_20260908/dataset>) — 3 local files: `README.md`, `data/test-00000-of-00001.parquet`, `data/train-00000-of-00001.parquet`.
- [experiments/dflash_coding_lora_20260908/features](<experiments/dflash_coding_lora_20260908/features>) — 129 local files: `check_native/00000.json`, `full/00000.json`, `full/00032.json`, `full/00064.json`, `full/00096.json`, `full/00128.json`, `full/00160.json`, `full/00192.json`; 121 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/measurements](<experiments/dflash_coding_lora_20260908/measurements>) — 52 local files: `architecture_check_draft_r12/mapped.json`, `architecture_check_draft_r3/mapped.json`, `architecture_check_fusion_full/mapped.json`, `architecture_check_fusion_r224/mapped.json`, `architecture_check_maps_full/mapped.json`, `architecture_full_draft_r12/mapped_part0.json`, `architecture_full_draft_r12/mapped_part1.json`, `architecture_full_draft_r12/mapped_part2.json`; 44 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/modules](<experiments/dflash_coding_lora_20260908/modules>) — 14 local files: `full/draft_r12/final.pt`, `full/draft_r12/summary.json`, `full/draft_r3/final.pt`, `full/draft_r3/summary.json`, `full/fusion_full/final.pt`, `full/fusion_full/summary.json`, `full/fusion_r224/final.pt`, `full/fusion_r224/summary.json`; 6 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/results](<experiments/dflash_coding_lora_20260908/results>) — 12 local files: `acceptance_latency.pdf`, `acceptance_latency.png`, `acceptance_survival.csv`, `architecture_acceptance_survival.csv`, `architecture_checkpoint_backup.json`, `architecture_metrics.csv`, `architecture_resource_audit.json`, `architectures.json`; 4 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/rollouts](<experiments/dflash_coding_lora_20260908/rollouts>) — 129 local files: `check_native/00000.json`, `full/00000.json`, `full/00032.json`, `full/00064.json`, `full/00096.json`, `full/00128.json`, `full/00160.json`, `full/00192.json`; 121 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/setup](<experiments/dflash_coding_lora_20260908/setup>) — 26 local files: `adapter_provenance.json`, `architecture_artifact_manifest.json`, `architecture_check_stages.json`, `architecture_done.json`, `architecture_graph.json`, `architecture_pipeline.log`, `architecture_scope.json`, `data_contract.json`; 18 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/validation](<experiments/dflash_coding_lora_20260908/validation>) — 67 local files: `boundary_draft_r12.json`, `boundary_draft_r3.json`, `boundary_fusion_full.json`, `boundary_fusion_r224.json`, `boundary_fusion_r56.json`, `boundary_maps_full.json`, `check_r3_draft_r12.json`, `check_r3_draft_r3.json`; 59 additional files in this collection.
- [experiments/dflash_coding_lora_20260908/upstream](<experiments/dflash_coding_lora_20260908/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_cross_size

Location: [experiments/dflash_cross_size](<experiments/dflash_cross_size>).

Study guide: [experiments/dflash_cross_size/README.md](<experiments/dflash_cross_size/README.md>) — DFlash cross-size study.

**Code and scripts**

- [experiments/dflash_cross_size](<experiments/dflash_cross_size>): `acceptance_distribution.py`, `build_report.py`, `study.py`.
- [experiments/dflash_cross_size/src/baseline](<experiments/dflash_cross_size/src/baseline>): `run.sh`.
- [experiments/dflash_cross_size/src/data](<experiments/dflash_cross_size/src/data>): `generate_rollouts.py`, `generate_rollouts_512.py`, `prepare_dataset.py`, `prepare_eval_prompts.py`.
- [experiments/dflash_cross_size/src/features](<experiments/dflash_cross_size/src/features>): `capture.py`, `capture_runtime.py`, `sampling.py`, `sitecustomize.py`.
- [experiments/dflash_cross_size/src/rollout_comparison/4096](<experiments/dflash_cross_size/src/rollout_comparison/4096>): `capture_features.py`, `capture_runtime.py`, `train_mapper.py`.
- [experiments/dflash_cross_size/src/rollout_comparison/512](<experiments/dflash_cross_size/src/rollout_comparison/512>): `capture_features.py`, `capture_runtime.py`, `train_mapper.py`.
- [experiments/dflash_cross_size/src/sweep](<experiments/dflash_cross_size/src/sweep>): `benchmark_revalidate_r1.py`, `capture_head.py`, `data.py`, `export.py`, `modules.py`, `rpc_tensor.py`, `runtime.py`, `runtime_revalidate_r1.py`, `sampling.py`, `sitecustomize.py`, `specs.py`, `train.py`, `transfer_runtime.py`, `worker_revalidate_r1.py`.

**Artifacts and supporting files**

- [experiments/dflash_cross_size](<experiments/dflash_cross_size>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_cross_size/provenance](<experiments/dflash_cross_size/provenance>) — 28 local files: `checkpoints.json`, `dataset.json`, `decoding.json`, `drafter_sizes.json`, `features.json`, `models.json`, `rollout_4096_training.json`, `rollout_512_training.json`; 20 additional files in this collection.
- [experiments/dflash_cross_size/results](<experiments/dflash_cross_size/results>) — 7 local files: `acceptance_distribution.csv`, `acceptance_distribution.json`, `acceptance_distribution.png`, `acceptance_distribution.svg`, `metrics.csv`, `metrics.json`, `training.csv`.
- [experiments/dflash_cross_size/src](<experiments/dflash_cross_size/src>) — 1 local files: `baseline/config.md`.

### dflash_cs_awq_20260909

Location: [experiments/dflash_cs_awq_20260909](<experiments/dflash_cs_awq_20260909>).

Study guide: [experiments/dflash_cs_awq_20260909/README.md](<experiments/dflash_cs_awq_20260909/README.md>) — Computer-science target: requested standalone and MoE study.

**Code and scripts**

- [experiments/dflash_cs_awq_20260909](<experiments/dflash_cs_awq_20260909>): `boundary.py`, `capture.py`, `check.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `download.py`, `evaluate_variants.py`, `full_pipeline.py`, `generate.py`, `launch.py`, `model.py`, `prepare_data.py`, `probe.py`, `probe_controller.py`, `quantized_worker.py`, `report.py`, `runtime.py`, `train.py`, `validate_collection.py`.
- [experiments/dflash_cs_awq_20260909/setup](<experiments/dflash_cs_awq_20260909/setup>): `collection_check.sh`, `full_capture_0.sh`, `full_capture_1.sh`, `full_capture_2.sh`, `full_capture_3.sh`, `full_eval_ar.sh`, `full_eval_fusion_r56.sh`, `full_eval_native.sh`, `full_generation_0.sh`, `full_generation_1.sh`, `full_generation_2.sh`, `full_generation_3.sh`, `full_training.sh`, `mapped_gate_ar.sh`, `mapped_gate_fusion_r56.sh`, `mapped_gate_native.sh`, `metrics_gate_fusion_r56.sh`, `metrics_gate_native.sh`, `probe_ar.sh`, `probe_ids_ar.sh`, `probe_ids_native.sh`, `probe_native.sh`, `quantized_gate_fusion_r56.sh`, `quantized_gate_native.sh`.

**Artifacts and supporting files**

- [experiments/dflash_cs_awq_20260909](<experiments/dflash_cs_awq_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_cs_awq_20260909/dataset](<experiments/dflash_cs_awq_20260909/dataset>) — 2 local files: `primeintellect/train-00002-of-00005.parquet`, `primeintellect/train-00003-of-00005.parquet`.
- [experiments/dflash_cs_awq_20260909/measurements](<experiments/dflash_cs_awq_20260909/measurements>) — 6 local files: `full_ar/ar.json`, `full_fusion_r56/mapped.json`, `full_native/native.json`, `gate_ar/ar.json`, `gate_fusion_r56/mapped.json`, `gate_native/native.json`.
- [experiments/dflash_cs_awq_20260909/modules](<experiments/dflash_cs_awq_20260909/modules>) — 2 local files: `full/fusion_r56/final.pt`, `full/fusion_r56/summary.json`.
- [experiments/dflash_cs_awq_20260909/results](<experiments/dflash_cs_awq_20260909/results>) — 5 local files: `acceptance_distribution.csv`, `acceptance_survival.csv`, `aggregation_stdout.json`, `exact_agreement.json`, `summary.json`.
- [experiments/dflash_cs_awq_20260909/rollouts](<experiments/dflash_cs_awq_20260909/rollouts>) — 129 local files: `check_native/00000.json`, `full/00000.json`, `full/00032.json`, `full/00064.json`, `full/00096.json`, `full/00128.json`, `full/00160.json`, `full/00192.json`; 121 additional files in this collection.
- [experiments/dflash_cs_awq_20260909/setup](<experiments/dflash_cs_awq_20260909/setup>) — 17 local files: `DeepCoder-Preview-Dataset_README.md`, `DeepCoder-Preview-Dataset_api.json`, `collection_check-30015_tail.log`, `data_contract.json`, `download_verified.json`, `eval.json`, `full_pipeline.log`, `full_pipeline.pid`; 9 additional files in this collection.
- [experiments/dflash_cs_awq_20260909/target](<experiments/dflash_cs_awq_20260909/target>) — 11 local files: `.gitattributes`, `LICENSE`, `README.md`, `SHA256SUMS`, `chat_template.jinja`, `config.json`, `generation_config.json`, `model.safetensors`; 3 additional files in this collection.
- [experiments/dflash_cs_awq_20260909/validation](<experiments/dflash_cs_awq_20260909/validation>) — 12 local files: `ar_probe.json`, `base_embedding_comparison.json`, `boundary_fusion_r56.json`, `check_r3_fusion_r56.json`, `collection_check_native.json`, `collection_full.json`, `mapped_gate_comparison.json`, `native_probe.json`; 4 additional files in this collection.

### dflash_cs_moe_20260909

Location: [experiments/dflash_cs_moe_20260909](<experiments/dflash_cs_moe_20260909>).

Study guide: [experiments/dflash_cs_moe_20260909/README.md](<experiments/dflash_cs_moe_20260909/README.md>) — Math + KiCad + CS fusion MoE with two resident target engines.

**Code and scripts**

- [experiments/dflash_cs_moe_20260909](<experiments/dflash_cs_moe_20260909>): `audit_resources.py`, `check.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `deployment_runtime.py`, `deployment_worker.py`, `full_pipeline.py`, `gate_pipeline.py`, `launch.py`, `mixture.py`, `model.py`, `prepare_bank.py`, `report.py`, `router_analysis.py`, `serve_separate.py`, `train.py`.
- [experiments/dflash_cs_moe_20260909/setup](<experiments/dflash_cs_moe_20260909/setup>): `check_router.sh`, `check_scratch.sh`, `full_serve_native_0.sh`, `full_serve_native_1.sh`, `full_serve_native_2.sh`, `full_serve_native_3.sh`, `full_serve_router_0.sh`, `full_serve_router_1.sh`, `full_serve_router_2.sh`, `full_serve_router_3.sh`, `full_serve_scratch_0.sh`, `full_serve_scratch_1.sh`, `full_serve_scratch_2.sh`, `full_serve_scratch_3.sh`, `full_serve_select_0.sh`, `full_serve_select_1.sh`, `full_serve_select_2.sh`, `full_serve_select_3.sh`, `full_train_router.sh`, `full_train_scratch.sh`, `serve_gate_ar.sh`, `serve_gate_native.sh`, `serve_gate_router.sh`, `serve_gate_scratch.sh`, `serve_gate_select.sh`.
- [experiments/dflash_cs_moe_20260909/setup/shared_runtime](<experiments/dflash_cs_moe_20260909/setup/shared_runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_cs_moe_20260909](<experiments/dflash_cs_moe_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_cs_moe_20260909/exports](<experiments/dflash_cs_moe_20260909/exports>) — 4 local files: `check/router/mixture.pt`, `check/scratch/mixture.pt`, `full/router/mixture.pt`, `full/scratch/mixture.pt`.
- [experiments/dflash_cs_moe_20260909/measurements](<experiments/dflash_cs_moe_20260909/measurements>) — 21 local files: `separate_ar_gate/part0.json`, `separate_native_full/part0.json`, `separate_native_full/part1.json`, `separate_native_full/part2.json`, `separate_native_full/part3.json`, `separate_native_gate/part0.json`, `separate_router_full/part0.json`, `separate_router_full/part1.json`; 13 additional files in this collection.
- [experiments/dflash_cs_moe_20260909/modules](<experiments/dflash_cs_moe_20260909/modules>) — 12 local files: `check/router/final.pt`, `check/router/progress.json`, `check/router/summary.json`, `check/scratch/final.pt`, `check/scratch/progress.json`, `check/scratch/summary.json`, `full/router/final.pt`, `full/router/routing.json`; 4 additional files in this collection.
- [experiments/dflash_cs_moe_20260909/results](<experiments/dflash_cs_moe_20260909/results>) — 6 local files: `acceptance_survival.csv`, `agreement.json`, `metrics.csv`, `remote_backup_verification.json`, `resource_audit.json`, `summary.json`.
- [experiments/dflash_cs_moe_20260909/setup](<experiments/dflash_cs_moe_20260909/setup>) — 9 local files: `bank_provenance.json`, `full_pipeline.log`, `full_pipeline.pid`, `gate_pipeline.log`, `gate_pipeline.pid`, `jobs.json`, `probe_indices.json`, `references.json`; 1 additional files in this collection.
- [experiments/dflash_cs_moe_20260909/validation](<experiments/dflash_cs_moe_20260909/validation>) — 8 local files: `base_embedding_comparison.json`, `check_triple_router.json`, `check_triple_scratch.json`, `deployment_gate.json`, `full_native_agreement.json`, `full_router_agreement.json`, `full_scratch_agreement.json`, `full_select_agreement.json`.

### dflash_decay32_20260912

Location: [experiments/dflash_decay32_20260912](<experiments/dflash_decay32_20260912>).

Study guide: [experiments/dflash_decay32_20260912/README.md](<experiments/dflash_decay32_20260912/README.md>) — Matched decaying-CE architecture comparison.

**Code and scripts**

- [experiments/dflash_decay32_20260912](<experiments/dflash_decay32_20260912>): `check_loss.py`, `collect.py`, `common.py`, `launch_jobs.py`, `model.py`, `pack_checkpoint.py`, `preflight_job.sh`, `report.py`, `stage_assets.py`, `sync.py`, `train.py`, `train_job.sh`.

**Artifacts and supporting files**

- [experiments/dflash_decay32_20260912](<experiments/dflash_decay32_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_decay32_20260912/measurements](<experiments/dflash_decay32_20260912/measurements>) — 72 local files: `kicad_bfloat16_full_decay32_body_r128_part0.json`, `kicad_bfloat16_full_decay32_body_r128_part1.json`, `kicad_bfloat16_full_decay32_body_r128_part2.json`, `kicad_bfloat16_full_decay32_body_r128_part3.json`, `kicad_bfloat16_full_decay32_fusion_delta_part0.json`, `kicad_bfloat16_full_decay32_fusion_delta_part1.json`, `kicad_bfloat16_full_decay32_fusion_delta_part2.json`, `kicad_bfloat16_full_decay32_fusion_delta_part3.json`; 64 additional files in this collection.
- [experiments/dflash_decay32_20260912/modules](<experiments/dflash_decay32_20260912/modules>) — 90 local files: `check_kicad_body_r128/body_r128/progress.json`, `check_kicad_body_r128/body_r128/summary.json`, `check_kicad_fusion_delta/fusion_delta/progress.json`, `check_kicad_fusion_delta/fusion_delta/summary.json`, `check_kicad_maps_full/maps_full/progress.json`, `check_kicad_maps_full/maps_full/summary.json`, `check_kicad_maps_r128/maps_r128/progress.json`, `check_kicad_maps_r128/maps_r128/summary.json`; 82 additional files in this collection.
- [experiments/dflash_decay32_20260912/results](<experiments/dflash_decay32_20260912/results>) — 3 local files: `table.csv`, `table.json`, `table.md`.
- [experiments/dflash_decay32_20260912/setup](<experiments/dflash_decay32_20260912/setup>) — 23 local files: `code.tar.gz`, `jobs.json`, `kicad_body_r128_export.json`, `kicad_fusion_delta_export.json`, `kicad_maps_full_export.json`, `kicad_maps_r128_export.json`, `kicad_maps_r28_export.json`, `kicad_maps_r56_export.json`; 15 additional files in this collection.
- [experiments/dflash_decay32_20260912/validation](<experiments/dflash_decay32_20260912/validation>) — 4 local files: `kicad_release.json`, `loss.json`, `math_release.json`, `nanocoder_release.json`.
- [experiments/dflash_decay32_20260912/__pycache__](<experiments/dflash_decay32_20260912/__pycache__>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_extensions_20260916

Location: [experiments/dflash_extensions_20260916](<experiments/dflash_extensions_20260916>).

Study guide: [experiments/dflash_extensions_20260916/README.md](<experiments/dflash_extensions_20260916/README.md>) — T1 MLP and EAGLE transfer pilots.

**Code and scripts**

- [experiments/dflash_extensions_20260916](<experiments/dflash_extensions_20260916>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `launch_parallel.py`, `launch_sixth.py`, `merge_caches.py`, `modules.py`, `parallel_capture.py`, `parallel_worker.sh`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_capture0](<experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_capture0>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `modules.py`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_capture1](<experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_capture1>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `modules.py`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_eval_all](<experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_eval_all>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `modules.py`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_eval_parallel](<experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_eval_parallel>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `launch_parallel.py`, `launch_sixth.py`, `merge_caches.py`, `modules.py`, `parallel_capture.py`, `parallel_worker.sh`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_full](<experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_full>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `modules.py`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_full_parallel](<experiments/dflash_extensions_20260916/source_snapshots/ext_eagle_full_parallel>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `launch_parallel.py`, `launch_sixth.py`, `merge_caches.py`, `modules.py`, `parallel_capture.py`, `parallel_worker.sh`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.
- [experiments/dflash_extensions_20260916/source_snapshots/ext_mlp_eval_all](<experiments/dflash_extensions_20260916/source_snapshots/ext_mlp_eval_all>): `capture_eagle.py`, `diagnose_eagle.py`, `evaluate.py`, `launch.py`, `modules.py`, `preflight.py`, `reconcile.py`, `runtime.py`, `train.py`, `worker.sh`.

**Artifacts and supporting files**

- [experiments/dflash_extensions_20260916](<experiments/dflash_extensions_20260916>) — 29 local files: `README.md`, `config.json`, `ext_eagle_all_check_launch.json`, `ext_eagle_capture0_launch.json`, `ext_eagle_capture1_launch.json`, `ext_eagle_capture_check_launch.json`, `ext_eagle_decode_check2_launch.json`, `ext_eagle_decode_check_launch.json`, `ext_eagle_diagnosis_launch.json`, `ext_eagle_eval_all_launch.json`, `ext_eagle_eval_parallel_launch.json`, `ext_eagle_fit_check_launch.json`, `ext_eagle_full_launch.json`, `ext_eagle_full_parallel_launch.json`, `ext_eagle_treeaudit_launch.json`, `ext_mlp_all_check_launch.json`, `ext_mlp_check2_launch.json`, `ext_mlp_check3_launch.json`, `ext_mlp_decode_check_launch.json`, `ext_mlp_eval_all_launch.json`, `ext_mlp_full_launch.json`, `ext_numeric_mlp_launch.json`, `merge_coordinator.log`, `merge_coordinator.pid`, `parallel_launch.json`, `remaining_capture.json`, `report_metrics.json`, `report_sources.json`, `state.json`.
- [experiments/dflash_extensions_20260916/measurements](<experiments/dflash_extensions_20260916/measurements>) — 8 local files: `eagle_chat.json`, `eagle_code.json`, `eagle_gsm.json`, `eagle_math.json`, `mlp_chat.json`, `mlp_code.json`, `mlp_gsm.json`, `mlp_math.json`.
- [experiments/dflash_extensions_20260916/runs](<experiments/dflash_extensions_20260916/runs>) — 2 local files: `eagle_n16384/summary.json`, `mlp_n16384/summary.json`.
- [experiments/dflash_extensions_20260916/source_snapshots](<experiments/dflash_extensions_20260916/source_snapshots>) — 132 local files: `ext_eagle_capture0/README.md`, `ext_eagle_capture0/config.json`, `ext_eagle_capture0/ext_eagle_all_check_launch.json`, `ext_eagle_capture0/ext_eagle_capture_check_launch.json`, `ext_eagle_capture0/ext_eagle_decode_check2_launch.json`, `ext_eagle_capture0/ext_eagle_decode_check_launch.json`, `ext_eagle_capture0/ext_eagle_diagnosis_launch.json`, `ext_eagle_capture0/ext_eagle_fit_check_launch.json`; 124 additional files in this collection.
- [experiments/dflash_extensions_20260916/validation](<experiments/dflash_extensions_20260916/validation>) — 7 local files: `eagle_approved.json`, `eagle_capture_approved.json`, `eagle_disagreements.json`, `eagle_eval_approved.json`, `mlp_approved.json`, `mlp_eval_approved.json`, `numeric.json`.
- [experiments/dflash_extensions_20260916/validation_eval](<experiments/dflash_extensions_20260916/validation_eval>) — 8 local files: `eagle_chat.json`, `eagle_code.json`, `eagle_gsm.json`, `eagle_math.json`, `mlp_chat.json`, `mlp_code.json`, `mlp_gsm.json`, `mlp_math.json`.

### dflash_features25_20260906

Location: [experiments/dflash_features25_20260906](<experiments/dflash_features25_20260906>).

**Code and scripts**

- [experiments/dflash_features25_20260906](<experiments/dflash_features25_20260906>): `capture.py`, `capture_runtime.py`, `controller.py`, `run.py`, `sampling.py`, `sitecustomize.py`.
- [experiments/dflash_features25_20260906/runtime_r1](<experiments/dflash_features25_20260906/runtime_r1>): `capture_runtime.py`, `sitecustomize.py`.
- [experiments/dflash_features25_20260906/setup](<experiments/dflash_features25_20260906/setup>): `capture_4.sh`, `capture_4_r1.sh`, `capture_8.sh`, `capture_8_r1.sh`, `check_4.sh`, `check_4_r1.sh`, `check_8.sh`, `check_8_r1.sh`.

**Artifacts and supporting files**

- [experiments/dflash_features25_20260906](<experiments/dflash_features25_20260906>) — 2 local files: `manifest.json`, `state.json`.
- [experiments/dflash_features25_20260906/setup](<experiments/dflash_features25_20260906/setup>) — 6 local files: `controller.log`, `data_contract.json`, `jobs.json`, `monitor.json`, `provenance.json`, `source_hashes_r1.json`.
- [experiments/dflash_features25_20260906/validation](<experiments/dflash_features25_20260906/validation>) — 2 local files: `comparison.json`, `gate.json`.

### dflash_five_ba32_20260912

Location: [experiments/dflash_five_ba32_20260912](<experiments/dflash_five_ba32_20260912>).

**Code and scripts**

- [experiments/dflash_five_ba32_20260912](<experiments/dflash_five_ba32_20260912>): `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `pca.py`, `queue_remaining.py`, `runtime.py`, `train.py`, `validate.py`.
- [experiments/dflash_five_ba32_20260912/setup](<experiments/dflash_five_ba32_20260912/setup>): `check_kicad_maps_r128.sh`, `check_kicad_maps_r28.sh`, `check_kicad_maps_r56.sh`, `check_math_maps_r128.sh`, `check_math_maps_r28.sh`, `check_math_maps_r56.sh`, `check_nanocoder_maps_r128.sh`, `check_nanocoder_maps_r28.sh`, `check_nanocoder_maps_r56.sh`, `fit_kicad_maps_r128.sh`, `fit_kicad_maps_r28.sh`, `fit_kicad_maps_r56.sh`, `fit_math_maps_r128.sh`, `fit_math_maps_r28.sh`, `fit_math_maps_r56.sh`, `fit_nanocoder_maps_r128.sh`, `fit_nanocoder_maps_r28.sh`, `fit_nanocoder_maps_r56.sh`, `pca32.sh`.

**Artifacts and supporting files**

- [experiments/dflash_five_ba32_20260912/results](<experiments/dflash_five_ba32_20260912/results>) — 1 local files: `math_partial.json`.
- [experiments/dflash_five_ba32_20260912/setup](<experiments/dflash_five_ba32_20260912/setup>) — 3 local files: `execution_node.txt`, `jobs.json`, `sweep_tails.json`.

### dflash_five_ba512_20260912

Location: [experiments/dflash_five_ba512_20260912](<experiments/dflash_five_ba512_20260912>).

Study guide: [experiments/dflash_five_ba512_20260912/README.md](<experiments/dflash_five_ba512_20260912/README.md>) — Five factorized replacement maps, AUF512.

**Code and scripts**

- [experiments/dflash_five_ba512_20260912](<experiments/dflash_five_ba512_20260912>): `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `migrate_queue.py`, `model.py`, `objectives.py`, `pca.py`, `prepare.py`, `queue_remaining.py`, `recover_queue.py`, `restore_pending.py`, `runtime.py`, `submit.py`, `sync_support.py`, `train.py`, `validate.py`.
- [experiments/dflash_five_ba512_20260912/setup](<experiments/dflash_five_ba512_20260912/setup>): `check_kicad_maps_r128.sh`, `check_kicad_maps_r28.sh`, `check_kicad_maps_r56.sh`, `check_math_maps_r128.sh`, `check_math_maps_r28.sh`, `check_math_maps_r56.sh`, `check_nanocoder_maps_r128.sh`, `check_nanocoder_maps_r28.sh`, `check_nanocoder_maps_r56.sh`, `collect.sh`, `full_kicad_maps_r128.sh`, `full_kicad_maps_r28.sh`, `full_kicad_maps_r56.sh`, `full_math_maps_r128.sh`, `full_math_maps_r28.sh`, `full_math_maps_r56.sh`, `full_nanocoder_maps_r128.sh`, `full_nanocoder_maps_r28.sh`, `full_nanocoder_maps_r56.sh`, `node06_check_kicad_maps_r128.sh`, `node06_check_kicad_maps_r28.sh`, `node06_check_kicad_maps_r56.sh`, `node06_check_math_maps_r128.sh`, `node06_check_math_maps_r28.sh`, `node06_check_math_maps_r56.sh`, `node06_check_nanocoder_maps_r128.sh`, `node06_check_nanocoder_maps_r28.sh`, `node06_check_nanocoder_maps_r56.sh`, `node06_collect.sh`, `node06_full_kicad_maps_r128.sh`, `node06_full_kicad_maps_r28.sh`, `node06_full_kicad_maps_r56.sh`, `node06_full_math_maps_r128.sh`, `node06_full_math_maps_r28.sh`, `node06_full_math_maps_r56.sh`, `node06_full_nanocoder_maps_r128.sh`, `node06_full_nanocoder_maps_r28.sh`, `node06_full_nanocoder_maps_r56.sh`, `node06_pca.sh`, `pca.sh`, `recovered_check_kicad_maps_r128.sh`, `recovered_check_kicad_maps_r28.sh`, `recovered_check_kicad_maps_r56.sh`, `recovered_check_math_maps_r128.sh`, `recovered_check_math_maps_r28.sh`, `recovered_check_math_maps_r56.sh`, `recovered_check_nanocoder_maps_r128.sh`, `recovered_check_nanocoder_maps_r28.sh`, `recovered_check_nanocoder_maps_r56.sh`, `recovered_collect.sh`, `recovered_full_kicad_maps_r128.sh`, `recovered_full_kicad_maps_r28.sh`, `recovered_full_kicad_maps_r56.sh`, `recovered_full_math_maps_r128.sh`, `recovered_full_math_maps_r28.sh`, `recovered_full_math_maps_r56.sh`, `recovered_full_nanocoder_maps_r128.sh`, `recovered_full_nanocoder_maps_r28.sh`, `recovered_full_nanocoder_maps_r56.sh`, `recovered_pca.sh`, `resume_check_kicad_maps_r128.sh`, `resume_check_kicad_maps_r28.sh`, `resume_check_kicad_maps_r56.sh`, `resume_check_math_maps_r128.sh`, `resume_check_math_maps_r28.sh`, `resume_check_math_maps_r56.sh`, `resume_check_nanocoder_maps_r128.sh`, `resume_check_nanocoder_maps_r28.sh`, `resume_check_nanocoder_maps_r56.sh`, `resume_collect.sh`, `resume_full_kicad_maps_r128.sh`, `resume_full_kicad_maps_r28.sh`, `resume_full_kicad_maps_r56.sh`, `resume_full_math_maps_r128.sh`, `resume_full_math_maps_r28.sh`, `resume_full_math_maps_r56.sh`, `resume_full_nanocoder_maps_r128.sh`, `resume_full_nanocoder_maps_r28.sh`, `resume_full_nanocoder_maps_r56.sh`, `resume_pca.sh`.

**Artifacts and supporting files**

- [experiments/dflash_five_ba512_20260912](<experiments/dflash_five_ba512_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_five_ba512_20260912/setup](<experiments/dflash_five_ba512_20260912/setup>) — 3 local files: `execution_node.txt`, `execution_root.txt`, `jobs.json`.

### dflash_fivew_decay_20260912

Location: [experiments/dflash_fivew_decay_20260912](<experiments/dflash_fivew_decay_20260912>).

Study guide: [experiments/dflash_fivew_decay_20260912/README.md](<experiments/dflash_fivew_decay_20260912/README.md>) — Five-W DFlash decay comparison.

**Code and scripts**

- [experiments/dflash_fivew_decay_20260912](<experiments/dflash_fivew_decay_20260912>): `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `queue_remaining.py`, `runtime.py`, `train.py`, `validate.py`.
- [experiments/dflash_fivew_decay_20260912/setup](<experiments/dflash_fivew_decay_20260912/setup>): `run_kicad.sh`, `run_math.sh`, `run_nanocoder.sh`.

**Artifacts and supporting files**

- [experiments/dflash_fivew_decay_20260912](<experiments/dflash_fivew_decay_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_fivew_decay_20260912/measurements](<experiments/dflash_fivew_decay_20260912/measurements>) — 12 local files: `kicad_maps_full_adapted/mapped_part0.json`, `kicad_maps_full_adapted/mapped_part1.json`, `kicad_maps_full_final_gate_adapted/mapped.json`, `kicad_maps_full_gate_adapted/mapped.json`, `math_maps_full_adapted/mapped_part0.json`, `math_maps_full_adapted/mapped_part1.json`, `math_maps_full_final_gate_adapted/mapped.json`, `math_maps_full_gate_adapted/mapped.json`; 4 additional files in this collection.
- [experiments/dflash_fivew_decay_20260912/modules](<experiments/dflash_fivew_decay_20260912/modules>) — 6 local files: `check_kicad_maps_full/maps_full/summary.json`, `check_math_maps_full/maps_full/summary.json`, `check_nanocoder_maps_full/maps_full/summary.json`, `kicad_maps_full/maps_full/summary.json`, `math_maps_full/maps_full/summary.json`, `nanocoder_maps_full/maps_full/summary.json`.
- [experiments/dflash_fivew_decay_20260912/results](<experiments/dflash_fivew_decay_20260912/results>) — 1 local files: `audited_summary.json`.
- [experiments/dflash_fivew_decay_20260912/setup](<experiments/dflash_fivew_decay_20260912/setup>) — 5 local files: `execution_node.txt`, `jobs.json`, `kicad_references.json`, `math_references.json`, `nanocoder_references.json`.

### dflash_fivew_deployment_20260912

Location: [experiments/dflash_fivew_deployment_20260912](<experiments/dflash_fivew_deployment_20260912>).

Study guide: [experiments/dflash_fivew_deployment_20260912/README.md](<experiments/dflash_fivew_deployment_20260912/README.md>) — Item4: full-five-W versus body-r128 practical multi-LoRA deployment.

**Code and scripts**

- [experiments/dflash_fivew_deployment_20260912](<experiments/dflash_fivew_deployment_20260912>): `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `body_runtime.py`, `build_requests.py`, `contract.py`, `counters.py`, `fusion_kernel.py`, `prepare_banks.py`, `prepare_inputs.py`, `prepare_router_data.py`, `prepare_selected.py`, `references.py`, `report.py`, `router.py`, `run.sh`, `server.py`, `snapshot_runtime.py`, `train_router.py`, `train_router.sh`.
- [experiments/dflash_fivew_deployment_20260912/setup](<experiments/dflash_fivew_deployment_20260912/setup>): `gate_learned.sh`, `gate_oracle.sh`, `prepare.sh`.
- [experiments/dflash_fivew_deployment_20260912/setup/runtime](<experiments/dflash_fivew_deployment_20260912/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_fivew_deployment_20260912](<experiments/dflash_fivew_deployment_20260912>) — 2 local files: `README.md`, `selection.template.json`.
- [experiments/dflash_fivew_deployment_20260912/setup](<experiments/dflash_fivew_deployment_20260912/setup>) — 1 local files: `jobs.json`.

### dflash_fivew_probes_20260912

Location: [experiments/dflash_fivew_probes_20260912](<experiments/dflash_fivew_probes_20260912>).

Study guide: [experiments/dflash_fivew_probes_20260912/README.md](<experiments/dflash_fivew_probes_20260912/README.md>) — Five-W AUF mechanistic probes.

**Code and scripts**

- [experiments/dflash_fivew_probes_20260912](<experiments/dflash_fivew_probes_20260912>): `calibrate.py`, `evaluate.py`, `optimization.py`, `plan.py`, `probe_worker.py`, `probes.py`, `report.py`, `run_eval.sh`, `stage1.sh`, `test_math.py`, `validate_export.py`.
- [experiments/dflash_fivew_probes_20260912/setup](<experiments/dflash_fivew_probes_20260912/setup>): `stage1_kicad.sh`, `stage1_math.sh`, `stage1_nanocoder.sh`.

**Artifacts and supporting files**

- [experiments/dflash_fivew_probes_20260912](<experiments/dflash_fivew_probes_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_fivew_probes_20260912/setup](<experiments/dflash_fivew_probes_20260912/setup>) — 1 local files: `jobs.json`.

### dflash_full_maps_20260911

Location: [experiments/dflash_full_maps_20260911](<experiments/dflash_full_maps_20260911>).

Study guide: [experiments/dflash_full_maps_20260911/README.md](<experiments/dflash_full_maps_20260911/README.md>) — Five full context maps: matched AUF and CE.

**Code and scripts**

- [experiments/dflash_full_maps_20260911](<experiments/dflash_full_maps_20260911>): `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `prepare_queue.py`, `queue_remaining.py`, `runtime.py`, `submit_jobs.py`, `sync_support.py`, `train.py`, `validate_maps.py`.
- [experiments/dflash_full_maps_20260911/setup](<experiments/dflash_full_maps_20260911/setup>): `bounded_train.sh`, `collect.sh`, `full_kicad_auf.sh`, `full_kicad_ce.sh`, `full_math_auf.sh`, `full_math_ce.sh`, `full_nanocoder_auf.sh`, `full_nanocoder_ce.sh`, `gate_kicad_auf.sh`, `gate_kicad_ce.sh`, `gate_math_auf.sh`, `gate_math_ce.sh`, `gate_nanocoder_auf.sh`, `gate_nanocoder_ce.sh`.

**Artifacts and supporting files**

- [experiments/dflash_full_maps_20260911](<experiments/dflash_full_maps_20260911>) — 1 local files: `README.md`.
- [experiments/dflash_full_maps_20260911/results](<experiments/dflash_full_maps_20260911/results>) — 3 local files: `completed_auf_partial.json`, `kicad_auf_partial.json`, `nanocoder_auf_partial.json`.
- [experiments/dflash_full_maps_20260911/setup](<experiments/dflash_full_maps_20260911/setup>) — 5 local files: `audit_access_job.txt`, `jobs.json`, `kicad_gate_ids.json`, `math_gate_ids.json`, `nanocoder_gate_ids.json`.
- [experiments/dflash_full_maps_20260911/validation](<experiments/dflash_full_maps_20260911/validation>) — 3 local files: `manual_gate_audit.json`, `node12_transfer.json`, `previous_jobs.json`.

### dflash_fusion_interpretability_20260909

Location: [experiments/dflash_fusion_interpretability_20260909](<experiments/dflash_fusion_interpretability_20260909>).

Study guide: [experiments/dflash_fusion_interpretability_20260909/README.md](<experiments/dflash_fusion_interpretability_20260909/README.md>) — Fusion LoRA interpretability.

**Code and scripts**

- [experiments/dflash_fusion_interpretability_20260909](<experiments/dflash_fusion_interpretability_20260909>): `audit_resources.py`, `control.py`, `controller.py`, `fetch.py`, `finalize.py`, `geometry.py`, `gradient_audit.py`, `interpret.py`, `launch.py`, `plot.py`, `summarize.py`.
- [experiments/dflash_fusion_interpretability_20260909/setup](<experiments/dflash_fusion_interpretability_20260909/setup>): `full_cs.sh`, `full_kicad.sh`, `full_math.sh`, `full_rust.sh`, `gate_cs.sh`, `gate_kicad.sh`, `gate_math.sh`, `gate_rust.sh`, `gradient_audit.sh`.

**Artifacts and supporting files**

- [experiments/dflash_fusion_interpretability_20260909](<experiments/dflash_fusion_interpretability_20260909>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_fusion_interpretability_20260909/results](<experiments/dflash_fusion_interpretability_20260909/results>) — 10 local files: `geometry.json`, `interpret_cs.json`, `interpret_kicad.json`, `interpret_math.json`, `interpret_rust.json`, `interventions.pdf`, `interventions.png`, `remote_verification.json`; 2 additional files in this collection.
- [experiments/dflash_fusion_interpretability_20260909/setup](<experiments/dflash_fusion_interpretability_20260909/setup>) — 27 local files: `capture_base_cs_32.json`, `capture_base_cs_gate_2.json`, `capture_base_kicad_32.json`, `capture_base_kicad_gate_2.json`, `capture_base_math_32.json`, `capture_base_math_gate_2.json`, `capture_base_rust_32.json`, `capture_base_rust_gate_2.json`; 19 additional files in this collection.
- [experiments/dflash_fusion_interpretability_20260909/validation](<experiments/dflash_fusion_interpretability_20260909/validation>) — 15 local files: `capture_base_cs_32.json`, `capture_base_cs_gate_2.json`, `capture_base_kicad_32.json`, `capture_base_kicad_gate_2.json`, `capture_base_math_32.json`, `capture_base_math_gate_2.json`, `capture_base_rust_32.json`, `capture_base_rust_gate_2.json`; 7 additional files in this collection.

### dflash_identity_20260915

Location: [experiments/dflash_identity_20260915](<experiments/dflash_identity_20260915>).

Study guide: [experiments/dflash_identity_20260915/README.md](<experiments/dflash_identity_20260915/README.md>) — T1 rectangular-identity retry.

**Code and scripts**

- [experiments/dflash_identity_20260915](<experiments/dflash_identity_20260915>): `check_auf.sh`, `check_decay7.sh`, `check_mse.sh`, `dispatch.py`, `eval_auf.sh`, `eval_auf_0.sh`, `eval_auf_1.sh`, `eval_auf_2.sh`, `eval_auf_3.sh`, `eval_decay7.sh`, `eval_decay7_0.sh`, `eval_decay7_1.sh`, `eval_decay7_2.sh`, `eval_decay7_3.sh`, `eval_mse.sh`, `eval_mse_0.sh`, `eval_mse_1.sh`, `eval_mse_2.sh`, `eval_mse_3.sh`, `gate_auf.sh`, `gate_decay7.sh`, `gate_mse.sh`, `native_a.sh`, `native_b.sh`, `stored_gate.py`, `train.py`, `train_auf.sh`, `train_decay7.sh`, `train_mse.sh`.

**Artifacts and supporting files**

- [experiments/dflash_identity_20260915](<experiments/dflash_identity_20260915>) — 4 local files: `README.md`, `comparison.json`, `dispatch_state.json`, `launch.json`.
- [experiments/dflash_identity_20260915/validation](<experiments/dflash_identity_20260915/validation>) — 3 local files: `auf_train_release.json`, `decay7_train_release.json`, `mse_train_release.json`.

### dflash_interface_complete_20260908

Location: [experiments/dflash_interface_complete_20260908](<experiments/dflash_interface_complete_20260908>).

Study guide: [experiments/dflash_interface_complete_20260908/README.md](<experiments/dflash_interface_complete_20260908/README.md>) — Interface replacement, controls and shared-drafter deployment.

**Code and scripts**

- [experiments/dflash_interface_complete_20260908](<experiments/dflash_interface_complete_20260908>): `analyze_mixture.py`, `audit_shared.py`, `build_deployment.py`, `build_graph.py`, `check.py`, `check_bias_lr.py`, `check_mixture.py`, `collect.py`, `collect_shared.py`, `common.py`, `compress.py`, `compress_fusion.py`, `control.py`, `controller.py`, `deployment_runtime.py`, `deployment_worker.py`, `evaluate.py`, `fetch_metadata.py`, `interface_runtime.py`, `joint_train.py`, `launch.py`, `mixture.py`, `model.py`, `plan_secondary.py`, `plot_primary.py`, `prepare_bank.py`, `prepare_basis.py`, `report_primary.py`, `runtime.py`, `seed_geometry.py`, `serve.py`, `study.py`, `study_generic.py`, `study_r2.py`, `tail.py`, `train.py`, `train_bias.py`, `truncate.py`, `work.py`.
- [experiments/dflash_interface_complete_20260908/setup](<experiments/dflash_interface_complete_20260908/setup>): `bank_fusion.sh`, `check_bias.sh`, `check_draft_r3.sh`, `check_fusion_r2.sh`, `check_maps.sh`, `compress_kicad_maps_full.sh`, `compress_kicad_maps_r56.sh`, `compress_math_maps_full.sh`, `compress_math_maps_r56.sh`, `eval_kicad_bias_0.sh`, `eval_kicad_bias_1.sh`, `eval_kicad_bias_2.sh`, `eval_kicad_bias_3.sh`, `eval_kicad_draft_r3_0.sh`, `eval_kicad_draft_r3_1.sh`, `eval_kicad_draft_r3_2.sh`, `eval_kicad_draft_r3_3.sh`, `eval_kicad_fusion_r2_0.sh`, `eval_kicad_fusion_r2_1.sh`, `eval_kicad_fusion_r2_2.sh`, `eval_kicad_fusion_r2_3.sh`, `eval_kicad_fusion_r50_0.sh`, `eval_kicad_fusion_r50_1.sh`, `eval_kicad_fusion_r50_2.sh`, `eval_kicad_fusion_r50_3.sh`, `eval_kicad_fusion_tail2_0.sh`, `eval_kicad_fusion_tail2_1.sh`, `eval_kicad_fusion_tail2_2.sh`, `eval_kicad_fusion_tail2_3.sh`, `eval_kicad_maps_full_0.sh`, `eval_kicad_maps_full_1.sh`, `eval_kicad_maps_full_2.sh`, `eval_kicad_maps_full_3.sh`, `eval_kicad_maps_full_svd1_0.sh`, `eval_kicad_maps_full_svd1_1.sh`, `eval_kicad_maps_full_svd1_2.sh`, `eval_kicad_maps_full_svd1_3.sh`, `eval_kicad_maps_full_svd2_0.sh`, `eval_kicad_maps_full_svd2_1.sh`, `eval_kicad_maps_full_svd2_2.sh`, `eval_kicad_maps_full_svd2_3.sh`, `eval_kicad_maps_full_svd4_0.sh`, `eval_kicad_maps_full_svd4_1.sh`, `eval_kicad_maps_full_svd4_2.sh`, `eval_kicad_maps_full_svd4_3.sh`, `eval_kicad_maps_full_svd56_0.sh`, `eval_kicad_maps_full_svd56_1.sh`, `eval_kicad_maps_full_svd56_2.sh`, `eval_kicad_maps_full_svd56_3.sh`, `eval_kicad_maps_full_tail2_0.sh`, `eval_kicad_maps_full_tail2_1.sh`, `eval_kicad_maps_full_tail2_2.sh`, `eval_kicad_maps_full_tail2_3.sh`, `eval_kicad_maps_r112_0.sh`, `eval_kicad_maps_r112_1.sh`, `eval_kicad_maps_r112_2.sh`, `eval_kicad_maps_r112_3.sh`, `eval_kicad_maps_r2_0.sh`, `eval_kicad_maps_r2_1.sh`, `eval_kicad_maps_r2_2.sh`, `eval_kicad_maps_r2_3.sh`, `eval_kicad_maps_r30_0.sh`, `eval_kicad_maps_r30_1.sh`, `eval_kicad_maps_r30_2.sh`, `eval_kicad_maps_r30_3.sh`, `eval_kicad_maps_r30_random_0.sh`, `eval_kicad_maps_r30_random_1.sh`, `eval_kicad_maps_r30_random_2.sh`, `eval_kicad_maps_r30_random_3.sh`, `eval_kicad_maps_r56_0.sh`, `eval_kicad_maps_r56_1.sh`, `eval_kicad_maps_r56_2.sh`, `eval_kicad_maps_r56_3.sh`, `eval_kicad_maps_r56_svd1_0.sh`, `eval_kicad_maps_r56_svd1_1.sh`, `eval_kicad_maps_r56_svd1_2.sh`, `eval_kicad_maps_r56_svd1_3.sh`, `eval_kicad_maps_r56_svd2_0.sh`, `eval_kicad_maps_r56_svd2_1.sh`, `eval_kicad_maps_r56_svd2_2.sh`, `eval_kicad_maps_r56_svd2_3.sh`, `eval_kicad_maps_r56_svd4_0.sh`, `eval_kicad_maps_r56_svd4_1.sh`, `eval_kicad_maps_r56_svd4_2.sh`, `eval_kicad_maps_r56_svd4_3.sh`, `eval_kicad_maps_r56_tail2_0.sh`, `eval_kicad_maps_r56_tail2_1.sh`, `eval_kicad_maps_r56_tail2_2.sh`, `eval_kicad_maps_r56_tail2_3.sh`, `eval_math_bias_0.sh`, `eval_math_bias_1.sh`, `eval_math_bias_2.sh`, `eval_math_bias_3.sh`, `eval_math_fusion_r50_0.sh`, `eval_math_fusion_r50_1.sh`, `eval_math_fusion_r50_2.sh`, `eval_math_fusion_r50_3.sh`, `eval_math_maps_full_0.sh`, `eval_math_maps_full_1.sh`, `eval_math_maps_full_2.sh`, `eval_math_maps_full_3.sh`, `eval_math_maps_full_svd1_0.sh`, `eval_math_maps_full_svd1_1.sh`, `eval_math_maps_full_svd1_2.sh`, `eval_math_maps_full_svd1_3.sh`, `eval_math_maps_full_svd2_0.sh`, `eval_math_maps_full_svd2_1.sh`, `eval_math_maps_full_svd2_2.sh`, `eval_math_maps_full_svd2_3.sh`, `eval_math_maps_full_svd4_0.sh`, `eval_math_maps_full_svd4_1.sh`, `eval_math_maps_full_svd4_2.sh`, `eval_math_maps_full_svd4_3.sh`, `eval_math_maps_full_svd56_0.sh`, `eval_math_maps_full_svd56_1.sh`, `eval_math_maps_full_svd56_2.sh`, `eval_math_maps_full_svd56_3.sh`, `eval_math_maps_full_tail2_0.sh`, `eval_math_maps_full_tail2_1.sh`, `eval_math_maps_full_tail2_2.sh`, `eval_math_maps_full_tail2_3.sh`, `eval_math_maps_r112_0.sh`, `eval_math_maps_r112_1.sh`, `eval_math_maps_r112_2.sh`, `eval_math_maps_r112_3.sh`, `eval_math_maps_r2_0.sh`, `eval_math_maps_r2_1.sh`, `eval_math_maps_r2_2.sh`, `eval_math_maps_r2_3.sh`, `eval_math_maps_r30_0.sh`, `eval_math_maps_r30_1.sh`, `eval_math_maps_r30_2.sh`, `eval_math_maps_r30_3.sh`, `eval_math_maps_r30_random_0.sh`, `eval_math_maps_r30_random_1.sh`, `eval_math_maps_r30_random_2.sh`, `eval_math_maps_r30_random_3.sh`, `eval_math_maps_r56_0.sh`, `eval_math_maps_r56_1.sh`, `eval_math_maps_r56_2.sh`, `eval_math_maps_r56_3.sh`, `eval_math_maps_r56_svd1_0.sh`, `eval_math_maps_r56_svd1_1.sh`, `eval_math_maps_r56_svd1_2.sh`, `eval_math_maps_r56_svd1_3.sh`, `eval_math_maps_r56_svd2_0.sh`, `eval_math_maps_r56_svd2_1.sh`, `eval_math_maps_r56_svd2_2.sh`, `eval_math_maps_r56_svd2_3.sh`, `eval_math_maps_r56_svd4_0.sh`, `eval_math_maps_r56_svd4_1.sh`, `eval_math_maps_r56_svd4_2.sh`, `eval_math_maps_r56_svd4_3.sh`, `eval_math_maps_r56_tail2_0.sh`, `eval_math_maps_r56_tail2_1.sh`, `eval_math_maps_r56_tail2_2.sh`, `eval_math_maps_r56_tail2_3.sh`, `fit_kicad_fusion_r50_s42.sh`, `fit_kicad_maps_full_s42.sh`, `fit_kicad_maps_r112_s42.sh`, `fit_kicad_maps_r2_s42.sh`, `fit_kicad_maps_r30_random_s42.sh`, `fit_kicad_maps_r30_s42.sh`, `fit_kicad_maps_r56_s42.sh`, `fit_math_bias_s42.sh`, `fit_math_fusion_r50_s42.sh`, `fit_math_maps_full_s42.sh`, `fit_math_maps_r112_s42.sh`, `fit_math_maps_r2_s42.sh`, `fit_math_maps_r30_random_s42.sh`, `fit_math_maps_r30_s42.sh`, `fit_math_maps_r56_s42.sh`, `kicad_basis.sh`, `kicad_tail.sh`, `math_basis.sh`, `math_check.sh`, `mixture_check_fusion_joint.sh`, `mixture_check_fusion_router.sh`, `mixture_ddp_check_fusion_joint.sh`, `mixture_ddp_check_fusion_router.sh`, `probe_kicad_bias.sh`, `probe_kicad_draft_r3.sh`, `probe_kicad_fusion_r2.sh`, `probe_kicad_fusion_r50.sh`, `probe_kicad_fusion_tail2.sh`, `probe_kicad_maps_full.sh`, `probe_kicad_maps_full_svd1.sh`, `probe_kicad_maps_full_svd2.sh`, `probe_kicad_maps_full_svd4.sh`, `probe_kicad_maps_full_svd56.sh`, `probe_kicad_maps_full_tail2.sh`, `probe_kicad_maps_r112.sh`, `probe_kicad_maps_r2.sh`, `probe_kicad_maps_r30.sh`, `probe_kicad_maps_r30_random.sh`, `probe_kicad_maps_r56.sh`, `probe_kicad_maps_r56_svd1.sh`, `probe_kicad_maps_r56_svd2.sh`, `probe_kicad_maps_r56_svd4.sh`, `probe_kicad_maps_r56_tail2.sh`, `probe_math_bias.sh`, `probe_math_fusion_r50.sh`, `probe_math_maps_full.sh`, `probe_math_maps_full_svd1.sh`, `probe_math_maps_full_svd2.sh`, `probe_math_maps_full_svd4.sh`, `probe_math_maps_full_svd56.sh`, `probe_math_maps_full_tail2.sh`, `probe_math_maps_r112.sh`, `probe_math_maps_r2.sh`, `probe_math_maps_r30.sh`, `probe_math_maps_r30_random.sh`, `probe_math_maps_r56.sh`, `probe_math_maps_r56_svd1.sh`, `probe_math_maps_r56_svd2.sh`, `probe_math_maps_r56_svd4.sh`, `probe_math_maps_r56_tail2.sh`, `shared_fusion_ar_probe_0.sh`, `shared_fusion_native_probe_0.sh`, `shared_fusion_select_probe_0.sh`, `train_kicad_controls.sh`.
- [experiments/dflash_interface_complete_20260908/setup/runtime](<experiments/dflash_interface_complete_20260908/setup/runtime>): `sitecustomize.py`.
- [experiments/dflash_interface_complete_20260908/setup/shared_runtime](<experiments/dflash_interface_complete_20260908/setup/shared_runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_interface_complete_20260908](<experiments/dflash_interface_complete_20260908>) — 2 local files: `README.md`, `state.json`.
- [experiments/dflash_interface_complete_20260908/measurements](<experiments/dflash_interface_complete_20260908/measurements>) — 53 local files: `kicad_full_draft_r3_draft_r3/mapped_part0.json`, `kicad_full_draft_r3_draft_r3/mapped_part1.json`, `kicad_full_draft_r3_draft_r3/mapped_part2.json`, `kicad_full_draft_r3_draft_r3/mapped_part3.json`, `kicad_full_fusion_r2_fusion_r2/mapped_part0.json`, `kicad_full_fusion_r2_fusion_r2/mapped_part1.json`, `kicad_full_fusion_r2_fusion_r2/mapped_part2.json`, `kicad_full_fusion_tail2_fusion_tail2/mapped_part0.json`; 45 additional files in this collection.
- [experiments/dflash_interface_complete_20260908/modules](<experiments/dflash_interface_complete_20260908/modules>) — 51 local files: `kicad_s42/bias/final.pt`, `kicad_s42/bias/progress.json`, `kicad_s42/bias/summary.json`, `kicad_s42/draft_r3/final.pt`, `kicad_s42/draft_r3/progress.json`, `kicad_s42/draft_r3/summary.json`, `kicad_s42/fusion_r2/final.pt`, `kicad_s42/fusion_r2/progress.json`; 43 additional files in this collection.
- [experiments/dflash_interface_complete_20260908/results](<experiments/dflash_interface_complete_20260908/results>) — 7 local files: `acceptance_survival.csv`, `checkpoint_backup.json`, `primary_metrics.csv`, `primary_metrics.json`, `selection.json`, `figures/architecture.pdf`, `figures/architecture.png`.
- [experiments/dflash_interface_complete_20260908/setup](<experiments/dflash_interface_complete_20260908/setup>) — 21 local files: `deployment_check_graph.json`, `fits.json`, `fits_controller.log`, `followup_requirements.json`, `graph.json`, `graph_done.json`, `jobs.json`, `kicad_fusion_r2.safetensors`; 13 additional files in this collection.
- [experiments/dflash_interface_complete_20260908/validation](<experiments/dflash_interface_complete_20260908/validation>) — 68 local files: `kicad_basis.json`, `kicad_bias_check.json`, `kicad_draft_r3_check.json`, `kicad_fusion_r2_check.json`, `kicad_maps_full_check.json`, `kicad_maps_r2_check.json`, `kicad_maps_r30_check.json`, `kicad_maps_r30_random_check.json`; 60 additional files in this collection.
- [experiments/dflash_interface_complete_20260908/upstream](<experiments/dflash_interface_complete_20260908/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_joint_auf_20260911

Location: [experiments/dflash_joint_auf_20260911](<experiments/dflash_joint_auf_20260911>).

Study guide: [experiments/dflash_joint_auf_20260911/README.md](<experiments/dflash_joint_auf_20260911/README.md>) — Joint fusion mapper + body-LoRA AUF.

**Code and scripts**

- [experiments/dflash_joint_auf_20260911](<experiments/dflash_joint_auf_20260911>): `collect.py`, `common.py`, `control.py`, `controller.py`, `eval_pair.py`, `evaluate.py`, `launch.py`, `model.py`, `objectives.py`, `queue_remaining.py`, `runtime.py`, `sync_support.py`, `train.py`, `validate_body.py`.
- [experiments/dflash_joint_auf_20260911/setup](<experiments/dflash_joint_auf_20260911/setup>): `bounded_live.sh`, `bounded_train.sh`, `collect.sh`, `full_kicad.sh`, `full_math.sh`, `full_nanocoder.sh`.

**Artifacts and supporting files**

- [experiments/dflash_joint_auf_20260911](<experiments/dflash_joint_auf_20260911>) — 1 local files: `README.md`.
- [experiments/dflash_joint_auf_20260911/measurements](<experiments/dflash_joint_auf_20260911/measurements>) — 3 local files: `kicad_gate_joint/mapped.json`, `math_gate_joint/mapped.json`, `nanocoder_gate_joint/mapped.json`.
- [experiments/dflash_joint_auf_20260911/results](<experiments/dflash_joint_auf_20260911/results>) — 3 local files: `2026-09-11_dflash_joint_auf.md`, `math_partial.json`, `summary.json`.
- [experiments/dflash_joint_auf_20260911/setup](<experiments/dflash_joint_auf_20260911/setup>) — 7 local files: `access_job.txt`, `execution_node.txt`, `handoff.json`, `jobs.json`, `kicad_gate_ids.json`, `math_gate_ids.json`, `nanocoder_gate_ids.json`.
- [experiments/dflash_joint_auf_20260911/validation](<experiments/dflash_joint_auf_20260911/validation>) — 4 local files: `body_check_kicad.json`, `body_check_math.json`, `body_check_nanocoder.json`, `manual_full_release.json`.

### dflash_joint_completion_20260914

Location: [experiments/dflash_joint_completion_20260914](<experiments/dflash_joint_completion_20260914>).

Study guide: [experiments/dflash_joint_completion_20260914/README.md](<experiments/dflash_joint_completion_20260914/README.md>) — Final joint-paper gap experiments.

**Code and scripts**

- [experiments/dflash_joint_completion_20260914](<experiments/dflash_joint_completion_20260914>): `audit_serving.py`, `capture.py`, `client.py`, `diagnose.py`, `full_worker.sh`, `graph_gate.sh`, `intervention_eval.py`, `mechanism_gate.sh`, `preflight.sh`, `prepare.py`, `report.py`, `server.py`, `serving.py`, `shared.py`, `test_contract.py`, `validate.py`.

**Artifacts and supporting files**

- [experiments/dflash_joint_completion_20260914](<experiments/dflash_joint_completion_20260914>) — 4 local files: `README.md`, `launch.json`, `prepared.json`, `selection.json`.
- [experiments/dflash_joint_completion_20260914/exports](<experiments/dflash_joint_completion_20260914/exports>) — 10 local files: `auf/export.json`, `auf_half_mse/export.json`, `decay/export.json`, `decay_half_mse/export.json`, `initial/export.json`, `mse/export.json`, `warm_seen_4096/export.json`, `warm_seen_8192/export.json`; 2 additional files in this collection.
- [experiments/dflash_joint_completion_20260914/intervention_measurements](<experiments/dflash_joint_completion_20260914/intervention_measurements>) — 4 local files: `auf_half_mse_code.json`, `auf_half_mse_math.json`, `decay_half_mse_code.json`, `decay_half_mse_math.json`.
- [experiments/dflash_joint_completion_20260914/results](<experiments/dflash_joint_completion_20260914/results>) — 5 local files: `diagnostic_summary.json`, `diagnostics.json`, `diagnostics.md`, `summary.json`, `table.md`.
- [experiments/dflash_joint_completion_20260914/serving_export](<experiments/dflash_joint_completion_20260914/serving_export>) — 2 local files: `config.json`, `model.safetensors.index.json`.
- [experiments/dflash_joint_completion_20260914/validation](<experiments/dflash_joint_completion_20260914/validation>) — 12 local files: `automated.json`, `capture_complete.json`, `capture_preflight.json`, `capture_release.json`, `compiled_disagreement_resolution.json`, `diagnose_preflight.json`, `diagnose_release.json`, `final_gate_stdout.json`; 4 additional files in this collection.
- [experiments/dflash_joint_completion_20260914/validation_intervention](<experiments/dflash_joint_completion_20260914/validation_intervention>) — 4 local files: `auf_half_mse_code.json`, `auf_half_mse_math.json`, `decay_half_mse_code.json`, `decay_half_mse_math.json`.
- [experiments/dflash_joint_completion_20260914/validation_serving](<experiments/dflash_joint_completion_20260914/validation_serving>) — 15 local files: `ar_c1.json`, `ar_c16.json`, `ar_c32.json`, `ar_c4.json`, `ar_c8.json`, `mapped_c1.json`, `mapped_c16.json`, `mapped_c32.json`; 7 additional files in this collection.
- [experiments/dflash_joint_completion_20260914/validation_serving_compiled_quarantine](<experiments/dflash_joint_completion_20260914/validation_serving_compiled_quarantine>) — 15 local files: `ar_c1.json`, `ar_c16.json`, `ar_c32.json`, `ar_c4.json`, `ar_c8.json`, `mapped_c1.json`, `mapped_c16.json`, `mapped_c32.json`; 7 additional files in this collection.

### dflash_jointw32_20260912

Location: [experiments/dflash_jointw32_20260912](<experiments/dflash_jointw32_20260912>).

Study guide: [experiments/dflash_jointw32_20260912/README.md](<experiments/dflash_jointw32_20260912/README.md>) — One joint full-W mapper: AUF and decaying CE.

**Code and scripts**

- [experiments/dflash_jointw32_20260912](<experiments/dflash_jointw32_20260912>): `collect.py`, `common.py`, `job.sh`, `launch_jobs.py`, `model.py`, `objectives.py`, `pack_checkpoint.py`, `report.py`, `sync.py`, `train.py`.

**Artifacts and supporting files**

- [experiments/dflash_jointw32_20260912](<experiments/dflash_jointw32_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_jointw32_20260912/measurements](<experiments/dflash_jointw32_20260912/measurements>) — 24 local files: `kicad_bfloat16_full_joint32_joint_auf_part0.json`, `kicad_bfloat16_full_joint32_joint_auf_part1.json`, `kicad_bfloat16_full_joint32_joint_auf_part2.json`, `kicad_bfloat16_full_joint32_joint_auf_part3.json`, `kicad_bfloat16_full_joint32_joint_decay7_part0.json`, `kicad_bfloat16_full_joint32_joint_decay7_part1.json`, `kicad_bfloat16_full_joint32_joint_decay7_part2.json`, `kicad_bfloat16_full_joint32_joint_decay7_part3.json`; 16 additional files in this collection.
- [experiments/dflash_jointw32_20260912/modules](<experiments/dflash_jointw32_20260912/modules>) — 30 local files: `check_kicad_joint_auf/joint_auf/progress.json`, `check_kicad_joint_auf/joint_auf/summary.json`, `check_kicad_joint_decay7/joint_decay7/progress.json`, `check_kicad_joint_decay7/joint_decay7/summary.json`, `check_math_joint_auf/joint_auf/progress.json`, `check_math_joint_auf/joint_auf/summary.json`, `check_math_joint_decay7/joint_decay7/progress.json`, `check_math_joint_decay7/joint_decay7/summary.json`; 22 additional files in this collection.
- [experiments/dflash_jointw32_20260912/results](<experiments/dflash_jointw32_20260912/results>) — 3 local files: `table.csv`, `table.json`, `table.md`.
- [experiments/dflash_jointw32_20260912/setup](<experiments/dflash_jointw32_20260912/setup>) — 9 local files: `code.tar.gz`, `jobs.json`, `kicad_joint_auf_export.json`, `kicad_joint_decay7_export.json`, `math_joint_auf_export.json`, `math_joint_decay7_export.json`, `nanocoder_joint_auf_export.json`, `nanocoder_joint_decay7_export.json`; 1 additional files in this collection.
- [experiments/dflash_jointw32_20260912/validation](<experiments/dflash_jointw32_20260912/validation>) — 2 local files: `joint_algebra.json`, `overnight_release.json`.

### dflash_kicad_auf_data_scale_20260910

Location: [experiments/dflash_kicad_auf_data_scale_20260910](<experiments/dflash_kicad_auf_data_scale_20260910>).

Study guide: [experiments/dflash_kicad_auf_data_scale_20260910/README.md](<experiments/dflash_kicad_auf_data_scale_20260910/README.md>) — KiCad AUF scaling with distinct training prompts.

**Code and scripts**

- [experiments/dflash_kicad_auf_data_scale_20260910](<experiments/dflash_kicad_auf_data_scale_20260910>): `capture.py`, `capture_target.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `fetch.py`, `finalize.py`, `finish_features.py`, `finish_generation.py`, `generate_spec.py`, `interface_runtime.py`, `launch.py`, `model.py`, `objectives.py`, `prepare_data.py`, `prepare_features.py`, `queue_downstream.py`, `queue_generation.py`, `queue_remaining.py`, `runtime.py`, `runtime_r2.py`, `sync_support.py`, `tail_gate.py`, `train.py`, `validate_features.py`, `validate_generation_gate.py`, `validate_training.py`.
- [experiments/dflash_kicad_auf_data_scale_20260910/setup](<experiments/dflash_kicad_auf_data_scale_20260910/setup>): `audit_full_features.sh`, `capture_full_0.sh`, `capture_full_1.sh`, `capture_full_2.sh`, `capture_full_3.sh`, `eval_distinct_0.sh`, `eval_distinct_1.sh`, `eval_distinct_2.sh`, `eval_distinct_3.sh`, `features_training_gate.sh`, `finalize_distinct.sh`, `finish_collection.sh`, `generate_0.sh`, `generate_1.sh`, `generate_2.sh`, `generate_3.sh`, `generation_gate.sh`, `tail_training_gate.sh`, `train_distinct.sh`, `training_gate_complete.sh`.

**Artifacts and supporting files**

- [experiments/dflash_kicad_auf_data_scale_20260910](<experiments/dflash_kicad_auf_data_scale_20260910>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_kicad_auf_data_scale_20260910/measurements](<experiments/dflash_kicad_auf_data_scale_20260910/measurements>) — 8 local files: `kicad_full_15366/mapped_part0.json`, `kicad_full_15366/mapped_part1.json`, `kicad_full_15366/mapped_part2.json`, `kicad_full_15366/mapped_part3.json`, `kicad_full_8000/mapped_part0.json`, `kicad_full_8000/mapped_part1.json`, `kicad_full_8000/mapped_part2.json`, `kicad_full_8000/mapped_part3.json`.
- [experiments/dflash_kicad_auf_data_scale_20260910/results](<experiments/dflash_kicad_auf_data_scale_20260910/results>) — 8 local files: `COMPLETE.json`, `acceptance_survival.csv`, `agreement.json`, `features_complete.json`, `report.md`, `rollouts_complete.json`, `summary.json`, `table.csv`.
- [experiments/dflash_kicad_auf_data_scale_20260910/setup](<experiments/dflash_kicad_auf_data_scale_20260910/setup>) — 12 local files: `ar_kicad.json`, `availability.json`, `check_train.json`, `collection_plan.json`, `downstream_handoff.json`, `eligible_train.json`, `execution_node.txt`, `feature_plan.json`; 4 additional files in this collection.
- [experiments/dflash_kicad_auf_data_scale_20260910/validation](<experiments/dflash_kicad_auf_data_scale_20260910/validation>) — 5 local files: `features.json`, `gate_schedule_note.json`, `generation_gate.json`, `tail.json`, `training.json`.

### dflash_kicad_mapping_20260908

Location: [experiments/dflash_kicad_mapping_20260908](<experiments/dflash_kicad_mapping_20260908>).

Study guide: [experiments/dflash_kicad_mapping_20260908/README.md](<experiments/dflash_kicad_mapping_20260908/README.md>) — Fixed KiCad-LoRA target: complete mapper experiment.

**Code and scripts**

- [experiments/dflash_kicad_mapping_20260908](<experiments/dflash_kicad_mapping_20260908>): `bootstrap.py`, `boundary.py`, `capture.py`, `check.py`, `common.py`, `compress.py`, `control.py`, `controller.py`, `evaluate.py`, `evaluate_r2.py`, `generate.py`, `generate_spec.py`, `launch.py`, `model.py`, `pipeline.py`, `pipeline_r2.py`, `prepare_data.py`, `report.py`, `runtime.py`, `runtime_r2.py`, `train.py`, `truncate.py`, `validate_collection.py`.
- [experiments/dflash_kicad_mapping_20260908/setup](<experiments/dflash_kicad_mapping_20260908/setup>): `capture_full_0.sh`, `capture_full_1.sh`, `capture_full_2.sh`, `capture_full_3.sh`, `collection_check.sh`, `compress_full.sh`, `ddp_check.sh`, `eval_check_ar.sh`, `eval_check_native.sh`, `eval_check_native_r2.sh`, `eval_full_ar_0.sh`, `eval_full_ar_1.sh`, `eval_full_ar_2.sh`, `eval_full_ar_3.sh`, `eval_full_fusion_r56_0.sh`, `eval_full_fusion_r56_1.sh`, `eval_full_fusion_r56_2.sh`, `eval_full_fusion_r56_3.sh`, `eval_full_fusion_svd2_0.sh`, `eval_full_fusion_svd2_1.sh`, `eval_full_fusion_svd2_2.sh`, `eval_full_fusion_svd2_3.sh`, `eval_full_native_0.sh`, `eval_full_native_1.sh`, `eval_full_native_2.sh`, `eval_full_native_3.sh`, `eval_probe_ar.sh`, `eval_probe_fusion_r56.sh`, `eval_probe_fusion_svd2.sh`, `eval_probe_native.sh`, `generate_full_0.sh`, `generate_full_1.sh`, `generate_full_2.sh`, `generate_full_3.sh`, `mapped_check.sh`, `spec_collection_check.sh`, `train_full.sh`.

**Artifacts and supporting files**

- [experiments/dflash_kicad_mapping_20260908](<experiments/dflash_kicad_mapping_20260908>) — 3 local files: `README.md`, `contract.json`, `state.json`.
- [experiments/dflash_kicad_mapping_20260908/features](<experiments/dflash_kicad_mapping_20260908/features>) — 1 local files: `check_native/00000.json`.
- [experiments/dflash_kicad_mapping_20260908/measurements](<experiments/dflash_kicad_mapping_20260908/measurements>) — 22 local files: `check_ar/ar.json`, `check_fusion_r56/mapped.json`, `check_r2_native/native.json`, `full_ar/ar_part0.json`, `full_ar/ar_part1.json`, `full_ar/ar_part2.json`, `full_ar/ar_part3.json`, `full_fusion_r56/mapped_part0.json`; 14 additional files in this collection.
- [experiments/dflash_kicad_mapping_20260908/modules](<experiments/dflash_kicad_mapping_20260908/modules>) — 5 local files: `check_ddp/fusion_r56/summary.json`, `full/fusion_r56/final.pt`, `full/fusion_r56/summary.json`, `full/fusion_svd2/factors.safetensors`, `full/fusion_svd2/summary.json`.
- [experiments/dflash_kicad_mapping_20260908/results](<experiments/dflash_kicad_mapping_20260908/results>) — 4 local files: `final.json`, `metrics.csv`, `rows.json`, `source_manifest.json`.
- [experiments/dflash_kicad_mapping_20260908/rollouts](<experiments/dflash_kicad_mapping_20260908/rollouts>) — 2 local files: `check_native/00000.json`, `check_spec/00000.json`.
- [experiments/dflash_kicad_mapping_20260908/setup](<experiments/dflash_kicad_mapping_20260908/setup>) — 18 local files: `contract.json`, `eval.json`, `eval_check_native-29427.log`, `handoff.json`, `job_timing.json`, `jobs.json`, `launch_check.log`, `launch_eval_checks.log`; 10 additional files in this collection.
- [experiments/dflash_kicad_mapping_20260908/validation](<experiments/dflash_kicad_mapping_20260908/validation>) — 14 local files: `boundary_fusion_r56.json`, `check_r3_fusion_r56.json`, `collection_check_native.json`, `collection_full.json`, `data.json`, `data_contract.json`, `final_audit.json`, `full_tokens.json`; 6 additional files in this collection.

### dflash_kicad_mechanism_20260908

Location: [experiments/dflash_kicad_mechanism_20260908](<experiments/dflash_kicad_mechanism_20260908>).

Study guide: [experiments/dflash_kicad_mechanism_20260908/README.md](<experiments/dflash_kicad_mechanism_20260908/README.md>) — KiCad target screen and math fusion mechanism.

**Code and scripts**

- [experiments/dflash_kicad_mechanism_20260908](<experiments/dflash_kicad_mechanism_20260908>): `audit_validator.py`, `collect_kicad.py`, `collect_math.py`, `control.py`, `controller.py`, `download.py`, `finish_screen.py`, `kicad_eval.py`, `launch_kicad.py`, `launch_math.py`, `launch_math_full.py`, `launch_math_r2.py`, `make_probe.py`, `math_eval.py`, `math_moments.py`, `mechanism_runtime.py`, `mechanism_runtime_r2.py`, `prepare.py`, `prepare_data.py`, `report_math.py`, `resume_download.py`.
- [experiments/dflash_kicad_mechanism_20260908/setup](<experiments/dflash_kicad_mechanism_20260908/setup>): `kicad_probe_base_ar.sh`, `kicad_probe_base_native.sh`, `kicad_probe_kicad_ar.sh`, `kicad_probe_kicad_native.sh`, `math_full_centered.sh`, `math_full_constant.sh`, `math_full_full.sh`, `math_full_original.sh`, `math_probe_centered.sh`, `math_probe_constant.sh`, `math_probe_full.sh`, `math_probe_original.sh`, `math_probe_r2_centered.sh`, `math_probe_r2_constant.sh`, `math_probe_r2_full.sh`, `math_probe_r2_original.sh`.
- [experiments/dflash_kicad_mechanism_20260908/setup/runtime](<experiments/dflash_kicad_mechanism_20260908/setup/runtime>): `sitecustomize.py`.
- [experiments/dflash_kicad_mechanism_20260908/setup/runtime_r2](<experiments/dflash_kicad_mechanism_20260908/setup/runtime_r2>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_kicad_mechanism_20260908](<experiments/dflash_kicad_mechanism_20260908>) — 2 local files: `README.md`, `state.json`.
- [experiments/dflash_kicad_mechanism_20260908/adapter](<experiments/dflash_kicad_mechanism_20260908/adapter>) — 5 local files: `adapter_config.json`, `adapter_model.safetensors`, `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`.
- [experiments/dflash_kicad_mechanism_20260908/data](<experiments/dflash_kicad_mechanism_20260908/data>) — 2 local files: `train.jsonl`, `train_tool_augmented.jsonl`.
- [experiments/dflash_kicad_mechanism_20260908/measurements](<experiments/dflash_kicad_mechanism_20260908/measurements>) — 12 local files: `kicad_probe_base/ar.json`, `kicad_probe_base/native.json`, `kicad_probe_kicad/ar.json`, `kicad_probe_kicad/native.json`, `math_full_centered/mapped.json`, `math_full_constant/native.json`, `math_full_full/mapped.json`, `math_full_original/native.json`; 4 additional files in this collection.
- [experiments/dflash_kicad_mechanism_20260908/mechanism](<experiments/dflash_kicad_mechanism_20260908/mechanism>) — 4 local files: `all_mean.pt`, `moments.json`, `response_mean.pt`, `source_factors.pt`.
- [experiments/dflash_kicad_mechanism_20260908/results](<experiments/dflash_kicad_mechanism_20260908/results>) — 5 local files: `kicad_gpu_usage.json`, `kicad_probe.json`, `kicad_screen.md`, `math.json`, `math_gpu_usage.json`.
- [experiments/dflash_kicad_mechanism_20260908/setup](<experiments/dflash_kicad_mechanism_20260908/setup>) — 26 local files: `dataset_52ce8608c3c0fd2f1b6b68e93b8784b88bc92373.json`, `dataset_726e74c42bdd93ff1a5ee2c12079b808b7c61a1e.json`, `datasets_tree.json`, `download.log`, `download_complete.log`, `downloads.json`, `eval.json`, `finish_screen.log`; 18 additional files in this collection.
- [experiments/dflash_kicad_mechanism_20260908/validation](<experiments/dflash_kicad_mechanism_20260908/validation>) — 10 local files: `adapter.json`, `data.json`, `download_resume.json`, `kicad_output_manual_audit.json`, `kicad_prompt_audit.json`, `math_full.json`, `math_probe_r2.json`, `preparation_audit.json`; 2 additional files in this collection.
- [experiments/dflash_kicad_mechanism_20260908/upstream](<experiments/dflash_kicad_mechanism_20260908/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_lora

Location: [experiments/dflash_lora](<experiments/dflash_lora>).

Study guide: [experiments/dflash_lora/README.md](<experiments/dflash_lora/README.md>) — DFlash LoRA and workload studies.

**Code and scripts**

- [experiments/dflash_lora](<experiments/dflash_lora>): `study.py`.
- [experiments/dflash_lora/src/controls](<experiments/dflash_lora/src/controls>): `analyze_math.py`, `audit_data.py`, `capture.py`, `common.py`, `evaluate.py`, `generate.py`, `model.py`, `prepare_subtitle.py`, `train.py`.
- [experiments/dflash_lora/src/objective](<experiments/dflash_lora/src/objective>): `capture_r3.py`, `common.py`, `evaluate.py`, `report.py`, `train_distributed.py`, `training.py`.
- [experiments/dflash_lora/src/pilot](<experiments/dflash_lora/src/pilot>): `math_batches.py`, `math_pipeline_r2.py`, `modules.py`, `prepare_math.py`, `sampling.py`.
- [experiments/dflash_lora/src/rank](<experiments/dflash_lora/src/rank>): `common.py`, `compress_body.py`, `compress_more.py`, `compress_single.py`, `evaluate.py`, `evaluate_confirmation.py`, `model.py`, `prepare_confirmation.py`, `seed_subspaces.py`, `train.py`, `train_r2.py`, `truncate.py`.
- [experiments/dflash_lora/src/runtime](<experiments/dflash_lora/src/runtime>): `acceptance_metrics.py`, `benchmark_safe_r3.py`, `capture_runtime.py`, `lora_draft_sharing.py`, `math_metrics.py`, `resume_state.py`, `safe_benchmark_worker.py`, `sampling.py`, `sitecustomize.py`.
- [experiments/dflash_lora/src/workload](<experiments/dflash_lora/src/workload>): `analyze_completed.py`, `capture.py`, `common.py`, `compress.py`, `evaluate_r2.py`, `format_metrics.py`, `generate.py`, `model.py`, `position_metrics.py`, `report_node06.py`, `train.py`.

**Artifacts and supporting files**

- [experiments/dflash_lora](<experiments/dflash_lora>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_lora/provenance](<experiments/dflash_lora/provenance>) — 13 local files: `measurements.json`, `sources.json`, `controls/contract.json`, `controls/subtitle/contract.json`, `objective/contract.json`, `pilot/math_contract.json`, `rank/analysis_contract.json`, `rank/confirmation_contract.json`; 5 additional files in this collection.
- [experiments/dflash_lora/results](<experiments/dflash_lora/results>) — 10 local files: `acceptance_survival.csv`, `controls.md`, `metrics.csv`, `metrics.json`, `objective.md`, `pilot.md`, `rank.md`, `training.csv`; 2 additional files in this collection.

### dflash_lora_decisive_20260907

Location: [experiments/dflash_lora_decisive_20260907](<experiments/dflash_lora_decisive_20260907>).

**Code and scripts**

- [experiments/dflash_lora_decisive_20260907](<experiments/dflash_lora_decisive_20260907>): `after_math.py`, `analyze_math.py`, `audit_data.py`, `audit_probe.py`, `boundary.py`, `capture.py`, `check.py`, `common.py`, `control.py`, `controller.py`, `data_stage.py`, `evaluate.py`, `generate.py`, `launch.py`, `model.py`, `prepare.py`, `prepare_subtitle.py`, `probe.py`, `report_math.py`, `run_math.py`, `subtitle_probe.py`, `train.py`, `transfer_subtitle.py`.
- [experiments/dflash_lora_decisive_20260907/setup](<experiments/dflash_lora_decisive_20260907/setup>): `audit_base.sh`, `base_length_probe.sh`, `base_rollout_probe.sh`, `capture_base_0.sh`, `capture_base_1.sh`, `capture_base_2.sh`, `capture_base_3.sh`, `capture_base_probe.sh`, `check_draft_r3.sh`, `check_fusion_r2.sh`, `check_fusion_r56.sh`, `direct_rank2_adapted.sh`, `fit_base_draft_r3.sh`, `fit_base_fusion_r2.sh`, `fit_base_fusion_r56.sh`, `fitcheck_adapted_adapted_fusion_r2.sh`, `fitcheck_adapted_base_draft_r3.sh`, `fitcheck_adapted_base_fusion_r2.sh`, `fitcheck_adapted_base_fusion_r56.sh`, `fitcheck_base_adapted_fusion_r2.sh`, `fitcheck_base_base_draft_r3.sh`, `fitcheck_base_base_fusion_r2.sh`, `fitcheck_base_base_fusion_r56.sh`, `generate_base_0.sh`, `generate_base_1.sh`, `generate_base_2.sh`, `generate_base_3.sh`, `mathfull_adapted_adapted_fusion_r2.sh`, `mathfull_adapted_base_draft_r3.sh`, `mathfull_adapted_base_fusion_r2.sh`, `mathfull_adapted_base_fusion_r56.sh`, `mathfull_base_adapted_fusion_r2.sh`, `mathfull_base_base_draft_r3.sh`, `mathfull_base_base_fusion_r2.sh`, `mathfull_base_base_fusion_r56.sh`, `probe_adapted_draft_r3.sh`, `probe_adapted_fusion_r2.sh`, `probe_adapted_fusion_r56.sh`, `probe_base_draft_r3.sh`, `probe_base_fusion_r2.sh`, `probe_base_fusion_r56.sh`, `subtitle_probe_base_ar.sh`, `subtitle_probe_base_original.sh`, `subtitle_probe_subtitle_ar.sh`, `subtitle_probe_subtitle_original.sh`.

**Artifacts and supporting files**

- [experiments/dflash_lora_decisive_20260907](<experiments/dflash_lora_decisive_20260907>) — 1 local files: `state.json`.
- [experiments/dflash_lora_decisive_20260907/features](<experiments/dflash_lora_decisive_20260907/features>) — 1 local files: `check_base/00000.json`.
- [experiments/dflash_lora_decisive_20260907/measurements](<experiments/dflash_lora_decisive_20260907/measurements>) — 26 local files: `check_adapted_check_r3_draft_r3/mapped.json`, `check_adapted_check_r3_fusion_r2/mapped.json`, `check_adapted_check_r3_fusion_r56/mapped.json`, `check_base_check_r3_draft_r3/mapped.json`, `check_base_check_r3_fusion_r2/mapped.json`, `check_base_check_r3_fusion_r56/mapped.json`, `fitcheck_adapted_adapted_fusion_r2/mapped.json`, `fitcheck_adapted_base_draft_r3/mapped.json`; 18 additional files in this collection.
- [experiments/dflash_lora_decisive_20260907/modules](<experiments/dflash_lora_decisive_20260907/modules>) — 4 local files: `adapted/fusion_r2/summary.json`, `base/draft_r3/summary.json`, `base/fusion_r2/summary.json`, `base/fusion_r56/summary.json`.
- [experiments/dflash_lora_decisive_20260907/results](<experiments/dflash_lora_decisive_20260907/results>) — 4 local files: `accounting.json`, `math.json`, `math_analysis.json`, `subtitle_probe.json`.
- [experiments/dflash_lora_decisive_20260907/rollouts](<experiments/dflash_lora_decisive_20260907/rollouts>) — 2 local files: `check_base/00000.json`, `check_base_length/00000.json`.
- [experiments/dflash_lora_decisive_20260907/setup](<experiments/dflash_lora_decisive_20260907/setup>) — 9 local files: `confirmation_eval.json`, `contract.json`, `jobs.json`, `subtitle/README.md`, `subtitle/contract.json`, `subtitle/dataset_v4adv.jsonl`, `subtitle/eval.json`, `subtitle/opus_test.parquet`; 1 additional files in this collection.
- [experiments/dflash_lora_decisive_20260907/validation](<experiments/dflash_lora_decisive_20260907/validation>) — 15 local files: `base_data.json`, `boundary_draft_r3.json`, `boundary_fusion_r2.json`, `boundary_fusion_r56.json`, `check_r3_draft_r3.json`, `check_r3_fusion_r2.json`, `check_r3_fusion_r56.json`, `data_release.json`; 7 additional files in this collection.

### dflash_lora_objective_20260907

Location: [experiments/dflash_lora_objective_20260907](<experiments/dflash_lora_objective_20260907>).

**Code and scripts**

- [experiments/dflash_lora_objective_20260907](<experiments/dflash_lora_objective_20260907>): `boundary_check.py`, `capture.py`, `capture_audit.py`, `capture_r2.py`, `capture_r3.py`, `check.py`, `common.py`, `control.py`, `control_r2.py`, `controller_r1.py`, `controller_r2.py`, `evaluate.py`, `finalize.py`, `launch.py`, `launch_r2.py`, `report.py`, `run_full.py`, `train_distributed.py`, `training.py`.
- [experiments/dflash_lora_objective_20260907/setup](<experiments/dflash_lora_objective_20260907/setup>): `boundary_check.sh`, `capture_full_0.sh`, `capture_full_1.sh`, `capture_full_2.sh`, `capture_full_3.sh`, `capture_native_check.sh`, `ddp_check_lora.sh`, `ddp_check_mapper.sh`, `export_check_lora.sh`, `export_check_mapper.sh`, `full_eval_lora_0.sh`, `full_eval_lora_1.sh`, `full_eval_mapper_0.sh`, `full_eval_mapper_1.sh`, `full_export_check_lora.sh`, `full_export_check_mapper.sh`, `objective_check.sh`, `train_full_lora.sh`, `train_full_mapper.sh`.

**Artifacts and supporting files**

- [experiments/dflash_lora_objective_20260907](<experiments/dflash_lora_objective_20260907>) — 1 local files: `state.json`.
- [experiments/dflash_lora_objective_20260907/measurements](<experiments/dflash_lora_objective_20260907/measurements>) — 8 local files: `check_native_lora/mapped.json`, `check_native_mapper/mapped.json`, `full_lora/mapped.json`, `full_lora/mapped_part0.json`, `full_lora/mapped_part1.json`, `full_mapper/mapped.json`, `full_mapper/mapped_part0.json`, `full_mapper/mapped_part1.json`.
- [experiments/dflash_lora_objective_20260907/modules](<experiments/dflash_lora_objective_20260907/modules>) — 4 local files: `check_native/lora/summary.json`, `check_native/mapper/summary.json`, `full/lora/summary.json`, `full/mapper/summary.json`.
- [experiments/dflash_lora_objective_20260907/results](<experiments/dflash_lora_objective_20260907/results>) — 11 local files: `accounting.json`, `artifact_manifest.json`, `capture_full_0.json`, `capture_full_1.json`, `capture_full_2.json`, `capture_full_3.json`, `capture_manifest.json`, `final.json`; 3 additional files in this collection.
- [experiments/dflash_lora_objective_20260907/setup](<experiments/dflash_lora_objective_20260907/setup>) — 2 local files: `contract.json`, `jobs.json`.
- [experiments/dflash_lora_objective_20260907/validation](<experiments/dflash_lora_objective_20260907/validation>) — 7 local files: `boundary_check.json`, `capture_audit.json`, `check_native_tokens.json`, `final_manual_audit.json`, `full_tokens.json`, `release.json`, `training_check.json`.
- [experiments/dflash_lora_objective_20260907/upstream](<experiments/dflash_lora_objective_20260907/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_lora_pilot_20260906

Location: [experiments/dflash_lora_pilot_20260906](<experiments/dflash_lora_pilot_20260906>).

**Code and scripts**

- [experiments/dflash_lora_pilot_20260906](<experiments/dflash_lora_pilot_20260906>): `benchmark_safe.py`, `benchmark_safe_r1.py`, `benchmark_safe_r2.py`, `benchmark_safe_r3.py`, `capture_runtime.py`, `controller.py`, `controller_r1.py`, `explicit_draft_tables.py`, `investigate.py`, `investigate_base.py`, `investigate_mapped.py`, `investigate_r1.py`, `investigate_r2.py`, `investigate_r3.py`, `investigate_r4.py`, `investigate_r5.py`, `investigate_r6.py`, `investigate_r7.py`, `investigate_worker.py`, `investigate_worker_r1.py`, `investigate_worker_r2.py`, `investigate_worker_r3.py`, `lora_draft_sharing.py`, `lora_kernel_probe.py`, `math_batches.py`, `math_disagreement_probe.py`, `math_disagreement_spec_probe.py`, `math_metrics.py`, `math_pipeline.py`, `math_pipeline_r1.py`, `math_pipeline_r2.py`, `math_pipeline_r3.py`, `math_report.py`, `modules.py`, `prepare_math.py`, `probe.py`, `probe_math.py`, `probe_math_r2.py`, `report_lora_final.py`, `resume_state.py`, `run_acceptance_128.py`, `run_math.py`, `run_math_four.py`, `run_math_train.py`, `run_safe_full.py`, `run_safe_resume.py`, `safe_benchmark_worker.py`, `sampling.py`, `sitecustomize.py`, `specs.py`, `sweep_r2.py`, `sweep_r3.py`, `verifier_audit.py`.
- [experiments/dflash_lora_pilot_20260906/setup](<experiments/dflash_lora_pilot_20260906/setup>): `acceptance128_20260907_mapped_0.sh`, `acceptance128_20260907_mapped_1.sh`, `acceptance128_20260907_native_0.sh`, `acceptance128_20260907_native_1.sh`, `acceptance_check_20260907_mapped_0.sh`, `acceptance_check_20260907_native_0.sh`, `investigate_ar_eager.sh`, `investigate_ar_graphs.sh`, `investigate_base_ar.sh`, `investigate_base_native.sh`, `investigate_mapped_graphs_clean.sh`, `investigate_native_eager.sh`, `investigate_native_graphs.sh`, `investigate_r1_ar_eager.sh`, `investigate_r1_ar_graphs.sh`, `investigate_r1_native_eager.sh`, `investigate_r1_native_graphs.sh`, `investigate_r2_native_eager.sh`, `investigate_r3_ar_eager.sh`, `investigate_r3_native_eager.sh`, `investigate_r4_ar_graphs.sh`, `investigate_r4_native_graphs.sh`, `investigate_r5_native_eager.sh`, `investigate_r5_native_graphs.sh`, `investigate_r5_native_graphs_clean.sh`, `investigate_r6_ar_eager.sh`, `investigate_r6_ar_graphs.sh`, `investigate_r6_mapped_eager.sh`, `investigate_r6_native_eager.sh`, `investigate_r7_ar.sh`, `investigate_r7_mapped.sh`, `investigate_r7_native.sh`, `lora_kernel_probe.sh`, `math_ar_probe.sh`, `math_capture_probe_adapted.sh`, `math_capture_probe_base.sh`, `math_capture_two_adapted_0.sh`, `math_capture_two_adapted_1.sh`, `math_capture_two_base_0.sh`, `math_capture_two_base_1.sh`, `math_disagreement_probe.sh`, `math_disagreement_spec_probe.sh`, `math_fit_probe_r1.sh`, `math_fit_probe_r2.sh`, `math_full_fit.sh`, `math_full_generate.sh`, `math_generate_four_0.sh`, `math_generate_four_1.sh`, `math_generate_four_2.sh`, `math_generate_four_3.sh`, `math_invariant_probe_ar.sh`, `math_invariant_probe_native.sh`, `math_mapped_probe_r1.sh`, `math_native_probe_r1.sh`, `math_rollout_probe.sh`, `probe_creative_writing.sh`, `probe_function_calling.sh`, `probe_math_r1.sh`, `probe_math_r2.sh`, `probe_translation.sh`, `safe_full_ar_0.sh`, `safe_full_ar_1.sh`, `safe_full_mapped_0.sh`, `safe_full_native_0.sh`, `safe_release_mapped.sh`, `safe_release_native.sh`, `safe_resume_ar_0.sh`, `safe_resume_ar_1.sh`, `safe_resume_mapped_0.sh`, `safe_resume_native_0.sh`.
- [experiments/dflash_lora_pilot_20260906/setup/math_upstream](<experiments/dflash_lora_pilot_20260906/setup/math_upstream>): `eval_gsm8k.py`, `grpo_rewards.py`, `gsm8k_extract.py`, `gsm8k_grpo.py`, `test_grpo_rewards.py`, `test_gsm8k_extract.py`.
- [experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime](<experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime>): `sitecustomize.py`.
- [experiments/dflash_lora_pilot_20260906/upstream_reference](<experiments/dflash_lora_pilot_20260906/upstream_reference>): `dflash.py`, `llm_base_proposer.py`, `qwen3_dflash.py`.

**Artifacts and supporting files**

- [experiments/dflash_lora_pilot_20260906](<experiments/dflash_lora_pilot_20260906>) — 1 local files: `state.json`.
- [experiments/dflash_lora_pilot_20260906/measurements](<experiments/dflash_lora_pilot_20260906/measurements>) — 22 local files: `acceptance128_20260907/mapped_part0.json`, `acceptance128_20260907/mapped_part1.json`, `acceptance128_20260907/native_part0.json`, `acceptance128_20260907/native_part1.json`, `acceptance_check_20260907/mapped.json`, `acceptance_check_20260907/native.json`, `full/ar.json`, `full/ar_part0.json`; 14 additional files in this collection.
- [experiments/dflash_lora_pilot_20260906/modules](<experiments/dflash_lora_pilot_20260906/modules>) — 3 local files: `full/summary.json`, `probe/summary.json`, `probe2/summary.json`.
- [experiments/dflash_lora_pilot_20260906/results](<experiments/dflash_lora_pilot_20260906/results>) — 3 local files: `acceptance128_20260907.json`, `lora_final.json`, `math_summary.json`.
- [experiments/dflash_lora_pilot_20260906/rollouts](<experiments/dflash_lora_pilot_20260906/rollouts>) — 1 local files: `probe/00000.json`.
- [experiments/dflash_lora_pilot_20260906/setup](<experiments/dflash_lora_pilot_20260906/setup>) — 13 local files: `candidate_audit.json`, `dataset_audit.json`, `index_full.json`, `index_probe.json`, `jobs.json`, `math_contract.json`, `math_eval.json`, `math_four_controller.log`; 5 additional files in this collection.
- [experiments/dflash_lora_pilot_20260906/upstream_reference](<experiments/dflash_lora_pilot_20260906/upstream_reference>) — 3 local files: `hashes.json`, `resolved_config.json`, `upstream_resolved_hashes.json`.
- [experiments/dflash_lora_pilot_20260906/validation](<experiments/dflash_lora_pilot_20260906/validation>) — 47 local files: `acceptance_counter_check.json`, `features_audit.json`, `math_disagreements.json`, `math_disagreements_spec.json`, `math_grpo_runtime.json`, `math_training_gate.json`, `parser_audit.json`, `rollout_audit.json`; 39 additional files in this collection.

### dflash_lora_rank_20260907

Location: [experiments/dflash_lora_rank_20260907](<experiments/dflash_lora_rank_20260907>).

**Code and scripts**

- [experiments/dflash_lora_rank_20260907](<experiments/dflash_lora_rank_20260907>): `archive.py`, `body_compression_study.py`, `boundary.py`, `check.py`, `check_r2.py`, `check_r3.py`, `common.py`, `compress_body.py`, `compress_more.py`, `compress_single.py`, `compression_study.py`, `confirmation.py`, `confirmation_extended.py`, `control.py`, `controller.py`, `evaluate.py`, `evaluate_confirmation.py`, `evaluate_r2.py`, `final_audit.py`, `finalize.py`, `finalize_r2.py`, `launch.py`, `launch_r2.py`, `launch_r3.py`, `launch_r4.py`, `mirror.py`, `model.py`, `plot_confirmation.py`, `plot_results.py`, `posthoc.py`, `prepare_confirmation.py`, `repeat.py`, `repeat_r2.py`, `report.py`, `report_confirmation.py`, `run_body_after_seed_submissions.py`, `run_full.py`, `run_repeats_after_confirmation.py`, `seed_subspaces.py`, `spectrum.py`, `summarize.py`, `train.py`, `train_r2.py`, `truncate.py`.
- [experiments/dflash_lora_rank_20260907/setup](<experiments/dflash_lora_rank_20260907/setup>): `body_compression_check.sh`, `body_compression_full.sh`, `check_draft_r12.sh`, `check_draft_r3.sh`, `check_draft_r6.sh`, `check_fusion_full.sh`, `check_fusion_r112.sh`, `check_fusion_r224.sh`, `check_fusion_r56.sh`, `check_r2_draft_r12.sh`, `check_r2_draft_r3.sh`, `check_r2_draft_r6.sh`, `check_r2_fusion_full.sh`, `check_r2_fusion_r112.sh`, `check_r2_fusion_r224.sh`, `check_r2_fusion_r56.sh`, `check_r3_draft_r12.sh`, `check_r3_draft_r3.sh`, `check_r3_draft_r6.sh`, `check_r3_fusion_full.sh`, `check_r3_fusion_r112.sh`, `check_r3_fusion_r224.sh`, `check_r3_fusion_r56.sh`, `compress_body.sh`, `compress_seed43.sh`, `compress_seed44.sh`, `compression_check_fusion_svd2_from_r56.sh`, `compression_check_fusion_svd4_from_r56.sh`, `compression_check_fusion_svd56.sh`, `compression_check_fusion_svd56_from_mapper.sh`, `compression_eval_fusion_svd2_from_r56.sh`, `compression_eval_fusion_svd4_from_r56.sh`, `compression_eval_fusion_svd56.sh`, `compression_eval_fusion_svd56_from_mapper.sh`, `compression_more.sh`, `confirm_check_adapted_ar.sh`, `confirm_check_adapted_draft_r3.sh`, `confirm_check_adapted_fusion_r56.sh`, `confirm_check_adapted_original.sh`, `confirm_check_base_ar.sh`, `confirm_check_base_draft_r3.sh`, `confirm_check_base_fusion_r56.sh`, `confirm_check_base_original.sh`, `confirm_extra_check_full_mapper.sh`, `confirm_extra_check_fusion_svd1_from_r56.sh`, `confirm_extra_check_fusion_svd2_from_r56.sh`, `confirm_extra_check_fusion_tail_after2.sh`, `confirmation_adapted_draft_r3.sh`, `confirmation_adapted_full_mapper.sh`, `confirmation_adapted_fusion_r56.sh`, `confirmation_adapted_fusion_svd1_from_r56.sh`, `confirmation_adapted_fusion_svd2_from_r56.sh`, `confirmation_adapted_fusion_tail_after2.sh`, `confirmation_adapted_original.sh`, `confirmation_ar_adapted_0.sh`, `confirmation_ar_adapted_1.sh`, `confirmation_ar_adapted_2.sh`, `confirmation_ar_adapted_3.sh`, `confirmation_ar_base_0.sh`, `confirmation_ar_base_1.sh`, `confirmation_ar_base_2.sh`, `confirmation_ar_base_3.sh`, `confirmation_base_draft_r3.sh`, `confirmation_base_fusion_r56.sh`, `confirmation_base_original.sh`, `ddp_check.sh`, `eval_draft_r12.sh`, `eval_draft_r3.sh`, `eval_draft_r6.sh`, `eval_fusion_full.sh`, `eval_fusion_r112.sh`, `eval_fusion_r224.sh`, `eval_fusion_r56.sh`, `export_check_r3_draft_r12.sh`, `export_check_r3_draft_r3.sh`, `export_check_r3_draft_r6.sh`, `export_check_r3_fusion_full.sh`, `export_check_r3_fusion_r112.sh`, `export_check_r3_fusion_r224.sh`, `export_check_r3_fusion_r56.sh`, `full_export_draft_r12.sh`, `full_export_draft_r3.sh`, `full_export_draft_r6.sh`, `full_export_fusion_full.sh`, `full_export_fusion_r112.sh`, `full_export_fusion_r224.sh`, `full_export_fusion_r56.sh`, `repeat_check_43_draft_r3.sh`, `repeat_check_43_fusion_r56.sh`, `repeat_check_43_fusion_svd2_from_r56.sh`, `repeat_check_44_draft_r3.sh`, `repeat_check_44_fusion_r56.sh`, `repeat_check_44_fusion_svd2_from_r56.sh`, `repeat_eval_43_draft_r3.sh`, `repeat_eval_43_fusion_r56.sh`, `repeat_eval_43_fusion_svd2_from_r56.sh`, `repeat_eval_44_draft_r3.sh`, `repeat_eval_44_fusion_r56.sh`, `repeat_eval_44_fusion_svd2_from_r56.sh`, `spectral_analysis.sh`, `tiny_spectrum_controls.sh`, `train_draft_r12.sh`, `train_draft_r3.sh`, `train_draft_r6.sh`, `train_fusion_full.sh`, `train_fusion_r112.sh`, `train_fusion_r224.sh`, `train_fusion_r56.sh`, `train_seed43_draft_r3.sh`, `train_seed43_fusion_r56.sh`, `train_seed44_draft_r3.sh`, `train_seed44_fusion_r56.sh`, `truncate_fusion.sh`.

**Artifacts and supporting files**

- [experiments/dflash_lora_rank_20260907](<experiments/dflash_lora_rank_20260907>) — 1 local files: `state.json`.
- [experiments/dflash_lora_rank_20260907/measurements](<experiments/dflash_lora_rank_20260907/measurements>) — 73 local files: `body_compression_check_adapted_full_draft_svd1_from_r3/mapped.json`, `body_compression_full_adapted_full_draft_svd1_from_r3/mapped.json`, `check_r3_draft_r12/mapped.json`, `check_r3_draft_r3/mapped.json`, `check_r3_draft_r6/mapped.json`, `check_r3_fusion_full/mapped.json`, `check_r3_fusion_r112/mapped.json`, `check_r3_fusion_r224/mapped.json`; 65 additional files in this collection.
- [experiments/dflash_lora_rank_20260907/modules](<experiments/dflash_lora_rank_20260907/modules>) — 32 local files: `check_native/fusion_r56/summary.json`, `full/draft_r12/progress.json`, `full/draft_r12/summary.json`, `full/draft_r3/progress.json`, `full/draft_r3/summary.json`, `full/draft_r6/progress.json`, `full/draft_r6/summary.json`, `full/draft_svd1_from_r3/summary.json`; 24 additional files in this collection.
- [experiments/dflash_lora_rank_20260907/results](<experiments/dflash_lora_rank_20260907/results>) — 22 local files: `accounting.json`, `artifact_manifest.json`, `body_compression.json`, `compression.json`, `compression_factors.json`, `concurrency.json`, `confirmation.json`, `confirmation.pdf`; 14 additional files in this collection.
- [experiments/dflash_lora_rank_20260907/setup](<experiments/dflash_lora_rank_20260907/setup>) — 9 local files: `analysis_contract.json`, `code_index.json`, `confirmation_contract.json`, `confirmation_eval.json`, `confirmation_secondary_contract.json`, `contract.json`, `jobs.json`, `positioning_sources.json`; 1 additional files in this collection.
- [experiments/dflash_lora_rank_20260907/validation](<experiments/dflash_lora_rank_20260907/validation>) — 35 local files: `body_compression.json`, `body_compression_check.json`, `body_compression_full.json`, `boundary_draft_r12.json`, `boundary_draft_r3.json`, `boundary_draft_r6.json`, `boundary_fusion_full.json`, `boundary_fusion_r112.json`; 27 additional files in this collection.

### dflash_moe_deployment_20260909

Location: [experiments/dflash_moe_deployment_20260909](<experiments/dflash_moe_deployment_20260909>).

Study guide: [experiments/dflash_moe_deployment_20260909/README.md](<experiments/dflash_moe_deployment_20260909/README.md>) — Shared-target fusion-expert deployment.

**Code and scripts**

- [experiments/dflash_moe_deployment_20260909](<experiments/dflash_moe_deployment_20260909>): `backup.py`, `build_graph.py`, `check.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `deployment_runtime.py`, `deployment_worker.py`, `finish_when_ready.py`, `launch.py`, `mixture.py`, `model.py`, `prepare_bank.py`, `report.py`, `resource_audit.py`, `router_analysis.py`, `schedule.py`, `serve.py`, `train.py`, `watch.py`.
- [experiments/dflash_moe_deployment_20260909/setup](<experiments/dflash_moe_deployment_20260909/setup>): `check_pair_router.sh`, `check_pair_scratch.sh`, `check_triple_router.sh`, `check_triple_scratch.sh`, `ddp_pair_router.sh`, `ddp_pair_scratch.sh`, `ddp_triple_router.sh`, `ddp_triple_scratch.sh`, `fit_pair_router.sh`, `fit_pair_scratch.sh`, `fit_triple_router.sh`, `fit_triple_scratch.sh`, `shared_pair_ar_probe_0.sh`, `shared_pair_native_full_0.sh`, `shared_pair_native_full_1.sh`, `shared_pair_native_full_2.sh`, `shared_pair_native_full_3.sh`, `shared_pair_native_probe_0.sh`, `shared_pair_router_checkmix_0.sh`, `shared_pair_router_full_0.sh`, `shared_pair_router_full_1.sh`, `shared_pair_router_full_2.sh`, `shared_pair_router_full_3.sh`, `shared_pair_router_probe_0.sh`, `shared_pair_scratch_checkmix_0.sh`, `shared_pair_scratch_full_0.sh`, `shared_pair_scratch_full_1.sh`, `shared_pair_scratch_full_2.sh`, `shared_pair_scratch_full_3.sh`, `shared_pair_scratch_probe_0.sh`, `shared_pair_select_full_0.sh`, `shared_pair_select_full_1.sh`, `shared_pair_select_full_2.sh`, `shared_pair_select_full_3.sh`, `shared_pair_select_probe_0.sh`, `shared_triple_ar_probe_0.sh`, `shared_triple_native_full_0.sh`, `shared_triple_native_full_1.sh`, `shared_triple_native_full_2.sh`, `shared_triple_native_full_3.sh`, `shared_triple_native_probe_0.sh`, `shared_triple_router_checkmix_0.sh`, `shared_triple_router_full_0.sh`, `shared_triple_router_full_1.sh`, `shared_triple_router_full_2.sh`, `shared_triple_router_full_3.sh`, `shared_triple_router_probe_0.sh`, `shared_triple_scratch_checkmix_0.sh`, `shared_triple_scratch_full_0.sh`, `shared_triple_scratch_full_1.sh`, `shared_triple_scratch_full_2.sh`, `shared_triple_scratch_full_3.sh`, `shared_triple_scratch_probe_0.sh`, `shared_triple_select_full_0.sh`, `shared_triple_select_full_1.sh`, `shared_triple_select_full_2.sh`, `shared_triple_select_full_3.sh`, `shared_triple_select_probe_0.sh`.
- [experiments/dflash_moe_deployment_20260909/setup/shared_runtime](<experiments/dflash_moe_deployment_20260909/setup/shared_runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_moe_deployment_20260909](<experiments/dflash_moe_deployment_20260909>) — 2 local files: `README.md`, `state.json`.
- [experiments/dflash_moe_deployment_20260909/backup_remote](<experiments/dflash_moe_deployment_20260909/backup_remote>) — 19 local files: `exports/pair/router/mixture.pt`, `exports/pair/scratch/mixture.pt`, `exports/triple/router/mixture.pt`, `exports/triple/scratch/mixture.pt`, `modules/pair/router/final.pt`, `modules/pair/router/routing.json`, `modules/pair/router/summary.json`, `modules/pair/scratch/final.pt`; 11 additional files in this collection.
- [experiments/dflash_moe_deployment_20260909/exports](<experiments/dflash_moe_deployment_20260909/exports>) — 4 local files: `pair/router/mixture.pt`, `pair/scratch/mixture.pt`, `triple/router/mixture.pt`, `triple/scratch/mixture.pt`.
- [experiments/dflash_moe_deployment_20260909/measurements](<experiments/dflash_moe_deployment_20260909/measurements>) — 46 local files: `shared_pair_ar_probe/part0.json`, `shared_pair_native_full/part0.json`, `shared_pair_native_full/part1.json`, `shared_pair_native_full/part2.json`, `shared_pair_native_full/part3.json`, `shared_pair_native_probe/part0.json`, `shared_pair_router_checkmix/part0.json`, `shared_pair_router_full/part0.json`; 38 additional files in this collection.
- [experiments/dflash_moe_deployment_20260909/modules](<experiments/dflash_moe_deployment_20260909/modules>) — 16 local files: `check_pair/router/summary.json`, `check_pair/scratch/summary.json`, `check_triple/router/summary.json`, `check_triple/scratch/summary.json`, `pair/router/final.pt`, `pair/router/routing.json`, `pair/router/summary.json`, `pair/scratch/final.pt`; 8 additional files in this collection.
- [experiments/dflash_moe_deployment_20260909/results](<experiments/dflash_moe_deployment_20260909/results>) — 8 local files: `acceptance_survival.csv`, `aggregation_stdout.json`, `artifacts_ready.json`, `checkpoint_backup.json`, `metrics.csv`, `pair_metrics.json`, `resource_audit.json`, `summary.json`.
- [experiments/dflash_moe_deployment_20260909/setup](<experiments/dflash_moe_deployment_20260909/setup>) — 15 local files: `bank_provenance.json`, `check_controller.log`, `check_done.json`, `check_graph.json`, `evaluation_contract.json`, `finalizer.log`, `full_controller.log`, `full_done.json`; 7 additional files in this collection.
- [experiments/dflash_moe_deployment_20260909/validation](<experiments/dflash_moe_deployment_20260909/validation>) — 53 local files: `check_pair_router.json`, `check_pair_scratch.json`, `check_triple_router.json`, `check_triple_scratch.json`, `implementation_review.json`, `manual_gate.json`, `reference_manual_review.json`, `tokens_shared_pair_ar_probe_0.json`; 45 additional files in this collection.

### dflash_mse100_20260914

Location: [experiments/dflash_mse100_20260914](<experiments/dflash_mse100_20260914>).

Study guide: [experiments/dflash_mse100_20260914/README.md](<experiments/dflash_mse100_20260914/README.md>) — MSE with complete token coverage.

**Code and scripts**

- [experiments/dflash_mse100_20260914](<experiments/dflash_mse100_20260914>): `audit_serving_outputs.py`, `audit_standalone_outputs.py`, `cache.py`, `capture.py`, `capture_lora.py`, `collect.py`, `compare_half.py`, `compare_outputs.py`, `compare_recipes.py`, `consolidate_stopped.py`, `controller_next.py`, `controller_reserved.py`, `copy_t1_cache.py`, `diagnose_architecture.py`, `diagnose_eval.py`, `diagnose_initial.py`, `diagnose_probe.py`, `eval_gate_phase2.py`, `export_selected_all.py`, `format_phase2.py`, `handoff_controller.py`, `plot_probes.py`, `plot_recipes.py`, `probes_selected.py`, `report.py`, `report_acceptance.py`, `report_architecture.py`, `report_controls.py`, `report_geometry.py`, `report_phase2_stopped.py`, `report_probes.py`, `report_serving.py`, `report_serving_acceptance.py`, `report_study.py`, `resume_expired.py`, `review_numerical_serving.py`, `review_original_serving_divergences.py`, `review_serving_logprobs.py`, `sampling.py`, `serve_contract.py`, `serve_contract_logprobs.py`, `serve_eager_contract.py`, `serve_eager_diagnostic.py`, `serve_eager_eagle_server.py`, `serve_eager_logprob_server.py`, `serve_eager_server.py`, `serve_export_selected.py`, `serve_flex_diagnostic.py`, `serve_flex_logprob_server.py`, `serve_flex_server.py`, `serve_graph_benchmark.py`, `serve_graph_cap_contract.py`, `serve_graph_contract.py`, `serve_graph_diagnostic.py`, `serve_graph_eagle_server.py`, `serve_graph_logprob_server.py`, `serve_graph_server.py`, `serve_invariant_diagnostic.py`, `serve_logprob_diagnostic.py`, `serve_logprob_server.py`, `serve_selected.py`, `serve_server_selected.py`, `serving_fp32_reference.py`, `train.py`, `train_architecture.py`, `train_lora.py`, `validate.py`, `validate_selected_probes.py`.
- [experiments/dflash_mse100_20260914/validation_sources](<experiments/dflash_mse100_20260914/validation_sources>): `serve_eager_diagnostic_c1_v1.py`, `serve_eager_logprob_server_c1_v1.py`, `serve_graph_diagnostic_c1_v1.py`, `serve_graph_logprob_server_c1_v1.py`, `serve_logprob_diagnostic_v1.py`, `serve_selected_before_log_separation.py`, `stage_runner_before_cache_scope.py`, `train_architecture_first_eight.py`.

**Artifacts and supporting files**

- [experiments/dflash_mse100_20260914](<experiments/dflash_mse100_20260914>) — 20 local files: `README.md`, `architecture_manifest.json`, `architecture_stages.json`, `continuation_allocations.json`, `execution_stages.json`, `graph_benchmark_manifest.json`, `initial_control_stages.json`, `manifest.json`, `mechanism_scope.json`, `method.md`, `p2_scope.json`, `probe_code_manifest.json`, `probe_code_stages.json`, `probe_evaluation_manifest.json`, `probe_evaluation_stages.json`, `selected_recipe.json`, `serving_contract_cases.json`, `serving_graph_cap_cases.json`, `serving_scope.json`, `serving_stages.json`.
- [experiments/dflash_mse100_20260914/results](<experiments/dflash_mse100_20260914/results>) — 1000 local files: `T1_4k_gsm_output_comparison.json`, `T1_mse100_n4096_e3_lr0.001_chat_output_comparison.json`, `T1_mse100_n4096_e3_lr0.001_code_output_comparison.json`, `T1_mse100_n4096_e3_lr0.001_gsm_output_comparison.json`, `T1_mse100_n4096_e3_lr0.001_math_output_comparison.json`, `T1_mse100_n8192_e3_lr0.001_chat_output_comparison.json`, `T1_mse100_n8192_e3_lr0.001_code_output_comparison.json`, `T1_mse100_n8192_e3_lr0.001_gsm_output_comparison.json`; 992 additional files in this collection.
- [experiments/dflash_mse100_20260914/validation](<experiments/dflash_mse100_20260914/validation>) — 72 local files: `T1_prompt_response_approved.json`, `T1_selected_ba128_auf_n8192_e3_architecture_approved.json`, `T1_selected_ba128_decay7_n8192_e3_architecture_approved.json`, `T1_selected_ba28_auf_n8192_e3_architecture_approved.json`, `T1_selected_ba28_decay7_n8192_e3_architecture_approved.json`, `T1_selected_ba56_auf_n8192_e3_architecture_approved.json`, `T1_selected_ba56_decay7_n8192_e3_architecture_approved.json`, `T1_selected_body128_auf_n8192_e3_architecture_approved.json`; 64 additional files in this collection.

### dflash_mse25_20260914

Location: [experiments/dflash_mse25_20260914](<experiments/dflash_mse25_20260914>).

**Code and scripts**

- [experiments/dflash_mse25_20260914](<experiments/dflash_mse25_20260914>): `cache_view.py`, `eval_gate.py`, `eval_worker.sh`, `sampling.py`, `train.py`, `train_worker.sh`, `validate.py`.

**Artifacts and supporting files**

- [experiments/dflash_mse25_20260914](<experiments/dflash_mse25_20260914>) — 2 local files: `launch.json`, `manifest.json`.

### dflash_mse50_20260914

Location: [experiments/dflash_mse50_20260914](<experiments/dflash_mse50_20260914>).

Study guide: [experiments/dflash_mse50_20260914/README.md](<experiments/dflash_mse50_20260914/README.md>) — MSE supervision at 50% coverage.

**Code and scripts**

- [experiments/dflash_mse50_20260914](<experiments/dflash_mse50_20260914>): `align_t4.py`, `audit_t1_prefix.py`, `capture_lora.py`, `capture_phase2.py`, `capture_t4.py`, `collect.py`, `controller.py`, `diagnose_eval.py`, `eval_gate_phase2.py`, `evaluate_t4.py`, `report.py`, `run_checks.py`, `sampling.py`, `stage_runner.py`, `status.py`, `train_lora.py`, `train_phase2.py`, `train_t4.py`, `validate_phase2.py`.

**Artifacts and supporting files**

- [experiments/dflash_mse50_20260914](<experiments/dflash_mse50_20260914>) — 4 local files: `README.md`, `manifest.json`, `stages.json`, `stages_before_t1_lora_priority.json`.
- [experiments/dflash_mse50_20260914/results](<experiments/dflash_mse50_20260914/results>) — 238 local files: `T1_4k_math_output_agreement.json`, `status.json`, `table.csv`, `table.json`, `table.md`, `node08/dflash_mse50_20260914/controller_status.json`, `node08/dflash_mse50_20260914/modules/math/progress.json`, `node08/dflash_mse50_20260914/modules/math/summary.json`; 230 additional files in this collection.
- [experiments/dflash_mse50_20260914/validation](<experiments/dflash_mse50_20260914/validation>) — 15 local files: `T1_prompt_response_approved.json`, `T1_training_approved.json`, `T2_prompt_response_approved.json`, `T2_training_approved.json`, `T3_prompt_response_approved.json`, `T3_training_approved.json`, `T4_alignment_approved.json`, `T4_capture_approved.json`; 7 additional files in this collection.

### dflash_mse_auf_20260914

Location: [experiments/dflash_mse_auf_20260914](<experiments/dflash_mse_auf_20260914>).

Study guide: [experiments/dflash_mse_auf_20260914/README.md](<experiments/dflash_mse_auf_20260914/README.md>) — T1: MSE initialization followed by AUF.

**Code and scripts**

- [experiments/dflash_mse_auf_20260914](<experiments/dflash_mse_auf_20260914>): `evaluate.py`, `mixed_seen_jobs.sh`, `preflight.sh`, `study.py`, `train.py`, `train_jobs.sh`.
- [experiments/dflash_mse_auf_20260914/orchestration](<experiments/dflash_mse_auf_20260914/orchestration>): `allocation.sh`, `allocation_extra.sh`, `controller.py`, `controller_extra.py`, `diagnose.py`, `priority_controller.py`, `priority_eval.sh`, `priority_train.sh`, `release_reviewed.py`, `report.py`.

**Artifacts and supporting files**

- [experiments/dflash_mse_auf_20260914](<experiments/dflash_mse_auf_20260914>) — 3 local files: `README.md`, `manifest.json`, `submission.json`.
- [experiments/dflash_mse_auf_20260914/measurements](<experiments/dflash_mse_auf_20260914/measurements>) — 52 local files: `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_chat_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_code_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_chat_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_code_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_gsm_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_math_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch2_chat_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch2_code_part0.json`; 44 additional files in this collection.
- [experiments/dflash_mse_auf_20260914/orchestration](<experiments/dflash_mse_auf_20260914/orchestration>) — 4 local files: `priority_queue.json`, `queue_node08.json`, `queue_node09.json`, `state_notes.md`.
- [experiments/dflash_mse_auf_20260914/results](<experiments/dflash_mse_auf_20260914/results>) — 3 local files: `results.csv`, `results.json`, `table.md`.
- [experiments/dflash_mse_auf_20260914/runs](<experiments/dflash_mse_auf_20260914/runs>) — 82 local files: `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/contract.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/progress.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/summary.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/epoch1/summary.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/epoch1/export/export.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/epoch2/summary.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/epoch2/export/export.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096/epoch3/summary.json`; 74 additional files in this collection.
- [experiments/dflash_mse_auf_20260914/validation](<experiments/dflash_mse_auf_20260914/validation>) — 33 local files: `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_disagreements.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_disagreements.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch2.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch2_disagreements.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch3.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch3_disagreements.json`; 25 additional files in this collection.
- [experiments/dflash_mse_auf_20260914/validation_eval](<experiments/dflash_mse_auf_20260914/validation_eval>) — 59 local files: `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_chat_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_code_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_gsm_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_math_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch2_chat_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch2_code_part0.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n4096_epoch2_math_part0.json`, `T1_mse50_n4096_e3_lr0.001_auf_unseen_n4096_epoch1_chat_part0.json`; 51 additional files in this collection.
- [experiments/dflash_mse_auf_20260914/validation_fits](<experiments/dflash_mse_auf_20260914/validation_fits>) — 40 local files: `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/contract.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/progress.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/summary.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/epoch1/summary.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/epoch1/export/export.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/epoch2/summary.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/epoch2/export/export.json`, `T1_mse100_n4096_e3_lr0.001_auf_unseen_n8192/epoch3/summary.json`; 32 additional files in this collection.

### dflash_multilora_serving_20260909

Location: [experiments/dflash_multilora_serving_20260909](<experiments/dflash_multilora_serving_20260909>).

Study guide: [experiments/dflash_multilora_serving_20260909/README.md](<experiments/dflash_multilora_serving_20260909/README.md>) — Supporting document; inspect its scope and provenance before use..

**Code and scripts**

- [experiments/dflash_multilora_serving_20260909](<experiments/dflash_multilora_serving_20260909>): `audit_resources.py`, `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `collect.py`, `control.py`, `controller.py`, `counters.py`, `deploy.py`, `full_pipeline.py`, `launch.py`, `prepare.py`, `report.py`, `server.py`.
- [experiments/dflash_multilora_serving_20260909/setup](<experiments/dflash_multilora_serving_20260909/setup>): `full_mapped_c12.sh`, `full_mapped_c6.sh`, `full_native_c12.sh`, `full_native_c6.sh`, `gate_ar_c6.sh`, `gate_mapped_c12.sh`, `gate_mapped_c6.sh`, `gate_native_c12.sh`, `gate_native_c6.sh`.
- [experiments/dflash_multilora_serving_20260909/setup/runtime](<experiments/dflash_multilora_serving_20260909/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_multilora_serving_20260909](<experiments/dflash_multilora_serving_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_multilora_serving_20260909/measurements](<experiments/dflash_multilora_serving_20260909/measurements>) — 9 local files: `full_mapped_c12.json`, `full_mapped_c6.json`, `full_native_c12.json`, `full_native_c6.json`, `gate_ar_c6.json`, `gate_mapped_c12.json`, `gate_mapped_c6.json`, `gate_native_c12.json`; 1 additional files in this collection.
- [experiments/dflash_multilora_serving_20260909/results](<experiments/dflash_multilora_serving_20260909/results>) — 7 local files: `acceptance_survival.csv`, `agreement.json`, `metrics.csv`, `per_domain_latencies.csv`, `remote_artifact_verification.json`, `resource_audit.json`, `summary.json`.
- [experiments/dflash_multilora_serving_20260909/setup](<experiments/dflash_multilora_serving_20260909/setup>) — 29 local files: `bank_provenance.json`, `full_mapped_c12-30134.log`, `full_mapped_c12_server.log`, `full_mapped_c6-30132.log`, `full_mapped_c6_server.log`, `full_native_c12-30133.log`, `full_native_c12_server.log`, `full_native_c6-30131.log`; 21 additional files in this collection.
- [experiments/dflash_multilora_serving_20260909/validation](<experiments/dflash_multilora_serving_20260909/validation>) — 8 local files: `cold_mapped_c12_attempt0.json`, `cold_mapped_c6_attempt0.json`, `cold_native_c12_attempt0.json`, `cold_native_c6_attempt0.json`, `full_completion_audit.json`, `kernel_check.json`, `kernel_reference_setup.json`, `scale_gate.json`.
- [experiments/dflash_multilora_serving_20260909/upstream](<experiments/dflash_multilora_serving_20260909/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_nanocoder_20260909

Location: [experiments/dflash_nanocoder_20260909](<experiments/dflash_nanocoder_20260909>).

Study guide: [experiments/dflash_nanocoder_20260909/README.md](<experiments/dflash_nanocoder_20260909/README.md>) — NanoCoder fusion-only experiment.

**Code and scripts**

- [experiments/dflash_nanocoder_20260909](<experiments/dflash_nanocoder_20260909>): `audit_gate.py`, `audit_resources.py`, `capture.py`, `capture_causality.py`, `check.py`, `collect.py`, `common.py`, `compatibility.py`, `control.py`, `controller.py`, `download_data.py`, `evaluate_variants.py`, `fetch.py`, `generate.py`, `launch.py`, `merge_ar.py`, `model.py`, `pipeline.py`, `prepare_data.py`, `probe.py`, `report.py`, `reuse_gate.py`, `runtime.py`, `train.py`, `validate_collection.py`.
- [experiments/dflash_nanocoder_20260909/dataset](<experiments/dflash_nanocoder_20260909/dataset>): `create_dataset.py`.
- [experiments/dflash_nanocoder_20260909/setup](<experiments/dflash_nanocoder_20260909/setup>): `full_ar_0.sh`, `full_ar_1.sh`, `full_capture_0.sh`, `full_capture_1.sh`, `full_capture_2.sh`, `full_capture_3.sh`, `full_generate_0.sh`, `full_generate_1.sh`, `full_generate_2.sh`, `full_generate_3.sh`, `full_mapped.sh`, `full_native.sh`, `full_train.sh`, `gate_ar.sh`, `gate_fit.sh`, `gate_native.sh`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_20260909](<experiments/dflash_nanocoder_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_nanocoder_20260909/adapter](<experiments/dflash_nanocoder_20260909/adapter>) — 6 local files: `README.md`, `adapter_config.json`, `adapter_model.safetensors`, `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`.
- [experiments/dflash_nanocoder_20260909/dataset](<experiments/dflash_nanocoder_20260909/dataset>) — 4 local files: `README.md`, `dataset_infos.json`, `data/test-00000-of-00001.parquet`, `data/train-00000-of-00001.parquet`.
- [experiments/dflash_nanocoder_20260909/measurements](<experiments/dflash_nanocoder_20260909/measurements>) — 8 local files: `full_ar/ar.json`, `full_ar/ar_part0.json`, `full_ar/ar_part1.json`, `full_fusion_r56/mapped.json`, `full_native/native.json`, `gate_ar/ar.json`, `gate_fusion_r56/mapped.json`, `gate_native/native.json`.
- [experiments/dflash_nanocoder_20260909/modules](<experiments/dflash_nanocoder_20260909/modules>) — 2 local files: `full/fusion_r56/final.pt`, `full/fusion_r56/summary.json`.
- [experiments/dflash_nanocoder_20260909/results](<experiments/dflash_nanocoder_20260909/results>) — 6 local files: `acceptance_distribution.csv`, `acceptance_survival.csv`, `deployment_gate.json`, `exact_agreement.json`, `resource_audit.json`, `summary.json`.
- [experiments/dflash_nanocoder_20260909/rollouts](<experiments/dflash_nanocoder_20260909/rollouts>) — 129 local files: `check_native/00000.json`, `full/00000.json`, `full/00032.json`, `full/00064.json`, `full/00096.json`, `full/00128.json`, `full/00160.json`, `full/00192.json`; 121 additional files in this collection.
- [experiments/dflash_nanocoder_20260909/setup](<experiments/dflash_nanocoder_20260909/setup>) — 25 local files: `adapter_manifest.json`, `causal_index.json`, `collect.log`, `data_contract.json`, `dataset_api.json`, `dataset_manifest.json`, `eval.json`, `full_ar_0-30253.log`; 17 additional files in this collection.
- [experiments/dflash_nanocoder_20260909/validation](<experiments/dflash_nanocoder_20260909/validation>) — 13 local files: `ar_probe.json`, `capture_causality.json`, `check_r3_fusion_r56.json`, `collection_full.json`, `compatibility.json`, `generation_full_0.json`, `generation_full_1.json`, `generation_full_2.json`; 5 additional files in this collection.

### dflash_nanocoder_dense_20260909

Location: [experiments/dflash_nanocoder_dense_20260909](<experiments/dflash_nanocoder_dense_20260909>).

Study guide: [experiments/dflash_nanocoder_dense_20260909/README.md](<experiments/dflash_nanocoder_dense_20260909/README.md>) — NanoCoder dense supervision.

**Code and scripts**

- [experiments/dflash_nanocoder_dense_20260909](<experiments/dflash_nanocoder_dense_20260909>): `analyze_probe.py`, `audit_resources.py`, `benchmark_chunks.py`, `collect.py`, `common.py`, `compare_probes.py`, `control.py`, `controller.py`, `coverage_manifest.py`, `dense.py`, `evaluate_variants.py`, `fetch.py`, `gate.py`, `gate_fp32.py`, `launch.py`, `model.py`, `probe.py`, `probe_model.py`, `report.py`, `run.py`, `runtime.py`, `train.py`.
- [experiments/dflash_nanocoder_dense_20260909/setup](<experiments/dflash_nanocoder_dense_20260909/setup>): `chunk_timing.sh`, `eval_dense.sh`, `eval_native.sh`, `eval_sparse.sh`, `gate.sh`, `gate_bf16.py`, `gate_fp32.sh`, `gate_train.sh`, `probe_dense.sh`, `train_dense.sh`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_dense_20260909](<experiments/dflash_nanocoder_dense_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_nanocoder_dense_20260909/measurements](<experiments/dflash_nanocoder_dense_20260909/measurements>) — 3 local files: `dense_fusion_r56/mapped.json`, `matched_native/native.json`, `sparse_fusion_r56/mapped.json`.
- [experiments/dflash_nanocoder_dense_20260909/modules](<experiments/dflash_nanocoder_dense_20260909/modules>) — 3 local files: `dense/fusion_r56/final.pt`, `dense/fusion_r56/summary.json`, `gate/fusion_r56/summary.json`.
- [experiments/dflash_nanocoder_dense_20260909/results](<experiments/dflash_nanocoder_dense_20260909/results>) — 10 local files: `acceptance_survival.csv`, `analysis_dense.json`, `coverage.csv`, `coverage.json`, `exact_agreement.json`, `paired_probe.json`, `persistence_audit.json`, `probe_dense.json`; 2 additional files in this collection.
- [experiments/dflash_nanocoder_dense_20260909/setup](<experiments/dflash_nanocoder_dense_20260909/setup>) — 17 local files: `chunk_timing-30365.log`, `collect.log`, `controller.log`, `design.json`, `eval.json`, `eval_dense-30420.log`, `eval_native-30424.log`, `eval_sparse-30422.log`; 9 additional files in this collection.
- [experiments/dflash_nanocoder_dense_20260909/validation](<experiments/dflash_nanocoder_dense_20260909/validation>) — 4 local files: `chunk_timing.json`, `fp32.json`, `gate.json`, `scale_authorized.json`.

### dflash_nanocoder_direct_20260910

Location: [experiments/dflash_nanocoder_direct_20260910](<experiments/dflash_nanocoder_direct_20260910>).

Study guide: [experiments/dflash_nanocoder_direct_20260910/README.md](<experiments/dflash_nanocoder_direct_20260910/README.md>) — NanoCoder direct-objective study.

**Code and scripts**

- [experiments/dflash_nanocoder_direct_20260910](<experiments/dflash_nanocoder_direct_20260910>): `audit_data.py`, `audit_ready.py`, `capture.py`, `capture_runtime.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `fetch.py`, `finalize_remote.py`, `gate.py`, `interface_runtime.py`, `launch.py`, `model.py`, `plot.py`, `prepare_controls.py`, `prepare_remote.py`, `queue_remaining.py`, `report.py`, `resources.py`, `resume_remaining.py`, `runtime.py`, `stages.py`, `start_training.py`, `sync_support.py`, `tail.py`, `train.py`, `verify.py`, `watch.py`, `worker.py`.
- [experiments/dflash_nanocoder_direct_20260910/setup](<experiments/dflash_nanocoder_direct_20260910/setup>): `capture_batch_gate.sh`, `capture_gate.sh`, `deploy_gate_full.sh`, `deploy_gate_linear56.sh`, `deploy_gate_mlp56.sh`, `eval_0.sh`, `eval_1.sh`, `eval_2.sh`, `eval_3.sh`, `eval_reference_gate.sh`, `eval_retry_0.sh`, `eval_retry_1.sh`, `eval_retry_2.sh`, `eval_retry_3.sh`, `finalize_all.sh`, `finalize_cpu.sh`, `finalize_retry.sh`, `gradient_1.sh`, `gradient_2.sh`, `gradient_repeat.sh`, `objective_gate_full.sh`, `objective_gate_linear56.sh`, `objective_gate_mlp56.sh`, `runtime_presence_gate.sh`, `tail.sh`, `teacher_full_0.sh`, `teacher_full_1.sh`, `teacher_full_2.sh`, `teacher_full_3.sh`, `teacher_full_controls0.sh`, `train_batch_0.sh`, `train_batch_1.sh`, `train_full_ce.sh`, `train_full_ce_mse.sh`, `train_full_mse.sh`, `train_linear56_ce.sh`, `train_linear56_ce_mse.sh`, `train_linear56_mse.sh`, `train_mlp56_ce.sh`, `train_mlp56_ce_mse.sh`, `train_mlp56_mse.sh`, `train_resume_remaining.sh`, `update_gate_1.sh`, `update_gate_2.sh`.
- [experiments/dflash_nanocoder_direct_20260910/setup/runtime](<experiments/dflash_nanocoder_direct_20260910/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_direct_20260910](<experiments/dflash_nanocoder_direct_20260910>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_nanocoder_direct_20260910/measurements](<experiments/dflash_nanocoder_direct_20260910/measurements>) — 49 local files: `auf/mapped_part0.json`, `auf/mapped_part1.json`, `auf/mapped_part2.json`, `auf/mapped_part3.json`, `full_ce/mapped_part0.json`, `full_ce/mapped_part1.json`, `full_ce/mapped_part2.json`, `full_ce/mapped_part3.json`; 41 additional files in this collection.
- [experiments/dflash_nanocoder_direct_20260910/modules](<experiments/dflash_nanocoder_direct_20260910/modules>) — 9 local files: `full_ce/summary.json`, `full_ce_mse/summary.json`, `full_mse/summary.json`, `linear56_ce/summary.json`, `linear56_ce_mse/summary.json`, `linear56_mse/summary.json`, `mlp56_ce/summary.json`, `mlp56_ce_mse/summary.json`; 1 additional files in this collection.
- [experiments/dflash_nanocoder_direct_20260910/results](<experiments/dflash_nanocoder_direct_20260910/results>) — 9 local files: `COMPLETE.json`, `acceptance_survival.csv`, `data_inventory.json`, `direct_objectives.pdf`, `direct_objectives.png`, `exact_agreement.json`, `resources.json`, `summary.json`; 1 additional files in this collection.
- [experiments/dflash_nanocoder_direct_20260910/rollouts](<experiments/dflash_nanocoder_direct_20260910/rollouts>) — 1 local files: `full/18016.json`.
- [experiments/dflash_nanocoder_direct_20260910/setup](<experiments/dflash_nanocoder_direct_20260910/setup>) — 15 local files: `capture_gate.json`, `environment.json`, `eval.json`, `eval_gate.json`, `eval_order.json`, `execution_node.txt`, `gate_reference.json`, `jobs.json`; 7 additional files in this collection.
- [experiments/dflash_nanocoder_direct_20260910/validation](<experiments/dflash_nanocoder_direct_20260910/validation>) — 10 local files: `all_fits_complete.json`, `data.json`, `deployment.json`, `objective_full.json`, `objective_linear56.json`, `objective_mlp56.json`, `output_contract.json`, `ready.json`; 2 additional files in this collection.

### dflash_nanocoder_domain_20260910

Location: [experiments/dflash_nanocoder_domain_20260910](<experiments/dflash_nanocoder_domain_20260910>).

Study guide: [experiments/dflash_nanocoder_domain_20260910/README.md](<experiments/dflash_nanocoder_domain_20260910/README.md>) — NanoCoder domain-mixture and drafter-LoRA comparison.

**Code and scripts**

- [experiments/dflash_nanocoder_domain_20260910](<experiments/dflash_nanocoder_domain_20260910>): `architecture_gate.py`, `audit_collection.py`, `audit_features.py`, `capture.py`, `capture_gate.py`, `check_training.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `dense.py`, `evaluate.py`, `export_prior.py`, `fetch.py`, `gate_helpers.py`, `generate.py`, `generation_gate.py`, `launch.py`, `model.py`, `objectives.py`, `prepare_control.py`, `prepare_data.py`, `prepare_references.py`, `queue_remaining.py`, `release_full.py`, `report.py`, `run_eval.py`, `runtime.py`, `sync_support.py`, `train.py`.
- [experiments/dflash_nanocoder_domain_20260910/setup](<experiments/dflash_nanocoder_domain_20260910/setup>): `audit_features.sh`, `audit_rollouts.sh`, `capture_full_0.sh`, `capture_full_1.sh`, `capture_full_2.sh`, `capture_full_3.sh`, `control_architecture_gate.sh`, `generate_full_0.sh`, `generate_full_1.sh`, `generate_full_2.sh`, `generate_full_3.sh`, `generation_capture_release.sh`, `mixture_generation_gate.sh`, `release_full.sh`, `standalone_eval_0.sh`, `standalone_eval_1.sh`, `standalone_eval_2.sh`, `standalone_eval_3.sh`, `standalone_finalize.sh`, `standalone_gate.sh`, `train_control_body.sh`, `train_control_fusion.sh`, `train_mixture_draft_r32.sh`, `train_mixture_fusion_r56.sh`.
- [experiments/dflash_nanocoder_domain_20260910/source](<experiments/dflash_nanocoder_domain_20260910/source>): `convert_to_alpaca.py`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_domain_20260910](<experiments/dflash_nanocoder_domain_20260910>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_nanocoder_domain_20260910/setup](<experiments/dflash_nanocoder_domain_20260910/setup>) — 11 local files: `control_eval.json`, `control_train.json`, `data_contract.json`, `data_release.json`, `execution_node.txt`, `generation_gate.json`, `jobs.json`, `mixture_eval.json`; 3 additional files in this collection.
- [experiments/dflash_nanocoder_domain_20260910/source](<experiments/dflash_nanocoder_domain_20260910/source>) — 2 local files: `README.md`, `code_instructions_120k.json`.
- [experiments/dflash_nanocoder_domain_20260910/validation](<experiments/dflash_nanocoder_domain_20260910/validation>) — 4 local files: `candidate_counts.json`, `data_release.json`, `manual_examples.json`, `source_example.json`.
- [experiments/dflash_nanocoder_domain_20260910/__pycache__](<experiments/dflash_nanocoder_domain_20260910/__pycache__>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_nanocoder_objectives_20260909

Location: [experiments/dflash_nanocoder_objectives_20260909](<experiments/dflash_nanocoder_objectives_20260909>).

**Code and scripts**

- [experiments/dflash_nanocoder_objectives_20260909](<experiments/dflash_nanocoder_objectives_20260909>): `agreement.py`, `analyze_probe.py`, `audit_followup.py`, `collect.py`, `common.py`, `compare_uniform.py`, `control.py`, `controller.py`, `dense.py`, `evaluate_variants.py`, `fetch.py`, `finalize_followup.py`, `finish_standalone.py`, `gate.py`, `handover_eval.py`, `launch.py`, `merge_parts.py`, `migrate_auf.py`, `model.py`, `objectives.py`, `probe.py`, `probe_model.py`, `queue_training.py`, `report.py`, `runtime.py`, `stages.py`, `start_migrated.py`, `train.py`.
- [experiments/dflash_nanocoder_objectives_20260909/setup](<experiments/dflash_nanocoder_objectives_20260909/setup>): `eval_0.sh`, `eval_1.sh`, `eval_2.sh`, `eval_3.sh`, `eval_gate.sh`, `eval_gate_v2.sh`, `eval_n4_0.sh`, `eval_n4_1.sh`, `eval_n4_2.sh`, `eval_n4_3.sh`, `objective_gate.sh`, `objective_gate_v2.sh`, `probe_auf.sh`, `probe_decay7.sh`, `train_auf.sh`, `train_auf_node07.sh`, `train_check_auf.sh`, `train_check_decay7.sh`, `train_decay7.sh`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_objectives_20260909](<experiments/dflash_nanocoder_objectives_20260909>) — 1 local files: `FILES.txt`.
- [experiments/dflash_nanocoder_objectives_20260909/measurements](<experiments/dflash_nanocoder_objectives_20260909/measurements>) — 25 local files: `auf_fusion_r56/mapped.json`, `auf_fusion_r56/mapped_part0.json`, `auf_fusion_r56/mapped_part1.json`, `auf_fusion_r56/mapped_part2.json`, `auf_fusion_r56/mapped_part3.json`, `decay7_fusion_r56/mapped.json`, `decay7_fusion_r56/mapped_part0.json`, `decay7_fusion_r56/mapped_part1.json`; 17 additional files in this collection.
- [experiments/dflash_nanocoder_objectives_20260909/modules](<experiments/dflash_nanocoder_objectives_20260909/modules>) — 17 local files: `auf/fusion_r56/final.pt`, `auf/fusion_r56/progress.json`, `auf/fusion_r56/resume.pt`, `auf/fusion_r56/summary.json`, `check_auf/fusion_r56/final.pt`, `check_auf/fusion_r56/progress.json`, `check_auf/fusion_r56/summary.json`, `check_decay7/fusion_r56/final.pt`; 9 additional files in this collection.
- [experiments/dflash_nanocoder_objectives_20260909/results](<experiments/dflash_nanocoder_objectives_20260909/results>) — 11 local files: `acceptance_survival.csv`, `all_resources.json`, `analysis_auf.json`, `analysis_decay7.json`, `exact_agreement.json`, `final_backup.json`, `paired_uniform.json`, `probe_auf.json`; 3 additional files in this collection.
- [experiments/dflash_nanocoder_objectives_20260909/setup](<experiments/dflash_nanocoder_objectives_20260909/setup>) — 36 local files: `analysis_auf.log`, `analysis_decay7.log`, `ar_reference.json`, `eval.json`, `eval_execution.json`, `eval_gate-30484.log`, `eval_gate_v2-30494.log`, `eval_mirror_copy.txt`; 28 additional files in this collection.
- [experiments/dflash_nanocoder_objectives_20260909/validation](<experiments/dflash_nanocoder_objectives_20260909/validation>) — 12 local files: `ar_reference_provenance.json`, `eval_mirror_node07.json`, `exact_auf.json`, `exact_decay7.json`, `exact_native.json`, `exact_uniform.json`, `final_eval_release.json`, `gate.json`; 4 additional files in this collection.

### dflash_nanocoder_sampled_auf_20260911

Location: [experiments/dflash_nanocoder_sampled_auf_20260911](<experiments/dflash_nanocoder_sampled_auf_20260911>).

**Code and scripts**

- [experiments/dflash_nanocoder_sampled_auf_20260911](<experiments/dflash_nanocoder_sampled_auf_20260911>): `collect.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `gate.py`, `launch.py`, `model.py`, `objectives.py`, `prepare.py`, `queue_remaining.py`, `queue_run.py`, `resume.py`, `run_eval.py`, `runtime.py`, `sync_support.py`, `train.py`.
- [experiments/dflash_nanocoder_sampled_auf_20260911/setup](<experiments/dflash_nanocoder_sampled_auf_20260911/setup>): `collect.sh`, `collect_retry.sh`, `eval_0.sh`, `eval_1.sh`, `eval_2.sh`, `eval_3.sh`, `eval_retry_0.sh`, `eval_retry_1.sh`, `eval_retry_2.sh`, `eval_retry_3.sh`, `final_gate.sh`, `final_gate_retry.sh`, `gate.sh`, `prepare.sh`, `release_retry.sh`, `train.sh`, `train_retry.sh`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_sampled_auf_20260911](<experiments/dflash_nanocoder_sampled_auf_20260911>) — 1 local files: `FILES.txt`.
- [experiments/dflash_nanocoder_sampled_auf_20260911/results](<experiments/dflash_nanocoder_sampled_auf_20260911/results>) — 3 local files: `COMPLETE.json`, `report.md`, `summary.json`.
- [experiments/dflash_nanocoder_sampled_auf_20260911/setup](<experiments/dflash_nanocoder_sampled_auf_20260911/setup>) — 2 local files: `gate_ids.json`, `jobs.json`.

### dflash_nanocoder_scale_20260909

Location: [experiments/dflash_nanocoder_scale_20260909](<experiments/dflash_nanocoder_scale_20260909>).

Study guide: [experiments/dflash_nanocoder_scale_20260909/README.md](<experiments/dflash_nanocoder_scale_20260909/README.md>) — NanoCoder diagnosis and continued-training scaling.

**Code and scripts**

- [experiments/dflash_nanocoder_scale_20260909](<experiments/dflash_nanocoder_scale_20260909>): `analyze_probe.py`, `audit_resources.py`, `audit_rollouts.py`, `capture.py`, `capture_causality.py`, `check.py`, `collect.py`, `common.py`, `compare_prefix_features.py`, `control.py`, `controller.py`, `evaluate_variants.py`, `failure_examples.py`, `fetch.py`, `gate_pipeline.py`, `generate.py`, `import_gate.py`, `launch.py`, `long_loss_gate.py`, `model.py`, `pipeline.py`, `plot_results.py`, `prepare_data.py`, `prepare_remote.py`, `probe.py`, `probe_model.py`, `report.py`, `runtime.py`, `stream_persist.py`, `train.py`, `validate_collection.py`.
- [experiments/dflash_nanocoder_scale_20260909/setup](<experiments/dflash_nanocoder_scale_20260909/setup>): `capture_0.sh`, `capture_1.sh`, `capture_2.sh`, `eval_control.sh`, `eval_initial.sh`, `eval_long.sh`, `eval_native.sh`, `eval_scale.sh`, `gate_long.sh`, `gate_long_training.sh`, `gate_probe.sh`, `generate_0.sh`, `generate_1.sh`, `generate_2.sh`, `generate_3.sh`, `generate_3_part_0.sh`, `generate_3_part_1.sh`, `generate_3_part_2.sh`, `generate_initial_workers.py`, `generate_partitioned_bulk.py`, `probe_original_full.sh`, `probe_scaled.sh`, `train_control.sh`, `train_long.sh`, `train_scale.sh`, `validate_collection.sh`.

**Artifacts and supporting files**

- [experiments/dflash_nanocoder_scale_20260909](<experiments/dflash_nanocoder_scale_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_nanocoder_scale_20260909/measurements](<experiments/dflash_nanocoder_scale_20260909/measurements>) — 5 local files: `control_fusion_r56/mapped.json`, `initial_fusion_r56/mapped.json`, `long_fusion_r56/mapped.json`, `matched_native/native.json`, `scale_fusion_r56/mapped.json`.
- [experiments/dflash_nanocoder_scale_20260909/modules](<experiments/dflash_nanocoder_scale_20260909/modules>) — 7 local files: `control/fusion_r56/final.pt`, `control/fusion_r56/summary.json`, `gate_train/fusion_r56/summary.json`, `long/fusion_r56/final.pt`, `long/fusion_r56/summary.json`, `scale/fusion_r56/final.pt`, `scale/fusion_r56/summary.json`.
- [experiments/dflash_nanocoder_scale_20260909/results](<experiments/dflash_nanocoder_scale_20260909/results>) — 16 local files: `analysis_control.json`, `analysis_long.json`, `analysis_original.json`, `analysis_scale.json`, `exact_agreement.json`, `first_failure_examples.json`, `persistence_audit.json`, `probe_control.json`; 8 additional files in this collection.
- [experiments/dflash_nanocoder_scale_20260909/rollouts](<experiments/dflash_nanocoder_scale_20260909/rollouts>) — 565 local files: `expanded/00000.json`, `expanded/00032.json`, `expanded/00064.json`, `expanded/00096.json`, `expanded/00128.json`, `expanded/00160.json`, `expanded/00192.json`, `expanded/00224.json`; 557 additional files in this collection.
- [experiments/dflash_nanocoder_scale_20260909/setup](<experiments/dflash_nanocoder_scale_20260909/setup>) — 35 local files: `capture_0-30298.log`, `capture_1-30299.log`, `capture_2-30300.log`, `causal_index.json`, `collect.log`, `data_contract.json`, `eval.json`, `eval_control-30334.log`; 27 additional files in this collection.
- [experiments/dflash_nanocoder_scale_20260909/validation](<experiments/dflash_nanocoder_scale_20260909/validation>) — 18 local files: `capture_causality.json`, `collection_expanded.json`, `full_rollout_manual_audit.json`, `generation_expanded_0.json`, `generation_expanded_1.json`, `generation_expanded_2.json`, `generation_expanded_3_0.json`, `generation_expanded_3_1.json`; 10 additional files in this collection.

### dflash_peak_deployment_20260912

Location: [experiments/dflash_peak_deployment_20260912](<experiments/dflash_peak_deployment_20260912>).

Study guide: [experiments/dflash_peak_deployment_20260912/README.md](<experiments/dflash_peak_deployment_20260912/README.md>) — Point4 — peak-profile vLLM serving, five-W AUF only.

**Code and scripts**

- [experiments/dflash_peak_deployment_20260912](<experiments/dflash_peak_deployment_20260912>): `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `collect.py`, `contract.py`, `counters.py`, `fusion_kernel.py`, `launch_clients.py`, `launch_jobs.py`, `prepare_requests.py`, `prepare_router_data.py`, `report.py`, `router.py`, `run.sh`, `server.py`, `snapshot_runtime.py`, `sync.py`, `train_router.py`, `train_router.sh`, `validate_router.py`.
- [experiments/dflash_peak_deployment_20260912/setup/runtime](<experiments/dflash_peak_deployment_20260912/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_peak_deployment_20260912](<experiments/dflash_peak_deployment_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_peak_deployment_20260912/data](<experiments/dflash_peak_deployment_20260912/data>) — 1 local files: `train.json`.
- [experiments/dflash_peak_deployment_20260912/measurements](<experiments/dflash_peak_deployment_20260912/measurements>) — 42 local files: `peak_clients_trial0_full_oracle_ar_c1.json`, `peak_clients_trial0_full_oracle_ar_c16.json`, `peak_clients_trial0_full_oracle_ar_c32.json`, `peak_clients_trial0_full_oracle_ar_c4.json`, `peak_clients_trial0_full_oracle_ar_c8.json`, `peak_clients_trial0_full_oracle_mapped_c1.json`, `peak_clients_trial0_full_oracle_mapped_c16.json`, `peak_clients_trial0_full_oracle_mapped_c32.json`; 34 additional files in this collection.
- [experiments/dflash_peak_deployment_20260912/modules](<experiments/dflash_peak_deployment_20260912/modules>) — 3 local files: `router.npz`, `sklearn.joblib`, `vocabulary.json`.
- [experiments/dflash_peak_deployment_20260912/results](<experiments/dflash_peak_deployment_20260912/results>) — 4 local files: `router.json`, `table.csv`, `table.json`, `workload.json`.
- [experiments/dflash_peak_deployment_20260912/setup](<experiments/dflash_peak_deployment_20260912/setup>) — 14 local files: `client_jobs.json`, `clients_code.tar.gz`, `code.tar.gz`, `eval.json`, `jobs.json`, `jobs_before_router_ready.json`, `original_oracle.json`, `requests_learned_trial0.json`; 6 additional files in this collection.
- [experiments/dflash_peak_deployment_20260912/validation](<experiments/dflash_peak_deployment_20260912/validation>) — 171 local files: `ar_c1_prefill_diagnosis.json`, `ar_c1_retry_diagnosis.json`, `client_release.json`, `client_release_remaining.json`, `data.json`, `jit_failure_diagnosis.json`, `kernel_check_learned_mapped.json`, `kernel_check_oracle_mapped.json`; 163 additional files in this collection.
- [experiments/dflash_peak_deployment_20260912/__pycache__](<experiments/dflash_peak_deployment_20260912/__pycache__>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_performance_20260912

Location: [experiments/dflash_performance_20260912](<experiments/dflash_performance_20260912>).

Study guide: [experiments/dflash_performance_20260912/README.md](<experiments/dflash_performance_20260912/README.md>) — Optimized inference comparison.

**Code and scripts**

- [experiments/dflash_performance_20260912](<experiments/dflash_performance_20260912>): `audit_results.py`, `audit_worker.py`, `benchmark.py`, `collect.py`, `diagnose.py`, `environment_snapshot.py`, `launch_followups.py`, `launch_jobs.py`, `monitor.py`, `report.py`, `run.sh`.

**Artifacts and supporting files**

- [experiments/dflash_performance_20260912](<experiments/dflash_performance_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_performance_20260912/measurements](<experiments/dflash_performance_20260912/measurements>) — 32 local files: `kicad_optimized_audit_gate/ar.json`, `kicad_optimized_audit_gate/native.json`, `kicad_optimized_audit_gate_attempt_1789220850087878957/native.json`, `kicad_optimized_audit_gate_no_worker_audit/native.json`, `kicad_optimized_full/ar_part0.json`, `kicad_optimized_full/ar_part1.json`, `kicad_optimized_full/ar_part2.json`, `kicad_optimized_full/ar_part3.json`; 24 additional files in this collection.
- [experiments/dflash_performance_20260912/results](<experiments/dflash_performance_20260912/results>) — 2 local files: `summary.json`, `table.csv`.
- [experiments/dflash_performance_20260912/setup](<experiments/dflash_performance_20260912/setup>) — 5 local files: `environment.json`, `followups.json`, `jobs.json`, `monitor.log`, `monitor.pid`.
- [experiments/dflash_performance_20260912/validation](<experiments/dflash_performance_20260912/validation>) — 13 local files: `divergence_report.json`, `kicad_approved.json`, `kicad_ar_optimized_verifier.jsonl`, `kicad_native_optimized_verifier.jsonl`, `kicad_optimized_verifier.jsonl`, `math_approved.json`, `math_ar_optimized_verifier.jsonl`, `math_native_optimized_verifier.jsonl`; 5 additional files in this collection.
- [experiments/dflash_performance_20260912/__pycache__](<experiments/dflash_performance_20260912/__pycache__>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_phase2_20260913

Location: [experiments/dflash_phase2_20260913](<experiments/dflash_phase2_20260913>).

Study guide: [experiments/dflash_phase2_20260913/README.md](<experiments/dflash_phase2_20260913/README.md>) — Phase 2 — section 6 implementation.

**Code and scripts**

- [experiments/dflash_phase2_20260913](<experiments/dflash_phase2_20260913>): `adopt_cache.py`, `assets.py`, `bundle.py`, `capture.py`, `collect.py`, `common.py`, `counters.py`, `data.py`, `evaluate.py`, `finalize_t2.py`, `generate_t2.py`, `interfaces.py`, `plan.py`, `prepare.py`, `probes.py`, `readiness.py`, `report.py`, `run.py`, `runtime.py`, `scheduler.py`, `serve.py`, `serve_export.py`, `serve_server.py`, `t2_generation_job.sh`, `train.py`, `vllm_runtime.py`, `worker.py`.
- [experiments/dflash_phase2_20260913/audit_cross_size_20260914](<experiments/dflash_phase2_20260913/audit_cross_size_20260914>): `check_math.py`.
- [experiments/dflash_phase2_20260913/launch_state](<experiments/dflash_phase2_20260913/launch_state>): `collect_live.py`, `driver.py`, `renew_allocations.py`, `report_all.py`, `serve_authorized.py`, `stage_runner.py`.
- [experiments/dflash_phase2_20260913/mechanism_extra](<experiments/dflash_phase2_20260913/mechanism_extra>): `residuals.py`.
- [experiments/dflash_phase2_20260913/runtime_audit](<experiments/dflash_phase2_20260913/runtime_audit>): `export_check.py`.
- [experiments/dflash_phase2_20260913/scripts](<experiments/dflash_phase2_20260913/scripts>): `T1_ar_chat.sh`, `T1_ar_code.sh`, `T1_ar_gsm.sh`, `T1_ar_math.sh`, `T1_ba128_auf_n4096_a32.sh`, `T1_ba128_auf_n4096_a32_code.sh`, `T1_ba128_auf_n4096_a32_math.sh`, `T1_ba128_decay7_n4096_a32.sh`, `T1_ba128_decay7_n4096_a32_code.sh`, `T1_ba128_decay7_n4096_a32_math.sh`, `T1_ba28_auf_n4096_a32.sh`, `T1_ba28_auf_n4096_a32_code.sh`, `T1_ba28_auf_n4096_a32_math.sh`, `T1_ba28_decay7_n4096_a32.sh`, `T1_ba28_decay7_n4096_a32_code.sh`, `T1_ba28_decay7_n4096_a32_math.sh`, `T1_ba56_auf_n4096_a32.sh`, `T1_ba56_auf_n4096_a32_code.sh`, `T1_ba56_auf_n4096_a32_math.sh`, `T1_ba56_decay7_n4096_a32.sh`, `T1_ba56_decay7_n4096_a32_code.sh`, `T1_ba56_decay7_n4096_a32_math.sh`, `T1_body128_auf_n4096_a32.sh`, `T1_body128_auf_n4096_a32_chat.sh`, `T1_body128_auf_n4096_a32_code.sh`, `T1_body128_auf_n4096_a32_gsm.sh`, `T1_body128_auf_n4096_a32_math.sh`, `T1_body128_decay7_n4096_a32.sh`, `T1_body128_decay7_n4096_a32_chat.sh`, `T1_body128_decay7_n4096_a32_code.sh`, `T1_body128_decay7_n4096_a32_gsm.sh`, `T1_body128_decay7_n4096_a32_math.sh`, `T1_capture.sh`, `T1_capture_scaling.sh`, `T1_fivew_auf_n12288_a32.sh`, `T1_fivew_auf_n12288_a32_code.sh`, `T1_fivew_auf_n12288_a32_math.sh`, `T1_fivew_auf_n16384_a32.sh`, `T1_fivew_auf_n16384_a32_code.sh`, `T1_fivew_auf_n16384_a32_math.sh`, `T1_fivew_auf_n4096_a128.sh`, `T1_fivew_auf_n4096_a128_code.sh`, `T1_fivew_auf_n4096_a128_math.sh`, `T1_fivew_auf_n4096_a24.sh`, `T1_fivew_auf_n4096_a24_code.sh`, `T1_fivew_auf_n4096_a24_math.sh`, `T1_fivew_auf_n4096_a32.sh`, `T1_fivew_auf_n4096_a32_chat.sh`, `T1_fivew_auf_n4096_a32_code.sh`, `T1_fivew_auf_n4096_a32_gsm.sh`, `T1_fivew_auf_n4096_a32_math.sh`, `T1_fivew_auf_n4096_a64.sh`, `T1_fivew_auf_n4096_a64_code.sh`, `T1_fivew_auf_n4096_a64_math.sh`, `T1_fivew_auf_n4096_a8.sh`, `T1_fivew_auf_n4096_a8_code.sh`, `T1_fivew_auf_n4096_a8_math.sh`, `T1_fivew_auf_n8192_a32.sh`, `T1_fivew_auf_n8192_a32_code.sh`, `T1_fivew_auf_n8192_a32_math.sh`, `T1_fivew_decay7_n4096_a32.sh`, `T1_fivew_decay7_n4096_a32_chat.sh`, `T1_fivew_decay7_n4096_a32_code.sh`, `T1_fivew_decay7_n4096_a32_gsm.sh`, `T1_fivew_decay7_n4096_a32_math.sh`, `T1_fivew_mse_n4096_a32.sh`, `T1_fivew_mse_n4096_a32_chat.sh`, `T1_fivew_mse_n4096_a32_code.sh`, `T1_fivew_mse_n4096_a32_gsm.sh`, `T1_fivew_mse_n4096_a32_math.sh`, `T1_fusion_auf_n4096_a32.sh`, `T1_fusion_auf_n4096_a32_code.sh`, `T1_fusion_auf_n4096_a32_math.sh`, `T1_fusion_decay7_n4096_a32.sh`, `T1_fusion_decay7_n4096_a32_code.sh`, `T1_fusion_decay7_n4096_a32_math.sh`, `T1_geometry.sh`, `T1_initial_chat.sh`, `T1_initial_code.sh`, `T1_initial_gsm.sh`, `T1_initial_math.sh`, `T1_joint_auf_n4096_a32.sh`, `T1_joint_auf_n4096_a32_code.sh`, `T1_joint_auf_n4096_a32_math.sh`, `T1_joint_decay7_n4096_a32.sh`, `T1_joint_decay7_n4096_a32_code.sh`, `T1_joint_decay7_n4096_a32_math.sh`, `T1_native_chat.sh`, `T1_native_code.sh`, `T1_native_gsm.sh`, `T1_native_math.sh`, `T1_probe_delta1.sh`, `T1_probe_delta128.sh`, `T1_probe_delta128_math.sh`, `T1_probe_delta1_math.sh`, `T1_probe_delta2.sh`, `T1_probe_delta2_math.sh`, `T1_probe_delta32.sh`, `T1_probe_delta32_math.sh`, `T1_probe_fusion_remove.sh`, `T1_probe_fusion_remove_math.sh`, `T1_probe_hook_control.sh`, `T1_probe_hook_control_math.sh`, `T1_probe_perpendicular.sh`, `T1_probe_perpendicular_math.sh`, `T1_probe_radial.sh`, `T1_probe_radial_math.sh`, `T1_probe_random_remove.sh`, `T1_probe_random_remove_math.sh`, `T1_probe_restore0.sh`, `T1_probe_restore0_math.sh`, `T1_probe_restore1.sh`, `T1_probe_restore1_math.sh`, `T1_probe_restore2.sh`, `T1_probe_restore2_math.sh`, `T1_probe_restore3.sh`, `T1_probe_restore3_math.sh`, `T1_probe_restore4.sh`, `T1_probe_restore4_math.sh`, `T1_serve_ar_c1.sh`, `T1_serve_ar_c16.sh`, `T1_serve_ar_c32.sh`, `T1_serve_ar_c4.sh`, `T1_serve_ar_c8.sh`, `T1_serve_export.sh`, `T1_serve_mapped_c1.sh`, `T1_serve_mapped_c16.sh`, `T1_serve_mapped_c32.sh`, `T1_serve_mapped_c4.sh`, `T1_serve_mapped_c8.sh`, `T1_serve_native_c1.sh`, `T1_serve_native_c16.sh`, `T1_serve_native_c32.sh`, `T1_serve_native_c4.sh`, `T1_serve_native_c8.sh`, `T2_ar_chat.sh`, `T2_ar_code.sh`, `T2_ar_gsm.sh`, `T2_ar_math.sh`, `T2_body128_auf_n4096_a32.sh`, `T2_body128_auf_n4096_a32_chat.sh`, `T2_body128_auf_n4096_a32_code.sh`, `T2_body128_auf_n4096_a32_gsm.sh`, `T2_body128_auf_n4096_a32_math.sh`, `T2_body128_decay7_n4096_a32.sh`, `T2_body128_decay7_n4096_a32_chat.sh`, `T2_body128_decay7_n4096_a32_code.sh`, `T2_body128_decay7_n4096_a32_gsm.sh`, `T2_body128_decay7_n4096_a32_math.sh`, `T2_capture.sh`, `T2_fivew_auf_n4096_a32.sh`, `T2_fivew_auf_n4096_a32_chat.sh`, `T2_fivew_auf_n4096_a32_code.sh`, `T2_fivew_auf_n4096_a32_gsm.sh`, `T2_fivew_auf_n4096_a32_math.sh`, `T2_fivew_decay7_n4096_a32.sh`, `T2_fivew_decay7_n4096_a32_chat.sh`, `T2_fivew_decay7_n4096_a32_code.sh`, `T2_fivew_decay7_n4096_a32_gsm.sh`, `T2_fivew_decay7_n4096_a32_math.sh`, `T2_fivew_mse_n4096_a32.sh`, `T2_fivew_mse_n4096_a32_chat.sh`, `T2_fivew_mse_n4096_a32_code.sh`, `T2_fivew_mse_n4096_a32_gsm.sh`, `T2_fivew_mse_n4096_a32_math.sh`, `T2_initial_chat.sh`, `T2_initial_code.sh`, `T2_initial_gsm.sh`, `T2_initial_math.sh`, `T2_native_chat.sh`, `T2_native_code.sh`, `T2_native_gsm.sh`, `T2_native_math.sh`, `T3_ar_chat.sh`, `T3_ar_code.sh`, `T3_ar_gsm.sh`, `T3_ar_math.sh`, `T3_ba128_auf_n4096_a32.sh`, `T3_ba128_auf_n4096_a32_code.sh`, `T3_ba128_auf_n4096_a32_math.sh`, `T3_ba128_decay7_n4096_a32.sh`, `T3_ba128_decay7_n4096_a32_code.sh`, `T3_ba128_decay7_n4096_a32_math.sh`, `T3_ba28_auf_n4096_a32.sh`, `T3_ba28_auf_n4096_a32_code.sh`, `T3_ba28_auf_n4096_a32_math.sh`, `T3_ba28_decay7_n4096_a32.sh`, `T3_ba28_decay7_n4096_a32_code.sh`, `T3_ba28_decay7_n4096_a32_math.sh`, `T3_ba56_auf_n4096_a32.sh`, `T3_ba56_auf_n4096_a32_code.sh`, `T3_ba56_auf_n4096_a32_math.sh`, `T3_ba56_decay7_n4096_a32.sh`, `T3_ba56_decay7_n4096_a32_code.sh`, `T3_ba56_decay7_n4096_a32_math.sh`, `T3_body128_auf_n4096_a32.sh`, `T3_body128_auf_n4096_a32_chat.sh`, `T3_body128_auf_n4096_a32_code.sh`, `T3_body128_auf_n4096_a32_gsm.sh`, `T3_body128_auf_n4096_a32_math.sh`, `T3_body128_decay7_n4096_a32.sh`, `T3_body128_decay7_n4096_a32_chat.sh`, `T3_body128_decay7_n4096_a32_code.sh`, `T3_body128_decay7_n4096_a32_gsm.sh`, `T3_body128_decay7_n4096_a32_math.sh`, `T3_capture.sh`, `T3_fivew_auf_n4096_a32.sh`, `T3_fivew_auf_n4096_a32_chat.sh`, `T3_fivew_auf_n4096_a32_code.sh`, `T3_fivew_auf_n4096_a32_gsm.sh`, `T3_fivew_auf_n4096_a32_math.sh`, `T3_fivew_decay7_n4096_a32.sh`, `T3_fivew_decay7_n4096_a32_chat.sh`, `T3_fivew_decay7_n4096_a32_code.sh`, `T3_fivew_decay7_n4096_a32_gsm.sh`, `T3_fivew_decay7_n4096_a32_math.sh`, `T3_fivew_mse_n4096_a32.sh`, `T3_fivew_mse_n4096_a32_chat.sh`, `T3_fivew_mse_n4096_a32_code.sh`, `T3_fivew_mse_n4096_a32_gsm.sh`, `T3_fivew_mse_n4096_a32_math.sh`, `T3_fusion_auf_n4096_a32.sh`, `T3_fusion_auf_n4096_a32_code.sh`, `T3_fusion_auf_n4096_a32_math.sh`, `T3_fusion_decay7_n4096_a32.sh`, `T3_fusion_decay7_n4096_a32_code.sh`, `T3_fusion_decay7_n4096_a32_math.sh`, `T3_geometry.sh`, `T3_initial_chat.sh`, `T3_initial_code.sh`, `T3_initial_gsm.sh`, `T3_initial_math.sh`, `T3_joint_auf_n4096_a32.sh`, `T3_joint_auf_n4096_a32_code.sh`, `T3_joint_auf_n4096_a32_math.sh`, `T3_joint_decay7_n4096_a32.sh`, `T3_joint_decay7_n4096_a32_code.sh`, `T3_joint_decay7_n4096_a32_math.sh`, `T3_native_chat.sh`, `T3_native_code.sh`, `T3_native_gsm.sh`, `T3_native_math.sh`, `T3_probe_delta128.sh`, `T3_probe_delta128_math.sh`, `T3_probe_hook_control.sh`, `T3_probe_hook_control_math.sh`, `T3_probe_perpendicular.sh`, `T3_probe_perpendicular_math.sh`, `T3_probe_radial.sh`, `T3_probe_radial_math.sh`, `worker_node08.sbatch`, `worker_node09.sbatch`.
- [experiments/dflash_phase2_20260913/t1_eagle](<experiments/dflash_phase2_20260913/t1_eagle>): `audit.py`, `diagnose.py`, `evaluate.py`, `output_contract.py`, `serve.py`, `server.py`.
- [experiments/dflash_phase2_20260913/t1_priority](<experiments/dflash_phase2_20260913/t1_priority>): `driver.py`, `train.py`.
- [experiments/dflash_phase2_20260913/t1_sweep](<experiments/dflash_phase2_20260913/t1_sweep>): `driver.before_fit_priority.py`, `driver.py`, `prepare_driver.py`, `prepare_mse.py`, `recipe_review.py`, `report.py`, `train.py`.
- [experiments/dflash_phase2_20260913/t4](<experiments/dflash_phase2_20260913/t4>): `audit_data.py`, `body_control.py`, `capture.py`, `check_evidence.py`, `collect.py`, `evaluate.py`, `full_pipeline.sh`, `generation.py`, `launch.py`, `paths.py`, `stage.py`, `summarize.py`, `train.py`, `vllm_preflight.sh`.
- [experiments/dflash_phase2_20260913/tests](<experiments/dflash_phase2_20260913/tests>): `test_contracts.py`.
- [experiments/dflash_phase2_20260913/validation_audit](<experiments/dflash_phase2_20260913/validation_audit>): `check_bridge.py`, `check_capture_contract.py`, `check_http_contract.py`, `collect_preflight.py`, `configure_preflight.py`, `diagnose_disagreements.py`, `inspect_contracts.py`, `inspect_shared.py`, `node08_weight_audit.py`, `node09_weight_audit.py`, `run_inference_matrix.py`, `run_probe_matrix.py`, `run_serving_matrix.py`, `run_train_matrix.py`, `stage_shared.py`.
- [experiments/dflash_phase2_20260913/validation_audit/shared](<experiments/dflash_phase2_20260913/validation_audit/shared>): `capture_runtime.py`, `family_benchmark.py`, `family_preflight.py`, `llama_pilot_data.py`, `pilot_data.py`, `prepare_benchmark.py`, `prepare_family_benchmark.py`, `vocab_support_audit.py`.
- [experiments/dflash_phase2_20260913/worker_bootstrap](<experiments/dflash_phase2_20260913/worker_bootstrap>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_phase2_20260913](<experiments/dflash_phase2_20260913>) — 1 local files: `README.md`.
- [experiments/dflash_phase2_20260913/audit_cross_size_20260914](<experiments/dflash_phase2_20260913/audit_cross_size_20260914>) — 2 local files: `README.md`, `math_check.json`.
- [experiments/dflash_phase2_20260913/configs](<experiments/dflash_phase2_20260913/configs>) — 4 local files: `T1.json`, `T2.json`, `T3.json`, `T4.json`.
- [experiments/dflash_phase2_20260913/data](<experiments/dflash_phase2_20260913/data>) — 26 local files: `workloads/llama/chat_confirmation.json`, `workloads/llama/chat_development.json`, `workloads/llama/chat_warmup.json`, `workloads/llama/code_confirmation.json`, `workloads/llama/code_development.json`, `workloads/llama/code_warmup.json`, `workloads/llama/gsm_confirmation.json`, `workloads/llama/gsm_development.json`; 18 additional files in this collection.
- [experiments/dflash_phase2_20260913/launch_state](<experiments/dflash_phase2_20260913/launch_state>) — 6 local files: `allocations.json`, `continuation_20260914.md`, `continuation_allocations.json`, `preflight_code_hashes.json`, `progress.md`, `scope.json`.
- [experiments/dflash_phase2_20260913/measurements](<experiments/dflash_phase2_20260913/measurements>) — 170 local files: `T1_ar_chat_part0.json`, `T1_ar_code_part0.json`, `T1_ar_gsm_part0.json`, `T1_ar_math_part0.json`, `T1_fivew_auf_n4096_a32_chat_part0.json`, `T1_fivew_auf_n4096_a32_code_part0.json`, `T1_fivew_auf_n4096_a32_gsm_part0.json`, `T1_fivew_auf_n4096_a32_math_part0.json`; 162 additional files in this collection.
- [experiments/dflash_phase2_20260913/results](<experiments/dflash_phase2_20260913/results>) — 347 local files: `T1_capture_initial4096.json`, `live_collection.json`, `recipe_review.md`, `standalone_all.json`, `standalone_all.md`, `t1_sweep.json`, `t1_sweep.md`, `table.json`; 339 additional files in this collection.
- [experiments/dflash_phase2_20260913/runs](<experiments/dflash_phase2_20260913/runs>) — 133 local files: `T1_ba128_auf_n4096_a32/progress.json`, `T1_ba128_auf_n4096_a32/summary.json`, `T1_ba128_decay7_n4096_a32/progress.json`, `T1_ba128_decay7_n4096_a32/summary.json`, `T1_ba28_auf_n4096_a32/progress.json`, `T1_ba28_auf_n4096_a32/summary.json`, `T1_ba28_decay7_n4096_a32/progress.json`, `T1_ba28_decay7_n4096_a32/summary.json`; 125 additional files in this collection.
- [experiments/dflash_phase2_20260913/setup](<experiments/dflash_phase2_20260913/setup>) — 10 local files: `T1_readiness.json`, `T2_generation_completion.json`, `T2_generation_job.json`, `T2_readiness.json`, `T3_readiness.json`, `T4_readiness.json`, `bundle_manifest.json`, `code_validation.json`; 2 additional files in this collection.
- [experiments/dflash_phase2_20260913/t1_eagle](<experiments/dflash_phase2_20260913/t1_eagle>) — 6 local files: `README.md`, `readiness.json`, `measurements/chat.json`, `measurements/code.json`, `measurements/gsm.json`, `measurements/math.json`.
- [experiments/dflash_phase2_20260913/t1_priority](<experiments/dflash_phase2_20260913/t1_priority>) — 2 local files: `README.md`, `scope.json`.
- [experiments/dflash_phase2_20260913/t1_sweep](<experiments/dflash_phase2_20260913/t1_sweep>) — 5 local files: `README.md`, `manifest.json`, `manifest_before_min32.json`, `manifest_before_three_loss_sizes.json`, `provenance.json`.
- [experiments/dflash_phase2_20260913/t4](<experiments/dflash_phase2_20260913/t4>) — 51 local files: `README.md`, `full_authorization.json`, `infrastructure.json`, `initializer_diagnosed.json`, `initializer_validation.json`, `job.json`, `planned_jobs.json`, `readiness.json`; 43 additional files in this collection.
- [experiments/dflash_phase2_20260913/validation_audit](<experiments/dflash_phase2_20260913/validation_audit>) — 126 local files: `README.md`, `T2_generation.jsonl`, `T2_generation_approved.json`, `accounting.txt`, `inspect_contracts.txt`, `inspect_shared.txt`, `jobs.json`, `node08_records.tar.gz`; 118 additional files in this collection.
- [experiments/dflash_phase2_20260913/cache](<experiments/dflash_phase2_20260913/cache>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_phase2_final_20260915

Location: [experiments/dflash_phase2_final_20260915](<experiments/dflash_phase2_final_20260915>).

Study guide: [experiments/dflash_phase2_final_20260915/README.md](<experiments/dflash_phase2_final_20260915/README.md>) — Final Phase 2 execution package.

**Code and scripts**

- [experiments/dflash_phase2_final_20260915](<experiments/dflash_phase2_final_20260915>): `audit.py`, `check_standalone.py`, `contract.py`, `data.py`, `export.py`, `fit.py`, `prepare.py`, `report.py`, `reuse.py`, `server.py`, `serving.py`, `standalone.py`, `t1_full.sh`, `t1_gate.sh`, `test_contract.py`.
- [experiments/dflash_phase2_final_20260915/analysis](<experiments/dflash_phase2_final_20260915/analysis>): `non_ar.py`.
- [experiments/dflash_phase2_final_20260915/artifacts/T1/scripts](<experiments/dflash_phase2_final_20260915/artifacts/T1/scripts>): `export.sh`, `serving-ar-small.sh`, `serving-ar.sh`, `serving-mapped-small.sh`, `serving-mapped.sh`, `serving-native-small.sh`, `serving-native.sh`, `standalone-ar-small.sh`, `standalone-ar.sh`, `standalone-mapped-small.sh`, `standalone-mapped.sh`, `standalone-native-small.sh`, `standalone-native.sh`.
- [experiments/dflash_phase2_final_20260915/artifacts/T2/scripts](<experiments/dflash_phase2_final_20260915/artifacts/T2/scripts>): `capture-small.sh`, `capture.sh`, `export.sh`, `fit-small.sh`, `fit.sh`, `generate-small.sh`, `generate.sh`, `serving-ar-small.sh`, `serving-ar.sh`, `serving-mapped-small.sh`, `serving-mapped.sh`, `serving-native-small.sh`, `serving-native.sh`, `standalone-ar-small.sh`, `standalone-ar.sh`, `standalone-mapped-small.sh`, `standalone-mapped.sh`, `standalone-native-small.sh`, `standalone-native.sh`.
- [experiments/dflash_phase2_final_20260915/artifacts/T3/scripts](<experiments/dflash_phase2_final_20260915/artifacts/T3/scripts>): `capture-small.sh`, `capture.sh`, `export.sh`, `fit-small.sh`, `fit.sh`, `generate-small.sh`, `generate.sh`, `serving-ar-small.sh`, `serving-ar.sh`, `serving-mapped-small.sh`, `serving-mapped.sh`, `standalone-ar-small.sh`, `standalone-ar.sh`, `standalone-mapped-small.sh`, `standalone-mapped.sh`.
- [experiments/dflash_phase2_final_20260915/artifacts/T4/scripts](<experiments/dflash_phase2_final_20260915/artifacts/T4/scripts>): `capture-small.sh`, `capture.sh`, `export.sh`, `fit-small.sh`, `fit.sh`, `generate-small.sh`, `generate.sh`, `serving-ar-small.sh`, `serving-ar.sh`, `serving-mapped-small.sh`, `serving-mapped.sh`, `serving-native-small.sh`, `serving-native.sh`, `standalone-ar-small.sh`, `standalone-ar.sh`, `standalone-mapped-small.sh`, `standalone-mapped.sh`, `standalone-native-small.sh`, `standalone-native.sh`.
- [experiments/dflash_phase2_final_20260915/bootstrap](<experiments/dflash_phase2_final_20260915/bootstrap>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_phase2_final_20260915](<experiments/dflash_phase2_final_20260915>) — 7 local files: `README.md`, `file_index.json`, `launch.json`, `manifest.json`, `parallel_launch.json`, `prompts.json`, `staging_note.md`.
- [experiments/dflash_phase2_final_20260915/artifacts](<experiments/dflash_phase2_final_20260915/artifacts>) — 81 local files: `T1/asset_audit.json`, `T1/non_ar_comparison.json`, `T1/stages.json`, `T1/preflight_serving/ar_math_c1.json`, `T1/preflight_serving/ar_math_c16.json`, `T1/preflight_serving/ar_math_c8.json`, `T1/preflight_serving/mapped_chat_c1.json`, `T1/preflight_serving/mapped_chat_c16.json`; 73 additional files in this collection.

### dflash_phase2_optimized_20260915

Location: [experiments/dflash_phase2_optimized_20260915](<experiments/dflash_phase2_optimized_20260915>).

Study guide: [experiments/dflash_phase2_optimized_20260915/README.md](<experiments/dflash_phase2_optimized_20260915/README.md>) — Optimized Phase 2 vLLM repetition.

**Code and scripts**

- [experiments/dflash_phase2_optimized_20260915](<experiments/dflash_phase2_optimized_20260915>): `audit.py`, `check.sh`, `contract.py`, `full.sh`, `server.py`, `serving.py`.
- [experiments/dflash_phase2_optimized_20260915/bootstrap](<experiments/dflash_phase2_optimized_20260915/bootstrap>): `sitecustomize.py`.
- [experiments/dflash_phase2_optimized_20260915/inference](<experiments/dflash_phase2_optimized_20260915/inference>): `full_retry.py`, `release_gate.py`.
- [experiments/dflash_phase2_optimized_20260915/inference/t4_bootstrap](<experiments/dflash_phase2_optimized_20260915/inference/t4_bootstrap>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_phase2_optimized_20260915](<experiments/dflash_phase2_optimized_20260915>) — 3 local files: `README.md`, `launch.json`, `prompts.json`.
- [experiments/dflash_phase2_optimized_20260915/artifacts](<experiments/dflash_phase2_optimized_20260915/artifacts>) — 149 local files: `T1/preflight_serving/mapped_chat_c1.json`, `T1/preflight_serving/mapped_chat_c16.json`, `T1/preflight_serving/mapped_chat_c32.json`, `T1/preflight_serving/mapped_chat_c8.json`, `T1/preflight_serving/mapped_code_c1.json`, `T1/preflight_serving/mapped_code_c16.json`, `T1/preflight_serving/mapped_code_c32.json`, `T1/preflight_serving/mapped_code_c8.json`; 141 additional files in this collection.

### dflash_phase2_remaining_20260915

Location: [experiments/dflash_phase2_remaining_20260915](<experiments/dflash_phase2_remaining_20260915>).

Study guide: [experiments/dflash_phase2_remaining_20260915/README.md](<experiments/dflash_phase2_remaining_20260915/README.md>) — T2–T4 continuation.

**Code and scripts**

- [experiments/dflash_phase2_remaining_20260915](<experiments/dflash_phase2_remaining_20260915>): `audit.py`, `check_standalone.py`, `contract.py`, `data.py`, `export.py`, `fit.py`, `generation_check_t2.sh`, `import_t2.sh`, `inspect_t2.sh`, `prepare.py`, `report.py`, `reuse.py`, `server.py`, `serving.py`, `standalone.py`, `test_contract.py`.
- [experiments/dflash_phase2_remaining_20260915/bootstrap](<experiments/dflash_phase2_remaining_20260915/bootstrap>): `sitecustomize.py`.
- [experiments/dflash_phase2_remaining_20260915/feature_capture](<experiments/dflash_phase2_remaining_20260915/feature_capture>): `audit.py`, `capture_t4.py`, `check.py`, `check_T2.sh`, `check_T3.sh`, `check_T4.sh`, `full.py`, `join_t4.py`, `prepare_t4.py`.
- [experiments/dflash_phase2_remaining_20260915/inference](<experiments/dflash_phase2_remaining_20260915/inference>): `audit_mapped.py`, `audit_native.py`, `mapped_check_T2.sh`, `mapped_check_T3.sh`, `mapped_check_T4.sh`, `native_check_T2.sh`, `native_check_T4.sh`, `t4_serving_retry.py`, `trace_t3.py`.
- [experiments/dflash_phase2_remaining_20260915/inference/t4_bootstrap](<experiments/dflash_phase2_remaining_20260915/inference/t4_bootstrap>): `sitecustomize.py`.
- [experiments/dflash_phase2_remaining_20260915/rollout_vllm](<experiments/dflash_phase2_remaining_20260915/rollout_vllm>): `audit_shared.sh`, `check_t2.sh`, `check_t3.sh`, `check_t3_pinned.sh`, `check_t4.sh`, `finalize.py`, `finalize_T2.sh`, `finalize_T3.sh`, `finalize_T4.sh`, `inspect_llama.sh`, `reuse_llama.py`, `runner.py`, `runner_t3.py`, `t2_part0.sh`, `t2_part1.sh`, `t2_part2.sh`, `t2_part3.sh`, `t3_part0.sh`, `t3_part1.sh`, `t4_part0.sh`, `t4_part1.sh`.

**Artifacts and supporting files**

- [experiments/dflash_phase2_remaining_20260915](<experiments/dflash_phase2_remaining_20260915>) — 5 local files: `README.md`, `launch.json`, `pause.json`, `prompts.json`, `reference_candidates.json`.
- [experiments/dflash_phase2_remaining_20260915/artifacts](<experiments/dflash_phase2_remaining_20260915/artifacts>) — 69 local files: `T2/serving_comparison.json`, `T2/standalone_comparison.json`, `T2/fit/progress.json`, `T2/fit/summary.json`, `T2/serving/mapped_chat_c16.json`, `T2/serving/mapped_code_c16.json`, `T2/serving/mapped_gsm_c16.json`, `T2/serving/mapped_math_c16.json`; 61 additional files in this collection.

### dflash_pooled_auf_20260911

Location: [experiments/dflash_pooled_auf_20260911](<experiments/dflash_pooled_auf_20260911>).

Study guide: [experiments/dflash_pooled_auf_20260911/README.md](<experiments/dflash_pooled_auf_20260911/README.md>) — One pooled AUF fusion mapper and active-LoRA AR serving controls.

**Code and scripts**

- [experiments/dflash_pooled_auf_20260911](<experiments/dflash_pooled_auf_20260911>): `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `collect.py`, `common.py`, `contract.py`, `control.py`, `controller.py`, `counters.py`, `launch.py`, `model.py`, `objectives.py`, `prepare.py`, `queue_full.py`, `queue_remaining.py`, `router.py`, `server.py`, `snapshot_runtime.py`, `start_gate.py`, `sync_support.py`, `train.py`, `validate.py`.
- [experiments/dflash_pooled_auf_20260911/setup](<experiments/dflash_pooled_auf_20260911/setup>): `check_release.sh`, `collect.sh`, `learned_ar_full_0.sh`, `learned_ar_full_1.sh`, `learned_ar_gate_0_check.sh`, `learned_pooled_full_0.sh`, `learned_pooled_full_1.sh`, `learned_pooled_gate_0.sh`, `learned_pooled_gate_0_check.sh`, `learned_repeat0.sh`, `learned_repeat1.sh`, `oracle_ar_full_0.sh`, `oracle_ar_full_1.sh`, `oracle_ar_gate_0_check.sh`, `oracle_pooled_full_0.sh`, `oracle_pooled_full_1.sh`, `oracle_pooled_gate_0.sh`, `oracle_pooled_gate_0_check.sh`, `oracle_repeat0.sh`, `oracle_repeat1.sh`, `prepare.sh`, `train_check.sh`, `train_full.sh`, `trained_release.sh`.
- [experiments/dflash_pooled_auf_20260911/setup/runtime](<experiments/dflash_pooled_auf_20260911/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_pooled_auf_20260911](<experiments/dflash_pooled_auf_20260911>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_pooled_auf_20260911/results](<experiments/dflash_pooled_auf_20260911/results>) — 6 local files: `2026-09-11_dflash_pooled_mixture.md`, `2026-09-11_dflash_pooled_target_router.md`, `COMPLETE.json`, `learned.json`, `oracle.json`, `partial.json`.
- [experiments/dflash_pooled_auf_20260911/setup](<experiments/dflash_pooled_auf_20260911/setup>) — 17 local files: `execution_node.txt`, `handoff.json`, `inherited_learned.json`, `inherited_oracle.json`, `jobs.json`, `manual_release.json`, `protocol.json`, `runtime_31219.json`; 9 additional files in this collection.
- [experiments/dflash_pooled_auf_20260911/validation](<experiments/dflash_pooled_auf_20260911/validation>) — 4 local files: `ar_postrun_audit.json`, `cache.json`, `check_release.json`, `manual_release.json`.

### dflash_portable_deployment_20260913

Location: [experiments/dflash_portable_deployment_20260913](<experiments/dflash_portable_deployment_20260913>).

**Code and scripts**

- [experiments/dflash_portable_deployment_20260913](<experiments/dflash_portable_deployment_20260913>): `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `collect.py`, `contract.py`, `counters.py`, `fusion_kernel.py`, `prepare_requests.py`, `prepare_router_data.py`, `release_eagle.py`, `report.py`, `router.py`, `run.sh`, `server.py`, `snapshot_runtime.py`, `train_router.py`, `validate_router.py`.
- [experiments/dflash_portable_deployment_20260913/setup/runtime](<experiments/dflash_portable_deployment_20260913/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_portable_deployment_20260913/measurements](<experiments/dflash_portable_deployment_20260913/measurements>) — 62 local files: `l40s_qwen4b_learned_c12_eagle3_full_learned_eagle3_c12.json`, `l40s_qwen4b_learned_c12_eagle3_gate_learned_eagle3_c12.json`, `l40s_qwen4b_oracle_c12_eagle3_full_oracle_eagle3_c12.json`, `l40s_qwen4b_oracle_c12_eagle3_gate_oracle_eagle3_c12.json`, `l40s_qwen4b_oracle_c16_eagle3_full_oracle_eagle3_c16.json`, `l40s_qwen4b_oracle_c16_eagle3_gate_oracle_eagle3_c16.json`, `l40s_qwen4b_oracle_c1_eagle3_full_oracle_eagle3_c1.json`, `l40s_qwen4b_oracle_c1_eagle3_gate_oracle_eagle3_c1.json`; 54 additional files in this collection.
- [experiments/dflash_portable_deployment_20260913/results](<experiments/dflash_portable_deployment_20260913/results>) — 1 local files: `comparison.json`.
- [experiments/dflash_portable_deployment_20260913/validation](<experiments/dflash_portable_deployment_20260913/validation>) — 223 local files: `kernel_check_learned_mapped.json`, `kernel_check_oracle_mapped.json`, `l40s_qwen4b_learned_c12_eagle3_cold_learned_eagle3_c12_attempt0.json`, `l40s_qwen4b_oracle_c12_eagle3_cold_oracle_eagle3_c12_attempt0.json`, `l40s_qwen8b_learned_c12_ar_cold_learned_ar_c12_attempt0.json`, `l40s_qwen8b_learned_c12_eagle3_cold_learned_eagle3_c12_attempt0.json`, `l40s_qwen8b_learned_c12_mapped_cold_learned_mapped_c12_attempt0.json`, `l40s_qwen8b_learned_c12_mapped_cold_learned_mapped_c12_attempt1.json`; 215 additional files in this collection.

### dflash_prometheus_code_20260909

Location: [experiments/dflash_prometheus_code_20260909](<experiments/dflash_prometheus_code_20260909>).

Study guide: [experiments/dflash_prometheus_code_20260909/README.md](<experiments/dflash_prometheus_code_20260909/README.md>) — Supporting document; inspect its scope and provenance before use..

**Code and scripts**

- [experiments/dflash_prometheus_code_20260909](<experiments/dflash_prometheus_code_20260909>): `analyze_weights.py`, `audit_gate.py`, `audit_resources.py`, `capture.py`, `capture_causality.py`, `check.py`, `collect.py`, `common.py`, `compatibility.py`, `control.py`, `controller.py`, `download.py`, `download_dataset.py`, `download_ranges.py`, `evaluate_variants.py`, `fetch.py`, `full_target_worker.py`, `generate.py`, `launch.py`, `merge_ar.py`, `model.py`, `pipeline.py`, `prepare_data.py`, `probe.py`, `report.py`, `reuse_gate.py`, `runtime.py`, `stage.py`, `train.py`, `validate_collection.py`.

**Artifacts and supporting files**

- [experiments/dflash_prometheus_code_20260909](<experiments/dflash_prometheus_code_20260909>) — 3 local files: `FILES.txt`, `README.md`, `state.json`.
- [experiments/dflash_prometheus_code_20260909/setup](<experiments/dflash_prometheus_code_20260909/setup>) — 4 local files: `download.log`, `download_dataset.log`, `download_ranges.log`, `publisher_api.json`.
- [experiments/dflash_prometheus_code_20260909/__pycache__](<experiments/dflash_prometheus_code_20260909/__pycache__>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_qwen3_4b_gsm8k_baseline_20260905

Location: [experiments/dflash_qwen3_4b_gsm8k_baseline_20260905](<experiments/dflash_qwen3_4b_gsm8k_baseline_20260905>).

**Code and scripts**

- [experiments/dflash_qwen3_4b_gsm8k_baseline_20260905](<experiments/dflash_qwen3_4b_gsm8k_baseline_20260905>): `run.sh`.

**Artifacts and supporting files**

- [experiments/dflash_qwen3_4b_gsm8k_baseline_20260905](<experiments/dflash_qwen3_4b_gsm8k_baseline_20260905>) — 2 local files: `2026-09-05_dflash_qwen3_4b_gsm8k_baseline.md`, `config.md`.

### dflash_qwen3_4b_transformers_preflight_20260905

Location: [experiments/dflash_qwen3_4b_transformers_preflight_20260905](<experiments/dflash_qwen3_4b_transformers_preflight_20260905>).

**Code and scripts**

No local first-party Python/shell entry point in this directory; use the linked artifacts or parent study.


**Artifacts and supporting files**

- [experiments/dflash_qwen3_4b_transformers_preflight_20260905](<experiments/dflash_qwen3_4b_transformers_preflight_20260905>) — 1 local files: `2026-09-05_dflash_qwen3_4b_transformers_preflight.md`.

### dflash_qwen8b_20260913

Location: [experiments/dflash_qwen8b_20260913](<experiments/dflash_qwen8b_20260913>).

Study guide: [experiments/dflash_qwen8b_20260913/README.md](<experiments/dflash_qwen8b_20260913/README.md>) — Qwen3-8B domain-mapper extension.

**Code and scripts**

- [experiments/dflash_qwen8b_20260913](<experiments/dflash_qwen8b_20260913>): `audit_gate.py`, `collect.py`, `common.py`, `diagnose_math.py`, `download_math_replacement.py`, `generate_features.py`, `launch_fit.py`, `model.py`, `objectives.py`, `prepare_requests.py`, `prepare_router.py`, `prepare_serving_bank.py`, `prepare_training.py`, `queue_math_baselines.py`, `release_code_evals.py`, `release_code_generation.py`, `release_math_evals.py`, `release_math_generation.py`, `release_serving.py`, `report.py`, `stage_serving.py`, `train.py`, `train_router.py`.
- [experiments/dflash_qwen8b_20260913/setup](<experiments/dflash_qwen8b_20260913/setup>): `check_codealpaca.sh`, `check_math.sh`, `train_codealpaca.sh`, `train_math.sh`.

**Artifacts and supporting files**

- [experiments/dflash_qwen8b_20260913](<experiments/dflash_qwen8b_20260913>) — 1 local files: `README.md`.
- [experiments/dflash_qwen8b_20260913/modules](<experiments/dflash_qwen8b_20260913/modules>) — 10 local files: `check_codealpaca/maps_full/progress.json`, `check_codealpaca/maps_full/summary.json`, `check_math/maps_full/progress.json`, `check_math/maps_full/summary.json`, `codealpaca/maps_full/progress.json`, `codealpaca/maps_full/summary.json`, `codealpaca/seen_4096/summary.json`, `math/maps_full/progress.json`; 2 additional files in this collection.
- [experiments/dflash_qwen8b_20260913/results](<experiments/dflash_qwen8b_20260913/results>) — 1 local files: `standalone.json`.
- [experiments/dflash_qwen8b_20260913/router](<experiments/dflash_qwen8b_20260913/router>) — 18 local files: `data/train.json`, `modules/router.npz`, `modules/sklearn.joblib`, `modules/vocabulary.json`, `results/router.json`, `results/workload.json`, `serving/requests_learned_trial0.json`, `serving/requests_oracle_trial0.json`; 10 additional files in this collection.
- [experiments/dflash_qwen8b_20260913/setup](<experiments/dflash_qwen8b_20260913/setup>) — 41 local files: `bank_job.json`, `codealpaca_gate.json`, `codealpaca_worker0.json`, `codealpaca_worker1.json`, `codealpaca_worker10.json`, `codealpaca_worker11.json`, `codealpaca_worker12.json`, `codealpaca_worker13.json`; 33 additional files in this collection.

### dflash_ready_20260913

Location: [experiments/dflash_ready_20260913](<experiments/dflash_ready_20260913>).

Study guide: [experiments/dflash_ready_20260913/README.md](<experiments/dflash_ready_20260913/README.md>) — Points 5, 7, 8 — preparation, 2026-09-13.

**Code and scripts**

- [experiments/dflash_ready_20260913](<experiments/dflash_ready_20260913>): `analyze_gradient.py`, `capture_gradient.py`, `capture_pairs.py`, `check_eagle_shapes.py`, `check_hardware.py`, `collect.py`, `dflash_benchmark.py`, `download.py`, `download_8b_pair.py`, `eagle_benchmark.py`, `emit_slurm.py`, `inventory.py`, `launch_gate.py`, `plan_launches.py`, `prepare_8b_data.py`, `prepare_deployment_assets.py`, `prepare_eagle_compat.py`, `prepare_initial_live_probes.py`, `prepare_probes.py`, `prepare_second_live_probes.py`, `queue_calibrated_probes.py`, `queue_calibration_followups.py`, `queue_extended_ranks.py`, `queue_gradient_analysis.py`, `queue_rank_repeats.py`, `rank_calibration.py`, `release_initial_kicad.py`, `release_second_live_probes.py`, `repeat_rank_controls.py`, `report.py`, `report_probes.py`, `run.sh`, `run_task.py`, `setup_eagle_env.sh`, `stage_8b.py`, `stage_portable_4b.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE](<experiments/dflash_ready_20260913/compat/EAGLE>): `setup.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle](<experiments/dflash_ready_20260913/compat/EAGLE/eagle>): `__init__.py`, `modeling_eagle.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/application](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/application>): `__init__.py`, `webui.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/evaluation](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/evaluation>): `__init__.py`, `alpha.py`, `gen_baseline_answer_llama2chat.py`, `gen_baseline_answer_llama3chat.py`, `gen_baseline_answer_mix.py`, `gen_baseline_answer_vicuna.py`, `gen_ea_alpha_llama2chat.py`, `gen_ea_alpha_vicuna.py`, `gen_ea_answer_ds.py`, `gen_ea_answer_llama2chat.py`, `gen_ea_answer_llama3chat.py`, `gen_ea_answer_mix.py`, `gen_ea_answer_qwen3.py`, `gen_ea_answer_vicuna.py`, `speed.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/model](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/model>): `__init__.py`, `choices.py`, `cnets.py`, `cnets1.py`, `configs.py`, `ea_model.py`, `kv_cache.py`, `modeling_llama_kv.py`, `modeling_mixtral_kv.py`, `modeling_qwen2_kv.py`, `modeling_qwen3_kv.py`, `utils.py`, `utils_c.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/testbug](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/testbug>): `testbbug.py`, `vis.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/testbug/model](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/testbug/model>): `__init__.py`, `choices.py`, `cnets.py`, `configs.py`, `ea_model.py`, `ea_modelbs.py`, `kv_cache.py`, `utils.py`, `utils_c.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/train](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/train>): `__init__.py`, `main.py`, `main_deepspeed.py`.
- [experiments/dflash_ready_20260913/compat/EAGLE/eagle/traineagle3](<experiments/dflash_ready_20260913/compat/EAGLE/eagle/traineagle3>): `cnets.py`, `configs.py`, `main.py`, `modeling_llama_kv.py`.
- [experiments/dflash_ready_20260913/resume20260916](<experiments/dflash_ready_20260913/resume20260916>): `benchmark.py`, `collect.py`, `launch.py`, `monitor.py`, `worker.py`, `worker.sh`.
- [experiments/dflash_ready_20260913/setup](<experiments/dflash_ready_20260913/setup>): `export_calibrated_kicad.sh`, `export_calibrated_math.sh`, `export_calibrated_nanocoder.sh`, `export_extended_nanocoder.sh`, `export_initial_kicad.sh`, `export_initial_math.sh`, `export_initial_nanocoder.sh`, `export_second_kicad.sh`, `export_second_math.sh`, `export_second_nanocoder.sh`, `move_8b_node09.sh`.

**Artifacts and supporting files**

- [experiments/dflash_ready_20260913](<experiments/dflash_ready_20260913>) — 2 local files: `.gitignore`, `README.md`.
- [experiments/dflash_ready_20260913/calibration](<experiments/dflash_ready_20260913/calibration>) — 3 local files: `kicad_gate.pt`, `math_gate.pt`, `nanocoder_gate.pt`.
- [experiments/dflash_ready_20260913/compat](<experiments/dflash_ready_20260913/compat>) — 39 local files: `EAGLE/.gitignore`, `EAGLE/LICENSE`, `EAGLE/README.md`, `EAGLE/requirements-rocm.txt`, `EAGLE/requirements.txt`, `EAGLE/eagle/data/judge_prompts.jsonl`, `EAGLE/eagle/data/alpaca/question.jsonl`, `EAGLE/eagle/data/gsm8k/question.jsonl`; 31 additional files in this collection.
- [experiments/dflash_ready_20260913/measurements](<experiments/dflash_ready_20260913/measurements>) — 201 local files: `codealpaca_bfloat16_full_l40s_qwen8b_ar_part0.json`, `codealpaca_bfloat16_full_l40s_qwen8b_mapped_part0.json`, `codealpaca_bfloat16_full_l40s_qwen8b_native_part0.json`, `codealpaca_bfloat16_gate_l40s_qwen8b_ar_part0.json`, `codealpaca_bfloat16_gate_l40s_qwen8b_mapped_part0.json`, `codealpaca_bfloat16_gate_l40s_qwen8b_native_part0.json`, `kicad_bfloat16_full_kicad_0_full_part0.json`, `kicad_bfloat16_full_kicad_1_native_part0.json`; 193 additional files in this collection.
- [experiments/dflash_ready_20260913/results](<experiments/dflash_ready_20260913/results>) — 15 local files: `kicad_geometry.json`, `kicad_geometry.pt`, `kicad_rank_calibration.json`, `math_geometry.json`, `math_geometry.pt`, `math_gradient_analysis.json`, `math_rank_calibration.json`, `nanocoder_geometry.json`; 7 additional files in this collection.
- [experiments/dflash_ready_20260913/resume20260916](<experiments/dflash_ready_20260913/resume20260916>) — 80 local files: `STOPPED`, `full_release.json`, `inventory.json`, `launches.json`, `progress.json`, `scheduler_status.json`, `stopped_summary.json`, `measurements/kicad_bfloat16_full_kicad_10_leave_out_part0.json`; 72 additional files in this collection.
- [experiments/dflash_ready_20260913/setup](<experiments/dflash_ready_20260913/setup>) — 50 local files: `.gate_jobs.lock`, `8b_node09_migration.json`, `artifacts.json`, `calibrated_probe_jobs.json`, `calibration_followup_jobs.json`, `cancelled_kicad_probes.json`, `code_stage.tar.gz`, `download.log`; 42 additional files in this collection.
- [experiments/dflash_ready_20260913/validation](<experiments/dflash_ready_20260913/validation>) — 178 local files: `eagle_shapes.json`, `l40s_qwen4b_kicad_eagle3.json`, `l40s_qwen4b_kicad_eagle_ar.json`, `l40s_qwen4b_kicad_paired_features.json`, `l40s_qwen4b_learned_c12_eagle3.json`, `l40s_qwen4b_math_eagle3.json`, `l40s_qwen4b_math_eagle_ar.json`, `l40s_qwen4b_math_paired_features.json`; 170 additional files in this collection.
- [experiments/dflash_ready_20260913/.venv-eagle](<experiments/dflash_ready_20260913/.venv-eagle>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.
- [experiments/dflash_ready_20260913/upstream](<experiments/dflash_ready_20260913/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_reconstruction_20260913

Location: [experiments/dflash_reconstruction_20260913](<experiments/dflash_reconstruction_20260913>).

Study guide: [experiments/dflash_reconstruction_20260913/README.md](<experiments/dflash_reconstruction_20260913/README.md>) — Five-W reconstruction objective: three-domain matched ablation.

**Code and scripts**

- [experiments/dflash_reconstruction_20260913](<experiments/dflash_reconstruction_20260913>): `capture.py`, `collect.py`, `common.py`, `job.sh`, `launch.py`, `objective.py`, `report.py`, `train.py`.
- [experiments/dflash_reconstruction_20260913/validation](<experiments/dflash_reconstruction_20260913/validation>): `capture_transformers_attempt.py`.

**Artifacts and supporting files**

- [experiments/dflash_reconstruction_20260913](<experiments/dflash_reconstruction_20260913>) — 1 local files: `README.md`.
- [experiments/dflash_reconstruction_20260913/measurements](<experiments/dflash_reconstruction_20260913/measurements>) — 24 local files: `kicad_bfloat16_full_reconstruction_32_part0.json`, `kicad_bfloat16_full_reconstruction_32_part1.json`, `kicad_bfloat16_full_reconstruction_32_part2.json`, `kicad_bfloat16_full_reconstruction_32_part3.json`, `kicad_bfloat16_full_reconstruction_32_part4.json`, `kicad_bfloat16_full_reconstruction_32_part5.json`, `kicad_bfloat16_full_reconstruction_32_part6.json`, `kicad_bfloat16_full_reconstruction_32_part7.json`; 16 additional files in this collection.
- [experiments/dflash_reconstruction_20260913/modules](<experiments/dflash_reconstruction_20260913/modules>) — 6 local files: `kicad/progress.json`, `kicad/summary.json`, `math/progress.json`, `math/summary.json`, `nanocoder/progress.json`, `nanocoder/summary.json`.
- [experiments/dflash_reconstruction_20260913/paired](<experiments/dflash_reconstruction_20260913/paired>) — 6 local files: `kicad/progress.json`, `kicad/summary.json`, `math/progress.json`, `math/summary.json`, `nanocoder/progress.json`, `nanocoder/summary.json`.
- [experiments/dflash_reconstruction_20260913/results](<experiments/dflash_reconstruction_20260913/results>) — 1 local files: `table.json`.
- [experiments/dflash_reconstruction_20260913/setup](<experiments/dflash_reconstruction_20260913/setup>) — 1 local files: `jobs.json`.
- [experiments/dflash_reconstruction_20260913/validation](<experiments/dflash_reconstruction_20260913/validation>) — 11 local files: `initial_gate_jobs.json`, `kicad_approved.json`, `math_approved.json`, `nanocoder_approved.json`, `vllm_attempt_jobs.json`, `kicad/fit_gate.json`, `kicad/summary.json`, `math/fit_gate.json`; 3 additional files in this collection.

### dflash_rollout_length_20260905

Location: [experiments/dflash_rollout_length_20260905](<experiments/dflash_rollout_length_20260905>).

Study guide: [experiments/dflash_rollout_length_20260905/README.md](<experiments/dflash_rollout_length_20260905/README.md>) — Rollout length increase study.

**Code and scripts**

- [experiments/dflash_rollout_length_20260905](<experiments/dflash_rollout_length_20260905>): `benchmark.py`, `continue_training.py`, `controller.py`, `controller_2048.py`, `controller_r1.py`, `controller_r2.py`, `controller_resilient.py`, `run_study.py`, `run_study_2048.py`, `run_study_r1.py`, `run_study_resilient.py`, `summarize.py`.
- [experiments/dflash_rollout_length_20260905/common](<experiments/dflash_rollout_length_20260905/common>): `capture_features.py`, `capture_runtime.py`, `export_mapper.py`, `generate_rollouts.py`, `generate_rollouts_r1.py`, `mapped_gate.py`, `mapped_worker.py`, `train_mapper.py`, `verifier_audit.py`.
- [experiments/dflash_rollout_length_20260905/common/audit_extension](<experiments/dflash_rollout_length_20260905/common/audit_extension>): `sitecustomize.py`.
- [experiments/dflash_rollout_length_20260905/common/capture_extension](<experiments/dflash_rollout_length_20260905/common/capture_extension>): `sitecustomize.py`.
- [experiments/dflash_rollout_length_20260905/evaluation2048](<experiments/dflash_rollout_length_20260905/evaluation2048>): `benchmark.py`, `prepare_prompts.py`, `report.sh`, `summarize.py`, `worker_0.sh`, `worker_1.sh`.
- [experiments/dflash_rollout_length_20260905/runtime](<experiments/dflash_rollout_length_20260905/runtime>): `sitecustomize.py`, `transfer_runtime.py`, `worker_metrics_r2.py`.
- [experiments/dflash_rollout_length_20260905/setup](<experiments/dflash_rollout_length_20260905/setup>): `capture_4.sh`, `capture_8.sh`, `env.sh`, `eval2048_0.sh`, `eval2048_1.sh`, `eval_0.sh`, `eval_1.sh`, `generate_0.sh`, `generate_0_r1.sh`, `generate_1.sh`, `generate_1_r1.sh`, `queue_check.sh`, `report.sh`, `train.sh`, `validate_0.sh`, `validate_0_r1.sh`, `validate_1.sh`, `validate_1_r1.sh`.
- [experiments/dflash_rollout_length_20260905/upstream_reference](<experiments/dflash_rollout_length_20260905/upstream_reference>): `benchmark.py`, `benchmark_sglang.py`.
- [experiments/dflash_rollout_length_20260905/upstream_reference/model](<experiments/dflash_rollout_length_20260905/upstream_reference/model>): `utils.py`.
- [experiments/dflash_rollout_length_20260905/validation](<experiments/dflash_rollout_length_20260905/validation>): `check_long.py`, `check_long_r1.py`.

**Artifacts and supporting files**

- [experiments/dflash_rollout_length_20260905](<experiments/dflash_rollout_length_20260905>) — 4 local files: `FILES.md`, `README.md`, `config.json`, `state.json`.
- [experiments/dflash_rollout_length_20260905/evaluation](<experiments/dflash_rollout_length_20260905/evaluation>) — 2 local files: `report.md`, `summary.json`.
- [experiments/dflash_rollout_length_20260905/evaluation2048](<experiments/dflash_rollout_length_20260905/evaluation2048>) — 22 local files: `protocol.json`, `report.md`, `source_hashes.json`, `static_check.json`, `summary.json`, `dataset/manifest.json`, `worker_0/ar4-r0.summary.json`, `worker_0/ar8-r0.jsonl`; 14 additional files in this collection.
- [experiments/dflash_rollout_length_20260905/features](<experiments/dflash_rollout_length_20260905/features>) — 2 local files: `RETENTION.json`, `retention_manifest.json`.
- [experiments/dflash_rollout_length_20260905/results](<experiments/dflash_rollout_length_20260905/results>) — 3 local files: `report.md`, `summary.json`, `superseded/summary_before_revalidation.json`.
- [experiments/dflash_rollout_length_20260905/setup](<experiments/dflash_rollout_length_20260905/setup>) — 16 local files: `controller.log`, `controller_2048.log`, `controller_resilient.log`, `controller_session.json`, `dataset_hashes.json`, `jobs.json`, `model_provenance.json`, `parent_config.json`; 8 additional files in this collection.
- [experiments/dflash_rollout_length_20260905/upstream_reference](<experiments/dflash_rollout_length_20260905/upstream_reference>) — 2 local files: `README.md`, `provenance.json`.
- [experiments/dflash_rollout_length_20260905/validation](<experiments/dflash_rollout_length_20260905/validation>) — 5 local files: `initial_failure.json`, `long_capture_4.json`, `long_capture_8.json`, `scale_gate.json`, `static_contract.json`.
- [experiments/dflash_rollout_length_20260905/variants](<experiments/dflash_rollout_length_20260905/variants>) — 3 local files: `context_linear_16k/export.json`, `context_linear_16k/summary.json`, `context_linear_16k/export/config.json`.

### dflash_scaling_decay_20260913

Location: [experiments/dflash_scaling_decay_20260913](<experiments/dflash_scaling_decay_20260913>).

Study guide: [experiments/dflash_scaling_decay_20260913/README.md](<experiments/dflash_scaling_decay_20260913/README.md>) — Matched decaying-CE scaling (prepared, not submitted).

**Code and scripts**

- [experiments/dflash_scaling_decay_20260913](<experiments/dflash_scaling_decay_20260913>): `check_loss.py`, `collect.py`, `collect_frontier_repeats.py`, `common.py`, `job.sh`, `launch_jobs.py`, `model.py`, `pack_checkpoint.py`, `preflight.sh`, `queue_frontier_repeats.py`, `report.py`, `supervision_inventory.py`, `sync.py`, `train.py`.

**Artifacts and supporting files**

- [experiments/dflash_scaling_decay_20260913](<experiments/dflash_scaling_decay_20260913>) — 1 local files: `README.md`.
- [experiments/dflash_scaling_decay_20260913/measurements](<experiments/dflash_scaling_decay_20260913/measurements>) — 168 local files: `kicad_bfloat16_full_scaling_ce_body_r128_n12288_a32_part0.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n12288_a32_part1.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n12288_a32_part2.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n12288_a32_part3.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n16384_a32_part0.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n16384_a32_part1.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n16384_a32_part2.json`, `kicad_bfloat16_full_scaling_ce_body_r128_n16384_a32_part3.json`; 160 additional files in this collection.
- [experiments/dflash_scaling_decay_20260913/modules](<experiments/dflash_scaling_decay_20260913/modules>) — 183 local files: `check_kicad_n16384_a32_body_r128/body_r128/progress.json`, `check_kicad_n16384_a32_body_r128/body_r128/summary.json`, `check_kicad_n16384_a32_maps_full/maps_full/progress.json`, `check_kicad_n16384_a32_maps_full/maps_full/summary.json`, `check_kicad_n4096_a128_body_r128/body_r128/progress.json`, `check_kicad_n4096_a128_body_r128/body_r128/summary.json`, `check_kicad_n4096_a128_maps_full/maps_full/progress.json`, `check_kicad_n4096_a128_maps_full/maps_full/summary.json`; 175 additional files in this collection.
- [experiments/dflash_scaling_decay_20260913/results](<experiments/dflash_scaling_decay_20260913/results>) — 17 local files: `combined_training_gpu_hours.pdf`, `combined_training_gpu_hours.png`, `combined_training_seconds.pdf`, `combined_training_seconds.png`, `frontier_repeats.json`, `frontier_repeats.md`, `kicad_supervision.json`, `latency_training_gpu_hours.pdf`; 9 additional files in this collection.
- [experiments/dflash_scaling_decay_20260913/setup](<experiments/dflash_scaling_decay_20260913/setup>) — 47 local files: `code.tar.gz`, `frontier_repeats.json`, `jobs.json`, `kicad_n12288_a32_body_r128_export.json`, `kicad_n12288_a32_maps_full_export.json`, `kicad_n16384_a32_body_r128_export.json`, `kicad_n16384_a32_maps_full_export.json`, `kicad_n4096_a128_body_r128_export.json`; 39 additional files in this collection.
- [experiments/dflash_scaling_decay_20260913/validation](<experiments/dflash_scaling_decay_20260913/validation>) — 3 local files: `kicad_release.json`, `loss.json`, `overnight_release.json`.

### dflash_scaling_transformers_20260912

Location: [experiments/dflash_scaling_transformers_20260912](<experiments/dflash_scaling_transformers_20260912>).

Study guide: [experiments/dflash_scaling_transformers_20260912/README.md](<experiments/dflash_scaling_transformers_20260912/README.md>) — Point3: Transformers five-W/body-r128 AUF scaling.

**Code and scripts**

- [experiments/dflash_scaling_transformers_20260912](<experiments/dflash_scaling_transformers_20260912>): `collect.py`, `common.py`, `job.sh`, `launch_jobs.py`, `model.py`, `objectives.py`, `pack_body.py`, `preflight.sh`, `report.py`, `stage_assets.py`, `sync.py`, `train.py`.

**Artifacts and supporting files**

- [experiments/dflash_scaling_transformers_20260912](<experiments/dflash_scaling_transformers_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_scaling_transformers_20260912/measurements](<experiments/dflash_scaling_transformers_20260912/measurements>) — 286 local files: `kicad_bfloat16_full_scaling_body_n12288_a32_part0.json`, `kicad_bfloat16_full_scaling_body_n12288_a32_part1.json`, `kicad_bfloat16_full_scaling_body_n12288_a32_part2.json`, `kicad_bfloat16_full_scaling_body_n12288_a32_part3.json`, `kicad_bfloat16_full_scaling_body_n16384_a32_part0.json`, `kicad_bfloat16_full_scaling_body_n16384_a32_part1.json`, `kicad_bfloat16_full_scaling_body_n16384_a32_part2.json`, `kicad_bfloat16_full_scaling_body_n16384_a32_part3.json`; 278 additional files in this collection.
- [experiments/dflash_scaling_transformers_20260912/modules](<experiments/dflash_scaling_transformers_20260912/modules>) — 111 local files: `check_kicad_n16384_a32/body_r128/progress.json`, `check_kicad_n16384_a32/body_r128/summary.json`, `check_kicad_n4096_a128/body_r128/progress.json`, `check_kicad_n4096_a128/body_r128/summary.json`, `check_kicad_n4096_a24/body_r128/progress.json`, `check_kicad_n4096_a24/body_r128/summary.json`, `check_kicad_n4096_a64/body_r128/progress.json`, `check_kicad_n4096_a64/body_r128/summary.json`; 103 additional files in this collection.
- [experiments/dflash_scaling_transformers_20260912/results](<experiments/dflash_scaling_transformers_20260912/results>) — 4 local files: `pareto_training_gpu_hours.pdf`, `pareto_training_seconds.pdf`, `table.csv`, `table.json`.
- [experiments/dflash_scaling_transformers_20260912/setup](<experiments/dflash_scaling_transformers_20260912/setup>) — 25 local files: `code.tar.gz`, `jobs.json`, `kicad_n12288_a32_body_export.json`, `kicad_n16384_a32_body_export.json`, `kicad_n4096_a128_body_export.json`, `kicad_n4096_a24_body_export.json`, `kicad_n4096_a64_body_export.json`, `kicad_n4096_a8_body_export.json`; 17 additional files in this collection.
- [experiments/dflash_scaling_transformers_20260912/validation](<experiments/dflash_scaling_transformers_20260912/validation>) — 3 local files: `math_release.json`, `nanocoder_gate_release.json`, `overnight_release.json`.
- [experiments/dflash_scaling_transformers_20260912/__pycache__](<experiments/dflash_scaling_transformers_20260912/__pycache__>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_serving_traffic_20260909

Location: [experiments/dflash_serving_traffic_20260909](<experiments/dflash_serving_traffic_20260909>).

**Code and scripts**

- [experiments/dflash_serving_traffic_20260909](<experiments/dflash_serving_traffic_20260909>): `batch_runtime.py`, `batch_worker.py`, `benchmark.py`, `collect.py`, `control.py`, `controller.py`, `counters.py`, `fetch.py`, `launch.py`, `prepare_bank.py`, `prepare_gates.py`, `report.py`, `retry_trial.py`, `run_full.py`, `server.py`.
- [experiments/dflash_serving_traffic_20260909/setup](<experiments/dflash_serving_traffic_20260909/setup>): `equal_requests_0_full_mapped_c12.sh`, `equal_requests_0_full_native_c12.sh`, `equal_requests_0_gate_mapped_c12.sh`, `equal_requests_0_gate_mapped_c12_v2.sh`, `equal_requests_0_gate_mapped_c12_v3.sh`, `equal_requests_0_gate_mapped_c12_v4.sh`, `equal_requests_0_gate_native_c12.sh`, `equal_requests_1_full_mapped_c12.sh`, `equal_requests_1_full_native_c12.sh`, `kicad_light_0_full_mapped_c12.sh`, `kicad_light_0_full_native_c12.sh`, `kicad_light_1_full_mapped_c12.sh`, `kicad_light_1_full_native_c12.sh`, `math_rust_0_full_mapped_c12.sh`, `math_rust_0_full_native_c12.sh`, `math_rust_1_full_mapped_c12.sh`, `math_rust_1_full_mapped_c12_steady.sh`, `math_rust_1_full_native_c12.sh`, `math_rust_1_full_native_c12_steady.sh`, `pair_equal_requests_0.sh`, `pair_equal_requests_1.sh`, `pair_kicad_light_0.sh`, `pair_kicad_light_1.sh`, `pair_math_rust_0.sh`, `pair_math_rust_1.sh`, `pair_math_rust_1_steady.sh`.
- [experiments/dflash_serving_traffic_20260909/setup/runtime](<experiments/dflash_serving_traffic_20260909/setup/runtime>): `sitecustomize.py`.
- [experiments/dflash_serving_traffic_20260909/validation/math_rust_1_initial](<experiments/dflash_serving_traffic_20260909/validation/math_rust_1_initial>): `batch_worker.py`, `benchmark.py`.
- [experiments/dflash_serving_traffic_20260909/validation/source_snapshots](<experiments/dflash_serving_traffic_20260909/validation/source_snapshots>): `gate_v2_batch_worker.py`, `gate_v3_batch_worker.py`.

**Artifacts and supporting files**

- [experiments/dflash_serving_traffic_20260909](<experiments/dflash_serving_traffic_20260909>) — 1 local files: `FILES.txt`.
- [experiments/dflash_serving_traffic_20260909/measurements](<experiments/dflash_serving_traffic_20260909/measurements>) — 14 local files: `equal_requests_0_full_mapped_c12.json`, `equal_requests_0_full_native_c12.json`, `equal_requests_0_gate_mapped_c12.json`, `equal_requests_0_gate_native_c12.json`, `equal_requests_1_full_mapped_c12.json`, `equal_requests_1_full_native_c12.json`, `kicad_light_0_full_mapped_c12.json`, `kicad_light_0_full_native_c12.json`; 6 additional files in this collection.
- [experiments/dflash_serving_traffic_20260909/results](<experiments/dflash_serving_traffic_20260909/results>) — 5 local files: `acceptance_survival.csv`, `metrics.csv`, `per_domain.csv`, `resources.json`, `summary.json`.
- [experiments/dflash_serving_traffic_20260909/setup](<experiments/dflash_serving_traffic_20260909/setup>) — 42 local files: `equal_requests_0_full_mapped_c12_server.log`, `equal_requests_0_full_native_c12_server.log`, `equal_requests_0_gate_mapped_c12-30548.log`, `equal_requests_0_gate_mapped_c12_server.log`, `equal_requests_0_gate_mapped_c12_v2-30551.log`, `equal_requests_0_gate_mapped_c12_v2_server.log`, `equal_requests_0_gate_mapped_c12_v3-30554.log`, `equal_requests_0_gate_mapped_c12_v3_server.log`; 34 additional files in this collection.
- [experiments/dflash_serving_traffic_20260909/validation](<experiments/dflash_serving_traffic_20260909/validation>) — 23 local files: `equal_requests_0_cold_mapped_c12_attempt0.json`, `equal_requests_0_cold_native_c12_attempt0.json`, `equal_requests_1_cold_mapped_c12_attempt0.json`, `equal_requests_1_cold_native_c12_attempt0.json`, `kernel_check.json`, `kicad_light_0_cold_mapped_c12_attempt0.json`, `kicad_light_0_cold_native_c12_attempt0.json`, `kicad_light_1_cold_mapped_c12_attempt0.json`; 15 additional files in this collection.
- [experiments/dflash_serving_traffic_20260909/upstream](<experiments/dflash_serving_traffic_20260909/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_small_scaling_20260916

Location: [experiments/dflash_small_scaling_20260916](<experiments/dflash_small_scaling_20260916>).

Study guide: [experiments/dflash_small_scaling_20260916/README.md](<experiments/dflash_small_scaling_20260916/README.md>) — Small-data extension of canonical Phase1/Phase2 sweeps.

**Code and scripts**

- [experiments/dflash_small_scaling_20260916](<experiments/dflash_small_scaling_20260916>): `collect.py`, `p1_eval.py`, `p2_eval.py`, `p2_train.py`, `prepare.py`, `prepare_512.py`, `submit.py`, `update_results.py`, `worker.sh`.
- [experiments/dflash_small_scaling_20260916/p1](<experiments/dflash_small_scaling_20260916/p1>): `common.py`, `model.py`, `objectives.py`, `train.py`.

**Artifacts and supporting files**

- [experiments/dflash_small_scaling_20260916](<experiments/dflash_small_scaling_20260916>) — 4 local files: `README.md`, `launches.json`, `manifest.json`, `update_results.log`.
- [experiments/dflash_small_scaling_20260916/p1](<experiments/dflash_small_scaling_20260916/p1>) — 21 local files: `measurements/kicad_bfloat16_gate_small_n16_part0.json`, `measurements/kicad_bfloat16_gate_small_n16_part1.json`, `measurements/math_bfloat16_gate_small_n16_part0.json`, `measurements/math_bfloat16_gate_small_n16_part1.json`, `measurements/nanocoder_bfloat16_gate_small_n16_part0.json`, `measurements/nanocoder_bfloat16_gate_small_n16_part1.json`, `setup/kicad_1024.json`, `setup/kicad_128.json`; 13 additional files in this collection.
- [experiments/dflash_small_scaling_20260916/p2](<experiments/dflash_small_scaling_20260916/p2>) — 4 local files: `validation_eval/T1_small_mse25_n16_e3_chat_part0.json`, `validation_eval/T1_small_mse25_n16_e3_code_part0.json`, `validation_eval/T1_small_mse25_n16_e3_gsm_part0.json`, `validation_eval/T1_small_mse25_n16_e3_math_part0.json`.
- [experiments/dflash_small_scaling_20260916/validation](<experiments/dflash_small_scaling_20260916/validation>) — 4 local files: `T1_approved.json`, `kicad_approved.json`, `math_approved.json`, `nanocoder_approved.json`.

### dflash_steering_20260909

Location: [experiments/dflash_steering_20260909](<experiments/dflash_steering_20260909>).

Study guide: [experiments/dflash_steering_20260909/README.md](<experiments/dflash_steering_20260909/README.md>) — Supporting document; inspect its scope and provenance before use..

**Code and scripts**

- [experiments/dflash_steering_20260909](<experiments/dflash_steering_20260909>): `agreement.py`, `calibrate_random_reader.py`, `calibrate_reader.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `evaluate.py`, `fetch.py`, `gate.py`, `interface_runtime.py`, `launch.py`, `model.py`, `prepare_mean.py`, `probe_model.py`, `report.py`, `runtime.py`, `stages.py`, `train.py`.
- [experiments/dflash_steering_20260909/setup](<experiments/dflash_steering_20260909/setup>): `eval_gate_kicad.sh`, `eval_gate_kicad_n4_0.sh`, `eval_gate_kicad_n4_1.sh`, `eval_gate_kicad_n4_2.sh`, `eval_gate_kicad_n4_3.sh`, `eval_gate_math.sh`, `eval_kicad_0.sh`, `eval_kicad_1.sh`, `eval_kicad_2.sh`, `eval_kicad_3.sh`, `eval_kicad_n4_0.sh`, `eval_kicad_n4_1.sh`, `eval_kicad_n4_2.sh`, `eval_kicad_n4_3.sh`, `eval_math_0.sh`, `eval_math_1.sh`, `eval_math_2.sh`, `eval_math_3.sh`, `eval_math_n4_0.sh`, `eval_math_n4_1.sh`, `eval_math_n4_2.sh`, `eval_math_n4_3.sh`, `gate_kicad.sh`, `gate_math.sh`, `train_kicad.sh`, `train_math.sh`.
- [experiments/dflash_steering_20260909/setup/runtime](<experiments/dflash_steering_20260909/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_steering_20260909](<experiments/dflash_steering_20260909>) — 2 local files: `FILES.txt`, `README.md`.
- [experiments/dflash_steering_20260909/measurements](<experiments/dflash_steering_20260909/measurements>) — 75 local files: `kicad_full_bias/mapped.json`, `kicad_full_bias/mapped_part0.json`, `kicad_full_bias/mapped_part1.json`, `kicad_full_bias/mapped_part2.json`, `kicad_full_bias/mapped_part3.json`, `kicad_full_bias_fusion/mapped.json`, `kicad_full_bias_fusion/mapped_part0.json`, `kicad_full_bias_fusion/mapped_part1.json`; 67 additional files in this collection.
- [experiments/dflash_steering_20260909/modules](<experiments/dflash_steering_20260909/modules>) — 24 local files: `kicad/bias/final.pt`, `kicad/bias/progress.json`, `kicad/bias/resume.pt`, `kicad/bias/summary.json`, `kicad/bias_fusion/final.pt`, `kicad/bias_fusion/progress.json`, `kicad/bias_fusion/resume.pt`, `kicad/bias_fusion/summary.json`; 16 additional files in this collection.
- [experiments/dflash_steering_20260909/results](<experiments/dflash_steering_20260909/results>) — 14 local files: `acceptance_survival.csv`, `agreement.json`, `mean_kicad.json`, `mean_math.json`, `random_reader_kicad.json`, `random_reader_kicad.pt`, `random_reader_math.json`, `random_reader_math.pt`; 6 additional files in this collection.
- [experiments/dflash_steering_20260909/setup](<experiments/dflash_steering_20260909/setup>) — 27 local files: `ar_kicad.json`, `ar_math.json`, `auf_cache_inventory_20260910.json`, `eval_execution.json`, `eval_gate_kicad_n4_0-30497.log`, `eval_gate_kicad_n4_1-30498.log`, `eval_gate_kicad_n4_2-30499.log`, `eval_gate_kicad_n4_3-30500.log`; 19 additional files in this collection.
- [experiments/dflash_steering_20260909/validation](<experiments/dflash_steering_20260909/validation>) — 34 local files: `exact_kicad_bias_fusion_part0.json`, `exact_kicad_bias_fusion_part1.json`, `exact_kicad_bias_fusion_part2.json`, `exact_kicad_bias_fusion_part3.json`, `exact_kicad_bias_part0.json`, `exact_kicad_bias_part1.json`, `exact_kicad_bias_part2.json`, `exact_kicad_bias_part3.json`; 26 additional files in this collection.

### dflash_steering_causality_20260909

Location: [experiments/dflash_steering_causality_20260909](<experiments/dflash_steering_causality_20260909>).

**Code and scripts**

- [experiments/dflash_steering_causality_20260909](<experiments/dflash_steering_causality_20260909>): `audit.py`, `collect.py`, `common.py`, `control.py`, `controller.py`, `fetch.py`, `launch.py`, `plot.py`, `prepare_gates.py`, `probe.py`, `probe_model.py`, `report.py`, `run_full.py`, `sync_small.py`.
- [experiments/dflash_steering_causality_20260909/setup](<experiments/dflash_steering_causality_20260909/setup>): `full_kicad.sh`, `full_math.sh`, `gate_kicad.sh`, `gate_math.sh`.

**Artifacts and supporting files**

- [experiments/dflash_steering_causality_20260909](<experiments/dflash_steering_causality_20260909>) — 1 local files: `FILES.txt`.
- [experiments/dflash_steering_causality_20260909/results](<experiments/dflash_steering_causality_20260909/results>) — 7 local files: `causal_effects.png`, `causal_effects.svg`, `kicad.json`, `math.json`, `metrics.csv`, `resources.json`, `summary.json`.
- [experiments/dflash_steering_causality_20260909/setup](<experiments/dflash_steering_causality_20260909/setup>) — 11 local files: `execution_node.txt`, `full_kicad-30583.log`, `full_math-30582.log`, `gate_kicad-30579.log`, `gate_math-30578.log`, `jobs.json`, `protocol.json`, `random_reader_kicad.json`; 3 additional files in this collection.
- [experiments/dflash_steering_causality_20260909/validation](<experiments/dflash_steering_causality_20260909/validation>) — 6 local files: `full_readout_audit.json`, `kicad.json`, `math.json`, `readout_audit.json`, `runtime_contract.json`, `scale_release.json`.

### dflash_target_router_20260910

Location: [experiments/dflash_target_router_20260910](<experiments/dflash_target_router_20260910>).

**Code and scripts**

- [experiments/dflash_target_router_20260910](<experiments/dflash_target_router_20260910>): `benchmark.py`, `collect.py`, `contract.py`, `control.py`, `controller.py`, `fetch.py`, `finalize.py`, `launch.py`, `prepare.py`, `report.py`, `resource_audit.py`, `router.py`, `run_full.py`, `server.py`, `snapshot_runtime.py`, `sync_support.py`, `train.py`, `validate_local.py`.
- [experiments/dflash_target_router_20260910/setup](<experiments/dflash_target_router_20260910/setup>): `paired_trial0.sh`, `paired_trial1.sh`, `trial0_full_learned_mapped.sh`, `trial0_full_learned_native.sh`, `trial0_full_oracle_mapped.sh`, `trial0_gate_learned_ar.sh`, `trial0_gate_learned_mapped.sh`, `trial0_gate_learned_native.sh`, `trial0_gate_oracle_mapped.sh`, `trial1_full_learned_mapped.sh`, `trial1_full_learned_native.sh`, `trial1_full_oracle_mapped.sh`.
- [experiments/dflash_target_router_20260910/setup/runtime](<experiments/dflash_target_router_20260910/setup/runtime>): `sitecustomize.py`.

**Artifacts and supporting files**

- [experiments/dflash_target_router_20260910](<experiments/dflash_target_router_20260910>) — 1 local files: `FILES.txt`.
- [experiments/dflash_target_router_20260910/data](<experiments/dflash_target_router_20260910/data>) — 1 local files: `train.json`.
- [experiments/dflash_target_router_20260910/measurements](<experiments/dflash_target_router_20260910/measurements>) — 10 local files: `trial0_full_learned_mapped_c12.json`, `trial0_full_learned_native_c12.json`, `trial0_full_oracle_mapped_c12.json`, `trial0_gate_learned_ar_c12.json`, `trial0_gate_learned_mapped_c12.json`, `trial0_gate_learned_native_c12.json`, `trial0_gate_oracle_mapped_c12.json`, `trial1_full_learned_mapped_c12.json`; 2 additional files in this collection.
- [experiments/dflash_target_router_20260910/modules](<experiments/dflash_target_router_20260910/modules>) — 3 local files: `router.npz`, `sklearn.joblib`, `vocabulary.json`.
- [experiments/dflash_target_router_20260910/results](<experiments/dflash_target_router_20260910/results>) — 8 local files: `acceptance_survival.csv`, `backup.json`, `metrics.csv`, `per_domain.csv`, `resources.json`, `router.json`, `router_diagnostics.json`, `summary.json`.
- [experiments/dflash_target_router_20260910/setup](<experiments/dflash_target_router_20260910/setup>) — 29 local files: `backup_manifest.json`, `draft_selection.json`, `eval.json`, `execution_node.txt`, `jobs.json`, `paired_trial0-30595.log`, `paired_trial1-30596.log`, `protocol.json`; 21 additional files in this collection.
- [experiments/dflash_target_router_20260910/validation](<experiments/dflash_target_router_20260910/validation>) — 15 local files: `data.json`, `kernel_check.json`, `local_release.json`, `router_gate.json`, `scale_release.json`, `trial0_cold_learned_mapped_c12_attempt0.json`, `trial0_cold_learned_native_c12_attempt0.json`, `trial0_cold_oracle_mapped_c12_attempt0.json`; 7 additional files in this collection.
- `experiments/dflash_target_router_20260910/batch_runtime.py` → `../dflash_serving_traffic_20260909/batch_runtime.py` (symlink; target availability is separate).
- `experiments/dflash_target_router_20260910/batch_worker.py` → `../dflash_serving_traffic_20260909/batch_worker.py` (symlink; target availability is separate).
- `experiments/dflash_target_router_20260910/counters.py` → `../dflash_serving_traffic_20260909/counters.py` (symlink; target availability is separate).

### dflash_transfer_confirm512_20260905

Location: [experiments/dflash_transfer_confirm512_20260905](<experiments/dflash_transfer_confirm512_20260905>).

Study guide: [experiments/dflash_transfer_confirm512_20260905/README.md](<experiments/dflash_transfer_confirm512_20260905/README.md>) — Supporting document; inspect its scope and provenance before use..

**Code and scripts**

- [experiments/dflash_transfer_confirm512_20260905](<experiments/dflash_transfer_confirm512_20260905>): `benchmark.py`, `report.sh`, `submit.py`, `summarize.py`, `worker_0.sh`, `worker_1.sh`.
- [experiments/dflash_transfer_confirm512_20260905/runtime](<experiments/dflash_transfer_confirm512_20260905/runtime>): `sitecustomize.py`, `transfer_runtime.py`, `worker_metrics_r2.py`.

**Artifacts and supporting files**

- [experiments/dflash_transfer_confirm512_20260905](<experiments/dflash_transfer_confirm512_20260905>) — 6 local files: `FILES.md`, `README.md`, `analysis_contract.json`, `config.json`, `source_manifest.json`, `state.json`.
- [experiments/dflash_transfer_confirm512_20260905/evaluation](<experiments/dflash_transfer_confirm512_20260905/evaluation>) — 17 local files: `differences.json`, `report.md`, `summary.json`, `validation_w0/native8-r0.summary.json`, `validation_w1/mapped-r0.summary.json`, `worker_0/mapped-r0.summary.json`, `worker_0/mapped-r1.summary.json`, `worker_0/naive-r0.summary.json`; 9 additional files in this collection.
- [experiments/dflash_transfer_confirm512_20260905/results](<experiments/dflash_transfer_confirm512_20260905/results>) — 4 local files: `accounting.json`, `report.md`, `summary.json`, `superseded/summary_before_revalidation.json`.
- [experiments/dflash_transfer_confirm512_20260905/setup](<experiments/dflash_transfer_confirm512_20260905/setup>) — 3 local files: `accounting.json`, `code_hashes.json`, `jobs.json`.
- [experiments/dflash_transfer_confirm512_20260905/validation](<experiments/dflash_transfer_confirm512_20260905/validation>) — 2 local files: `analysis_check.json`, `gate.json`.

### dflash_transfer_cost_pilot_20260905

Location: [experiments/dflash_transfer_cost_pilot_20260905](<experiments/dflash_transfer_cost_pilot_20260905>).

Study guide: [experiments/dflash_transfer_cost_pilot_20260905/README.md](<experiments/dflash_transfer_cost_pilot_20260905/README.md>) — Qwen3 transfer pilot source.

**Code and scripts**

- [experiments/dflash_transfer_cost_pilot_20260905/common](<experiments/dflash_transfer_cost_pilot_20260905/common>): `benchmark.py`, `benchmark_final.py`, `benchmark_r1.py`, `capture_check.py`, `capture_check_r1.py`, `capture_features.py`, `capture_runtime.py`, `custom_check_v1.py`, `custom_check_v2.py`, `custom_check_v3.py`, `export_mapper.py`, `generate_rollouts.py`, `interface_cost.py`, `mapped_gate.py`, `mapped_worker.py`, `native_check.py`, `native_check_r1.py`, `numerical_audit.py`, `numerical_audit_r1.py`, `prepare_dataset.py`, `sitecustomize.py`, `summarize_pilot.py`, `train_mapper.py`, `transfer_runtime.py`, `verifier_audit.py`, `verifier_audit_profile_v0.py`, `verifier_contract.py`, `worker_metrics.py`, `worker_metrics_r2.py`.
- [experiments/dflash_transfer_cost_pilot_20260905/common/audit_extension](<experiments/dflash_transfer_cost_pilot_20260905/common/audit_extension>): `sitecustomize.py`.
- [experiments/dflash_transfer_cost_pilot_20260905/common/capture_extension](<experiments/dflash_transfer_cost_pilot_20260905/common/capture_extension>): `sitecustomize.py`.
- [experiments/dflash_transfer_cost_pilot_20260905/common/runtime_v1](<experiments/dflash_transfer_cost_pilot_20260905/common/runtime_v1>): `sitecustomize.py`, `transfer_runtime.py`.
- [experiments/dflash_transfer_cost_pilot_20260905/common/runtime_v3](<experiments/dflash_transfer_cost_pilot_20260905/common/runtime_v3>): `sitecustomize.py`, `transfer_runtime.py`.
- [experiments/dflash_transfer_cost_pilot_20260905/fast128](<experiments/dflash_transfer_cost_pilot_20260905/fast128>): `controls.sh`, `fit_and_eval.sh`, `generate_rollouts.py`, `probe.sh`, `report.sh`, `retain_features.py`, `summarize.py`, `worker_0.sh`, `worker_1.sh`.
- [experiments/dflash_transfer_cost_pilot_20260905/setup](<experiments/dflash_transfer_cost_pilot_20260905/setup>): `bootstrap.sh`, `capture_and_cost.sh`, `cost_r1.sh`, `custom_check_v1.sh`, `custom_check_v2.sh`, `custom_check_v3.sh`, `feature_fit_cost.sh`, `fetch_dataset.py`, `final_ar8.sh`, `final_four.sh`, `final_mapped.sh`, `final_report.sh`, `final_spec8.sh`, `native_check.sh`, `native_check_r1.sh`, `numerical_audit.sh`, `numerical_audit_r1.sh`, `train_full.sh`, `verifier_audit.sh`, `verifier_contract.sh`.

**Artifacts and supporting files**

- [experiments/dflash_transfer_cost_pilot_20260905](<experiments/dflash_transfer_cost_pilot_20260905>) — 4 local files: `FILES.md`, `README.md`, `source_manifest.json`, `state.json`.
- [experiments/dflash_transfer_cost_pilot_20260905/common](<experiments/dflash_transfer_cost_pilot_20260905/common>) — 4 local files: `config.json`, `pilot_resolved.json`, `dataset/manifest.json`, `dataset/selection.json`.
- [experiments/dflash_transfer_cost_pilot_20260905/evaluation](<experiments/dflash_transfer_cost_pilot_20260905/evaluation>) — 20 local files: `pilot_report.md`, `pilot_summary.json`, `cost32r1/ar4-r0.summary.json`, `cost32r1/ar8-r0.summary.json`, `cost32r1/naive-r0.summary.json`, `cost32r1/native4-r0.summary.json`, `cost32r1/native8-r0.summary.json`, `fast128/ar4-r0.provenance.json`; 12 additional files in this collection.
- [experiments/dflash_transfer_cost_pilot_20260905/fast128](<experiments/dflash_transfer_cost_pilot_20260905/fast128>) — 4 local files: `batch_gate.json`, `config.json`, `submitted_code_hashes.json`, `probe_rollouts/dev/00000.meta.json`.
- [experiments/dflash_transfer_cost_pilot_20260905/features](<experiments/dflash_transfer_cost_pilot_20260905/features>) — 2 local files: `RETENTION.json`, `retention_manifest.json`.
- [experiments/dflash_transfer_cost_pilot_20260905/results](<experiments/dflash_transfer_cost_pilot_20260905/results>) — 3 local files: `accounting.json`, `pilot_summary.json`, `superseded/pilot_summary_before_revalidation.json`.
- [experiments/dflash_transfer_cost_pilot_20260905/setup](<experiments/dflash_transfer_cost_pilot_20260905/setup>) — 7 local files: `accounting.json`, `job_manifest.json`, `model_provenance.json`, `runtime_versions.json`, `submitted_code_hashes.json`, `upstream_hashes.json`, `upstream_resolved_hashes.json`.
- [experiments/dflash_transfer_cost_pilot_20260905/variants](<experiments/dflash_transfer_cost_pilot_20260905/variants>) — 3 local files: `context_linear_16k/export.json`, `context_linear_16k/summary.json`, `context_linear_16k/export/config.json`.

### dflash_transformers_20260912

Location: [experiments/dflash_transformers_20260912](<experiments/dflash_transformers_20260912>).

Study guide: [experiments/dflash_transformers_20260912/README.md](<experiments/dflash_transformers_20260912/README.md>) — Transformers re-evaluation.

**Code and scripts**

- [experiments/dflash_transformers_20260912](<experiments/dflash_transformers_20260912>): `benchmark.py`, `collect_rerun.py`, `launch.py`, `launch_audit.py`, `launch_audit_math.py`, `launch_comparison.py`, `launch_full.py`, `launch_rerun.py`, `pack_assets.py`, `replicate_base.py`, `replicate_upstream.py`, `report_rerun.py`, `run.sh`, `summarize_comparison.py`, `sync.py`, `sync_rerun.py`.
- [experiments/dflash_transformers_20260912/setup](<experiments/dflash_transformers_20260912/setup>): `benchmark_before_eval_only.py`, `copy_node08.py`, `run_fp32_full128_8k.sh`.
- [experiments/dflash_transformers_20260912/upstream_audit/dflash](<experiments/dflash_transformers_20260912/upstream_audit/dflash>): `benchmark.py`, `cli.py`, `model.py`.

**Artifacts and supporting files**

- [experiments/dflash_transformers_20260912](<experiments/dflash_transformers_20260912>) — 1 local files: `README.md`.
- [experiments/dflash_transformers_20260912/assets](<experiments/dflash_transformers_20260912/assets>) — 1 local files: `manifest.json`.
- [experiments/dflash_transformers_20260912/measurements](<experiments/dflash_transformers_20260912/measurements>) — 97 local files: `kicad_bfloat16_full_auf_cap2048_part0.json`, `kicad_bfloat16_full_auf_cap2048_part1.json`, `kicad_bfloat16_full_auf_cap2048_part2.json`, `kicad_bfloat16_full_auf_cap2048_part3.json`, `kicad_bfloat16_full_frontier_repeat0_part0.json`, `kicad_bfloat16_full_frontier_repeat1_part0.json`, `kicad_bfloat16_full_native_cap2048_part0.json`, `kicad_bfloat16_full_native_cap2048_part1.json`; 89 additional files in this collection.
- [experiments/dflash_transformers_20260912/results](<experiments/dflash_transformers_20260912/results>) — 8 local files: `gsm8k_comparison.csv`, `gsm8k_comparison.json`, `manual_audit.md`, `manual_audit_selected.json`, `rerun_table.csv`, `rerun_table.json`, `rerun_table.md`, `token_difference_counts.json`.
- [experiments/dflash_transformers_20260912/setup](<experiments/dflash_transformers_20260912/setup>) — 21 local files: `audit_jobs.json`, `audit_math_jobs.json`, `base_job.json`, `code.tar.gz`, `comparison_jobs.json`, `gpu_policy_updates.json`, `jobs.json`, `jobs_tokenizer_attempt.json`; 13 additional files in this collection.
- [experiments/dflash_transformers_20260912/upstream_audit](<experiments/dflash_transformers_20260912/upstream_audit>) — 5 local files: `commits.json`, `findings.md`, `issue159_comments.json`, `issues.json`, `pyproject.toml`.
- [experiments/dflash_transformers_20260912/validation](<experiments/dflash_transformers_20260912/validation>) — 5 local files: `sampling_audit_summary.json`, `token_comparisons.json`, `upstream_base_515.json`, `upstream_driver_515.json`, `upstream_driver_shared.json`.
- [experiments/dflash_transformers_20260912/runtime_515](<experiments/dflash_transformers_20260912/runtime_515>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.
- [experiments/dflash_transformers_20260912/upstream](<experiments/dflash_transformers_20260912/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### dflash_workload_transfer_20260908

Location: [experiments/dflash_workload_transfer_20260908](<experiments/dflash_workload_transfer_20260908>).

**Code and scripts**

- [experiments/dflash_workload_transfer_20260908](<experiments/dflash_workload_transfer_20260908>): `analyze_completed.py`, `audit_data.py`, `boundary.py`, `capture.py`, `check.py`, `common.py`, `compress.py`, `control.py`, `control_node06.py`, `control_node07.py`, `controller.py`, `controller_node06.py`, `controller_node07.py`, `evaluate.py`, `evaluate_r2.py`, `finish_node07.py`, `format_metrics.py`, `generate.py`, `launch.py`, `launch_node06.py`, `launch_node07.py`, `migrate_node06.py`, `migrate_node07.py`, `model.py`, `node06_worker.py`, `position_metrics.py`, `prepare.py`, `probe.py`, `probe_node07.py`, `report.py`, `report_node06.py`, `report_node07.py`, `resume_node07.py`, `run_full.py`, `run_full_node07.py`, `run_node06.py`, `start.py`, `start_node07.py`, `train.py`.
- [experiments/dflash_workload_transfer_20260908/setup](<experiments/dflash_workload_transfer_20260908/setup>): `ar_math_base.sh`, `ar_math_math.sh`, `ar_math_math_resume1.sh`, `ar_subtitle_base.sh`, `ar_subtitle_subtitle.sh`, `audit_data.sh`, `capture_0.sh`, `capture_1.sh`, `capture_2.sh`, `capture_3.sh`, `capture_probe.sh`, `compress.sh`, `export_check_draft_r3.sh`, `export_check_fusion_r56.sh`, `finish_bundle_0.sh`, `finish_bundle_1.sh`, `finish_bundle_2.sh`, `finish_bundle_3.sh`, `fit_draft_r3.sh`, `fit_fusion_r56.sh`, `full_math_base_math_fusion.sh`, `full_math_base_original.sh`, `full_math_base_subtitle_fusion.sh`, `full_math_math_math_body.sh`, `full_math_math_math_fusion.sh`, `full_math_math_math_rank2.sh`, `full_math_math_original.sh`, `full_math_math_subtitle_body.sh`, `full_math_math_subtitle_fusion.sh`, `full_math_math_subtitle_rank2.sh`, `full_subtitle_base_math_fusion.sh`, `full_subtitle_base_original.sh`, `full_subtitle_base_subtitle_fusion.sh`, `full_subtitle_subtitle_math_body.sh`, `full_subtitle_subtitle_math_fusion.sh`, `full_subtitle_subtitle_math_rank2.sh`, `full_subtitle_subtitle_original.sh`, `full_subtitle_subtitle_subtitle_body.sh`, `full_subtitle_subtitle_subtitle_fusion.sh`, `full_subtitle_subtitle_subtitle_rank2.sh`, `fullcheck_math_base_math_fusion.sh`, `fullcheck_math_base_original.sh`, `fullcheck_math_base_subtitle_fusion.sh`, `fullcheck_math_math_math_body.sh`, `fullcheck_math_math_math_fusion.sh`, `fullcheck_math_math_math_rank2.sh`, `fullcheck_math_math_original.sh`, `fullcheck_math_math_subtitle_body.sh`, `fullcheck_math_math_subtitle_fusion.sh`, `fullcheck_math_math_subtitle_rank2.sh`, `fullcheck_subtitle_base_math_fusion.sh`, `fullcheck_subtitle_base_original.sh`, `fullcheck_subtitle_base_subtitle_fusion.sh`, `fullcheck_subtitle_subtitle_math_body.sh`, `fullcheck_subtitle_subtitle_math_fusion.sh`, `fullcheck_subtitle_subtitle_math_rank2.sh`, `fullcheck_subtitle_subtitle_original.sh`, `fullcheck_subtitle_subtitle_subtitle_body.sh`, `fullcheck_subtitle_subtitle_subtitle_fusion.sh`, `fullcheck_subtitle_subtitle_subtitle_rank2.sh`, `generate_0.sh`, `generate_1.sh`, `generate_2.sh`, `generate_3.sh`, `length_probe.sh`, `length_probe_node07.sh`, `node06_all_evaluations.sh`, `position_math_math.sh`, `position_subtitle_base.sh`, `position_subtitle_subtitle.sh`, `rollout_probe.sh`, `rollout_probe_node07.sh`, `train_check_draft_r3.sh`, `train_check_fusion_r56.sh`, `vllm_metrics_reader.py`, `vllm_spec_decode_metrics.py`.

**Artifacts and supporting files**

- [experiments/dflash_workload_transfer_20260908](<experiments/dflash_workload_transfer_20260908>) — 1 local files: `state.json`.
- [experiments/dflash_workload_transfer_20260908/features](<experiments/dflash_workload_transfer_20260908/features>) — 1 local files: `check_subtitle/00000.json`.
- [experiments/dflash_workload_transfer_20260908/measurements](<experiments/dflash_workload_transfer_20260908/measurements>) — 57 local files: `check_r3_subtitle_subtitle_subtitle_body/mapped.json`, `check_r3_subtitle_subtitle_subtitle_fusion/mapped.json`, `full_math_base_ar/ar.json`, `full_math_math_ar/ar.json`, `full_math_math_math_body/mapped.json`, `full_math_math_math_fusion/mapped.json`, `full_math_math_math_rank2/mapped.json`, `full_math_math_original/native.json`; 49 additional files in this collection.
- [experiments/dflash_workload_transfer_20260908/modules](<experiments/dflash_workload_transfer_20260908/modules>) — 3 local files: `full/draft_r3/summary.json`, `full/fusion_r56/summary.json`, `full/fusion_svd2/summary.json`.
- [experiments/dflash_workload_transfer_20260908/results](<experiments/dflash_workload_transfer_20260908/results>) — 6 local files: `acceptance_positions.csv`, `acceptance_positions.png`, `acceptance_positions.svg`, `analysis.json`, `gpu_usage.json`, `transfer.json`.
- [experiments/dflash_workload_transfer_20260908/rollouts](<experiments/dflash_workload_transfer_20260908/rollouts>) — 2 local files: `check_length/00000.json`, `check_subtitle/00000.json`.
- [experiments/dflash_workload_transfer_20260908/setup](<experiments/dflash_workload_transfer_20260908/setup>) — 14 local files: `contract.json`, `eval_bundles.json`, `jobs.json`, `math_eval.json`, `migration_filelist.txt`, `migration_node06_files.json`, `migration_node07.json`, `migration_node07_files.json`; 6 additional files in this collection.
- [experiments/dflash_workload_transfer_20260908/validation](<experiments/dflash_workload_transfer_20260908/validation>) — 23 local files: `ar_math_math_timeout_partial.json`, `ar_resume.json`, `boundary_draft_r3.json`, `boundary_fusion_r56.json`, `check_r3_draft_r3.json`, `check_r3_fusion_r56.json`, `final_format_audit.json`, `full_data.json`; 15 additional files in this collection.

### kicad_erc_accuracy_20260918

Location: [experiments/kicad_erc_accuracy_20260918](<experiments/kicad_erc_accuracy_20260918>).

**Code and scripts**

- [experiments/kicad_erc_accuracy_20260918](<experiments/kicad_erc_accuracy_20260918>): `score.py`.

**Artifacts and supporting files**

- [experiments/kicad_erc_accuracy_20260918/results](<experiments/kicad_erc_accuracy_20260918/results>) — 1 local files: `erc8192.json`.
- [experiments/kicad_erc_accuracy_20260918/upstream](<experiments/kicad_erc_accuracy_20260918/upstream>) — vendored implementation/environment/cache; recursive contents omitted to avoid conflating dependencies with experiment code.

### phase1_eagle_auf_20260916

Location: [experiments/phase1_eagle_auf_20260916](<experiments/phase1_eagle_auf_20260916>).

Study guide: [experiments/phase1_eagle_auf_20260916/README.md](<experiments/phase1_eagle_auf_20260916/README.md>) — Phase1 EAGLE3 AUF correction.

**Code and scripts**

- [experiments/phase1_eagle_auf_20260916](<experiments/phase1_eagle_auf_20260916>): `diagnose.py`, `evaluate.py`, `submit.py`, `train.py`, `worker.sh`.

**Artifacts and supporting files**

- [experiments/phase1_eagle_auf_20260916](<experiments/phase1_eagle_auf_20260916>) — 2 local files: `README.md`, `launches.json`.
- [experiments/phase1_eagle_auf_20260916/gate](<experiments/phase1_eagle_auf_20260916/gate>) — 3 local files: `kicad/summary.json`, `math/summary.json`, `nanocoder/summary.json`.
- [experiments/phase1_eagle_auf_20260916/measurements](<experiments/phase1_eagle_auf_20260916/measurements>) — 11 local files: `kicad_eagle.json`, `kicad_eagle_part0.json`, `kicad_eagle_part1.json`, `kicad_eagle_part2.json`, `kicad_eagle_part3.json`, `math_eagle.json`, `math_eagle_part0.json`, `math_eagle_part1.json`; 3 additional files in this collection.
- [experiments/phase1_eagle_auf_20260916/runs](<experiments/phase1_eagle_auf_20260916/runs>) — 3 local files: `kicad/summary.json`, `math/summary.json`, `nanocoder/summary.json`.
- [experiments/phase1_eagle_auf_20260916/validation](<experiments/phase1_eagle_auf_20260916/validation>) — 3 local files: `kicad.json`, `math.json`, `nanocoder.json`.
- [experiments/phase1_eagle_auf_20260916/validation_eval](<experiments/phase1_eagle_auf_20260916/validation_eval>) — 9 local files: `kicad_disagreements.json`, `kicad_eagle.json`, `kicad_posterior_audit.json`, `math_disagreements.json`, `math_eagle.json`, `math_posterior_audit.json`, `nanocoder_disagreements.json`, `nanocoder_eagle.json`; 1 additional files in this collection.

### phase1_extensions_20260916

Location: [experiments/phase1_extensions_20260916](<experiments/phase1_extensions_20260916>).

Study guide: [experiments/phase1_extensions_20260916/README.md](<experiments/phase1_extensions_20260916/README.md>) — Phase 1 extensions — launched after GPU preflight.

**Code and scripts**

- [experiments/phase1_extensions_20260916](<experiments/phase1_extensions_20260916>): `audit_assets.py`, `capture_eagle.py`, `evaluate.py`, `modules.py`, `parallel_kicad.py`, `preflight_worker.sh`, `queue_domain.py`, `submit.py`, `train_eagle.py`, `train_mlp.py`, `validate_interfaces.py`, `worker.sh`.

**Artifacts and supporting files**

- [experiments/phase1_extensions_20260916](<experiments/phase1_extensions_20260916>) — 8 local files: `README.md`, `kicad_chain.json`, `kicad_parallel_launch.json`, `launches.json`, `manifest.json`, `math_chain.json`, `nanocoder_chain.json`, `parallel_kicad.log`.
- [experiments/phase1_extensions_20260916/eagle](<experiments/phase1_extensions_20260916/eagle>) — 12 local files: `modules/kicad/summary.json`, `modules/math/summary.json`, `modules/nanocoder/summary.json`, `paired/kicad/worker_0.json`, `paired/math/worker_0.json`, `paired/nanocoder/worker_0.json`, `validation/kicad_approved.json`, `validation/math_approved.json`; 4 additional files in this collection.
- [experiments/phase1_extensions_20260916/measurements](<experiments/phase1_extensions_20260916/measurements>) — 14 local files: `kicad_eagle.json`, `kicad_eagle_part0.json`, `kicad_eagle_part1.json`, `kicad_eagle_part2.json`, `kicad_eagle_part3.json`, `kicad_eagle_part4.json`, `kicad_eagle_part5.json`, `kicad_eagle_part6.json`; 6 additional files in this collection.
- [experiments/phase1_extensions_20260916/mlp](<experiments/phase1_extensions_20260916/mlp>) — 3 local files: `modules/kicad/maps_full/summary.json`, `modules/math/maps_full/summary.json`, `modules/nanocoder/maps_full/summary.json`.
- [experiments/phase1_extensions_20260916/validation](<experiments/phase1_extensions_20260916/validation>) — 10 local files: `kicad_eagle_eval.json`, `kicad_mlp_eval.json`, `kicad_mlp_train.json`, `kicad_parallel.json`, `math_eagle_eval.json`, `math_mlp_eval.json`, `math_mlp_train.json`, `nanocoder_eagle_eval.json`; 2 additional files in this collection.
- [experiments/phase1_extensions_20260916/validation_eval](<experiments/phase1_extensions_20260916/validation_eval>) — 6 local files: `kicad_eagle.json`, `kicad_mlp.json`, `math_eagle.json`, `math_mlp.json`, `nanocoder_eagle.json`, `nanocoder_mlp.json`.
- [experiments/phase1_extensions_20260916/validation_fits](<experiments/phase1_extensions_20260916/validation_fits>) — 3 local files: `mlp/modules/kicad/maps_full/summary.json`, `mlp/modules/math/maps_full/summary.json`, `mlp/modules/nanocoder/maps_full/summary.json`.


## Shared code, paper builds, model staging and operational support

### scripts/

- [scripts/analyze_scaling.py](<scripts/analyze_scaling.py>)
- [scripts/build_phase_reports.py](<scripts/build_phase_reports.py>)
- [scripts/consolidate_agreement.py](<scripts/consolidate_agreement.py>)
- [scripts/plot_scaling.py](<scripts/plot_scaling.py>)
- [scripts/report_ablation.py](<scripts/report_ablation.py>)
- [scripts/report_eagle.py](<scripts/report_eagle.py>)
- [scripts/report_extensions_20260916.py](<scripts/report_extensions_20260916.py>)
- [scripts/report_fivew_mechanism.py](<scripts/report_fivew_mechanism.py>)
- [scripts/report_incomplete.py](<scripts/report_incomplete.py>)
- [scripts/report_mixture.py](<scripts/report_mixture.py>)
- [scripts/report_qwen8b.py](<scripts/report_qwen8b.py>)
- [scripts/report_scaling.py](<scripts/report_scaling.py>)
- [scripts/report_scaling_experiment.py](<scripts/report_scaling_experiment.py>)
- [scripts/report_scaling_repeats.py](<scripts/report_scaling_repeats.py>)

### tools/

- [tools/audit_research_artifacts.py](<tools/audit_research_artifacts.py>)
- [tools/backup_deduplicated.py](<tools/backup_deduplicated.py>)
- [tools/backup_node06_driver.py](<tools/backup_node06_driver.py>)
- [tools/backup_node06_inventory.py](<tools/backup_node06_inventory.py>)
- [tools/backup_result_files.py](<tools/backup_result_files.py>)
- [tools/backup_stream.py](<tools/backup_stream.py>)
- [tools/build_directory_structure.py](<tools/build_directory_structure.py>)
- [tools/cleanup_research_workspace.py](<tools/cleanup_research_workspace.py>)
- [tools/index_research_workspace.py](<tools/index_research_workspace.py>)
- [tools/map_phase_studies.py](<tools/map_phase_studies.py>)
- [tools/migrate_auf512_node06.py](<tools/migrate_auf512_node06.py>)
- [tools/recover_audited_sources.py](<tools/recover_audited_sources.py>)
- [tools/sync_node_sources.py](<tools/sync_node_sources.py>)

### paper/

- [paper/README.md](<paper/README.md>)
- [paper/agreement_note.tex](<paper/agreement_note.tex>)
- [paper/architecture_figure.tex](<paper/architecture_figure.tex>)
- [paper/audit_reading.py](<paper/audit_reading.py>)
- [paper/auf_probe_methods.tex](<paper/auf_probe_methods.tex>)
- [paper/build.sh](<paper/build.sh>)
- [paper/build_assets.py](<paper/build_assets.py>)
- [paper/build_deployment_metrics.py](<paper/build_deployment_metrics.py>)
- [paper/build_history.py](<paper/build_history.py>)
- [paper/build_joint_assets.py](<paper/build_joint_assets.py>)
- [paper/build_narrative_assets.py](<paper/build_narrative_assets.py>)
- [paper/build_output.txt](<paper/build_output.txt>)
- [paper/check_submission.py](<paper/check_submission.py>)
- [paper/data](<paper/data>) — collection.
- [paper/evidence_audit_20260914](<paper/evidence_audit_20260914>) — collection.
- [paper/extensions_build.log](<paper/extensions_build.log>)
- [paper/extensions_new.tex](<paper/extensions_new.tex>)
- [paper/extra_sweep_tables.py](<paper/extra_sweep_tables.py>)
- [paper/figures](<paper/figures>) — collection.
- [paper/final_lora_audit.md](<paper/final_lora_audit.md>)
- [paper/final_lora_build.log](<paper/final_lora_build.log>)
- [paper/generate_sweep.py](<paper/generate_sweep.py>)
- [paper/generated](<paper/generated>) — collection.
- [paper/historical_results.tex](<paper/historical_results.tex>)
- [paper/history_build.log](<paper/history_build.log>)
- [paper/history_contracts.tex](<paper/history_contracts.tex>)
- [paper/history_format.py](<paper/history_format.py>)
- [paper/history_steering.tex](<paper/history_steering.tex>)
- [paper/joint_audit_appendix.tex](<paper/joint_audit_appendix.tex>)
- [paper/joint_build.log](<paper/joint_build.log>)
- [paper/joint_transfer.tex](<paper/joint_transfer.tex>)
- [paper/latest_methods.tex](<paper/latest_methods.tex>)
- [paper/latest_results.tex](<paper/latest_results.tex>)
- [paper/main.bbl](<paper/main.bbl>)
- [paper/main.blg](<paper/main.blg>)
- [paper/main.log](<paper/main.log>)
- [paper/main.out](<paper/main.out>)
- [paper/main.pdf](<paper/main.pdf>)
- [paper/main.tex](<paper/main.tex>)
- [paper/methods.tex](<paper/methods.tex>)
- [paper/new_methods.tex](<paper/new_methods.tex>)
- [paper/new_results.tex](<paper/new_results.tex>)
- [paper/output_audit.tex](<paper/output_audit.tex>)
- [paper/package_sources.py](<paper/package_sources.py>)
- [paper/package_sweep.py](<paper/package_sweep.py>)
- [paper/paper_sources.zip](<paper/paper_sources.zip>)
- [paper/phase2](<paper/phase2>) — collection.
- [paper/plot_sweep.py](<paper/plot_sweep.py>)
- [paper/pooled_methods.tex](<paper/pooled_methods.tex>)
- [paper/reading_text.txt](<paper/reading_text.txt>)
- [paper/reconstruction.tex](<paper/reconstruction.tex>)
- [paper/references.bib](<paper/references.bib>)
- [paper/refresh_evidence.py](<paper/refresh_evidence.py>)
- [paper/related_comparison.tex](<paper/related_comparison.tex>)
- [paper/steering_the_draft.pdf](<paper/steering_the_draft.pdf>)
- [paper/steering_the_draft_source.zip](<paper/steering_the_draft_source.zip>)
- [paper/style](<paper/style>) — collection.
- [paper/submission_audit.json](<paper/submission_audit.json>)
- [paper/submission_review.md](<paper/submission_review.md>)
- [paper/sweep_appendix.tex](<paper/sweep_appendix.tex>)
- [paper/verified_history.tex](<paper/verified_history.tex>)
- [paper/verify.py](<paper/verify.py>)
- [paper/verify_history.py](<paper/verify_history.py>)
- [paper/verify_sweep.py](<paper/verify_sweep.py>)
- [paper/versions](<paper/versions>) — collection.
- [paper/data/history](<paper/data/history>): `unabridged_render.tex`.
- [paper/evidence_audit_20260914](<paper/evidence_audit_20260914>): `audit_lora_outputs.py`, `audit_primary.py`, `audit_shared.py`, `reconcile.py`.
- [paper/evidence_audit_20260914/shared/transfer-reproduction-20260907/full-package/src](<paper/evidence_audit_20260914/shared/transfer-reproduction-20260907/full-package/src>): `mapper.py`, `metrics.py`, `sampling.py`, `train.py`.
- [paper/generated](<paper/generated>): `all_results.tex`, `auf_probe_main.tex`, `deployment_metrics.tex`, `evidence_counts.tex`, `history_results.tex`, `joint_diagnostics.tex`.
- [paper/generated/sweep](<paper/generated/sweep>): `ablation_kicad.tex`, `ablation_math.tex`, `ablation_nanocoder.tex`, `controls.tex`, `eagle.tex`, `eight_standalone.tex`, `geometry_math.tex`, `geometry_nanocoder.tex`, `gradient_math.tex`, `gradient_nanocoder.tex`, `main_arch.tex`, `main_serving.tex`, `operational_qwen4b.tex`, `operational_qwen8b.tex`, `probes_math.tex`, `probes_nanocoder.tex`, `scaling_kicad.tex`, `scaling_math.tex`, `scaling_nanocoder.tex`, `serving_qwen4b.tex`, `serving_qwen8b.tex`, `uncertainty_kicad.tex`, `uncertainty_math.tex`, `uncertainty_nanocoder.tex`, `verified_vllm_scaling.tex`.
- [paper/phase2](<paper/phase2>): `agreement_note.tex`, `appendix.tex`, `build.sh`, `build_assets.py`, `check_paper.py`, `collect_serving.py`, `extensions_new.tex`, `main.tex`, `package_source.py`, `references.bib`, `update_serving_report.py`.
- [paper/phase2/generated](<paper/phase2/generated>): `ar_inventory.tex`, `collection_costs.tex`, `legacy_serving_31.tex`, `legacy_serving_35.tex`, `legacy_serving_37.tex`, `legacy_serving_38.tex`, `lora_coverage.tex`, `probe_00.tex`, `probe_01.tex`, `probe_02.tex`, `probe_03.tex`, `probe_04.tex`, `probe_05.tex`, `probe_06.tex`, `probe_07.tex`, `probe_08.tex`, `probe_09.tex`, `probe_10.tex`, `probe_11.tex`, `probe_12.tex`, `probe_13.tex`, `probe_14.tex`, `probe_15.tex`, `result_00_comparisons.tex`, `result_00_cost.tex`, `result_00_performance.tex`, `result_05.tex`, `result_08.tex`, `result_09.tex`, `result_10.tex`, `result_26.tex`, `result_27.tex`, `scaling_all.tex`, `scaling_main.tex`, `serving_accounting.tex`, `serving_ar_comparisons.tex`, `serving_latency.tex`, `serving_main.tex`, `serving_other.tex`, `serving_survival.tex`, `serving_t1.tex`, `t1_ar.tex`, `transfer_main.tex`, `transfer_pooled.tex`.
- [paper/style](<paper/style>): `iclr2027_conference.tex`, `math_commands.tex`, `official_template.tex`.

### papers/

- [papers/README.md](<papers/README.md>)
- [papers/manual_semantic_audit_provenance.json](<papers/manual_semantic_audit_provenance.json>)
- [papers/markdown_coverage.json](<papers/markdown_coverage.json>)
- [papers/mechanistic_coverage.md](<papers/mechanistic_coverage.md>)
- [papers/phase1.pdf](<papers/phase1.pdf>)
- [papers/phase2.pdf](<papers/phase2.pdf>)
- [papers/phase2_source.zip](<papers/phase2_source.zip>)

### diagnostics/

- [diagnostics/dflash_determinism_20260912](<diagnostics/dflash_determinism_20260912>) — collection.
- [diagnostics/dflash_upstream_vllm_20260914](<diagnostics/dflash_upstream_vllm_20260914>) — collection.
- [diagnostics/naive_live_once_20260905](<diagnostics/naive_live_once_20260905>) — collection.
- [diagnostics/transformers_native_ar_short_20260914](<diagnostics/transformers_native_ar_short_20260914>) — collection.
- [diagnostics/vllm_native_mapper_20260914](<diagnostics/vllm_native_mapper_20260914>) — collection.
- [diagnostics/vllm_native_mapper_20260914_r2](<diagnostics/vllm_native_mapper_20260914_r2>) — collection.
- [diagnostics/vllm_native_mapper_20260914_r3](<diagnostics/vllm_native_mapper_20260914_r3>) — collection.
- [diagnostics/vllm_native_mapper_20260914_r4](<diagnostics/vllm_native_mapper_20260914_r4>) — collection.
- [diagnostics/dflash_determinism_20260912](<diagnostics/dflash_determinism_20260912>): `benchmark.py`, `collect.py`, `compare.py`, `launch.py`, `run.sh`.
- [diagnostics/dflash_upstream_vllm_20260914](<diagnostics/dflash_upstream_vllm_20260914>): `client.py`, `launch.py`, `run.sh`.
- [diagnostics/naive_live_once_20260905](<diagnostics/naive_live_once_20260905>): `benchmark.py`, `controller.py`, `run_once.py`.
- [diagnostics/naive_live_once_20260905/setup](<diagnostics/naive_live_once_20260905/setup>): `check.sh`, `worker_0.sh`, `worker_1.sh`.
- [diagnostics/transformers_native_ar_short_20260914](<diagnostics/transformers_native_ar_short_20260914>): `compare.py`, `run.sh`.
- [diagnostics/vllm_native_mapper_20260914](<diagnostics/vllm_native_mapper_20260914>): `benchmark.py`, `run.sh`.
- [diagnostics/vllm_native_mapper_20260914_r2](<diagnostics/vllm_native_mapper_20260914_r2>): `benchmark.py`, `run.sh`.
- [diagnostics/vllm_native_mapper_20260914_r3](<diagnostics/vllm_native_mapper_20260914_r3>): `benchmark.py`, `collect.py`, `launch.py`, `run.sh`.
- [diagnostics/vllm_native_mapper_20260914_r4](<diagnostics/vllm_native_mapper_20260914_r4>): `benchmark.py`, `collect.py`, `launch.py`, `run.sh`.

### model_staging/

- [model_staging/.hf_cache](<model_staging/.hf_cache>) — collection.
- [model_staging/adapter_reviews](<model_staging/adapter_reviews>) — collection.
- [model_staging/dflash_qwen3_4b](<model_staging/dflash_qwen3_4b>) — collection.
- [model_staging/dflash_qwen3_8b](<model_staging/dflash_qwen3_8b>) — collection.
- [model_staging/eagle3_qwen3_4b](<model_staging/eagle3_qwen3_4b>) — collection.
- [model_staging/eagle3_qwen3_8b](<model_staging/eagle3_qwen3_8b>) — collection.
- [model_staging/nanocoder_v1](<model_staging/nanocoder_v1>) — collection.
- [model_staging/qwen3_4b_coding_lora_20260908](<model_staging/qwen3_4b_coding_lora_20260908>) — collection.
- [model_staging/qwen3_4b_lora_20260906](<model_staging/qwen3_4b_lora_20260906>) — collection.
- [model_staging/qwen3_4b_math_lora_20260906](<model_staging/qwen3_4b_math_lora_20260906>) — collection.
- [model_staging/qwen3_4b_subtitle_lora_20260908](<model_staging/qwen3_4b_subtitle_lora_20260908>) — collection.
- [model_staging/qwen3_8b_loras](<model_staging/qwen3_8b_loras>) — collection.

### research/

- [research/2026-09-10_steering_prior_art.md](<research/2026-09-10_steering_prior_art.md>)
- [research/lora_selection_20260907](<research/lora_selection_20260907>) — collection.

### sources/

- [sources/dflash-0.1.0](<sources/dflash-0.1.0>) — collection.

### maintenance/

- [maintenance/repository_cleanup_20260918](<maintenance/repository_cleanup_20260918>) — collection.
- [maintenance/cache_cleanup_20260921](<maintenance/cache_cleanup_20260921>) — dependency audit and receipts for the earlier LoRA feature-cache cleanup.
- [maintenance/cache_cleanup_20260923](<maintenance/cache_cleanup_20260923>) — exact allowlist, compressed inventories, filesystem measurements, and receipts for the E2/T1 matched-domain feature cleanup.
- [maintenance/scratch_cleanup_20260919](<maintenance/scratch_cleanup_20260919>) — collection.

## Archives, snapshots and reference-only material

- `documentation_archive/`: historical plans, result presentations and agreement wording; use root reports for current navigation. `phase2_plan_before_stop_20260914.md` preserves an earlier plan, not current authorization.
- `node_inventory/`: dated metadata inventories, source snapshots and synchronization manifests for older nodes. `FILES.txt` files enumerate their captured paths; `inventory.json` and `sync_manifest.json` preserve sizes/classification/sync decisions.
- `results_backup/`: dated backups, often duplicates of scientific evidence; not independent repeated experiments.
- Root `FILES.txt`: current local file listing, regenerated during cleanup; historical node-specific listings remain under `node_inventory/`.
- `dflash.pdf`, `relay_spec.pdf`, `exp.pdf`: reference PDFs. `aryama.md` indexes collaborator assets; excluded collaborator experiments must not silently fill canonical five-map tables.
- `wheelhouse/`: retained environment resolution/requirement metadata. Unneeded staging executables and first-party Python/test bytecode caches were removed; installed environments and compilation caches remain intact.
- Root credential/account/username files and editor logs are intentionally omitted from research indexing; no contents were read.

## Paper build and reproducibility map

Phase 1 source is `paper/main.tex`, built via `paper/build.sh`, with `references.bib`, method/result/probe TeX, `generated/`, `figures/`, and copied evidence in `data/`. Phase 2 source/build are `paper/phase2/main.tex` and `paper/phase2/build.sh`, with their own references, generated assets, data, figures and coverage audit. Reader PDFs are `papers/phase1.pdf` and `papers/phase2.pdf`; intermediate `paper/main.pdf` and `paper/phase2/main.pdf` are build products. `papers/phase2_source.zip` and source ZIPs in `paper/` are packaged snapshots, not automatically live mirrors.

`scripts/build_phase_reports.py` builds consolidated report documents; `scripts/report_extensions_20260916.py` handles extension reporting. `papers/markdown_coverage.json`, `papers/mechanistic_coverage.md`, `paper/phase2/result_coverage.json`, and the paper audit files document their own audited snapshots. Later raw results, including the September 18 FP32 comparison, must be explicitly integrated before claiming those PDFs contain them.

## Maintaining this catalogue

`tools/index_research_workspace.py` regenerates this document's local path catalogue and retains the historical inventory appendix. It does not launch jobs, change models, inspect credentials, follow symlinks, or mutate experimental artifacts. The manually curated scientific/remote snapshot sections require a fresh evidence audit when new runs arrive.

`tools/build_directory_structure.py` is now a compatibility entry point for the same safe indexer. The old source-deleting implementation has been removed.

Some root plans and extension introductions still carry historical launch/queued wording. Read the result table and source completion records rather than interpreting those introductions as live scheduler state. This update changes the catalogue, not those scientific reports or job policies.

## Historical node06/node12 inventory (September 11 snapshot)

The following retained inventories are historical evidence only. Their paths, byte counts and synchronization decisions were not revalidated on node06/node12 during this update. They do not describe current job status or current node free space.


The following retained inventories are historical evidence only. Their paths, byte counts and synchronization decisions were not revalidated on node06/node12 during this update. They do not describe current job status or current node free space.


The following retained inventories are historical evidence only. Their paths, byte counts and synchronization decisions were not revalidated on node06/node12 during this update. They do not describe current job status or current node free space.


## Node source snapshots

- **node06**: 2450 source/support files; 54 missing files added, 2341 identical, 55 differing local files preserved. [Full inventory](node_inventory/node06/FILES.txt), [sync decisions](node_inventory/node06/sync_manifest.json), [source snapshot](node_inventory/node06/sources/).
- **node12**: 2184 source/support files; 455 missing files added, 1711 identical, 18 differing local files preserved. [Full inventory](node_inventory/node12/FILES.txt), [sync decisions](node_inventory/node12/sync_manifest.json), [source snapshot](node_inventory/node12/sources/).

## node06: artifacts and logs

[Every inventoried path, size and symlink target](node_inventory/node06/FILES.txt). Sizes below sum regular file lengths (not disk allocation); symlinks are not double-counted. Large collections are summarized, with example filenames taken from the actual inventory.

```text
/tmp/yashas.kotre/spec_decode/
  datasets/hf_cache  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    hf_cache
  experiment_logs/2026-09-09_dflash_coding_diagnosis.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_coding_diagnosis.md
  experiment_logs/2026-09-09_dflash_cs_awq.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_cs_awq.md
  experiment_logs/2026-09-09_dflash_cs_moe.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_cs_moe.md
  experiment_logs/2026-09-09_dflash_fusion_interpretability.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_fusion_interpretability.md
  experiment_logs/2026-09-09_dflash_moe_deployment.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_moe_deployment.md
  experiment_logs/2026-09-09_dflash_multilora_serving.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_multilora_serving.md
  experiment_logs/2026-09-09_dflash_nanocoder.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_nanocoder.md
  experiment_logs/2026-09-09_dflash_nanocoder_dense.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_nanocoder_dense.md
  experiment_logs/2026-09-09_dflash_nanocoder_diagnosis.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_nanocoder_diagnosis.md
  experiment_logs/2026-09-09_dflash_nanocoder_scaling.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-09_dflash_nanocoder_scaling.md
  experiment_logs/2026-09-10_dflash_auf_scale.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-10_dflash_auf_scale.md
  experiment_logs/2026-09-10_dflash_kicad_auf_data_scale.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-10_dflash_kicad_auf_data_scale.md
  experiment_logs/2026-09-11_dflash_auf_mapper_probes.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-11_dflash_auf_mapper_probes.md
  experiment_logs/2026-09-11_dflash_auf_mixture.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-11_dflash_auf_mixture.md
  experiment_logs/2026-09-11_dflash_auf_target_router.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-11_dflash_auf_target_router.md
  experiment_logs/2026-09-11_dflash_body_auf_baseline.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-11_dflash_body_auf_baseline.md
  experiment_logs/2026-09-11_dflash_nanocoder_sampled_auf.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-11_dflash_nanocoder_sampled_auf.md
  experiment_logs/2026-09-11_dflash_pooled_mixture.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-11_dflash_pooled_mixture.md
  experiment_logs/2026-09-11_dflash_pooled_target_router.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-11_dflash_pooled_target_router.md
  experiments/dflash_auf_domains_20260910/audit_cache.py  [1 entries; 0.00 MiB; 1 artifact]
    audit_cache.py
  experiments/dflash_auf_domains_20260910/exports  [8 entries; 4.00 GiB; 8 artifact]
    kicad/fusion_r56/config.json
    kicad/fusion_r56/model.safetensors
    kicad_check/fusion_r56/config.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_auf_domains_20260910/measurements  [46 entries; 69.20 MiB; 46 artifact]
    kicad_cap_gate_auf/mapped.json
    kicad_full_auf/mapped_part0.json
    kicad_full_auf/mapped_part1.json
    ... 43 more entries in node06/FILES.txt
  experiments/dflash_auf_domains_20260910/modules  [8 entries; 26.27 MiB; 8 artifact]
    kicad/fusion_r56/final.pt
    kicad/fusion_r56/progress.json
    kicad/fusion_r56/resume.pt
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_auf_domains_20260910/results  [1 entries; 0.01 MiB; 1 artifact]
    resources.json
  experiments/dflash_auf_domains_20260910/setup  [21 entries; 7.30 MiB; 2 artifact, 1 excluded_cache_directory, 18 log]
    ar_kicad.json
    audit_cache.sh
    eval_kicad_n4_0-30758.log
    ... 18 more entries in node06/FILES.txt
  experiments/dflash_auf_domains_20260910/validation  [6 entries; 0.05 MiB; 6 artifact]
    cache.json
    kicad_fusion_r56_check.json
    kicad_support.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/exports  [36 entries; 18.02 GiB; 36 artifact]
    check_kicad/body_r16/config.json
    check_kicad/body_r16/model.safetensors
    check_math/body_r16/config.json
    ... 33 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/features  [6 entries; 0.00 MiB; 6 symlink]
    check_kicad -> /tmp/yashas.kotre/spec_decode/experiments/dflash_pooled_auf_20260911/features/check_kicad
    check_math -> /tmp/yashas.kotre/spec_decode/experiments/dflash_pooled_auf_20260911/features/check_math
    check_nanocoder -> /tmp/yashas.kotre/spec_decode/experiments/dflash_pooled_auf_20260911/features/check_nanocoder
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/measurements  [48 entries; 38.33 MiB; 48 artifact]
    kicad_body/mapped_part0.json
    kicad_body/mapped_part1.json
    kicad_body/mapped_part2.json
    ... 45 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/modules  [57 entries; 1.08 GiB; 57 artifact]
    check_kicad/body_r16/final.pt
    check_kicad/body_r16/progress.json
    check_kicad/body_r16/summary.json
    ... 54 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/results  [9 entries; 78.65 MiB; 9 artifact]
    2026-09-11_dflash_auf_mapper_probes.md
    2026-09-11_dflash_body_auf_baseline.md
    body_summary.json
    ... 6 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/setup  [29 entries; 74.04 MiB; 9 artifact, 20 log]
    body_eval_gate-31282.log
    body_train_gate-31278.log
    collect_reports-31310.log
    ... 26 more entries in node06/FILES.txt
  experiments/dflash_auf_followup_20260911/validation  [12 entries; 5.64 MiB; 12 artifact]
    body_check_kicad.json
    body_check_math.json
    body_check_nanocoder.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_auf_live_probes_20260911/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_auf_live_probes_20260911/exports  [60 entries; 24.03 GiB; 60 artifact]
    kicad/centered/config.json
    kicad/centered/context_bias.pt
    kicad/centered/model.safetensors
    ... 57 more entries in node06/FILES.txt
  experiments/dflash_auf_live_probes_20260911/measurements  [25 entries; 42.74 MiB; 25 artifact]
    kicad_gate_centered/mapped.json
    kicad_gate_mean/mapped.json
    kicad_gate_radial/mapped.json
    ... 22 more entries in node06/FILES.txt
  experiments/dflash_auf_live_probes_20260911/setup  [18 entries; 73.63 MiB; 9 artifact, 1 excluded_cache_directory, 8 log]
    eval_svd1-31460.log
    eval_svd2-31462.log
    eval_svd4-31463.log
    ... 15 more entries in node06/FILES.txt
  experiments/dflash_auf_live_probes_20260911/validation  [6 entries; 0.04 MiB; 6 artifact]
    manual_gate_audit.json
    prepare_kicad.json
    prepare_math.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_auf_scale_20260910/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_auf_scale_20260910/exports  [40 entries; 20.02 GiB; 40 artifact]
    gate_kicad/fusion_r56/config.json
    gate_kicad/fusion_r56/model.safetensors
    gate_kicad/seen_16/config.json
    ... 37 more entries in node06/FILES.txt
  experiments/dflash_auf_scale_20260910/measurements  [16 entries; 23.84 MiB; 16 artifact]
    kicad_full_16000/mapped_part0.json
    kicad_full_16000/mapped_part1.json
    kicad_full_16000/mapped_part2.json
    ... 13 more entries in node06/FILES.txt
  experiments/dflash_auf_scale_20260910/modules  [62 entries; 242.93 MiB; 62 artifact]
    gate_kicad/fusion_r56/final.pt
    gate_kicad/fusion_r56/progress.json
    gate_kicad/fusion_r56/summary.json
    ... 59 more entries in node06/FILES.txt
  experiments/dflash_auf_scale_20260910/results  [6 entries; 0.02 MiB; 6 artifact]
    COMPLETE.json
    acceptance_survival.csv
    agreement.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_auf_scale_20260910/setup  [15 entries; 7.25 MiB; 1 artifact, 1 excluded_cache_directory, 13 log]
    ar_kicad.json
    eval_kicad_0-30832.log
    eval_kicad_1-30833.log
    ... 12 more entries in node06/FILES.txt
  experiments/dflash_auf_scale_20260910/validation  [1 entries; 0.00 MiB; 1 artifact]
    snapshots.json
  experiments/dflash_auf_serving_20260911/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_auf_serving_20260911/data  [1 entries; 12.41 MiB; 1 artifact]
    train.json
  experiments/dflash_auf_serving_20260911/measurements  [12 entries; 86.69 MiB; 12 artifact]
    trial0_full_learned_mapped_c12.json
    trial0_full_learned_native_c12.json
    trial0_full_oracle_mapped_c12.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_auf_serving_20260911/results  [8 entries; 0.33 MiB; 8 artifact]
    2026-09-11_dflash_auf_mixture.md
    2026-09-11_dflash_auf_target_router.md
    COMPLETE.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_auf_serving_20260911/setup  [37 entries; 53.69 MiB; 10 artifact, 27 log]
    collect_v4-31207.log
    eval.json
    extra_references.json
    ... 34 more entries in node06/FILES.txt
  experiments/dflash_auf_serving_20260911/validation  [14 entries; 107.53 MiB; 14 artifact]
    data.json
    kernel_check_learned.json
    kernel_check_oracle.json
    ... 11 more entries in node06/FILES.txt
  experiments/dflash_auf_tail_decay_20260911/exports  [36 entries; 18.02 GiB; 36 artifact]
    check_kicad/fusion_r56/config.json
    check_kicad/fusion_r56/model.safetensors
    check_math/fusion_r56/config.json
    ... 33 more entries in node06/FILES.txt
  experiments/dflash_auf_tail_decay_20260911/features  [6 entries; 0.00 MiB; 6 symlink]
    check_kicad/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_kicad_mapping_20260908/features/full/00000.pt
    check_math/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_lora_objective_20260907/features/full/00000.pt
    check_nanocoder/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_20260909/features/full/00000.pt
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_auf_tail_decay_20260911/measurements  [22 entries; 17.06 MiB; 22 artifact]
    kicad_final_gate_hybrid/mapped.json
    kicad_gate_hybrid/mapped.json
    kicad_hybrid/mapped_part0.json
    ... 19 more entries in node06/FILES.txt
  experiments/dflash_auf_tail_decay_20260911/modules  [57 entries; 206.83 MiB; 57 artifact]
    check_kicad/fusion_r56/final.pt
    check_kicad/fusion_r56/progress.json
    check_kicad/fusion_r56/summary.json
    ... 54 more entries in node06/FILES.txt
  experiments/dflash_auf_tail_decay_20260911/results  [3 entries; 53.69 MiB; 3 artifact]
    COMPLETE.json
    report.md
    summary.json
  experiments/dflash_auf_tail_decay_20260911/setup  [16 entries; 73.24 MiB; 9 artifact, 7 log]
    bounded_gate-31425.log
    collect_hybrid_only-31442.log
    hybrid_only_kicad-31440.log
    ... 13 more entries in node06/FILES.txt
  experiments/dflash_auf_tail_decay_20260911/validation  [8 entries; 0.02 MiB; 8 artifact]
    body_check_kicad.json
    body_check_math.json
    body_check_nanocoder.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_body_decay_20260911/exports  [10 entries; 5.01 GiB; 10 artifact]
    kicad/body_r16/config.json
    kicad/body_r16/model.safetensors
    kicad/seen_12000/config.json
    ... 7 more entries in node06/FILES.txt
  experiments/dflash_body_decay_20260911/features  [6 entries; 0.00 MiB; 6 symlink]
    check_kicad -> /tmp/yashas.kotre/spec_decode/experiments/dflash_pooled_auf_20260911/features/check_kicad
    check_math -> /tmp/yashas.kotre/spec_decode/experiments/dflash_pooled_auf_20260911/features/check_math
    check_nanocoder -> /tmp/yashas.kotre/spec_decode/experiments/dflash_pooled_auf_20260911/features/check_nanocoder
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_body_decay_20260911/measurements  [7 entries; 12.68 MiB; 7 artifact]
    kicad_body/mapped_part0.json
    kicad_body/mapped_part1.json
    kicad_final_gate_body/mapped.json
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_body_decay_20260911/modules  [18 entries; 350.53 MiB; 18 artifact]
    kicad/body_r16/final.pt
    kicad/body_r16/progress.json
    kicad/body_r16/resume.pt
    ... 15 more entries in node06/FILES.txt
  experiments/dflash_body_decay_20260911/results  [2 entries; 0.02 MiB; 2 artifact]
    2026-09-11_dflash_body_decay.md
    summary.json
  experiments/dflash_body_decay_20260911/setup  [11 entries; 72.68 MiB; 9 artifact, 2 log]
    collect-31419.log
    kicad_eval.json
    kicad_references.json
    ... 8 more entries in node06/FILES.txt
  experiments/dflash_body_decay_20260911/validation  [1 entries; 0.00 MiB; 1 artifact]
    body_kicad.json
  experiments/dflash_body_mixture_20260911/measurements  [8 entries; 43.65 MiB; 8 artifact]
    trial0_full_oracle_body_c12.json
    trial0_full_oracle_mapped_c12.json
    trial0_gate_oracle_body_c12.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_body_mixture_20260911/results  [2 entries; 0.07 MiB; 2 artifact]
    2026-09-11_dflash_body_mixture.md
    summary.json
  experiments/dflash_body_mixture_20260911/setup  [24 entries; 82.81 MiB; 5 artifact, 19 log]
    body_bank.pt
    bounded_body_0.log
    bounded_body_1.log
    ... 21 more entries in node06/FILES.txt
  experiments/dflash_body_mixture_20260911/validation  [16 entries; 53.96 MiB; 16 artifact]
    kernel_check_oracle.json
    kernel_check_oracle_body.json
    kernel_check_oracle_mapped.json
    ... 13 more entries in node06/FILES.txt
  experiments/dflash_coding_diagnosis_20260909/features  [136 entries; 4.70 GiB; 136 artifact]
    adapted_cs/000.pt
    adapted_cs/001.pt
    adapted_cs/002.pt
    ... 133 more entries in node06/FILES.txt
  experiments/dflash_coding_diagnosis_20260909/results  [14 entries; 14.82 MiB; 14 artifact]
    fixed_prefix_summary.json
    fixed_prefix_survival.pdf
    fixed_prefix_survival.png
    ... 11 more entries in node06/FILES.txt
  experiments/dflash_coding_diagnosis_20260909/setup  [25 entries; 2.63 MiB; 12 artifact, 13 log]
    capture_adapted_cs_32.json
    capture_adapted_cs_gate_2.json
    capture_adapted_kicad_32.json
    ... 22 more entries in node06/FILES.txt
  experiments/dflash_coding_diagnosis_20260909/validation  [13 entries; 0.76 MiB; 13 artifact]
    capture_adapted_cs_32.json
    capture_adapted_cs_gate_2.json
    capture_adapted_kicad_32.json
    ... 10 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/adapter  [3 entries; 136.96 MiB; 3 artifact]
    adapter_model.safetensors
    chat_template.jinja
    tokenizer.json
  experiments/dflash_coding_lora_20260908/exports  [26 entries; 13.01 GiB; 26 artifact]
    check_r3/draft_r12/config.json
    check_r3/draft_r12/model.safetensors
    check_r3/draft_r3/config.json
    ... 23 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/features  [258 entries; 86.66 GiB; 256 artifact, 2 symlink]
    check_native/00000.json
    check_native/00000.pt
    full/00000.json -> ../check_native/00000.json
    ... 255 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/measurements  [52 entries; 13.54 MiB; 52 artifact]
    architecture_check_draft_r12/mapped.json
    architecture_check_draft_r3/mapped.json
    architecture_check_fusion_full/mapped.json
    ... 49 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/modules  [26 entries; 1.11 GiB; 26 artifact]
    full/draft_r12/final.pt
    full/draft_r12/progress.json
    full/draft_r12/resume.pt
    ... 23 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/rollouts  [129 entries; 103.20 MiB; 128 artifact, 1 symlink]
    check_native/00000.json
    full/00000.json -> ../check_native/00000.json
    full/00032.json
    ... 126 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/setup  [84 entries; 14.00 MiB; 8 artifact, 76 log]
    architecture_check_draft_r12-29786.log
    architecture_check_draft_r3-29785.log
    architecture_check_fusion_full-29788.log
    ... 81 more entries in node06/FILES.txt
  experiments/dflash_coding_lora_20260908/validation  [19 entries; 0.03 MiB; 19 artifact]
    boundary_draft_r12.json
    boundary_draft_r3.json
    boundary_fusion_full.json
    ... 16 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/exports  [4 entries; 2.00 GiB; 4 artifact]
    check_r3/fusion_r56/config.json
    check_r3/fusion_r56/model.safetensors
    full/fusion_r56/config.json
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/features  [258 entries; 130.95 GiB; 258 artifact]
    check_native/00000.json
    check_native/00000.pt
    full/00000.json
    ... 255 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/measurements  [6 entries; 3.65 MiB; 6 artifact]
    full_ar/ar.json
    full_fusion_r56/mapped.json
    full_native/native.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/modules  [4 entries; 13.13 MiB; 4 artifact]
    full/fusion_r56/final.pt
    full/fusion_r56/progress.json
    full/fusion_r56/resume.pt
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/results  [5 entries; 0.02 MiB; 5 artifact]
    acceptance_distribution.csv
    acceptance_survival.csv
    aggregation_stdout.json
    ... 2 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/rollouts  [129 entries; 151.25 MiB; 129 artifact]
    check_native/00000.json
    full/00000.json
    full/00032.json
    ... 126 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/setup  [37 entries; 14.93 MiB; 10 artifact, 27 log]
    DeepCoder-Preview-Dataset_api.json
    capture_index_check_native_0.json
    capture_index_full_0.json
    ... 34 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/target  [6 entries; 3.22 GiB; 6 artifact]
    .gitattributes
    LICENSE
    SHA256SUMS
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_cs_awq_20260909/validation  [9 entries; 0.15 MiB; 9 artifact]
    ar_probe.json
    boundary_fusion_r56.json
    check_r3_fusion_r56.json
    ... 6 more entries in node06/FILES.txt
  experiments/dflash_cs_moe_20260909/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_cs_moe_20260909/exports  [4 entries; 39.97 MiB; 4 artifact]
    check/router/mixture.pt
    check/scratch/mixture.pt
    full/router/mixture.pt
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_cs_moe_20260909/measurements  [21 entries; 46.72 MiB; 21 artifact]
    separate_ar_gate/part0.json
    separate_native_full/part0.json
    separate_native_full/part1.json
    ... 18 more entries in node06/FILES.txt
  experiments/dflash_cs_moe_20260909/modules  [16 entries; 50.71 MiB; 16 artifact]
    check/router/final.pt
    check/router/progress.json
    check/router/summary.json
    ... 13 more entries in node06/FILES.txt
  experiments/dflash_cs_moe_20260909/results  [6 entries; 0.08 MiB; 6 artifact]
    acceptance_survival.csv
    agreement.json
    metrics.csv
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_cs_moe_20260909/setup  [31 entries; 24.83 MiB; 4 artifact, 27 log]
    check_router-30055.log
    check_scratch-30056.log
    full_pipeline.log
    ... 28 more entries in node06/FILES.txt
  experiments/dflash_cs_moe_20260909/validation  [7 entries; 0.00 MiB; 7 artifact]
    base_embedding_comparison.json
    check_triple_router.json
    check_triple_scratch.json
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_fusion_interpretability_20260909/features  [136 entries; 4.70 GiB; 136 artifact]
    base_cs/000.pt
    base_cs/001.pt
    base_cs/002.pt
    ... 133 more entries in node06/FILES.txt
  experiments/dflash_fusion_interpretability_20260909/results  [9 entries; 60.38 MiB; 9 artifact]
    geometry.json
    interpret_cs.json
    interpret_kicad.json
    ... 6 more entries in node06/FILES.txt
  experiments/dflash_fusion_interpretability_20260909/setup  [17 entries; 0.13 MiB; 8 artifact, 9 log]
    capture_base_cs_32.json
    capture_base_cs_gate_2.json
    capture_base_kicad_32.json
    ... 14 more entries in node06/FILES.txt
  experiments/dflash_fusion_interpretability_20260909/validation  [15 entries; 3.82 MiB; 15 artifact]
    capture_base_cs_32.json
    capture_base_cs_gate_2.json
    capture_base_kicad_32.json
    ... 12 more entries in node06/FILES.txt
  experiments/dflash_interface_complete_20260908/exports  [66 entries; 31.03 GiB; 66 artifact]
    kicad_check/bias/config.json
    kicad_check/bias/context_bias.pt
    kicad_check/bias/model.safetensors
    ... 63 more entries in node06/FILES.txt
  experiments/dflash_interface_complete_20260908/measurements  [55 entries; 31.16 MiB; 55 artifact]
    kicad_full_draft_r3_draft_r3/mapped_part0.json
    kicad_full_draft_r3_draft_r3/mapped_part1.json
    kicad_full_draft_r3_draft_r3/mapped_part2.json
    ... 52 more entries in node06/FILES.txt
  experiments/dflash_interface_complete_20260908/modules  [63 entries; 622.88 MiB; 63 artifact]
    kicad_s42/bias/final.pt
    kicad_s42/bias/progress.json
    kicad_s42/bias/resume.pt
    ... 60 more entries in node06/FILES.txt
  experiments/dflash_interface_complete_20260908/setup  [84 entries; 41.03 MiB; 5 artifact, 79 log]
    check_bias-29556.log
    check_draft_r3-29557.log
    check_fusion_r2-29558.log
    ... 81 more entries in node06/FILES.txt
  experiments/dflash_interface_complete_20260908/validation  [12 entries; 0.01 MiB; 12 artifact]
    kicad_basis.json
    kicad_bias_check.json
    kicad_draft_r3_check.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_joint_auf_20260911/exports  [36 entries; 18.02 GiB; 36 artifact]
    check_kicad/joint_r56_r16/config.json
    check_kicad/joint_r56_r16/model.safetensors
    check_math/joint_r56_r16/config.json
    ... 33 more entries in node06/FILES.txt
  experiments/dflash_joint_auf_20260911/measurements  [12 entries; 12.90 MiB; 12 artifact]
    kicad_final_gate_joint/mapped.json
    kicad_gate_joint/mapped.json
    kicad_joint/mapped_part0.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_joint_auf_20260911/modules  [57 entries; 1.28 GiB; 57 artifact]
    check_kicad/joint_r56_r16/final.pt
    check_kicad/joint_r56_r16/progress.json
    check_kicad/joint_r56_r16/summary.json
    ... 54 more entries in node06/FILES.txt
  experiments/dflash_joint_auf_20260911/results  [2 entries; 0.02 MiB; 2 artifact]
    2026-09-11_dflash_joint_auf.md
    summary.json
  experiments/dflash_joint_auf_20260911/setup  [15 entries; 72.93 MiB; 9 artifact, 6 log]
    bounded_live-31398.log
    bounded_train-31391.log
    collect-31402.log
    ... 12 more entries in node06/FILES.txt
  experiments/dflash_joint_auf_20260911/validation  [7 entries; 0.02 MiB; 7 artifact]
    body_check_kicad.json
    body_check_math.json
    body_check_nanocoder.json
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/exports  [24 entries; 12.01 GiB; 24 artifact]
    gate/fusion_r56/config.json
    gate/fusion_r56/model.safetensors
    gate/seen_16/config.json
    ... 21 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/features  [839 entries; 979.84 GiB; 711 artifact, 128 symlink]
    check/00000.json
    check/00000.pt
    check_extra/00000.json
    ... 836 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/measurements  [8 entries; 22.96 MiB; 8 artifact]
    kicad_full_15366/mapped_part0.json
    kicad_full_15366/mapped_part1.json
    kicad_full_15366/mapped_part2.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/modules  [37 entries; 137.88 MiB; 37 artifact]
    gate/fusion_r56/final.pt
    gate/fusion_r56/progress.json
    gate/fusion_r56/summary.json
    ... 34 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/results  [8 entries; 0.01 MiB; 8 artifact]
    COMPLETE.json
    acceptance_survival.csv
    agreement.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/rollouts  [483 entries; 1.11 GiB; 355 artifact, 128 symlink]
    check/00000.json
    check_extra/00000.json
    full/00000.json -> ../../../dflash_kicad_mapping_20260908/rollouts/full/00000.json
    ... 480 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/setup  [30 entries; 56.41 MiB; 11 artifact, 19 log]
    ar_kicad.json
    audit_full_features-31000.log
    capture_full_0-30996.log
    ... 27 more entries in node06/FILES.txt
  experiments/dflash_kicad_auf_data_scale_20260910/validation  [4 entries; 0.00 MiB; 4 artifact]
    features.json
    generation_gate.json
    tail.json
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/exports  [8 entries; 4.00 GiB; 8 artifact]
    check_ddp/fusion_r56/config.json
    check_ddp/fusion_r56/model.safetensors
    check_r3/fusion_r56/config.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/features  [258 entries; 358.70 GiB; 258 artifact]
    check_native/00000.json
    check_native/00000.pt
    full/00000.json
    ... 255 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/measurements  [22 entries; 47.75 MiB; 22 artifact]
    check_ar/ar.json
    check_fusion_r56/mapped.json
    check_r2_native/native.json
    ... 19 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/modules  [9 entries; 16.54 MiB; 9 artifact]
    check_ddp/fusion_r56/final.pt
    check_ddp/fusion_r56/progress.json
    check_ddp/fusion_r56/summary.json
    ... 6 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/rollouts  [130 entries; 420.12 MiB; 130 artifact]
    check_native/00000.json
    check_spec/00000.json
    full/00000.json
    ... 127 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/setup  [53 entries; 62.59 MiB; 8 artifact, 45 log]
    capture_full_0-29468.log
    capture_full_1-29469.log
    capture_full_2-29470.log
    ... 50 more entries in node06/FILES.txt
  experiments/dflash_kicad_mapping_20260908/validation  [6 entries; 0.01 MiB; 6 artifact]
    boundary_fusion_r56.json
    check_r3_fusion_r56.json
    collection_check_native.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_kicad_mechanism_20260908/adapter  [3 entries; 514.96 MiB; 3 artifact]
    adapter_model.safetensors
    chat_template.jinja
    tokenizer.json
  experiments/dflash_kicad_mechanism_20260908/measurements  [12 entries; 3.08 MiB; 12 artifact]
    kicad_probe_base/ar.json
    kicad_probe_base/native.json
    kicad_probe_kicad/ar.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_kicad_mechanism_20260908/mechanism  [3 entries; 3.31 MiB; 3 artifact]
    all_mean.pt
    response_mean.pt
    source_factors.pt
  experiments/dflash_kicad_mechanism_20260908/setup  [31 entries; 6.24 MiB; 5 artifact, 26 log]
    dataset_52ce8608c3c0fd2f1b6b68e93b8784b88bc92373.json
    dataset_726e74c42bdd93ff1a5ee2c12079b808b7c61a1e.json
    datasets_tree.json
    ... 28 more entries in node06/FILES.txt
  experiments/dflash_kicad_mechanism_20260908/upstream  [2 entries; 0.01 MiB; 1 artifact, 1 excluded_cache_directory]
    __pycache__
    training_args.bin
  experiments/dflash_lora/artifacts  [2 entries; 0.00 MiB; 2 symlink]
    multilora_serving -> ../../dflash_multilora_serving_20260909
    nanocoder_dense -> ../../dflash_nanocoder_dense_20260909
  experiments/dflash_lora/src  [36 entries; 0.00 MiB; 36 symlink]
    multilora_serving/audit_resources.py -> ../../../dflash_multilora_serving_20260909/audit_resources.py
    multilora_serving/batch_runtime.py -> ../../../dflash_multilora_serving_20260909/batch_runtime.py
    multilora_serving/batch_worker.py -> ../../../dflash_multilora_serving_20260909/batch_worker.py
    ... 33 more entries in node06/FILES.txt
  experiments/dflash_lora_objective_20260907/features  [256 entries; 22.20 GiB; 256 artifact]
    full/00000.json
    full/00000.pt
    full/00032.json
    ... 253 more entries in node06/FILES.txt
  experiments/dflash_lora_objective_20260907/upstream  [41 entries; 3.00 MiB; 32 artifact, 9 log]
    SpecForge/.devcontainer/Dockerfile
    SpecForge/.editorconfig
    SpecForge/.github/CODEOWNERS
    ... 38 more entries in node06/FILES.txt
  experiments/dflash_lora_pilot_20260906/setup  [2 entries; 4.22 MiB; 1 artifact, 1 excluded_cache_directory]
    cache_safe_v1
    math_train.json
  experiments/dflash_lora_rank_20260907/exports  [6 entries; 3.00 GiB; 6 artifact]
    full/draft_r3/config.json
    full/draft_r3/model.safetensors
    full/fusion_r56/config.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_moe_deployment_20260909/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_moe_deployment_20260909/exports  [8 entries; 66.62 MiB; 8 artifact]
    check_pair/router/mixture.pt
    check_pair/scratch/mixture.pt
    check_triple/router/mixture.pt
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_moe_deployment_20260909/measurements  [46 entries; 90.64 MiB; 46 artifact]
    shared_pair_ar_probe/part0.json
    shared_pair_native_full/part0.json
    shared_pair_native_full/part1.json
    ... 43 more entries in node06/FILES.txt
  experiments/dflash_moe_deployment_20260909/modules  [32 entries; 84.53 MiB; 32 artifact]
    check_pair/router/final.pt
    check_pair/router/progress.json
    check_pair/router/summary.json
    ... 29 more entries in node06/FILES.txt
  experiments/dflash_moe_deployment_20260909/results  [8 entries; 0.19 MiB; 8 artifact]
    acceptance_survival.csv
    aggregation_stdout.json
    artifacts_ready.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_moe_deployment_20260909/setup  [67 entries; 30.20 MiB; 5 artifact, 1 excluded_cache_directory, 61 log]
    check_controller.log
    check_pair_router-29867.log
    check_pair_scratch-29868.log
    ... 64 more entries in node06/FILES.txt
  experiments/dflash_moe_deployment_20260909/validation  [53 entries; 0.02 MiB; 53 artifact]
    check_pair_router.json
    check_pair_scratch.json
    check_triple_router.json
    ... 50 more entries in node06/FILES.txt
  experiments/dflash_multilora_serving_20260909/measurements  [9 entries; 46.08 MiB; 9 artifact]
    full_mapped_c12.json
    full_mapped_c6.json
    full_native_c12.json
    ... 6 more entries in node06/FILES.txt
  experiments/dflash_multilora_serving_20260909/results  [7 entries; 0.03 MiB; 7 artifact]
    acceptance_survival.csv
    agreement.json
    metrics.csv
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_multilora_serving_20260909/setup  [24 entries; 21.74 MiB; 4 artifact, 20 log]
    full_mapped_c12-30134.log
    full_mapped_c12_server.log
    full_mapped_c6-30132.log
    ... 21 more entries in node06/FILES.txt
  experiments/dflash_multilora_serving_20260909/upstream  [1 entries; 0.05 MiB; 1 log]
    v1/metrics/loggers.py
  experiments/dflash_multilora_serving_20260909/validation  [8 entries; 45.08 MiB; 8 artifact]
    cold_mapped_c12_attempt0.json
    cold_mapped_c6_attempt0.json
    cold_native_c12_attempt0.json
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/adapter  [3 entries; 262.96 MiB; 3 artifact]
    adapter_model.safetensors
    chat_template.jinja
    tokenizer.json
  experiments/dflash_nanocoder_20260909/dataset  [3 entries; 3.19 MiB; 3 artifact]
    data/test-00000-of-00001.parquet
    data/train-00000-of-00001.parquet
    dataset_infos.json
  experiments/dflash_nanocoder_20260909/exports  [4 entries; 2.00 GiB; 4 artifact]
    check_r3/fusion_r56/config.json
    check_r3/fusion_r56/model.safetensors
    full/fusion_r56/config.json
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/features  [258 entries; 29.80 GiB; 258 artifact]
    check_native/00000.json
    check_native/00000.pt
    full/00000.json
    ... 255 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/measurements  [7 entries; 1.81 MiB; 7 artifact]
    full_ar/ar_part0.json
    full_ar/ar_part1.json
    full_fusion_r56/mapped.json
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/modules  [4 entries; 13.13 MiB; 4 artifact]
    full/fusion_r56/final.pt
    full/fusion_r56/progress.json
    full/fusion_r56/resume.pt
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/results  [6 entries; 0.02 MiB; 6 artifact]
    acceptance_distribution.csv
    acceptance_survival.csv
    deployment_gate.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/rollouts  [129 entries; 36.78 MiB; 129 artifact]
    check_native/00000.json
    full/00000.json
    full/00032.json
    ... 126 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/setup  [27 entries; 6.09 MiB; 9 artifact, 18 log]
    capture_index_check_native_0.json
    capture_index_full_0.json
    capture_index_full_1.json
    ... 24 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_20260909/validation  [13 entries; 0.03 MiB; 13 artifact]
    ar_probe.json
    capture_causality.json
    check_r3_fusion_r56.json
    ... 10 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_dense_20260909/exports  [5 entries; 2.00 GiB; 4 artifact, 1 symlink]
    dense/fusion_r56/config.json
    dense/fusion_r56/model.safetensors
    gate/fusion_r56/config.json
    ... 2 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_dense_20260909/features  [2 entries; 0.00 MiB; 2 symlink]
    expanded -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_scale_20260909/features/expanded
    probe_all -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_scale_20260909/features/probe_all
  experiments/dflash_nanocoder_dense_20260909/measurements  [3 entries; 1.81 MiB; 3 artifact]
    dense_fusion_r56/mapped.json
    matched_native/native.json
    sparse_fusion_r56/mapped.json
  experiments/dflash_nanocoder_dense_20260909/modules  [7 entries; 16.42 MiB; 7 artifact]
    dense/fusion_r56/final.pt
    dense/fusion_r56/progress.json
    dense/fusion_r56/resume.pt
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_dense_20260909/results  [10 entries; 6.32 MiB; 10 artifact]
    acceptance_survival.csv
    analysis_dense.json
    coverage.csv
    ... 7 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_dense_20260909/setup  [14 entries; 13.60 MiB; 2 artifact, 12 log]
    chunk_timing-30365.log
    collect.log
    controller.log
    ... 11 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_dense_20260909/validation  [4 entries; 0.00 MiB; 4 artifact]
    chunk_timing.json
    fp32.json
    gate.json
    ... 1 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/exports  [14 entries; 7.01 GiB; 14 artifact]
    control/draft_r32/config.json
    control/draft_r32/model.safetensors
    control/fusion_r56/config.json
    ... 11 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/features  [380 entries; 72.30 GiB; 254 artifact, 126 symlink]
    check/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_scale_20260909/features/expanded/00000.pt
    check_control/00000.json
    check_control/00000.pt
    ... 377 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/measurements  [54 entries; 8.15 MiB; 54 artifact]
    control_control_draft_r32/mapped_part0.json
    control_control_draft_r32/mapped_part1.json
    control_control_draft_r32/mapped_part2.json
    ... 51 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/modules  [22 entries; 344.77 MiB; 22 artifact]
    control/draft_r32/final.pt
    control/draft_r32/progress.json
    control/draft_r32/resume.pt
    ... 19 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/results  [1 entries; 0.00 MiB; 1 artifact]
    collection.json
  experiments/dflash_nanocoder_domain_20260910/rollouts  [132 entries; 89.59 MiB; 131 artifact, 1 symlink]
    check_control/00000.json -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_scale_20260909/rollouts/expanded/00000.json
    eval_reference/00000.json
    eval_reference/00032.json
    ... 129 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/setup  [37 entries; 19.41 MiB; 14 artifact, 23 log]
    audit_features-31051.log
    audit_rollouts-31046.log
    capture_full_0-31047.log
    ... 34 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_domain_20260910/validation  [7 entries; 0.01 MiB; 7 artifact]
    architectures.json
    capture.json
    control_reuse.json
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_objectives_20260909/exports  [6 entries; 3.00 GiB; 6 artifact]
    check_auf/fusion_r56/config.json
    check_auf/fusion_r56/model.safetensors
    check_decay7/fusion_r56/config.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_objectives_20260909/features  [2 entries; 0.00 MiB; 2 symlink]
    expanded -> ../../dflash_nanocoder_scale_20260909/features/expanded
    probe_all -> ../../dflash_nanocoder_scale_20260909/features/probe_all
  experiments/dflash_nanocoder_objectives_20260909/modules  [10 entries; 19.70 MiB; 10 artifact]
    check_auf/fusion_r56/final.pt
    check_auf/fusion_r56/progress.json
    check_auf/fusion_r56/summary.json
    ... 7 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_objectives_20260909/setup  [8 entries; 0.22 MiB; 3 artifact, 5 log]
    eval.json
    gate_eval.json
    objective_gate-30437.log
    ... 5 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_objectives_20260909/validation  [1 entries; 0.00 MiB; 1 artifact]
    gate.json
  experiments/dflash_nanocoder_sampled_auf_20260911/exports  [12 entries; 6.01 GiB; 12 artifact]
    check/fusion_r56/config.json
    check/fusion_r56/model.safetensors
    full/fusion_r56/config.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_sampled_auf_20260911/features  [129 entries; 0.00 MiB; 129 symlink]
    check/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_20260909/features/full/00000.pt
    full/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_20260909/features/full/00000.pt
    full/00032.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_20260909/features/full/00032.pt
    ... 126 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_sampled_auf_20260911/measurements  [11 entries; 1.26 MiB; 11 artifact]
    final_gate_mapped/mapped.json
    gate_mapped/mapped.json
    gate_native/native.json
    ... 8 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_sampled_auf_20260911/modules  [19 entries; 68.94 MiB; 19 artifact]
    check/fusion_r56/final.pt
    check/fusion_r56/progress.json
    check/fusion_r56/summary.json
    ... 16 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_sampled_auf_20260911/results  [3 entries; 0.01 MiB; 3 artifact]
    COMPLETE.json
    report.md
    summary.json
  experiments/dflash_nanocoder_sampled_auf_20260911/setup  [13 entries; 3.94 MiB; 3 artifact, 10 log]
    collect_retry-31148.log
    eval.json
    eval_retry_0-31144.log
    ... 10 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_sampled_auf_20260911/validation  [2 entries; 0.00 MiB; 2 artifact]
    cache.json
    release.json
  experiments/dflash_nanocoder_scale_20260909/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_nanocoder_scale_20260909/exports  [9 entries; 4.00 GiB; 8 artifact, 1 symlink]
    control/fusion_r56/config.json
    control/fusion_r56/model.safetensors
    gate_train/fusion_r56/config.json
    ... 6 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/features  [1141 entries; 152.20 GiB; 1140 artifact, 1 symlink]
    expanded/00000.json
    expanded/00000.pt
    expanded/00032.json
    ... 1138 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/measurements  [5 entries; 3.01 MiB; 5 artifact]
    control_fusion_r56/mapped.json
    initial_fusion_r56/mapped.json
    long_fusion_r56/mapped.json
    ... 2 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/modules  [15 entries; 42.69 MiB; 15 artifact]
    control/fusion_r56/final.pt
    control/fusion_r56/progress.json
    control/fusion_r56/resume.pt
    ... 12 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/results  [16 entries; 23.14 MiB; 16 artifact]
    analysis_control.json
    analysis_long.json
    analysis_original.json
    ... 13 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/rollouts  [571 entries; 186.86 MiB; 570 artifact, 1 symlink]
    expanded/00000.json
    expanded/00032.json
    expanded/00064.json
    ... 568 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/row_cache  [3458 entries; 33.24 MiB; 3458 artifact]
    000bb3eba5ae6399a0dd046bc46966dc0daafef47384e21392b6afa841f81a31.json
    0019b47bbfd35bb715ec1f46801756ec98d1475fcd0ffafe39951446bfb0fd59.json
    001bd7b916903616d386b9db643aabd0a4494bad27669fd7f69d88149e277852.json
    ... 3455 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/setup  [35 entries; 23.41 MiB; 9 artifact, 26 log]
    capture_0-30298.log
    capture_1-30299.log
    capture_2-30300.log
    ... 32 more entries in node06/FILES.txt
  experiments/dflash_nanocoder_scale_20260909/validation  [18 entries; 0.11 MiB; 18 artifact]
    capture_causality.json
    collection_expanded.json
    full_rollout_manual_audit.json
    ... 15 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/exports  [14 entries; 7.01 GiB; 14 artifact]
    check/fusion_r56/config.json
    check/fusion_r56/model.safetensors
    check/seen_48/config.json
    ... 11 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/features  [6 entries; 0.00 MiB; 6 symlink]
    check_kicad/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_kicad_mapping_20260908/features/full/00000.pt
    check_math/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_lora_objective_20260907/features/full/00000.pt
    check_nanocoder/00000.pt -> /tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_20260909/features/full/00000.pt
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/measurements  [12 entries; 86.64 MiB; 12 artifact]
    trial0_full_learned_ar_c12.json
    trial0_full_learned_pooled_c12.json
    trial0_full_oracle_ar_c12.json
    ... 9 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/modules  [22 entries; 82.07 MiB; 22 artifact]
    check/fusion_r56/final.pt
    check/fusion_r56/progress.json
    check/fusion_r56/summary.json
    ... 19 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/results  [5 entries; 0.49 MiB; 5 artifact]
    2026-09-11_dflash_pooled_mixture.md
    2026-09-11_dflash_pooled_target_router.md
    COMPLETE.json
    ... 2 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/setup  [39 entries; 0.40 MiB; 1 excluded_cache_directory, 30 log, 8 symlink]
    check_release-31225.log
    collect-31236.log
    learned_ar_full_0.log
    ... 36 more entries in node06/FILES.txt
  experiments/dflash_pooled_auf_20260911/validation  [14 entries; 107.51 MiB; 14 artifact]
    cache.json
    check_release.json
    manual_release.json
    ... 11 more entries in node06/FILES.txt
  experiments/dflash_steering_20260909/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_steering_20260909/exports  [38 entries; 12.01 GiB; 34 artifact, 4 symlink]
    kicad/bias/config.json
    kicad/bias/context_bias.pt
    kicad/bias/model.safetensors
    ... 35 more entries in node06/FILES.txt
  experiments/dflash_steering_20260909/modules  [24 entries; 52.70 MiB; 24 artifact]
    kicad/bias/final.pt
    kicad/bias/progress.json
    kicad/bias/resume.pt
    ... 21 more entries in node06/FILES.txt
  experiments/dflash_steering_20260909/results  [10 entries; 0.50 MiB; 10 artifact]
    mean_kicad.json
    mean_math.json
    random_reader_kicad.json
    ... 7 more entries in node06/FILES.txt
  experiments/dflash_steering_20260909/setup  [7 entries; 6.66 MiB; 2 artifact, 1 excluded_cache_directory, 4 log]
    ar_kicad.json
    eval_execution.json
    gate_kicad-30443.log
    ... 4 more entries in node06/FILES.txt
  experiments/dflash_steering_20260909/validation  [6 entries; 0.00 MiB; 6 artifact]
    kicad_bias_check.json
    kicad_bias_fusion_check.json
    kicad_fusion_r56_check.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/setup  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    cache
  experiments/dflash_workload_transfer_20260908/exports  [6 entries; 3.00 GiB; 6 artifact]
    full/draft_r3/config.json
    full/draft_r3/model.safetensors
    full/fusion_r56/config.json
    ... 3 more entries in node06/FILES.txt
  experiments/dflash_workload_transfer_20260908/measurements  [36 entries; 11.15 MiB; 36 artifact]
    full_math_base_ar/ar.json
    full_math_math_ar/ar.json
    full_subtitle_base_ar/ar.json
    ... 33 more entries in node06/FILES.txt
  experiments/dflash_workload_transfer_20260908/setup  [39 entries; 6.37 MiB; 5 artifact, 34 log]
    eval_bundles.json
    math_eval.json
    node06_all_evaluations-29287.log
    ... 36 more entries in node06/FILES.txt
  experiments/dflash_workload_transfer_20260908/validation  [24 entries; 0.53 MiB; 24 artifact]
    ar_math_math_timeout_partial.json
    ar_resume.json
    boundary_draft_r3.json
    ... 21 more entries in node06/FILES.txt
  ipc  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    ipc
  model_staging/dflash_qwen3_4b  [24 entries; 8.51 GiB; 22 artifact, 2 excluded_cache_directory]
    draft/.cache
    draft/.gitattributes
    draft/README.md
    ... 21 more entries in node06/FILES.txt
  model_staging/qwen3_4b_math_lora_20260906  [5 entries; 252.16 MiB; 5 artifact]
    math_grpo/README.md
    math_grpo/adapter_config.json
    math_grpo/adapter_model.safetensors
    ... 2 more entries in node06/FILES.txt
  model_staging/qwen3_4b_subtitle_lora_20260908  [6 entries; 126.08 MiB; 6 artifact]
    README.md
    adapter_config.json
    adapter_model.safetensors
    ... 3 more entries in node06/FILES.txt
```

## node12: artifacts and logs

[Every inventoried path, size and symlink target](node_inventory/node12/FILES.txt). Sizes below sum regular file lengths (not disk allocation); symlinks are not double-counted. Large collections are summarized, with example filenames taken from the actual inventory.

```text
/tmp/yashas.kotre/spec_decode/
  datasets/hf_cache  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    hf_cache
  diagnostics/naive_live_once_20260905/check  [3 entries; 0.11 MiB; 1 artifact, 2 log]
    naive-r0.jsonl
    naive-references.json
    verifier.jsonl
  diagnostics/naive_live_once_20260905/setup  [3 entries; 0.10 MiB; 3 log]
    check-27716.log
    worker_0-27718.log
    worker_1-27719.log
  diagnostics/naive_live_once_20260905/worker_0  [2 entries; 0.35 MiB; 1 artifact, 1 log]
    naive-r0.jsonl
    naive-references.json
  diagnostics/naive_live_once_20260905/worker_1  [2 entries; 0.36 MiB; 1 artifact, 1 log]
    naive-r0.jsonl
    naive-references.json
  envs  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    envs
  experiment_logs/2026-09-07_dflash_lora_objective.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-07_dflash_lora_objective.md
  experiment_logs/2026-09-07_dflash_lora_pilot.md  [1 entries; 0.00 MiB; 1 log]
    2026-09-07_dflash_lora_pilot.md
  experiment_logs/2026-09-07_dflash_lora_rank.md  [1 entries; 0.01 MiB; 1 log]
    2026-09-07_dflash_lora_rank.md
  experiment_logs/README.md  [1 entries; 0.00 MiB; 1 log]
    README.md
  experiment_logs/dflash_cross_size.md  [1 entries; 0.02 MiB; 1 log]
    dflash_cross_size.md
  experiments/dflash_ablation_20260906/setup  [51 entries; 0.04 MiB; 48 artifact, 3 log]
    modules/C_l1024_n4096_added_linear.json
    modules/C_l1024_n4096_added_post.json
    modules/C_l1024_n4096_added_pre.json
    ... 48 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r1/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_ablation_20260906_r1/head_features  [244 entries; 4.49 GiB; 244 artifact]
    1024/dev/00000.pt
    1024/dev/00001.pt
    1024/train/00000.pt
    ... 241 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r1/setup  [95 entries; 0.69 MiB; 49 artifact, 46 log]
    cost_probe_0-28043.log
    cost_probe_1-28044.log
    full_sweep_controller.log
    ... 92 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r1/validation  [289 entries; 59.50 GiB; 251 artifact, 38 log]
    probe/exports/C_l512_n4096_added_linear/config.json
    probe/exports/C_l512_n4096_added_linear/embedding_source.safetensors
    probe/exports/C_l512_n4096_added_linear/export.json
    ... 286 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_ablation_20260906_r2/exports  [128 entries; 45.08 GiB; 128 artifact]
    C_l4096_n1024_added_linear/config.json
    C_l4096_n1024_added_linear/embedding_source.safetensors
    C_l4096_n1024_added_linear/export.json
    ... 125 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/head_features  [128 entries; 2.35 GiB; 128 artifact]
    4096/train/00000.pt
    4096/train/00001.pt
    4096/train/00002.pt
    ... 125 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/measurements  [210 entries; 42.11 MiB; 140 artifact, 70 log]
    equivalence_ar128/worker_0/ar8-r0.jsonl
    equivalence_ar128/worker_0/ar8-r0.summary.json
    equivalence_ar128/worker_0/ar8-references.json
    ... 207 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/modules  [51 entries; 9.38 GiB; 51 artifact]
    C_l4096_n1024_added_linear/final.pt
    C_l4096_n1024_added_linear/resume.pt
    C_l4096_n1024_added_linear/summary.json
    ... 48 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/results  [14 entries; 0.23 MiB; 14 artifact]
    accounting.json
    equivalence_full.json
    equivalence_probe.json
    ... 11 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/setup  [120 entries; 3.19 MiB; 19 artifact, 101 log]
    check_fit_C_l4096_n4096_added_linear-28060.log
    check_fit_C_l4096_n4096_added_post-28065.log
    check_fit_C_l4096_n4096_added_pre-28063.log
    ... 117 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/shared_weights  [40 entries; 9.06 GiB; 40 artifact]
    embedding_E_l4096_n1024_added_linear.lock
    embedding_E_l4096_n1024_added_linear.safetensors
    embedding_E_l4096_n16384_added_linear.lock
    ... 37 more entries in node12/FILES.txt
  experiments/dflash_ablation_20260906_r2/validation  [67 entries; 14.74 GiB; 62 artifact, 4 log, 1 symlink]
    equivalence_gate.json
    probe/exports/C_l4096_n4096_added_linear__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear/config.json
    probe/exports/C_l4096_n4096_added_linear__E_l4096_n4096_added_linear__H_l4096_n4096_added_linear/embedding_E_l4096_n4096_added_linear.safetensors
    ... 64 more entries in node12/FILES.txt
  experiments/dflash_auf_live_probes_20260911/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_auf_live_probes_20260911/exports  [36 entries; 3.00 GiB; 27 artifact, 9 symlink]
    kicad/centered/config.json
    kicad/centered/context_bias.pt
    kicad/centered/model.safetensors
    ... 33 more entries in node12/FILES.txt
  experiments/dflash_auf_live_probes_20260911/measurements  [4 entries; 8.20 MiB; 4 artifact]
    kicad_gate_mean/mapped.json
    kicad_mean/mapped.json
    math_gate_mean/mapped.json
    ... 1 more entries in node12/FILES.txt
  experiments/dflash_auf_live_probes_20260911/setup  [10 entries; 72.67 MiB; 9 artifact, 1 log]
    eval_mean-31465.log
    kicad_eval.json
    kicad_references.json
    ... 7 more entries in node12/FILES.txt
  experiments/dflash_auf_live_probes_20260911/validation  [2 entries; 0.02 MiB; 2 artifact]
    node12_transfer.json
    runtime_algebra.json
  experiments/dflash_cross_size/artifacts  [5 entries; 0.00 MiB; 5 symlink]
    features -> ../../dflash_features25_20260906
    gsm8k -> ../../dflash_qwen3_4b_gsm8k_baseline_20260905
    pilot_data -> ../../dflash_transfer_cost_pilot_20260905
    ... 2 more entries in node12/FILES.txt
  experiments/dflash_cross_size/provenance  [3 entries; 0.00 MiB; 3 artifact]
    dataset.json
    rollout_4096_training.json
    rollout_512_training.json
  experiments/dflash_cross_size/results  [3 entries; 0.07 MiB; 3 artifact]
    metrics.csv
    metrics.json
    training.csv
  experiments/dflash_cross_size/src  [4 entries; 0.01 MiB; 4 artifact]
    features/capture.py
    features/capture_runtime.py
    features/sampling.py
    ... 1 more entries in node12/FILES.txt
  experiments/dflash_features25_20260906/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_features25_20260906/features  [520 entries; 341.44 GiB; 520 artifact]
    dev/4/00000.meta.json
    dev/4/00000.pt
    dev/4/00001.meta.json
    ... 517 more entries in node12/FILES.txt
  experiments/dflash_features25_20260906/setup  [7 entries; 3.06 MiB; 1 artifact, 6 log]
    capture_4_r1-27770.log
    capture_8_r1-27771.log
    check_4-27765.log
    ... 4 more entries in node12/FILES.txt
  experiments/dflash_features25_20260906/validation  [11 entries; 1.29 GiB; 11 artifact]
    comparison.json
    dense/4/check.meta.json
    dense/4/check.pt
    ... 8 more entries in node12/FILES.txt
  experiments/dflash_kicad_mechanism_20260908/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_kicad_mechanism_20260908/adapter  [3 entries; 514.96 MiB; 3 artifact]
    adapter_model.safetensors
    chat_template.jinja
    tokenizer.json
  experiments/dflash_kicad_mechanism_20260908/mechanism  [3 entries; 3.31 MiB; 3 artifact]
    all_mean.pt
    response_mean.pt
    source_factors.pt
  experiments/dflash_kicad_mechanism_20260908/setup  [1 entries; 0.00 MiB; 1 log]
    moments-29355.log
  experiments/dflash_lora_decisive_20260907/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_lora_decisive_20260907/exports  [14 entries; 7.01 GiB; 14 artifact]
    adapted/fusion_r2/config.json
    adapted/fusion_r2/model.safetensors
    base/draft_r3/config.json
    ... 11 more entries in node12/FILES.txt
  experiments/dflash_lora_decisive_20260907/features  [261 entries; 22.71 GiB; 258 artifact, 3 symlink]
    adapted -> /tmp/yashas.kotre/spec_decode/experiments/dflash_lora_objective_20260907/features/full
    base/00000.json
    base/00000.pt
    ... 258 more entries in node12/FILES.txt
  experiments/dflash_lora_decisive_20260907/measurements  [26 entries; 3.84 MiB; 26 artifact]
    check_adapted_check_r3_draft_r3/mapped.json
    check_adapted_check_r3_fusion_r2/mapped.json
    check_adapted_check_r3_fusion_r56/mapped.json
    ... 23 more entries in node12/FILES.txt
  experiments/dflash_lora_decisive_20260907/modules  [12 entries; 6.83 MiB; 12 artifact]
    adapted/fusion_r2/final.pt
    adapted/fusion_r2/progress.json
    adapted/fusion_r2/summary.json
    ... 9 more entries in node12/FILES.txt
  experiments/dflash_lora_decisive_20260907/rollouts  [130 entries; 26.64 MiB; 130 artifact]
    base/00000.json
    base/00032.json
    base/00064.json
    ... 127 more entries in node12/FILES.txt
  experiments/dflash_lora_decisive_20260907/setup  [55 entries; 9.15 MiB; 9 artifact, 46 log]
    audit_base-29034.log
    base_length_probe-29013.log
    base_rollout_probe-29002.log
    ... 52 more entries in node12/FILES.txt
  experiments/dflash_lora_decisive_20260907/validation  [11 entries; 0.01 MiB; 11 artifact]
    base_data.json
    boundary_draft_r3.json
    boundary_fusion_r2.json
    ... 8 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/exports  [12 entries; 6.01 GiB; 12 artifact]
    check/lora/config.json
    check/lora/model.safetensors
    check/mapper/config.json
    ... 9 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/features  [266 entries; 23.24 GiB; 266 artifact]
    check/00000.json
    check/00000.pt
    check_boundary/01056.json
    ... 263 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/measurements  [8 entries; 0.86 MiB; 8 artifact]
    check_native_lora/mapped.json
    check_native_mapper/mapped.json
    full_lora/mapped.json
    ... 5 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/modules  [12 entries; 495.05 MiB; 12 artifact]
    check_native/lora/final.pt
    check_native/lora/progress.json
    check_native/lora/summary.json
    ... 9 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/results  [14 entries; 0.06 MiB; 14 artifact]
    accounting.json
    artifact_manifest.json
    capture_check_0.json
    ... 11 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/setup  [19 entries; 0.30 MiB; 19 log]
    boundary_check-28479.log
    capture_full_0-28484.log
    capture_full_1-28485.log
    ... 16 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/upstream  [42 entries; 3.00 MiB; 32 artifact, 1 excluded_cache_directory, 9 log]
    SpecForge/.devcontainer/Dockerfile
    SpecForge/.editorconfig
    SpecForge/.git
    ... 39 more entries in node12/FILES.txt
  experiments/dflash_lora_objective_20260907/validation  [7 entries; 0.01 MiB; 7 artifact]
    boundary_check.json
    capture_audit.json
    check_native_tokens.json
    ... 4 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_lora_pilot_20260906/exports  [17 entries; 9.35 GiB; 17 artifact]
    explicit_mapped/config.json
    explicit_mapped/draft.safetensors
    explicit_mapped/export_provenance.json
    ... 14 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/features  [517 entries; 11.27 GiB; 516 artifact, 1 symlink]
    full/adapted/00000.json
    full/adapted/00000.pt
    full/adapted/00032.json
    ... 514 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/measurements  [23 entries; 3.11 MiB; 23 artifact]
    acceptance128_20260907/mapped_part0.json
    acceptance128_20260907/mapped_part1.json
    acceptance128_20260907/native_part0.json
    ... 20 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/modules  [6 entries; 562.52 MiB; 6 artifact]
    full/final.pt
    full/summary.json
    probe/final.pt
    ... 3 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/results  [3 entries; 0.00 MiB; 3 artifact]
    acceptance128_20260907.json
    lora_final.json
    math_summary.json
  experiments/dflash_lora_pilot_20260906/rollouts  [129 entries; 26.05 MiB; 129 artifact]
    full/00000.json
    full/00032.json
    full/00064.json
    ... 126 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/setup  [79 entries; 8.24 MiB; 5 artifact, 3 excluded_cache_directory, 71 log]
    acceptance128_20260907_mapped_0-28446.log
    acceptance128_20260907_mapped_1-28447.log
    acceptance128_20260907_native_0-28444.log
    ... 76 more entries in node12/FILES.txt
  experiments/dflash_lora_pilot_20260906/validation  [54 entries; 10.03 MiB; 47 artifact, 7 log]
    acceptance_counter_check.json
    features_audit.json
    investigation_base/ar_graphs.json
    ... 51 more entries in node12/FILES.txt
  experiments/dflash_lora_rank_20260907/exports  [59 entries; 20.02 GiB; 58 artifact, 1 symlink]
    check/draft_r3/config.json
    check/fusion_r112/config.json
    check/fusion_r56/config.json
    ... 56 more entries in node12/FILES.txt
  experiments/dflash_lora_rank_20260907/measurements  [73 entries; 13.07 MiB; 73 artifact]
    body_compression_check_adapted_full_draft_svd1_from_r3/mapped.json
    body_compression_full_adapted_full_draft_svd1_from_r3/mapped.json
    check_r3_draft_r12/mapped.json
    ... 70 more entries in node12/FILES.txt
  experiments/dflash_lora_rank_20260907/modules  [54 entries; 195.80 MiB; 54 artifact]
    check_native/fusion_r56/final.pt
    check_native/fusion_r56/progress.json
    check_native/fusion_r56/summary.json
    ... 51 more entries in node12/FILES.txt
  experiments/dflash_lora_rank_20260907/results  [22 entries; 0.88 MiB; 22 artifact]
    accounting.json
    artifact_manifest.json
    body_compression.json
    ... 19 more entries in node12/FILES.txt
  experiments/dflash_lora_rank_20260907/setup  [111 entries; 2.00 MiB; 1 artifact, 110 log]
    body_compression_check-28913.log
    body_compression_full-28916.log
    check_draft_r3-28738.log
    ... 108 more entries in node12/FILES.txt
  experiments/dflash_lora_rank_20260907/validation  [58 entries; 0.07 MiB; 58 artifact]
    body_compression.json
    body_compression_check.json
    body_compression_full.json
    ... 55 more entries in node12/FILES.txt
  experiments/dflash_nanocoder_20260909/adapter  [3 entries; 262.96 MiB; 3 artifact]
    adapter_model.safetensors
    chat_template.jinja
    tokenizer.json
  experiments/dflash_rollout_length_20260905/common  [260 entries; 222.30 MiB; 130 artifact, 130 log]
    rollouts/dev/00000.jsonl
    rollouts/dev/00000.meta.json
    rollouts/dev/00001.jsonl
    ... 257 more entries in node12/FILES.txt
  experiments/dflash_rollout_length_20260905/evaluation2048  [40 entries; 5.39 MiB; 14 artifact, 26 log]
    ar4_0.log
    ar4_1.log
    ar8_0.log
    ... 37 more entries in node12/FILES.txt
  experiments/dflash_rollout_length_20260905/features  [522 entries; 33.03 GiB; 522 artifact]
    RETENTION.json
    dev/4/00000.meta.json
    dev/4/00000.pt
    ... 519 more entries in node12/FILES.txt
  experiments/dflash_rollout_length_20260905/results  [3 entries; 0.53 MiB; 3 artifact]
    report.md
    summary.json
    superseded/summary_before_revalidation.json
  experiments/dflash_rollout_length_20260905/setup  [26 entries; 0.43 MiB; 1 artifact, 25 log]
    capture_4-27661.log
    capture_8-27662.log
    capture_dev_4.log
    ... 23 more entries in node12/FILES.txt
  experiments/dflash_rollout_length_20260905/validation  [34 entries; 7.59 MiB; 17 artifact, 17 log]
    capture_4.log
    capture_4.pt
    capture_8.log
    ... 31 more entries in node12/FILES.txt
  experiments/dflash_rollout_length_20260905/variants  [4 entries; 2.54 GiB; 3 artifact, 1 log]
    context_linear_16k/best.pt
    context_linear_16k/export/model.safetensors
    context_linear_16k/last.pt
    ... 1 more entries in node12/FILES.txt
  experiments/dflash_transfer_confirm512_20260905/evaluation  [18 entries; 10.94 MiB; 18 log]
    mapped-combined512.jsonl
    naive-combined512.jsonl
    native4-combined512.jsonl
    ... 15 more entries in node12/FILES.txt
  experiments/dflash_transfer_confirm512_20260905/results  [4 entries; 0.52 MiB; 4 artifact]
    accounting.json
    report.md
    summary.json
    ... 1 more entries in node12/FILES.txt
  experiments/dflash_transfer_confirm512_20260905/setup  [20 entries; 0.51 MiB; 2 artifact, 18 log]
    access-27593.log
    access-27609.log
    inspect-27606.log
    ... 17 more entries in node12/FILES.txt
  experiments/dflash_transfer_confirm512_20260905/validation  [4 entries; 0.04 MiB; 2 artifact, 2 log]
    analysis_check.json
    gate.json
    smoke_0.log
    ... 1 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/common  [264 entries; 361.50 MiB; 131 artifact, 133 log]
    dataset/dev.jsonl
    dataset/eval.jsonl
    dataset/train-00000.parquet
    ... 261 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/evaluation  [19 entries; 4.18 MiB; 19 log]
    cost32r1/ar4-r0.jsonl
    cost32r1/ar8-r0.jsonl
    cost32r1/naive-r0.jsonl
    ... 16 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/fast128  [20 entries; 1.11 MiB; 2 artifact, 18 log]
    batch128_probe.log
    capture_4_dev.log
    capture_4_train.log
    ... 17 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/features  [522 entries; 33.03 GiB; 522 artifact]
    RETENTION.json
    dev/4/00000.meta.json
    dev/4/00000.pt
    ... 519 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/results  [3 entries; 0.04 MiB; 3 artifact]
    accounting.json
    pilot_summary.json
    superseded/pilot_summary_before_revalidation.json
  experiments/dflash_transfer_cost_pilot_20260905/setup  [39 entries; 0.41 MiB; 3 artifact, 1 excluded_cache_directory, 35 log]
    bootstrap-cost-27526.out
    cache
    capture128_4.log
    ... 36 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/validation  [56 entries; 609.72 MiB; 24 artifact, 32 log]
    analysis_contract.json
    ar4.engine.log
    capture_4.engine.log
    ... 53 more entries in node12/FILES.txt
  experiments/dflash_transfer_cost_pilot_20260905/variants  [4 entries; 2.54 GiB; 3 artifact, 1 log]
    context_linear_16k/best.pt
    context_linear_16k/export/model.safetensors
    context_linear_16k/last.pt
    ... 1 more entries in node12/FILES.txt
  experiments/dflash_workload_transfer_20260908/__pycache__  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    __pycache__
  experiments/dflash_workload_transfer_20260908/features  [2 entries; 0.00 MiB; 2 symlink]
    check_boundary -> /tmp/yashas.kotre/spec_decode/experiments/dflash_lora_objective_20260907/features/check_boundary
    check_native -> /tmp/yashas.kotre/spec_decode/experiments/dflash_workload_transfer_20260908/features/check_subtitle
  experiments/dflash_workload_transfer_20260908/setup  [5 entries; 5.52 MiB; 4 artifact, 1 log]
    math_eval.json
    subtitle/dataset_v4adv.jsonl
    subtitle/eval.json
    ... 2 more entries in node12/FILES.txt
  ipc  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    ipc
  model_staging/dflash_qwen3_4b  [24 entries; 8.51 GiB; 22 artifact, 2 excluded_cache_directory]
    draft/.cache
    draft/.gitattributes
    draft/README.md
    ... 21 more entries in node12/FILES.txt
  model_staging/dflash_qwen3_8b  [26 entries; 17.22 GiB; 24 artifact, 2 excluded_cache_directory]
    draft/.cache
    draft/.gitattributes
    draft/README.md
    ... 23 more entries in node12/FILES.txt
  model_staging/qwen3_4b_lora_20260906  [38 entries; 392.71 MiB; 37 artifact, 1 log]
    README.md
    creative_writing/README.md
    creative_writing/adapter_config.json
    ... 35 more entries in node12/FILES.txt
  model_staging/qwen3_4b_math_lora_20260906  [10 entries; 252.18 MiB; 9 artifact, 1 log]
    download.log
    download.py
    manifest.json
    ... 7 more entries in node12/FILES.txt
  model_staging/qwen3_4b_subtitle_lora_20260908  [6 entries; 126.08 MiB; 6 artifact]
    README.md
    adapter_config.json
    adapter_model.safetensors
    ... 3 more entries in node12/FILES.txt
  setup/dflash  [1 entries; 0.00 MiB; 1 excluded_cache_directory]
    wheelhouse
  setup/sglang-cu129  [2 entries; 0.00 MiB; 2 excluded_cache_directory]
    uv_cache
    wheelhouse
  sources/dflash-0.1.0  [8 entries; 0.01 MiB; 7 artifact, 1 excluded_cache_directory]
    bin/dflash
    dflash-0.1.0.dist-info/INSTALLER
    dflash-0.1.0.dist-info/METADATA
    ... 5 more entries in node12/FILES.txt
```


### Latest paper supplements (19 September 2026)

- `phase1_recent_results.md`: completed small-data AUF, EAGLE AUF, response-cap, precision and ERC tables.
- `phase2_recent_results.md`: T1 small-data MSE scaling on all four tasks.
- `scripts/update_recent_papers.py`: regenerates these supplements and the included LaTeX tables from retained reports/measurements.
- `papers/recent_results_sources.json`: SHA-256 provenance for supplement inputs.
- `paper/recent_completed.tex`, `paper/phase2/recent_completed.tex`: included supplemental tables in the rebuilt phase PDFs.
