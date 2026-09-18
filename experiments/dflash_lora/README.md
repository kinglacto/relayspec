# DFlash LoRA and workload studies

This is the canonical entry point for the five LoRA/application experiments. Reports describe final scientific methods and results; source and raw measurement identities are kept separately here.

| Study | Report | Method source group |
|---|---|---|
| Feature-MSE pilot | [Pilot](../../experiment_logs/2026-09-07_dflash_lora_pilot.md) | `src/pilot/` |
| Token objective | [CE mapper versus body LoRA](../../experiment_logs/2026-09-07_dflash_lora_objective.md) | `src/objective/` |
| Rank/compression | [Rank study](../../experiment_logs/2026-09-07_dflash_lora_rank.md) | `src/rank/` |
| Matched training-target controls | [Controls](../../experiment_logs/2026-09-08_dflash_lora_decisive_controls.md) | `src/controls/` |
| Math/subtitle application | [Workload transfer](../../experiment_logs/2026-09-08_dflash_workload_transfer.md) | `src/workload/` |

## Audit and tables

From the repository root, run `python3 experiments/dflash_lora/study.py build` to build the source index and all metric/training tables. `python3 experiments/dflash_lora/study.py verify` checks source and measurement hashes. Both are CPU-only; neither submits experiments. The builder uses an explicit final-result selection, joins sharded outputs, checks unique prompt IDs and exact target-specific AR tokens/finish reasons, then computes metrics.

`results/metrics.{json,csv}` contains every final scientific/control row, including complete seed and compression comparisons. `results/training.{json,csv}` contains all independent fits, parameter counts, steps, losses and fitting costs. Shared controls appear in more than one study and are not independent repetitions. Source paths in the JSON make that reuse explicit. Per-study Markdown tables are in `results/{pilot,objective,rank,controls,workload}.md`.

Tau includes one verifier bonus token; draft-only mean and accepted/proposed/verification counts are separate fields. Throughput is generated tokens divided by summed one-request latency, not saturated serving throughput. Paired prompt intervals use10,000 resamples, seed20260907 (20260908 for workload transfer), conditional on recorded timing trials. TTFT/TPOT and historical per-position counters are not invented where absent. Per-position records and plots for workload transfer are under `artifacts/workload/results/`.

## Source organization and reproduction

`src/` contains selected method source snapshots, organized by purpose. `src/runtime/` holds the shared final vLLM inference, feature-capture and acceptance-counter implementation. `provenance/sources.json` pins each snapshot to its original path and SHA-256. Dataset/prompt contracts are grouped under `provenance/<study>/`. `provenance/measurements.json` pins raw outputs and training summaries.

Use the reports for the recipe; the following source map gives the actual implementation:

| Stage | Implementation |
|---|---|
| Math prompt selection | `pilot/prepare_math.py`; `pilot/sampling.py` |
| Pilot paired-feature objective and export | `pilot/math_pipeline_r2.py:fit`; `pilot/modules.py`; `pilot/math_batches.py` |
| Subtitle train/eval selection | `controls/prepare_subtitle.py`; `provenance/workload/subtitle/contract.json` |
| Dense adapted-target features | `objective/capture_r3.py` |
| Full CE mapper/body construction | `objective/training.py` |
| Two-GPU CE training | `objective/train_distributed.py`; `rank/train_r2.py`; `controls/train.py`; `workload/train.py` |
| Low-rank fusion/body and export | `rank/model.py` and corresponding controls/workload models |
| Update compression | `rank/{truncate,compress_more,compress_single,compress_body}.py`; `workload/compress.py` |
| Seed geometry | `rank/seed_subspaces.py` |
| Target-specific evaluation | `rank/evaluate_confirmation.py`; `controls/evaluate.py`; `workload/evaluate_r2.py`, using `runtime/benchmark_safe_r3.py` |
| Acceptance positions and formatting | `workload/{position_metrics,format_metrics}.py` |

The upstream loss/mask code is SpecForge revision953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef at `artifacts/objective/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py`; drafter architecture is its `specforge/modeling/draft/dflash.py`. All wrappers use that pinned implementation with the settings in the reports.

Snapshots are for inspection. Executable scripts resolve datasets/checkpoints relative to their original experiment directory, so run the selected script through `artifacts/<study>/`, which resolves to that directory. For example, within an appropriately budgeted two-GPU Slurm allocation, the rank fit command is `torchrun --standalone --nproc_per_node=2 experiments/dflash_lora/artifacts/rank/train_r2.py --tag full --kind fusion_r56 --epochs 3`. Prepare an isolated copy and a new output tag/directory before producing another experiment; published outputs must not be overwritten. Runtime shell environment and exact flags are retained in each backing `setup/` directory. Reproduction does not require the old job-control sequence.

`artifacts/` links preserve stable paths for existing imports, model weights, datasets, caches and source hashes. Large remote-only tensors may not exist locally; training caches are on node12/node07 and the application evaluation on node06, all within `/tmp/yashas.kotre/spec_decode`. No data or code was moved into unrelated directories. The cross-size study has its separate canonical collection at `../dflash_cross_size/`.

## Subsequent coding studies

The RustMentor study and architecture follow-up retain their executable sources and data in [the coding family](../dflash_coding_lora_20260908/). See [coding methods/results](../../experiment_logs/2026-09-09_dflash_coding_lora.md) and [architecture comparison](../../experiment_logs/2026-09-09_dflash_coding_architectures.md). Their [metric table](../dflash_coding_lora_20260908/results/architecture_metrics.csv) and [acceptance curves](../dflash_coding_lora_20260908/results/architecture_acceptance_survival.csv) are separate from the five-study builder above.

## Shared target-LoRA expert deployment

The [MoE family](../dflash_moe_deployment_20260909/README.md) tests two and three active target-LoRA sets with residual fusion-r56 experts: scratch experts+router and a fresh router over frozen fitted experts. `src/moe/` links the executable sources, and `artifacts/moe/` retains the complete backing family. Training, routing, deployment, exact-output validation and aggregation are separate entry points in that family.

[Completed MoE report](../../experiment_logs/2026-09-09_dflash_moe_deployment.md), [metrics](../dflash_moe_deployment_20260909/results/metrics.csv), and [acceptance curves](../dflash_moe_deployment_20260909/results/acceptance_survival.csv).
