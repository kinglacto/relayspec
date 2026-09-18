# DFlash cross-size study

[Complete report](../../experiment_logs/dflash_cross_size.md) · [Performance CSV](results/metrics.csv) · [Training CSV](results/training.csv)

This collection contains the non-LoRA target/drafter transfer study: 18 sweep pipelines, two training-rollout-length pipelines, matched 8B controls and the separately configured native 4B GSM8K measurement. It consolidates the selected implementations and final records without moving large datasets/checkpoints or breaking dependent experiments.

## Entry point

```bash
python3 experiments/dflash_cross_size/study.py list
python3 experiments/dflash_cross_size/study.py verify
python3 experiments/dflash_cross_size/study.py report
python3 experiments/dflash_cross_size/study.py commands
```

`verify` checks source/raw-file hashes, unique prompt coverage, all token IDs and finish reasons. `report` regenerates the Markdown and complete metric exports using saved records, without GPUs. `commands` describes the GPU stage entry points; it does not submit jobs. Analysis uses Python's standard library.

## Source layout

- `src/data/`: pinned split preparation and 512/4096-cap 8B rollout generation.
- `src/features/`: 25% token sampler and vLLM teacher-feature capture/pooling implementation.
- `src/sweep/`: objective definitions, data loader, independent C/E/H training, head-state collection, folded export, vLLM draft wrappers, benchmark and worker telemetry. Submitted revision filenames are retained so worker imports and source hashes remain auditable. `runtime_revalidate_r1.py`, `benchmark_revalidate_r1.py`, and `worker_revalidate_r1.py` are the selected benchmark entry points.
- `src/rollout_comparison/{512,4096}/`: 32-position feature/training implementations.
- `provenance/`: pinned model/dataset identities, file checksums, variants, and all 17 fitting summaries. `sources.json` maps every snapshot to its backing source.
- `results/`: all measured pipeline metrics and training records.
- `artifacts/`: relative links to the backing families holding rollouts, vectors, exports, configs, raw measurements and accounting. Large artifacts are on node12; compact records and code are local.

The source snapshots preserve the recorded directory contracts. Training/export/evaluation accept `SD_SWEEP_OUTPUT`; dataset generation and feature-capture scripts use their recorded backing paths. Do not relocate raw artifacts merely to match the snapshot directory. For capture use the backing family's script with the corresponding selected runtime on `PYTHONPATH`, as specified by its immutable `setup/*.sh`. The exact source content is also collected here. New layouts require explicit path configuration and validation before execution.

## Reproduction sequence

1. Stage the four pinned Qwen/DFlash model snapshots and the pinned first NuminaMath shard. Run dataset preparation once; preserve split IDs and prompt tokens. Reproduce evaluation prompts using the separate suffix documented in the report.
2. Generate 16,384 training and 256 dev continuations with the 8B target, greedy, no thinking, 4096 output tokens maximum. Persist prompt/output IDs, hashes and finish reasons. The separate 512-cap comparison uses its own generation source.
3. Prepare deterministic 25% position metadata. Check sampled capture against dense capture on bounded representative sequences; verify layer/position alignment across teachers. Then capture both teacher representations using the pooling runner. Existing vectors can be reused directly.
4. For H fits, capture 30 native-4B draft query states per training example using the two recorded-response anchors. The capture hooks must never be enabled for evaluation.
5. Train the 17 independent modules from the JSON recipes under `artifacts/sweep/setup/modules/`. Use the first N training examples, 3 epochs and final checkpoint. Export the 18 recipes under `setup/variants/`; the export checks verify folded/unfolded numerical agreement on bounded states, not held-out generalization.
6. Validate every materially different serving path on known answers, EOS and length-cap cases. Then evaluate the fixed 128 prompts at a 2048 output-token cap, checking exact output tokens and finish reasons against AR8. Keep all new outputs under an unused tag. Reuse reference timing only when the hardware and complete benchmark contract match.
7. Retain raw per-request IDs/times/counters and complete source/config identities. Audit before building the report.

The 32-position comparison instead uses its own sparse capture, best-dev selection, and saved 512/4096-cap checkpoints; do not mix that selection procedure with the final-checkpoint sweep.

## Runtime environment

GPU work uses an authorized Slurm allocation on node12 and the read-only `/home/yashas.kotre/opsd/.venv`, with vLLM 0.28.0+cu129, torch 2.13.0+cu129 and Transformers 5.16.1. Artifacts live exclusively below `/tmp/yashas.kotre/spec_decode`; the master home project is for control metadata. Maximum four assistant-launched GPUs in aggregate, including other active studies.

For the selected benchmark set `VLLM_BATCH_INVARIANT=1`, `VLLM_USE_V2_MODEL_RUNNER=0`, `VLLM_NO_USAGE_STATS=1`, `OMP_NUM_THREADS=8`, and `PYTHONDONTWRITEBYTECODE=1`; unset `SD_HEAD_CAPTURE`, `SD_VERIFIER_AUDIT`, and `SD_EQ_EAGER`. Point `PYTHONPATH` at `src/sweep` and `SD_SWEEP_OUTPUT` at the backing sweep artifact root. Put HF/vLLM/Triton caches and `TMPDIR` below the project scratch directory, as in the saved setup scripts. Do not modify the installed environment.

`src/sweep/sitecustomize.py` is needed by subprocesses for capture/runtime registration; keep its selected dependencies together. Files in the older backing families remain available for other studies, but the report and collection here are the canonical non-LoRA entry points.

[Acceptance distribution plot](results/acceptance_distribution.svg) and [all-variant CSV](results/acceptance_distribution.csv) are generated by `acceptance_distribution.py`. These counters exclude warmup but include cold measurement attempts; the JSON records exact scope and count checks.
