# Five-W AUF mechanistic probes

Prepared locally; **nothing submitted**. Study specification: `../../probe.md`. Domains: GSM8K (`math`), KiCad and NanoCoder. Start with the selected 4096-example, 32-anchor, one-epoch five-W checkpoints. Do not silently substitute later scaling checkpoints.

## Components

- `calibrate.py`: reproducible, bounded training-only sampling from existing dense feature shards; no target generation. Default 64 examples × at most 16 generated positions. Increase only deliberately, recording the cohort.
- `probes.py geometry`: full-W/change/fusion spectra, principal angles with random controls, cross-layer cancellation, RMSNorm Jacobian and radial geometry. With exactly paired base features, also target-shift cosine/shuffled control and a fixed shift-subspace basis.
- `probes.py export`: whole-W/change rank truncations, fusion subspace/complement, leave-one/only-one-layer, correction strength, exact additive reparameterization and fixed target-shift projections. Source another domain's checkpoint for swaps, keeping the target domain unchanged. Verify identical frozen fusion hash and feature-layer order first.
- `plan.py`: explicit three-domain staged task manifest. Adaptive ranks are candidates, not an instruction to evaluate every rank. No automatic job submission.
- `probe_worker.py`: tokenwise radial/perpendicular correction **before RMSNorm**, plus matched native/full hook controls. These controls all compute native and adapted fusion; include their actual overhead in reporting.
- `evaluate.py`, `run_eval.sh`: reuse the existing vLLM target-LoRA runtime, sampler, warmup, counters and exact token/finish references. One allocated GPU per variant; safe to parallelize distinct tags. Small correctness gate precedes the 128-prompt benchmark.
- `optimization.py`: first-step zero-moment AdamW coordinate comparison, given a genuine AUF effective-fusion gradient from a recorded canonical batch. Never substitute a random gradient and claim it is an empirical training result.
- `report.py`: paired-prompt speedup/latency-retention intervals, acceptance, parameters and original fitting/preparation time, preserving every variant including negative results.

## Example (inside this directory)

```bash
python3 plan.py --out setup/tasks.json
python3 calibrate.py --features ../dflash_auf32_20260912/features/math --out setup/math_calibration.pt
python3 probes.py geometry --native ../../model_staging/dflash_qwen3_4b/draft \
  --checkpoint ../dflash_auf32_20260912/modules/math_maps_full/maps_full/final.pt \
  --calibration setup/math_calibration.pt --out results/math_geometry.json
python3 probes.py export --native ../../model_staging/dflash_qwen3_4b/draft \
  --checkpoint ../dflash_auf32_20260912/modules/math_maps_full/maps_full/final.pt \
  --kind delta_rank --rank 2 --training-seconds 159.7576 --out exports/math_delta_r2
python3 validate_export.py --export exports/math_delta_r2
# Only after allocation and bounded validation; no sbatch is performed by this script:
SD_DOMAIN=math CUDA_VISIBLE_DEVICES=0 bash run_eval.sh --export exports/math_delta_r2 --tag delta_r2
```

Resolve actual cache/checkpoint paths against the selected run before execution. The training-time example is the existing GSM8K five-W result; use each source checkpoint's own measured time. New export paths are required: exports refuse overwrites. Use new benchmark tags for different exports. Static exports retain the same dense inference graph; low-rank factor storage is not evidence of inference acceleration.

## Input contracts and remaining GPU gates

Calibration `.pt`: `split='train'`, `adapted [tokens,12800]`, unique `token_keys`, `provenance`. Optional `base` must have identical shape and `base_token_keys == token_keys`. Paired base features require canonical teacher-forced prefill on the same token IDs if absent. **This package does not generate those missing features or pretend cached projections are a live two-model benchmark.** The costed tokenwise target-shift two-model diagnostic remains conditional; fixed-projector interventions are implemented.

Dynamic exports use `--kind full --hook radial` (or perpendicular/full/native). Before their evaluation, run a representative GPU numerical and CUDA-graph audit of the fc hook against explicit native/adapted projection formulas. Record `runtime_validation.json` in that export with `numerical_pass`, `cuda_graph_pass`, `export_sha256`. Evaluation refuses to run without this evidence. CPU unit tests do not establish vLLM hook correctness. The runtime is custom, not an official upstream probe implementation.

Pinned training implementation remains SpecForge `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`; inference reuses `dflash_auf32_20260912/runtime.py` and `dflash_lora_pilot_20260906/benchmark_safe_r3.py`. No loss/training modification is part of these post-hoc probes. The gradient input to `optimization.py` needs `F,W,H` tensors `[5,d,d]`, `objective='auf'`, and batch/checkpoint/anchor provenance. Capturing that actual gradient and any short training trajectory are separate from this offline update comparison; no new fit is queued.

Report manifest: `native` and `full` are lists of raw benchmark JSON paths (128 unique prompts each); `variants` entries have `name`, `files` (raw JSON list), `provenance` (export JSON path). Run `python3 report.py manifest.json results/table.json`. Retention ≥0.98 concerns latency reduction, not energy or speedup ratios. Boundary candidates require repeat timing confirmation; prompt bootstrap alone misses run-to-run noise.

Before a large probe batch: audit geometry sample/provenance, export equivalence, frozen weights, short/long exact agreement and any hook discrepancies. Keep gate evidence in `validation/`. Final experiment log must include all measured interventions, settings, formulas, timing and limitations; no results are claimed yet.
