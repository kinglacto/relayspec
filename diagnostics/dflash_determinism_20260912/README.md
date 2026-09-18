# Isolated AR / native DFlash determinism investigation

Purpose: find a supported vLLM configuration that gives exact generated token IDs and finish reasons for AR versus native DFlash, and measure its cost relative to optimized execution. This directory does not release deployment, probes, or the 18-way ablation re-evaluation.

Pinned runtime: vLLM 0.28.0, torch 2.13.0+cu129, NVIDIA L40S on node09. Targets are Qwen3-4B **with each active GSM8K/KiCad/NanoCoder target adapter**. The frozen native DFlash drafter uses the existing safe weight-sharing fix: share embedding/head weight storage, not the target's LoRA-wrapped modules. This is a local integration modification, not an upstream configuration flag.

Prompt/tokenization, datasets, target/draft paths, LoRA requests, acceptance counters, warmup, and synchronized completed-generation timing are inherited from `experiments/dflash_auf32_20260912` and `experiments/dflash_lora_pilot_20260906/benchmark_safe_r3.py`. Thinking disabled; temperature 0, seed 0; single request at a time. Caps remain 2048 (math/NanoCoder) and 8192 (KiCad). Diagnostic gates use the two existing per-domain gate IDs, including previously divergent prompts. Compilation/model loading/warmup are outside inference timing; new-JIT repetitions are retained separately by the inherited runner.

## Candidates

- `compiled_custom`: `VLLM_BATCH_INVARIANT=1`, compilation mode 3 / Inductor, `custom_ops=["all"]`, async scheduling false, CUDA graphs enabled by resolved default. This specifically preserves custom operator dispatch, including the batch-invariant RMSNorm implementation, which Inductor can otherwise replace.
- `fast_workspace`: batch invariance off, compilation mode 3, custom operators all, async false, `CUBLAS_WORKSPACE_CONFIG=:16:8`, `CUBLASLT_WORKSPACE_SIZE=1`, FlashAttention maximum graph split count 1. This is an unverified candidate, **not a guarantee of batch invariance**. It does not force every attention path to one split.
- `legacy`: batch invariance on, compilation mode 0, async false, FULL CUDA graphs with capture sizes 1,2,4,8,16,32,64. Previous full evaluations used this profile; historical results must not be relabeled as newly measured here.

All actual engine arguments and resolved compilation/scheduling config are saved with the raw outputs. Gate success alone is not 128/128 validation. Reject any failed pair regardless of whether numerical near ties explain it. Do not scale a failed candidate. Preserve raw outputs.

## Source findings

- Installed vLLM `config/compilation.py` documents that Inductor defaults to disabling custom ops; enabling `all` preserves them.
- Installed `model_executor/layers/layernorm.py` dispatches `forward_cuda` to `rms_norm_batch_invariant` under batch invariance.
- Installed `model_executor/layers/batch_invariant.py` uses persistent Triton matmul overrides on compute-capability family 8.x (including L40S 8.9); this can explain a substantial performance cost. It is not sufficient to blame compilation alone.
- Official batch-invariance documentation explicitly warns of performance cost: https://docs.vllm.ai/en/latest/features/batch_invariance/ . It does not promise peak speed for DFlash+LoRA.

## DFlash paper

Local `dflash.pdf`, main section 5.1 and Table 1: Qwen3, thinking disabled, Transformers backend, H200, block size 16, 2048 generated-token maximum; temperature 0 greedy and temperature 1 experiments are reported separately. The top-k 10 / seven draft steps in that paragraph refer to **EAGLE's tree**, not DFlash sampling. Appendix A.4 reports vLLM for **Qwen3.5-9B** at concurrency 1/8/16/32. The PDF does not disclose the exact vLLM compilation, async scheduling, batch-invariance, or CUDA-graph flags; do not invent those or call this an exact vLLM paper replication.

`dflash.txt` is a local pdftotext extraction for locating these passages. `setup/jobs.json` identifies isolated jobs. `collect.py` retrieves small raw result JSONs and checks pairwise exact agreement.

## Bounded search outcome

No near-optimized profile passed all tested AR/native comparisons. The compilation-enabled invariant/custom-op profile passed 2/2 per domain but is substantially slower and has NOT been tested on 128 prompts in this diagnostic. No full-scale run is released.

| Profile / domain | Exact | AR tok/s | Native tok/s |
|---|---:|---:|---:|
| kicad_compiled_custom_gate | 2/2 | 27.06 | 141.58 |
| kicad_fast_workspace_gate | 0/2 | 59.52 | 248.23 |
| math_compiled_custom_gate | 2/2 | 29.97 | 132.02 |
| math_fast_workspace_confirm | 13/16 | 64.54 | 230.48 |
| math_fast_workspace_gate | 2/2 | 64.18 | 245.82 |
| nanocoder_compiled_custom_gate | 2/2 | 29.86 | 127.80 |
| nanocoder_fast_fixedgraph_gate | 1/2 | 64.91 | 253.58 |
| nanocoder_fast_workspace_gate | 1/2 | 64.30 | 250.38 |

These are diagnostic prompt subsets, not full evaluation or directly comparable speedup measurements between profiles with differing outputs. Raw output IDs, first divergence positions and finish reasons are in `comparison.json` / `measurements`. All isolated jobs finished; no downstream jobs launched. The `fast_fixedgraph` candidate additionally requested FULL CUDA graphs with capture size exactly 16; it also failed.
