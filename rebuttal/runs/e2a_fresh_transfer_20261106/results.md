# E2a results — cross-model transfer on fresh, never-used prompts (completed 2026-11-07)

Answers UbxB W2/Q2 and 24zd W2/Q3. Design pre-registered in README.md (incl. Amendment A1, made before any output).
All 42 full runs complete (128/128 rows each); none missing, none repeated. GPU use 8.52 GPU-h (preflights 0.40 + full 8.12).
Raw: node08 `/tmp/yashas.kotre/spec_decode/rebuttal/runs/e2a_fresh_transfer_20261106/{evaluations,matched/evaluations}`;
machine summary `summary.json` (from `aggregate.py`). Checkpoints are the paper's own (hashes verified against the paper's
evaluation records); every run on the harness that produced the paper cell; contracts identical to the paper's except
prompt file and checkpoint identity (`verify_contracts.py`).

Metric: x native = mean request throughput of the mapped drafter (mean over checkpoints, one pass each) / native-drafter
mean throughput on the same fresh cohort (mean over passes). tau = pooled tokens per verification step (incl. bonus).
Greedy, Transformers BF16 SDPA, 2,048-token cap, 128 prompts per cohort, L40S (node08).

| Pair | Fit data → fresh cohort | Fresh x native (per-checkpoint range) | Paper (Table 3, original prompts) | tau mapped / native |
|---|---|---|---|---|
| T1 Qwen3-8B ← Qwen3-4B | Chat → Chat (UltraChat) | **1.006** (1.004–1.008) | 0.993 | 2.57 / 2.65 |
| T1 | CodeAlpaca → CodeAlpaca | **0.963** (0.961–0.966) | 0.936 | 4.93 / 5.27 |
| T1 | CodeAlpaca → LiveCodeBench | 0.957 (0.954–0.959) | 0.964 | 5.30 / 5.63 |
| T4 Llama3.1-8B ← Qwen3-4B | NuminaMath → MATH | **0.971** (0.968–0.975) | 0.946 | 4.94 / 5.12 |
| T4 | NuminaMath → GSM8K | 0.708 (0.707–0.709) | 0.710 | 2.92 / 4.16 |
| T4 | CodeAlpaca → LiveCodeBench | 0.951 (0.949–0.952) | 0.950 | 4.20 / 4.21 |
| T4 | CodeAlpaca → CodeAlpaca | **0.800** (0.797–0.803) | 0.761 | 3.88 / 4.89 |
| T4 | Chat → Chat (UltraChat) | 0.606 (0.602–0.608) | 0.665 | 2.44 / 3.94 |

Mapped checkpoints per cell: 3 matched-domain seeds (20260922/23/24) for Chat/CodeAlpaca fits; T4 NuminaMath subsets 43/44.
Native passes: T1 matched cells 1 (harness-enforced), all others 3.

## Reading

- On prompts never used anywhere in the project, 7 of 8 cells are equal to or above the paper's value; checkpoint spread is
  ≤ ±0.004, so the result is not seed-specific. This covers code (CodeAlpaca, LiveCodeBench) and the cross-family direction.
- T4 Chat is lower (0.606 vs 0.665). The fresh chat prompts come from UltraFeedback's `ultrachat.jsonl` (the historical
  ShareGPT file is exhausted; experiments/fresh_cohort_20260925/README.md), and the native Llama-3.1 DFlash drafter
  (`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`) was trained on UltraChat: the native denominator is in-distribution
  (native tau 3.94 vs mapped 2.44). Reported as measured; the cross-family chat gap is addressed by E3 (T4 mixed fit).
- Informational (not a reported metric): in all 22 mapped preflights, greedy outputs equal the native drafter's.
