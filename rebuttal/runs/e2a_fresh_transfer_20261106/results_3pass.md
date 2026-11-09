# E2a Amendment A2 results — 3 timing passes on the fresh cohorts

README.md Amendment A2. Pass 0 = the E2a runs of 2026-11-06/07 (results.md, unchanged). Passes 1–2 = A2 runs on node08 (Slurm jobs 62488, 62489, 62490, 62491, 62492, 62493, 62494, 62495, 62496, 62497, 62498, 62499). Machine summary: `summary_3pass.json`; audits `audit_3pass_release.json`, `audit_3pass_check.json`.

x native (3-pass) = mean mapped request throughput over checkpoints × timing passes {0,1,2} / mean native throughput over its 3 passes, on the same fresh cohort. Native passes: T1 CodeAlpaca = pass 0 + 2 same-contract repeats run in the A2 jobs (the T1 harness allows timing passes > 0 for mapped only); all other cells = the original 3 passes (2026-11-06/07). tau = pooled tokens per verification step; every new run reproduced pass 0 exactly (outputs and tau) unless marked.

| Pair | Fit data → fresh cohort | x native, pass 0 only (results.md) | **x native, 3 passes** (per-checkpoint range) | Paper (Table 3) | tau mapped / native | tau parity, new passes | mapped ckpts × passes | native passes |
|---|---|---|---|---|---|---|---|---|
| T1 Qwen3-8B <- Qwen3-4B | CodeAlpaca -> CodeAlpaca | 0.963 | **0.947** (0.939–0.958) | 0.936 | 4.93 / 5.27 | identical to pass 0 | 3 × 3 | 3 |
| T1 Qwen3-8B <- Qwen3-4B | CodeAlpaca -> LiveCodeBench | 0.957 | **0.956** (0.951–0.961) | 0.964 | 5.30 / 5.63 | identical to pass 0 | 3 × 3 | 3 |
| T4 Llama3.1-8B <- Qwen3-4B | NuminaMath -> MATH | 0.971 | **0.964** (0.964–0.964) | 0.946 | 4.94 / 5.12 | identical to pass 0 | 2 × 3 | 3 |
| T4 Llama3.1-8B <- Qwen3-4B | NuminaMath -> GSM8K | 0.708 | **0.700** (0.700–0.700) | 0.710 | 2.92 / 4.16 | identical to pass 0 | 2 × 3 | 3 |
| T4 Llama3.1-8B <- Qwen3-4B | CodeAlpaca -> LiveCodeBench | 0.951 | **0.941** (0.939–0.942) | 0.950 | 4.20 / 4.21 | identical to pass 0 | 3 × 3 | 3 |
| T4 Llama3.1-8B <- Qwen3-4B | CodeAlpaca -> CodeAlpaca | 0.800 | **0.793** (0.792–0.794) | 0.761 | 3.88 / 4.89 | identical to pass 0 | 3 × 3 | 3 |

## Diagnostics: day drift (not the reported metric)

Pass 0 ran 2026-11-06/07; passes 1–2 ran in the A2 jobs. Identical outputs, so throughput differences are timing only. Session-matched = mean mapped passes 1–2 / mean of the native session reference run in the same jobs (diagnostic re-run of native passes 1–2 into rep/; not used in x native).

| Cell | Mapped day split per checkpoint (mean p1–2 vs p0) | Session-matched x native (p1–2) | Native session ref vs original p1–2 |
|---|---|---|---|
| T1 CodeAlpaca -> CodeAlpaca | 20260922: -7.5%, 20260923: -5.2%, 20260924: -6.4% | nan | (native re-run as passes 1–2; new-passes-only x native 0.939) |
| T1 CodeAlpaca -> LiveCodeBench | 20260922: +0.2%, 20260923: -0.4%, 20260924: -0.5% | 0.959 | -0.5% |
| T4 NuminaMath -> MATH | subset43: -1.6%, subset44: -0.6% | 0.965 | -0.5% |
| T4 NuminaMath -> GSM8K | subset43: -2.0%, subset44: -1.4% | 0.698 | -0.2% |
| T4 CodeAlpaca -> LiveCodeBench | 20260922: -1.4%, 20260923: -1.7%, 20260924: -1.5% | 0.942 | -0.7% |
| T4 CodeAlpaca -> CodeAlpaca | 20260922: -1.0%, 20260923: -1.7%, 20260924: -1.7% | 0.793 | -0.6% |
