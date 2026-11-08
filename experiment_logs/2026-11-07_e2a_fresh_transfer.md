# E2a — fresh-prompt validation of cross-model transfer (ICLR rebuttal), 2026-11-06/07

**Purpose.** Reviewers UbxB and 24zd noted that the Table 3–4 prompts were used during method development and asked for
untouched cohorts, including code and another transfer direction. This study evaluates the paper's existing T1
(Qwen3-8B ← Qwen3-4B) and T4 (Llama-3.1-8B ← Qwen3-4B) checkpoints on five newly built, never-used 128-prompt cohorts.
No model is trained; no recipe or setting is changed.

**Cohorts.** `rebuttal/runs/e2a_fresh_transfer_20261106/build_cohort.py`: historical builder rule (seed 20260911, seeded
shuffle, template-group dedup, cross-workload exclusion, historical suffixes, ≤3,056 prompt tokens under Qwen and Llama),
excluding every source ID / template group / normalized prompt / rendered token list found anywhere in the repository
(`scan_exposure.py`, incl. the September fresh cohorts). Sources pinned and SHA-256 checked: MATH-lighteval@0530c786,
GSM8K@740312ad, LiveCodeBench code_generation_lite@0fe84c39, UltraFeedback ultrachat.jsonl@40b43656,
CodeAlpaca_20K test@798c567f. Self-checks: all historical confirmation prompts and all 256 matched-domain confirmation
prompts re-render byte-identically.

**Evaluation.** Each cell on the harness that produced the paper cell, loaded unmodified: T1/T4 Chat and CodeAlpaca on
the matched-domain harnesses (`experiments/dflash_matched_domain_20260922/evaluate_matched.py`,
`..._t2_t4_20260923/evaluate_matched.py`, `..._seed_extension_t2_t4_20260924/evaluate_matched.py`); LiveCodeBench, MATH and
GSM8K on `experiments/paper_expansion_20260919/evaluate.py`. Transformers BF16 SDPA, greedy, 2,048 cap, node08 L40S,
`/home/yashas.kotre/.venv` (torch 2.13.0+cu129, transformers 5.16.1). Models re-staged on node08 with every file hash-checked
against the paper's evaluation contracts. Gates: 30 bounded preflights, audit (prompts, eval/warmup files, checkpoint and
harness hashes) all passed; contract diff vs paper contracts: only prompt-file and checkpoint identity differ.

**Runs.** Slurm 58242 (model staging, CPU), preflights 58322–58351, full runs 58358/58368/58378 and the repacked set in
`~/spec_decode/rebuttal/e2a_a1/submitted_full_repack.txt`. 22 mapped runs (one pass per checkpoint) + 20 native runs.
GPU use 8.52 GPU-h.

**Results.** See `rebuttal/runs/e2a_fresh_transfer_20261106/results.md` (and `summary.json`). Fresh ×native: T1 Chat 1.006,
T1 CodeAlpaca 0.963, T1 LiveCodeBench 0.957, T4 MATH 0.971, T4 GSM8K 0.708, T4 LiveCodeBench 0.951, T4 CodeAlpaca 0.800,
T4 Chat 0.606 (paper: 0.993, 0.936, 0.964, 0.946, 0.710, 0.950, 0.761, 0.665).

**Limitations.** Fresh Chat comes from UltraChat (ShareGPT pool exhausted); the native Llama DFlash drafter was trained on
UltraChat, which favours the native denominator for T4 Chat. T1 NuminaMath checkpoints and all T2 checkpoints were lost
with node scratch; T1 MATH has the earlier fresh check (Appendix A.2), T2 is covered by E2b (refit with the frozen recipe).

**Disposition.** Raw outputs on node08 scratch (temporary); summary, audit, contracts and code preserved locally in
`rebuttal/runs/e2a_fresh_transfer_20261106/`.
