# E2a — fresh, untouched prompts for cross-model transfer (pre-registered 2026-11-06)

Answers: **UbxB W2/Q2** ("fully untouched evaluation cohort for code and at least one additional transfer
direction, with the fitting recipe fixed in advance") and **24zd W2/Q3** ("fresh-prompt evaluation for the
reverse same-family transfer or the cross-family setting"). Plan: [`../../plan.md`](../../plan.md) §3.2.

Everything below was fixed **before** any cohort file or output existed. No fit, recipe or hyperparameter is
changed; the checkpoints are the ones already reported in the paper. Fresh cohorts are never used for tuning.

## Cohorts (`build_cohort.py`)

128 prompts each, built with the historical builder's rule (seed 20260911, seeded shuffle, template-group
dedup, cross-workload exclusion, historical suffixes, single user turn, ≤ 3,056 prompt tokens under both
tokenizers). Every source ID, template group, normalized prompt and rendered token list already present
anywhere in the repository — including the September fresh cohorts — is excluded (`scan_exposure.py`).
Selection takes the first 128 surviving candidates; nothing else is inspected.

| Cohort | Source (pinned) | Start of selection |
|---|---|---|
| `math` | MATH test, `DigitalLearningGmbH/MATH-lighteval@0530c786` | after the 260 historical rows |
| `gsm` | GSM8K test, `openai/gsm8k@740312ad` | after the 260 historical rows |
| `code` | LiveCodeBench `code_generation_lite@0fe84c39`, `test*.jsonl` (1,055 problems) | after the 260 historical rows |
| `chat` | UltraFeedback `ultrachat.jsonl@40b43656` (the historical ShareGPT file is exhausted; see `experiments/fresh_cohort_20260925/README.md`) | start of seeded order; September fresh rows are excluded as exposed |
| `codealpaca` | CodeAlpaca_20K publisher test split `@798c567f`, verbatim prompt | start of seeded order; matched-domain warmup/dev/confirmation rows excluded |

Each cohort is written twice with identical text: `data/qwen/` (Qwen3 template, thinking off) and
`data/llama/` (Llama-3.1 template with the historical `Today Date` string). The builder first re-renders every
historical confirmation prompt and requires byte-identical token lists.

## Arms (all existing checkpoints; Transformers BF16 SDPA, greedy, 2,048-token cap, canonical evaluator unchanged)

| Pair | Fits (from `~/rebuttal_backup_20261006`) | Fresh cohorts | Mapped runs | Native runs |
|---|---|---|---|---|
| T1 Qwen3-8B ← Qwen3-4B | CodeAlpaca matched fits, seeds 20260922/23/24 | `codealpaca`, `code` | 3 + 3 | 3 + 3 |
| T1 | Chat matched fits, seeds 20260922/23/24 | `chat` | 3 | 3 |
| T4 Llama3.1-8B ← Qwen3-4B | CodeAlpaca matched fits, 3 seeds | `codealpaca`, `code` | 3 + 3 | 3 + 3 |
| T4 | Chat matched fits, 3 seeds | `chat` | 3 | 3 |
| T4 | NuminaMath fits, subsets 43/44 | `math`, `gsm` | 2 + 2 | 3 + 3 |
| **Total** | | | **22** | **24** |

This mirrors Table 3 (same dataset: Chat→Chat, CodeAlpaca→CodeAlpaca; other dataset: CodeAlpaca→LiveCodeBench,
NuminaMath→MATH/GSM8K). T1 NuminaMath fits no longer exist (scratch purged); T1 MATH already has a fresh check
(Appendix A.2). The reverse direction T2 is covered by E2b (one new fit with the frozen recipe).

- **Mapped:** one timing pass per checkpoint (the checkpoints are the repeated measure).
- **Native:** three timing passes (0/1/2); the mean is the ×native denominator.
- **Reported metric (fixed now):** ×native = mean mapped throughput over checkpoints ÷ mean native throughput
  over passes, per pair and cohort; plus τ (pooled acceptance) for both arms. Also reported per checkpoint.
  All 22 + 24 runs are reported; none is dropped or repeated except for a documented infrastructure failure
  (crash or node fault), in which case the identical run is resubmitted and the failure recorded.
- **Comparison to the paper:** the same cells of Tables 3 (original prompts) are shown side by side.

## Budget

46 runs (≈ 18–20 min each incl. load; T4 includes the tokenizer bridge) + bounded preflights ≈ **20 GPU-h**
(plan.md estimated 13; difference is the LiveCodeBench and CodeAlpaca cohorts for both pairs). Max 4 GPUs.

## Files

- `fetch_sources.py` → `sources/receipt.json` (pinned files, SHA-256 checked; LiveCodeBench streamed to `sources/lcb_light.jsonl`).
- `scan_exposure.py` → `exposure/` (repository-wide exposure index).
- `build_cohort.py` → `data/{qwen,llama}/*_fresh.json`, `data/cohort_provenance.json`.
- Evaluation wrapper, job rendering, staging and aggregation: added before launch; listed here when created.

## Amendment A1 (2026-11-06, before any preflight or full output existed)

Consistency audit against the paper's evaluation code found that the same-dataset cells (Chat fit → Chat,
CodeAlpaca fit → CodeAlpaca) were produced by the **matched-domain harnesses**, not the canonical evaluator.
The first preflight submission (30 jobs) was cancelled before any job started (0 s elapsed). Every fresh cell
now runs on the harness that produced the corresponding paper cell, loaded unmodified from its original path:

| Cells | Harness (unmodified) | Verified identical to the paper's |
|---|---|---|
| T1 Chat, T1 CodeAlpaca | `experiments/dflash_matched_domain_20260922/evaluate_matched.py` (`e2a_eval_matched.py --harness t1`) | sha `3cb30dc6…` in 12 paper evaluation contracts |
| T4 Chat, T4 CodeAlpaca seed 20260922 + native | `experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py` (`--harness t2t4`) | sha `b9c7e39c…` equals the copy in the shipped fit/eval archive |
| T4 seeds 20260923/24 | `experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py` (`--harness seedext`) | sha `86680df8…` equals the copy in the shipped archive |
| CodeAlpaca → LiveCodeBench (T1, T4), NuminaMath → MATH/GSM8K (T4) | canonical `experiments/paper_expansion_20260919/evaluate.py` (`e2a_eval.py`), as in `p1_code_pairing` | sha `ddc05c57…` in 464 paper records |

Consequences (all inherited from the original harnesses, not chosen here):
- Matched cells use the matched warmup prompts (byte-identical copies) and the Llama date `22 Sep 2026`; the
  fresh Chat/CodeAlpaca prompts are re-rendered in that format (`make_matched_files.py`, self-checked against all
  256 original matched confirmation prompts).
- **T1 matched native runs one timing pass** (the T1 harness authorizes repetitions only for mapped). T4 native: 3.
- Slurm resources per harness as in the paper's jobs: matched 16 CPUs / 128G; canonical 8 CPUs / 64G; `OMP_NUM_THREADS=2`.
- Totals: 22 mapped runs (unchanged) + 20 native runs; 30 preflights.

Before release of the full stage, `verify_contracts.py` diffs every preflight contract against a paper contract of
the same harness/pair/method; only prompt-file and checkpoint identity may differ.
