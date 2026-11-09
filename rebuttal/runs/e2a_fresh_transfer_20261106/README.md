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

## Amendment A2 (2026-11-09, three timing passes for every rebuttal cell; requested by the user through the lead; written before any A2 output exists)

**Reason.** The user requires every fresh evaluation in the rebuttal to be a 3-timing-pass mean. In the pass-0 design
(above) each mapped checkpoint has one timing pass and the T1 matched native has one pass. A2 adds timing passes 1 and 2
for every mapped checkpoint of the six cells the rebuttal reports (UbxB W2), and two more native passes where the native
has one. Evaluation only: no fit, no new checkpoint, no change to cohorts, harnesses, decoding or metric definitions.
The Chat → Chat cells are not in A2 (the rebuttal omits them). An earlier attempt on Modal (`modal_setup/e2a_3pass/`)
was stopped by the user and is not used; A2 runs only on Turing node08, where pass 0 ran.

**Cells and runs (34 + 10 diagnostic).**

| Cell | Harness (as pass 0) | Mapped checkpoints × new passes | Native |
|---|---|---|---|
| T1 CodeAlpaca → CodeAlpaca | matched `t1` | 3 seeds × {1, 2} | pass-0 contract re-run twice (`native_rep`, counts as passes 1–2) |
| T1 CodeAlpaca → LiveCodeBench | canonical | 3 seeds × {1, 2} | 3 original passes; session reference ×2 (diagnostic) |
| T4 NuminaMath → MATH | canonical | subsets 43/44 × {1, 2} | 3 original passes; session reference ×2 (diagnostic) |
| T4 NuminaMath → GSM8K | canonical | subsets 43/44 × {1, 2} | 3 original passes; session reference ×2 (diagnostic) |
| T4 CodeAlpaca → LiveCodeBench | canonical | 3 seeds × {1, 2} | 3 original passes; session reference ×2 (diagnostic) |
| T4 CodeAlpaca → CodeAlpaca | matched `t2t4` / `seedext` | 3 seeds × {1, 2} | 3 original passes; session reference ×2 (diagnostic) |

Checkpoints are the pass-0 files (sha256 re-verified on Turing against `checkpoint_sha256.txt`, 2026-11-09: 8/8 OK).

**Contracts (every A2 contract is derived from the completed pass-0 contract of the same run; nothing else changes).**
- Canonical mapped, pass r: pass-0 contract with `timing_pass = r` (new key → new release, staged by the audit).
- T1 matched mapped, pass r: the harness's own repetition contract, i.e. pass-0 contract + `timing_pass = r` +
  `validated_parent_contract = <pass-0 key>`; it requires the existing pass-0 release. For seed 20260922 the harness
  hard-codes the parent as the paper's original-prompt contract (`AUDITED_ORIGINAL_MAPPED_CONTRACT`); `e2a3_eval_matched.py
  --parent-key` rebinds that one module constant to the fresh pass-0 key, which is what the harness already computes for
  seeds 20260923/24. The harness file is not modified.
- T4 matched mapped, pass r: the T2/T4 harness keeps the pass out of the key (same key and release as pass 0) and writes
  `pass<r>.json`, exactly as the T4 natives' passes 1–2 did.
- T1 matched native: the T1 harness refuses timing passes > 0 for native. Its pass-0 contract (identical key) is re-run
  twice, each into a separate root `rep/p<r>/matched` that holds byte-identical copies of `matched/data/frozen/
  codealpaca_{confirmation,warmup}.json` and of the pass-0 release (`e2a3_eval_matched.py --root`; HERE/BASE rebinding
  only, as `e2a_eval_matched.py` already does). These two runs are native passes 1 and 2 of this cell.
- Native session references (diagnostic): the existing native pass-r contract re-run unchanged into `rep/p<r>/`
  (`e2a3_eval_ref.py` rebinds only `canonical.HERE`; matched via `e2a3_eval_matched.py --root`). Not used in x native.

**Metric (unchanged definition).** x native = mean mapped request throughput over checkpoints × passes {0, 1, 2} / mean
native throughput over its 3 passes. Reported next to the pass-0-only value (results.md, unchanged), with per-checkpoint
range, tau for both arms, and the per-checkpoint pass list. `results.md`/`summary.json` are not modified; A2 writes
`results_3pass.md`/`summary_3pass.json` (`aggregate_3pass.py`).

**Tau parity (greedy determinism).** Every new run must reproduce its pass 0 exactly (pooled tau; per-row output tokens and
acceptance lengths reported). A run that does not is reported and excluded, and its cell is marked unusable; it is not
re-run to obtain parity.

**Day-drift disclosure and diagnostic.** L1 Amendment A4 found that identical outputs ran up to 6–7% faster two days
after pass 0. Passes 1–2 here run 2026-11-09 or later, pass 0 ran 2026-11-06/07. For five cells the native passes are all
from 2026-11-06/07, so day drift enters the 3-pass x native through the mapped passes 1–2 only. To make this visible
without changing the metric, `results_3pass.md` shows (a) the mapped day split per checkpoint (mean of passes 1–2 / pass 0)
and (b) for those five cells a same-session ratio: mean mapped passes 1–2 / mean of a native session reference re-run in
the same Slurm jobs (on the same GPU, immediately before or after the mapped runs). For T1 CodeAlpaca the two new native
passes run in the same jobs as the new mapped passes, so its new-passes-only ratio is shown instead.

**Jobs.** One Slurm job per cell × new pass (12 jobs), 1 GPU each, runs sequential on that GPU: pass 1 = mapped checkpoints
(checkpoint order) then native; pass 2 = native then mapped. GPU identity is logged at job start and before every run. A
failed run is recorded (rc) and the job continues; a documented infrastructure failure is resubmitted identically. Two
dependency lanes → **at most 2 GPUs** (the rest of the 6-GPU cap is held by other packages). Resources: 8 CPUs / 64G
(deviation: pass-0 matched jobs had 16 CPUs / 128G; resources are not part of any contract and `OMP_NUM_THREADS=2` as
before), account `priyesh.shukla`, partition `u22`, QoS `high`, node08. Own bundle path `~/spec_decode/rebuttal/e2a3_code_bundle.tar`.

**Budget.** From the measured pass-0 elapsed times (sacct 58404–58441): 34 A2 runs ≈ 4.6 GPU-h + 10 diagnostic natives
≈ 1.35 GPU-h ≈ **6.0 GPU-h**, ≈ 3 h wall on 2 lanes.

**Gate.** New policy flag `e2a3_authorized`, **false** until `audit_3pass.py --stage release <fresh node copy>` passes
(pass-0 runs complete, keys, checkpoint hashes, releases; derives `validation/e2a3_plan.json`, writes the new canonical
releases and the `rep/` copies). Each A2 job runs `e2a3_plan.guard()` (flag + Slurm allocation) before any run; the
evaluators' own guards and releases apply unchanged.

**New files.** `e2a3_plan.py` (definitions, job guard), `e2a3_eval_matched.py`, `e2a3_eval_ref.py`, `audit_3pass.py`
(`--stage release`, `--stage check`), `make_jobs_3pass.py` (→ `jobs_3pass/`, `schedule_3pass.json`, `submit_3pass.sh`),
`aggregate_3pass.py`. Changed: `execution_policy.json` (adds `e2a3_authorized`), this README (this section). Not changed:
`e2a_eval.py`, `e2a_eval_matched.py`, the harnesses, `plan.json`, `aggregate.py`, all existing releases and outputs.

**Runbook.** (1) fetch node copy; `audit_3pass.py --stage release <copy>` → PASS. (2) set `e2a3_authorized` true (note in
policy). (3) `make_jobs_3pass.py`; `build_code_bundle.py --package rebuttal/runs/e2a_fresh_transfer_20261106`; upload to
`~/spec_decode/rebuttal/e2a3_code_bundle.tar`, sha256 checked on Turing; copy `jobs_3pass/` + `submit_3pass.sh` to
`~/spec_decode/rebuttal/e2a3/`. (4) `squeue`, then `bash submit_3pass.sh`. (5) fetch node copy; `audit_3pass.py --stage
check <copy>` and `aggregate_3pass.py <copy>`.


## Amendment A3 (2026-11-10, the two Chat → Chat cells; requested by the user; written before any A3 output exists)

**Reason.** The rebuttal (UbxB W2) now reports the Chat → Chat cells for Qwen3-8B ← Qwen3-4B (T1) and
Llama3.1-8B ← Qwen3-4B (T4), which A2 left out. A3 adds timing passes 1 and 2 for their mapped checkpoints (3 Chat-fit
seeds each) so that every reported fresh cell is a 3-pass mean. Evaluation only; same cohorts, harnesses, decoding and
metric. A2's subagent was stopped by the user at 01:05; the lead takes over A2's remaining aggregation and runs A3.

**Design = A2, applied to `CELLS = [('T1','chat'), ('T4','chat')]`.** Selected with `E2A3_SET=chat`; every A3 file has the
suffix `_chat` (`validation/e2a3_plan_chat.json`, `audit_3pass_release_chat.json`, `audit_3pass_check_chat.json`,
`jobs_3pass_chat/`, `schedule_3pass_chat.json`, `submit_3pass_chat.sh`, `results_3pass_chat.md`, `summary_3pass_chat.json`).
No A2 file is touched. T1 Chat native has one pass (T1 harness), so, as for T1 CodeAlpaca, its pass-0 contract is re-run
twice in the same jobs (`native_rep`, counts as native passes 1–2). T4 Chat native already has 3 passes; its pass-r
contract is re-run in the same jobs as a diagnostic same-session reference (`native_ref`, not in × native).
Run order per job as A2 (pass 1: mapped then native; pass 2: native then mapped). Tau parity with pass 0 is required.

**Gate.** New flag `e2a3_chat_authorized`, false until `E2A3_SET=chat audit_3pass.py --stage release <fresh node copy>`
passes. Up to 3 dependency lanes (node08; total with other jobs within the 6-GPU cap). Code changes: `e2a3_plan.py`
(the set switch and the chat PASS0_MIN entries), file-name suffixes in `audit_3pass.py`, `make_jobs_3pass.py`,
`aggregate_3pass.py` (empty suffix for A2, so A2 behaviour is unchanged), and `--lanes` up to 3 for the chat set.

**A3 status (2026-11-10 01:22): not run.** The user decided against the Chat-cell passes; `e2a3_chat_authorized` is false again. The A3 release audit, plan and `rep/` copies remain on disk (nothing submitted, no bundle uploaded).
