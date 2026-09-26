# Spec-Bench evaluation of the T1 cross-transfer pair (prepared 2026-09-25, NOT launched)

This package runs the T1 pair on all 480 Spec-Bench questions:
- target: Qwen3-8B;
- drafter: the Qwen3-4B DFlash drafter, moved to the target through RelaySpec's five input maps;
- references: Qwen3-8B's native DFlash drafter and autoregressive decoding (AR).

Decoding and timing are those of Table 1 in the paper. Nothing has been submitted. Both flags in
`execution_policy.json` are `false`, and every GPU stage and the CPU tokenization check refuse to run until the
user sets them.

The package copies `experiments/fresh_cohort_20260925/` file by file. It differs in three places:
- the eval file is split into four shards;
- the preflight must cover every Spec-Bench category;
- there are more arms.

## Design

| Item | Setting |
| --- | --- |
| Evaluator | `specbench_eval.py`. It is a thin wrapper that runs `experiments/paper_expansion_20260919/evaluate.py` **unchanged** by calling its `main()`, as `fresh_eval.py` does. It rebinds only four names: `resolve_case` (the canonical T1 case with `eval` swapped to one shard), `HERE`, `execution_guard` (reads this folder's policy) and `source_hashes` (adds the wrapper and `cohort_selection.json` hashes). Its only extra argument is `--shard K`, which it consumes before the canonical parser runs. The canonical parser requires `--task`, so `--task chat` is passed as a placeholder; once `eval` is swapped, the case and contract carry no task. |
| Decoding | Canonical T1: BF16, SDPA, greedy, seed 0, 2,048-token cap, natural EOS, two 64-token warmups from the canonical T1 `experiments/dflash_phase2_20260913/data/workloads/qwen/warmup.json`, CUDA-synchronized timer around generation only, source E/H facade for mapped arms, and a release-gated key per contract (the pass is part of the contract). |
| Arms | `ar`; `native`; `mapped_math_{original,subset43,subset44}`, the three NuminaMath fits used by fresh_cohort (same paths and node08 sha256); `mapped_chat_s{20260922,20260923,20260924}`, the three T1 in-domain UltraFeedback Chat fits from `dflash_matched_domain_20260922`; `mapped_mixed`, a placeholder that is bound later (see below). |
| Passes | 3 timing passes (0/1/2) per DFlash arm. AR gets 1 pass by default, as requested; `--ar-passes 3` renders three. |
| Shards | The canonical evaluator asserts exactly 128 rows per eval file (`evaluate.py`, `assert len(rows)==128`), and 480 is not a multiple of 128. The 480 questions are therefore split into 4 shards. Each shard holds 120 real questions (20 from each category group) plus 8 pad rows. **Pads** are exact copies of the first 4 translation and 4 qa questions of the *next* shard, with id `<id>#pad`. They are excluded from every metric and serve only as a cross-job greedy determinism check. Pads add 32 short requests per pass, about 2% of tokens. |
| Full job | One Slurm job per arm and pass. It runs the 4 shards one after another, as 4 separate evaluator processes, each under its own `timeout`. A re-submitted job resumes, because the canonical resume skips complete shards and finished rows. |
| Preflight | One per arm: the canonical `--preflight` on shard 0, with 8 prompts stratified by `len(json.dumps(row))` at indices 0/18/36/54/72/90/108/127 and caps 1/16/64/64/64/64/64/2048. The shard-assignment seed was advanced until those 8 rows were real rows covering **all six category groups**: qa ×2 (caps 1 and 16), mt_bench ×2, math_reasoning, translation, rag, and summarization (1,494-token prompt, cap 2048). There is also one CPU-only job, `tokcheck_cpu`, which re-renders the prompts under the node runtime (`--cpus-per-task=2`, no GPU). |
| Slurm | Account `priyesh.shukla`, partition `u22`, qos `high`. Every job is pinned to node08 with `--nodelist` and uses 1 GPU. Each job runs `flock` and then extracts `/home/yashas.kotre/spec_decode/specbench_t1_20260925.tar` into `/tmp/yashas.kotre/spec_decode`, the same pattern as fresh_cohort. Outputs go to `/scratch/node08/yashas.kotre/spec_decode/experiments/specbench_t1_20260925/{preflight_eval,evaluations,tokcheck}`. |
| Lanes | Dependency lanes (`afterany`) bound the number of GPUs in use. Schedules for 1, 2, 3 and 4 lanes are always rendered (`schedules/*_lanesN.txt`), and the submit scripts take the lane count as their first argument (default 2). |

### Fits (all verified read-only on node08 scratch on 2026-09-25)

| Arm | Export (repo-relative, same path under node08 scratch) | node08 sha256 |
| --- | --- | --- |
| mapped_math_original | `experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001/export/overrides.safetensors` | `0a910656…a8f005` |
| mapped_math_subset43 | `experiments/paper_expansion_20260919/fits/T1_subset43_fivew/export/overrides.safetensors` | `3565bc6a…e424f` |
| mapped_math_subset44 | `experiments/paper_expansion_20260919/fits/T1_subset44_fivew/export/overrides.safetensors` | `d244ce64…9d7a` |
| mapped_chat_s20260922 | `experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260922_fivew/export/overrides.safetensors` | `069d0a38…25c50` |
| mapped_chat_s20260923 | `…/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors` | `3065a785…da2bf` |
| mapped_chat_s20260924 | `…/T1_subsetmatched_chat_20260924_fivew/export/overrides.safetensors` | `6bb1901a…286a7` |

- The full hashes are pinned in `make_jobs.py:FITS` and in `plan.json`.
- The three math hashes equal fresh_cohort's `FIT_SHA`.
- The three chat hashes equal the `checkpoint_sha256` recorded in every `dflash_matched_domain_20260922/evaluations/*` contract. These are the fits behind `results/robustness_summary.json`, where Chat mapped reaches 89.5 / 88.5 / 89.2 tok/s.
- The following files are hash-identical between local and node08: canonical `evaluate.py` (`ddc05c57…`), `common.py`, upstream `dflash/model.py` (`f55b7fe0…`), T1 `warmup.json` (`0ac2272b…`), the Qwen3-8B tokenizer files, `configs/T1.json` and the historical T1 confirmation cohorts.

**node09 fallback.**
- node09 holds identical copies of the original math fit, the three chat fits, both drafters and the canonical code.
- It does **not** hold `T1_subset43_fivew` or `T1_subset44_fivew`.
- `make_jobs.py --node node09` therefore refuses to run unless `--submit-arms` excludes those two arms (and `mapped_mixed`).
- The contract hashes the node's asset files. Releases staged from node08 preflights are therefore valid on node09 only if every hashed file is byte-identical there. If you switch nodes, re-run the preflights on node09.

### `mapped_mixed` (bound later)

`experiments/mixed_fit_t1_20260925` does not exist yet. Once it has written its export, bind it as follows:

```bash
python3 make_jobs.py --lanes 2 --mixed-checkpoint experiments/mixed_fit_t1_20260925/<...>/export/overrides.safetensors \
                     --mixed-sha256 <sha256 of that file on node08>
```

- The file must be in the same format as the matched-domain exports.
- This adds the arm to `plan.json`, `jobs/`, the schedules and the estimates.
- Adding `--submit-arms mapped_mixed` makes the submit scripts submit only that arm's jobs. Use it when the other arms are already submitted.
- The other arms' contracts and releases do not change, because the plan is not part of the contract.
- Before the full stage, re-run `audit_preflights.py`, which covers every arm in the plan, and then rebuild the archive.
- Everything else runs without the mixed arm.

## Data provenance and cohort (`build_cohort.py`)

**Source.** `data/specbench_question.jsonl` is a byte copy of
`https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl`:
- sha256 `4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04`;
- 480 questions, with `question_id` 81–560 and keys `question_id`, `category`, `turns` and `reference`.

The URL points at `main` rather than a commit, so the sha256 is what pins the exact bytes.

**Categories.**
- mt_bench: 80 questions, grouped from the 8 MT-Bench categories writing, roleplay, reasoning, math, coding, extraction, stem and humanities (10 each).
- translation, summarization, qa, math_reasoning and rag: 80 questions each.

**Rendering.** It follows the historical T1 builder (`dflash_phase2_20260913/t4/upstream/experiments/auf_vllm/build_workload_manifests.py`, as reproduced in `fresh_cohort_20260925/build_cohort.py:render`):
- The **first turn only** is used verbatim as a single user message. The 80 MT-Bench questions have two turns, and their second turns are dropped.
- There is no system prompt and no suffix. Spec-Bench prompts already carry their task instruction, for example `Translate German to English:` or `Summarize:`.
- The prompt uses the Qwen3-8B chat template with `add_generation_prompt=True` and `enable_thinking=False`. It is rendered to text and then encoded with `add_special_tokens=False`.

**Records.** Records keep the historical schema `{id, messages, prompt_token_ids, source_row_id}`:
- `id` is `specbench:<question_id>`.
- `source_row_id` is `spec_bench/question.jsonl:question_id=<n>`.
- They also carry `question_id`, `category` (the six groups above), `specbench_category` and `num_turns_in_source`.
- The evaluator ignores the extra fields.
- Pad rows additionally carry `pad_of` and `pad_source_category`, and have `category: "pad"`.

**Files.**

| File | sha256 |
| --- | --- |
| `data/specbench_t1_cohort.json` (480 records) | `9b030379…` |
| `data/shards/specbench_t1_shard0.json` | `b809fee7…` |
| `data/shards/specbench_t1_shard1.json` | `4d042016…` |
| `data/shards/specbench_t1_shard2.json` | `da65c8b1…` |
| `data/shards/specbench_t1_shard3.json` | `4f9b5c1d…` |

Shard seed: 20260926, which is 20260925 advanced by one attempt. The build is deterministic: a rebuild reproduces every hash.
`data/cohort_provenance.json` records everything.

### Checks that passed locally

**Template contract.**
- All 528 rows of the historical T1 Qwen cohorts re-render byte-identically: chat, math, gsm and code confirmation, plus warmup.
- For all 480 Spec-Bench prompts, the evaluator's fallback path (`apply_chat_template(tokenize=True)`) gives the same IDs as the builder path.

**Library versions.** Prompts were tokenized locally with transformers 5.3.0 and tokenizers 0.22.2, the same versions as the fresh_cohort build. The node venv has 5.16.1 / 0.23.1. The evaluator consumes the stored IDs, so the version gap cannot change the decoded prompts. The CPU job `tokcheck_cpu` re-renders everything under the node runtime anyway (see the preflight audit).

**Context limit.** The largest prompt plus cap is 1,500 + 2,048 = 3,548 tokens:
- T1 `max_context` is 8,192 and the Qwen3-8B / DFlash `max_position_embeddings` is 40,960, so there are 0 violations.
- No prompt exceeds the historical 3,056-token prompt rule.
- 19 prompts are longer than 1,024 tokens.

**Prompt-length statistics** (Qwen3-8B tokens, including the template):

| Group | n | min | mean | median | p90 | max |
| --- | --- | --- | --- | --- | --- | --- |
| mt_bench | 80 | 24 | 80.0 | 50 | 191 | 368 |
| translation | 80 | 26 | 53.2 | 51 | 78 | 116 |
| summarization | 80 | 160 | 742.3 | 677 | 1,281 | 1,500 |
| qa | 80 | 21 | 23.5 | 23 | 26 | 30 |
| math_reasoning | 80 | 39 | 71.3 | 67 | 99 | 128 |
| rag | 80 | 629 | 732.0 | 736 | 793 | 855 |
| **all** | 480 | 21 | 283.7 | 69 | 770 | 1,500 |

**Duplicates.** There are no duplicate first turns.

**Overlap with the repository** (`overlap_check.py`, output in `data/overlap_check.json`; informational only):
- The check uses the fresh_cohort exposure index, which covers training, dev, eval and warmup cohorts and saved outputs.
- 272 of 480 questions appear somewhere in the repository: every mt_bench, qa and summarization question, 32 math_reasoning questions, and no translation or rag question.
- Every one of the 44 containing files is a benchmark or evaluation file:
  - the upstream EAGLE benchmark data (`dflash_ready_20260913/{upstream,compat}/EAGLE/eagle/data/{mt_bench,qa,sum,gsm8k}`);
  - the Sept-14 paired-AR eval manifests;
  - GSM8K eval cohorts. **10 Spec-Bench math_reasoning questions are in the T1 `gsm_confirmation` cohort** (with the `\boxed{}` suffix) and 9 are in `gsm_development`;
  - serving and LoRA eval request files.
- No training, fit, rollout or capture file matches, so no mapper-fit input overlaps Spec-Bench.

## Preflight audit (`audit_preflights.py`)

The logic is fresh_cohort's, plus the Spec-Bench-specific checks. Per arm, the audit checks:
- There is exactly one complete bounded 8-row run, with positive timings and pass 0.
- The contract `eval_sha` equals the local shard 0.
- The case target, draft, warmup and pair are canonical T1.
- cap 2048, temperature 0, seed 0, BF16, SDPA, transformers; no smoke, trace or profile.
- The canonical `evaluate.py`, `common.py`, wrapper, `cohort_selection.json` and upstream `model.py` hashes equal the local files.
- The checkpoint sha equals the plan.
- The 8 rows are exactly the canonical preflight selection and cover all six groups.
- The prompt IDs equal the frozen `prompt_token_ids`.
- **Greedy output equality as prefixes:** every mapped arm against native, and native against AR.
- The tokcheck report shows zero mismatches, for both the builder and the fallback path, on files whose hashes match.

**Reviewed exceptions.** BF16 near-ties between the 16-token verification forward and the 1-token AR forward can break prefix equality; fresh_cohort saw native-vs-AR differences on 2/8 math prompts and 6/8 chat prompts. Handle them as follows:
- Inspect the divergences. `audit.json` lists the first differing token and the category of each one.
- Record each accepted case in `reviewed_exceptions.json` as `{arm: note}`.
- Only output-prefix problems can be excepted.

**Releases.** Releases are staged only if every arm passes. For every arm, each of shards 0–3 and each pass in the plan gets a release. Its contract is the preflight contract with only `case.eval`, `eval_sha` and `timing_pass` replaced. The audit asserts that the shard-0 / pass-0 key equals the preflight key. That gives 88 releases for the 8 arms (AR 1 pass), or 100 with `mapped_mixed`.

**Scope difference from fresh_cohort.** Shards 1–3 are admitted through this derivation. Their contents differ from shard 0 only in data: every row's token IDs are checked locally against the frozen cohort, and the node tokcheck re-renders them. They are not decoded in a preflight.

The whole audit, archive and aggregation pipeline was exercised end to end on synthetic outputs in a scratch mirror of this folder:
- An injected divergence was caught.
- A reviewed exception released it.
- All 88 derived keys matched the keys recomputed from full contracts.
- The archive gates refused to build while the flags were false.

## Aggregation (`aggregate.py`)

A pass counts only when all 4 shards are complete. Pads are excluded. For each arm, `aggregate.py` reports, overall and for each of the 6 groups:
- **mean per-request TPS** (tokens / request seconds, averaged over the 480 questions): the mean over passes, with the SD over passes;
- pooled TPS;
- **pooled acceptance length τ** (sum of acceptance lengths / verification steps);
- mean output length and the number of outputs that hit the 2,048 cap;
- **×native** and **×AR** (ratios of pass-averaged mean TPS in the same scope).

For the fit families (`math_fits`, `chat_fits`), it reports the mean and **SD across the three fits** of TPS, τ, ×native and ×AR, overall and per category.

Output-equality checks:
- pass-0 output equality against native, exact and as prefixes, per category, plus native vs AR;
- pad determinism;
- cross-pass output equality.

It writes `summary.json`.

## Cost estimate

No Qwen3-8B outputs on Spec-Bench exist in the repository. The Sept-14 paired-AR runs executed only math500, although their manifests list MT-Bench. Output lengths are therefore assumptions, based on measured T1 lengths: Chat averages 710 tokens per prompt, GSM 286 and MATH about 700.

| Group | Assumed tokens per question |
| --- | --- |
| mt_bench | 800 |
| translation | 100 |
| summarization | 250 |
| qa | 250 |
| math_reasoning | 300 |
| rag | 300 |

That comes to about 41.4k tokens per shard including pads, or 166k per arm-pass.

Assumed pooled throughput comes from saved T1 canonical runs:

| Arm kind | Assumed tok/s | Basis |
| --- | --- | --- |
| native | 88 | T1 Chat native 88 |
| Chat fits | 85 | 87–89 on Chat |
| math fits | 72 | 64–68 on Chat, 150–175 on GSM, ~160–215 on MATH |
| AR | 36 | 35.1 Chat, 37.8 MATH, 37.4 math500 |

Overhead is 4 min for the first shard (cold load, asset hashing, warmup) and 1.5 min for each later shard (page cache).

| Stage | Jobs | Minutes per job | GPU-h |
| --- | --- | --- | --- |
| Preflights | 8 GPU + 1 CPU | ~6 (limit 30) | 0.8 |
| native × 3 | 3 | 40 | 2.0 |
| Chat fits × 3 × 3 | 9 | 41 | 6.2 |
| math fits × 3 × 3 | 9 | 47 | 7.0 |
| AR × 1 | 1 | 85 | 1.4 |
| **Full total, without mixed** | 22 jobs (88 evaluator runs) | | **16.6** |
| **Package total, without mixed** | | | **17.4 GPU-h** |
| `mapped_mixed`: 1 preflight + 3 passes | 4 | 6 + 3 × 41 | +2.15, giving **19.5 GPU-h** in total |

Wall time (from `schedule.json`, greedy longest-first lanes):

| Lanes | Preflight wall | Full wall (8 arms) | Full wall (with mixed) |
| --- | --- | --- | --- |
| 2 | ~0.4 h | **~8.6 h** | ~9.3 h |
| 4 | ~0.2 h | **~4.4 h** | ~5.0 h |

The audit and the archive rebuild between the two stages add some time on top of these figures.

- `--ar-passes 3` adds 2 × 85 min, i.e. +2.8 GPU-h.
- If Qwen3 answers are 1.5× longer than assumed (it is verbose on qa and summaries), the full stage grows to about 23 GPU-h: about 12 h on 2 lanes and 6 h on 4 lanes.
- The Slurm upper bound, with every job at its limit (DFlash 170 min, AR 310 min, preflight 30 min), is 68.7 GPU-h, or 77.7 GPU-h with mixed.

## Launch order

1. On Turing, check what is running (`squeue -u yashas.kotre`). On 2026-09-25 the fresh_cohort full runs were in progress on node08, with 15 of 26 evaluation directories written and 2 lanes. The 4-GPU cap covers everything we run, so use 2 lanes while fresh_cohort is running (or prefix `AFTER=<jobid>`), and 4 lanes once it is done.
2. Locally, after the user authorizes the preflights:
   - Set `evaluation_preflight_authorized: true` in `execution_policy.json`.
   - Run `python3 build_archive.py --stage preflight`.
   - Run `scp dist/specbench_t1_20260925.tar yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/`.
   - Run `rsync -a jobs schedules submit_preflight.sh submit_full.sh dist/specbench_t1_20260925.tar.sha256 yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/sb_jobs/`.
3. On Turing, run `bash /home/yashas.kotre/spec_decode/sb_jobs/submit_preflight.sh 2`. This submits 1 CPU tokcheck job and 8 GPU preflights in 2 lanes, about 0.4 h.
4. When all of them are done, fetch the results and audit:
   - `rsync -a turing:/scratch/node08/yashas.kotre/spec_decode/experiments/specbench_t1_20260925/preflight_eval/ pf_raw/`
   - `rsync -a turing:/scratch/node08/yashas.kotre/spec_decode/experiments/specbench_t1_20260925/tokcheck/ tokcheck/`
   - Run `python3 audit_preflights.py pf_raw`. It must print `ALL PASSED 88 releases staged`.
   - Review any BF16 near-tie in `audit.json` and record it in `reviewed_exceptions.json`.
5. After the user authorizes the full runs:
   - Set `evaluation_authorized: true`.
   - Run `python3 build_archive.py --stage full`.
   - Copy the tar and the `.sha256` file again. They replace the old ones.
6. On Turing, run `bash sb_jobs/submit_full.sh 2` (about 8.6 h) or `bash sb_jobs/submit_full.sh 4` (about 4.4 h). This submits 22 jobs.
7. Fetch `…/specbench_t1_20260925/evaluations/` into `ev_raw/`, then run `python3 aggregate.py ev_raw`.
8. Mixed arm, once it exists:
   - Run `python3 make_jobs.py --lanes 2 --mixed-checkpoint … --mixed-sha256 … --submit-arms mapped_mixed`.
   - Rsync `jobs`, `schedules` and the submit scripts.
   - Run `submit_preflight.sh 1`.
   - Fetch the new preflight, then re-run `audit_preflights.py pf_raw`, which now covers 9 arms and 100 releases.
   - Run `build_archive.py --stage full`, copy the tar, and run `submit_full.sh 1` (or 2).

## Files

- `build_cohort.py`: frozen cohort, shards, provenance and `cohort_selection.json`.
- `overlap_check.py`: `data/overlap_check.json`.
- `data/`: the Spec-Bench copy, the cohort, the shards, provenance and the overlap report.
- `specbench_eval.py`: the evaluator wrapper.
- `check_tokenization.py`: the CPU-only node re-render.
- `execution_policy.json`: both flags `false`.
- `reviewed_exceptions.json`: empty.
- `make_jobs.py`: writes `jobs/*.sbatch`, `plan.json`, `schedule.json`, `schedules/` and the submit scripts.
- `submit_preflight.sh [LANES]`, `submit_full.sh [LANES]`: the submit scripts.
- `build_archive.py`: gated by the policy flags; the full stage also requires the audit to have passed.
- `audit_preflights.py`, `aggregate.py`: the preflight audit and the aggregation.

## Uncertainties and caveats

1. **Not the official Spec-Bench protocol for MT-Bench.**
   - Only the first turn is used; official Spec-Bench also decodes the second turn, conditioned on the model's own first answer.
   - There is no system prompt, the chat template is Qwen3 non-thinking, and outputs are capped at 2,048 tokens.
   - The numbers are therefore Table-1-comparable, but not leaderboard-comparable.
2. **Output lengths are assumed**, so the GPU-hour figures could be off by up to about 1.5×. The first full job's log gives the real figure.
3. **Shard-derived releases.** Shards 1–3 are released through contract derivation from the shard-0 preflight, not through their own bounded decode (see the preflight audit section).
4. **Exposure.** 10 math_reasoning questions are also in the T1 GSM confirmation cohort, and every mt_bench, qa and summarization question sits in upstream benchmark files in the repository. None of them is in any fit's training data.
5. **The Chat fits were measured historically with `evaluate_matched.py`** (seed 42). Here they go through the canonical evaluator, seed 0, the same one used for the math fits and Table 1. Decoding is greedy, so the seed does not change outputs.
6. **Scratch is not durable.** Re-verify the node08 hashes if much time passes before submission; `make_jobs.py:FITS` holds the full values.
7. **Side effect.** While `overlap_check.py` was being built, importing `fresh_cohort_20260925/scan_exposure.py` created a new file, `experiments/fresh_cohort_20260925/__pycache__/scan_exposure.cpython-310.pyc`. It was left in place; nothing was deleted. The script now sets `sys.dont_write_bytecode`.
