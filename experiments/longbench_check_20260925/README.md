# LongBench long-input degradation check (prepared 2026-09-25, NOT launched)

**Question.** Does the native Qwen3-4B DFlash drafter accept fewer tokens as the input gets longer? DFlash's
Table 4 reports this for its base Qwen3.5-27B drafter on LongBench hotpotqa, qasper and gov_report:

| Context | hotpotqa | qasper | gov_report |
| --- | --- | --- | --- |
| 4K | 4.91 | 5.17 | 3.93 |
| 8K | 4.46 | 4.17 | 3.32 |
| 16K | 3.61 | 3.57 | 2.67 |

The DFlash drafters were trained with a maximum sequence length of 3,072 tokens (DFlash appendix). Our
2–4K bucket therefore straddles the training length, and the other two buckets lie beyond it.

Nothing has been submitted. Both flags in `execution_policy.json` are `false`.

## Design

| Item | Setting |
| --- | --- |
| Target / drafter | Base `model_staging/dflash_qwen3_4b/target` (Qwen3-4B, no adapter) with the native `model_staging/dflash_qwen3_4b/draft` (z-lab Qwen3-4B-DFlash-b16) and AR. There is no mapping. |
| Code path | `longbench_eval.py`. It uses the pinned `experiments/dflash_transformers_20260912/upstream/dflash` `dflash_generate`, with the same generation and timing as `experiments/dgx_spark_20260924/spark_eval.py`: BF16, SDPA, greedy (T=0, top-p 1, top-k 0), seed 0 reset per call, block size 16 (AR uses block 1 through the same function), two 64-token warmups excluded, CUDA-synchronized timer around the generate call only. **Cap 512**, natural EOS, 1 timing pass. |
| Prompts | `data/longbench_buckets.json`: 96 prompts in 3 buckets × 4 datasets × 8. Each record stores `messages`, `prompt_token_ids`, `bucket`, `dataset` and the reference `answers`. |
| Preflight | 4 prompts with caps 16/64/64/512: the shortest overall (2,300 tokens), the median of 4–8K, the median of 8–16K, and the longest overall (16,311 tokens, at the full 512-token cap), which probes worst-case memory. The preflight also re-renders all 98 stored prompts under the node runtime before loading any model. |
| Release | Full runs require `validation/eval_<key>_release.json`. The preflight and full contracts are identical, so the key is the same. |
| Slurm | Default node09, which has the same hash-verified 4B assets and upstream code as node08. Account `priyesh.shukla`, `u22`, `high`, 1 GPU/job, **1 dependency lane** (1 GPU). This fits next to the fresh-cohort package's 3 node08 lanes. Jobs extract `/home/yashas.kotre/spec_decode/longbench_check_20260925.tar`. `python3 make_jobs.py --node node08 --lanes 2` also works. |

## Prompt construction (`build_prompts.py`)

- **Source:** `zai-org/LongBench` (formerly THUDM/LongBench) `data.zip` at revision `5e628be4…`
  (sha256 `cb45b11a…`). The standard and LongBench-E files of hotpotqa, qasper, gov_report and
  multifieldqa_en are in `sources/` (69 MB) and are merged by `_id`.
- **Template:** the official LongBench prompt from `sources/dataset2prompt.json` (THUDM/LongBench
  `LongBench/config`), formatted with the record's context and input.
- **Rendering:** one user turn with the Qwen3 chat template, `add_generation_prompt=True`,
  `enable_thinking=False`, Qwen3-4B tokenizer.
- **No truncation:** a record's bucket is its full rendered prompt length.
- **Order:** within each dataset and bucket, the first 8 records by `sha256("20260925:<dataset>:<_id>")`.
- **Warmup:** two unused records (qasper at 2.5K tokens and hotpotqa at 8.5K tokens), stored in
  `data/warmup.json`.

| Bucket | Qwen prompt tokens (min / mean / max) | Eligible records (hotpotqa / qasper / gov_report / multifieldqa_en) |
| --- | --- | --- |
| b2k_4k [2048, 4096) | 2,300 / 3,123 / 4,059 | 29 / 121 / 90 / 30 |
| b4k_8k [4096, 8192) | 4,160 / 5,675 / 7,992 | 111 / 254 / 175 / 49 |
| b8k_16k [8192, 16384) | 8,240 / 11,220 / 16,311 | 250 / 32 / 172 / 61 |

**Context limits.**
- Target and drafter both have `max_position_embeddings = 40960`, `rope_theta = 1e6`, no rope scaling and
  no sliding window. The drafter has 5 full-attention layers reading target layers [1, 9, 17, 25, 33].
- The longest prompt plus the 512-token cap is 16,823 tokens, well within the limit.
- Estimated memory at 16.8K tokens:
  - 4B BF16 weights: about 8 GB
  - KV cache (36 layers × 8 KV heads × 128 × 2 × 2 B per token): about 2.5 GB
  - Prefill hidden states for all 37 layers (needed to extract the context features): about 3.1 GB
  - Drafter: under 1 GB
- This fits a 48 GB L40S, and the preflight runs the longest prompt to confirm it.

## Metrics (`aggregate.py`)

Reported per bucket, and per bucket × dataset:
- Native pooled acceptance: emitted tokens per verification step, including the bonus token. This is the
  primary metric and matches DFlash's τ.
- Mean per-request acceptance.
- Request TPS including prefill, and decode TPS (`seconds − ttft`), for native and AR.
- Native/AR ratios.
- Mean TTFT, output length, cap hits, and whether native output exactly equals AR output.

## Cost estimate

The expected output is about 13–16k tokens per 96-prompt pass: 24 gov_report summaries near the 512-token
cap plus short QA answers. AR runs at about 30 tok/s at 2–16K context, and prefill is under 2 s per prompt.
Each run also has about 4 min of load, asset hashing and warmup.

| Stage | Jobs | Estimate | GPU-hours | Wall time (1 lane) |
| --- | --- | --- | --- | --- |
| Preflights (native, AR) | 2 | ~6 min each (limit 30) | 0.2 | ~0.2 h |
| Full (native ~12 min, AR ~22 min; limits 60 / 90) | 2 | | 0.57 | ~0.6 h |
| **Total** | 4 | | **≈0.8 GPU-h** (Slurm upper bound 3.5) | **≈0.8 h**, plus the audit |

Three timing passes would add only about 0.6 GPU-h, but the task specified 1 pass. The acceptance lengths are
deterministic under greedy decoding, so a single pass fully answers the degradation question. TPS ratios
from one pass carry timing noise.

## Files

- `sources/`: the LongBench jsonl files, `dataset2prompt.json` and `dataset2maxlen.json`.
- `build_prompts.py`, `data/`: the buckets, the warmup prompts and `provenance.json`.
- `longbench_eval.py`: the evaluator.
- `execution_policy.json`: both flags `false`.
- `make_jobs.py`: writes `jobs/{native,ar}_{pf,p0}.sbatch`, `plan.json`, `schedule.json` and
  `submit_{preflight,full}.sh`.
- `build_archive.py`: builds the job tar.
- `audit_preflights.py`: stages the 2 releases.
- `aggregate.py`: builds the summary.

## Submission order

1. On Turing, check `squeue -u yashas.kotre`. Together with the fresh-cohort package (3 lanes), we stay at 4
   GPUs or fewer.
2. Locally, after the user authorizes the preflights:
   - Set `evaluation_preflight_authorized: true`.
   - Run `python3 build_archive.py --stage preflight`.
   - Run `scp dist/longbench_check_20260925.tar yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/`.
   - Run `rsync -a jobs submit_preflight.sh submit_full.sh yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/lb_jobs/`.
3. On Turing, run `bash /home/yashas.kotre/spec_decode/lb_jobs/submit_preflight.sh`. This submits `native_pf`
   and then `ar_pf` in one lane.
4. Run `rsync -a turing:/scratch/node09/yashas.kotre/spec_decode/experiments/longbench_check_20260925/preflight_eval/ pf_raw/`,
   then `python3 audit_preflights.py pf_raw`. It must print `ALL PASSED`. If a native/AR prefix mismatch comes
   from a BF16 tie, inspect it and record it in `reviewed_exceptions.json` (`{"native": note}`).
5. After the user authorizes the full runs:
   - Set `evaluation_authorized: true`.
   - Run `python3 build_archive.py --stage full`.
   - Copy the tar again.
6. Run `bash lb_jobs/submit_full.sh`. This submits `native_p0` and then `ar_p0`.
7. Fetch `…/evaluations/` into `ev_raw/`, then run `python3 aggregate.py ev_raw`.

## Blockers and risks

1. **Not authorized.** Both flags are `false`, and `build_archive.py` refuses to run until they are set.
2. **Short outputs.** 72 of the 96 prompts are extractive QA (hotpotqa, qasper, multifieldqa), where
   nonthinking Qwen3 usually answers in under 50 tokens. Per-request acceptance then rests on a few blocks,
   and it is influenced by answer formatting. gov_report (8 per bucket, near the 512-token cap) is the
   long-output anchor. Report pooled acceptance per dataset, not only per bucket.
3. **No short reference bucket.** A bucket under 2K was not requested, and 2–4K already straddles the
   drafter's 3,072-token training length. These four LongBench sets cannot supply a balanced 1–2K bucket: they
   contain only 3 / 0 / 4 / 9 such records (hotpotqa / qasper / gov_report / multifieldqa_en). An
   in-distribution baseline would need other, non-length-matched data.
4. **Library versions.** Prompt IDs were built locally with transformers 5.3.0 / tokenizers 0.22.2, while the
   node venv has 5.16.1 / 0.23.1. The preflight asserts that all 98 re-renders are equal before any GPU
   work, and a mismatch stops the package there.
5. **TPS includes prefill.** At 16K tokens, prefill dominates request TPS for short answers. Use acceptance
   and decode TPS as the primary evidence. With a single pass, timing ratios carry noise.
6. **Contamination.** LongBench is public and may appear in Qwen3 pretraining data. This does not affect the
   acceptance-length question.
