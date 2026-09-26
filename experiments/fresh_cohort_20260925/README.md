# Fresh T1 confirmation cohort (prepared 2026-09-25, NOT launched)

This package prepares a confirmation run on prompts nobody has used yet. The paper's T1 cross-transfer rows
(Qwen3-4B DFlash drafter moved to a Qwen3-8B target) are measured on 128 fixed prompts per workload. Those
prompts were reused during method development. This package builds new 128-prompt cohorts for **MATH** and
**Chat**. None of these prompts appears anywhere in the repository. It also renders the evaluation jobs.
Nothing has been submitted. `execution_policy.json` blocks every GPU stage until the user sets its flags.

## Design

| Item | Setting |
| --- | --- |
| Arms (per workload) | T1 mapped with the three NuminaMath fits: `original` = `experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001/export/overrides.safetensors`, `subset43` / `subset44` = `experiments/paper_expansion_20260919/fits/T1_subset4{3,4}_fivew/export/overrides.safetensors`; native (Qwen3-8B DFlash drafter); AR |
| Evaluator | `fresh_eval.py`. This is a thin wrapper that runs `experiments/paper_expansion_20260919/evaluate.py` **unchanged**, calling its `main()`. It rebinds only `resolve_case` (the eval file is swapped; target, drafts, layers, tokenizer and warmup are canonical), `HERE` (outputs and releases go to this folder), `execution_guard` (reads this folder's policy) and `source_hashes` (adds the wrapper hash). |
| Decoding | Canonical: BF16, SDPA, greedy, seed 0, 2,048-token cap, natural EOS, two 64-token warmups from the canonical T1 `warmup.json`, CUDA-synchronized timer around generation only, source E/H facade for mapped. |
| Passes | 3 timing passes (0/1/2) for every arm, **AR included**. The timing pass is part of the canonical contract, so each pass has its own release key. |
| Preflight | Canonical `--preflight`: 8 prompts stratified by length, caps 1/16/64/64/64/64/64/2048. There is one per cell (10 in total). |
| Slurm | node08, account `priyesh.shukla`, partition `u22`, qos `high`, 1 GPU/job. Each job extracts `/home/yashas.kotre/spec_decode/fresh_cohort_20260925.tar` (the same pattern as `p1_code_pairing_20260925/make_jobs.py`). |
| Concurrency | Rendered with **3 dependency lanes**, so this package uses at most 3 GPUs. The 4th GPU is left for `longbench_check_20260925`. Re-render with `python3 make_jobs.py --lanes 4` if LongBench is not run at the same time. |

## Cohort construction (`build_cohort.py`)

The historical builder was
`experiments/dflash_phase2_20260913/t4/upstream/experiments/auf_vllm/build_workload_manifests.py`, and this
package follows it exactly. Its steps:

- Seed 20260911, and `random.Random(seed).shuffle` of the source rows for each workload.
- Deduplication by template group key (NFKC, lowercase, digits replaced by `#`, punctuation stripped, SHA-256).
- Cross-workload group exclusion.
- MATH suffix `\nSolve the problem and put your final answer within \boxed{}.`; no suffix for chat.
- One user turn, rendered with the Qwen3 chat template, `enable_thinking=False`.
- Prompt length ≤ 3,056 tokens under **both** the Qwen and the Llama tokenizer.

Records keep the historical schema `{id = group id, messages, prompt_token_ids, source_row_id}`.

Checks against the historical cohorts:
- All 260 historical rows (dev 128, confirmation 128, warmup 4) are reproduced, in order, as a subsequence
  of the seeded shuffle.
- All 128 historical confirmation `prompt_token_ids` re-render byte-identically for both math and chat.
- New selection resumes strictly **after** the last historical row, so items the old builder already
  inspected are never reused.

**Exclusions** (`scan_exposure.py`, output in `exposure/`):
- The scan read every `*.json` / `*.jsonl` in the repository: 17.6k files, 2,593 of them containing prompts.
- It collected 20,081 source IDs, 521,847 template groups, 523,667 normalized prompts and 66,824 prompt-token
  lists. These cover the training cohorts, all eval/dev/warmup cohorts (Qwen and Llama), the matched-domain
  cohorts including all three chat training seeds and the seed extension, the paper-expansion pools,
  P1/E4/DGX runs and saved evaluation outputs.
- The only files not counted are the two enumerated, never-consumed matched-domain `*_candidates.json` pools.
- On Turing, the experiment folder names were compared with the local ones. The only Turing-only folder
  (`dflash_joint_relay_serving_20260914`) holds just an import manifest.
- `data/overlap_check.json` confirms zero overlap by ID, group, exact prompt and token list for every
  delivered cohort.

| Cohort file | Source | Selected | Skipped after historical position | Qwen prompt tokens mean / max / >1024 |
| --- | --- | --- | --- | --- |
| `data/math_fresh.json` (**default**) | MATH test, `DigitalLearningGmbH/MATH-lighteval@0530c786` `test-00000-of-00001.parquet` (sha `7dca8d6e…`, the file of the historical cohort) | 128 | 29 exposed groups (17 in the Sept-14 paired-AR eval manifests, 16 in the NuminaMath shared pool, …), 2 duplicates | 92 / 897 / 0 (historical 100 / – / 0) |
| `data/chat_fresh_ultrachat.json` (**default**) | `openbmb/UltraFeedback@40b43656` `ultrachat.jsonl` (sha `1955e926…`), field `instruction` | 128 | 0 | 124 / 1,119 / 2 (historical 161 / – / 3) |
| `data/chat_fresh_sharegpt.json` (alternative, **not recommended**) | same revision, `sharegpt.jsonl` (the historical file) | 128 | 6,560 exposed groups, 12 duplicates, 1 over 3,056 tokens | **1,084** / 2,374 / **100** |

**Why Chat defaults to `ultrachat.jsonl`.** The historical file `sharegpt.jsonl` has run out of usable
prompts:
- The matched-domain study used 19,280 of its 19,350 rows that are ≤1,024 tokens, across its three chat
  training seeds.
- The historical builder took 260 more.
- Only 381 eligible prompts (≤3,056 tokens, deduplicated) remain unused, and only 79 of them are
  ≤1,024 tokens. A cohort drawn from the same file under the same rules is therefore 78% prompts over
  1,024 tokens, with a mean length 6.7× the historical one. That is a different workload. Even a
  length-matched 128-prompt ShareGPT cohort is impossible, because only 79 short prompts are left.

`ultrachat.jsonl` is the closest option that has never been used:
- Same dataset, same revision and same `instruction` field.
- Built with identical code.
- Its prompt-length distribution matches the historical cohort (mean 124 vs 161 tokens, p90 ≈ 434 in both).

Caveats:
- It is still a different UltraFeedback sub-source: synthetic UltraChat openers instead of real ShareGPT
  turns.
- The Qwen3 DFlash drafters were trained on Nemotron-Post-Training-V2 and CodeAlpaca (DFlash paper). Only the
  unrelated LLaMA DFlash drafter used UltraChat.

To use the ShareGPT alternative anyway, point `cohort_selection.json:"chat"` at `data/chat_fresh_sharegpt.json`
and re-run `make_jobs.py`.

Rebuild (CPU only): `./download_sources.sh`, then `python3 scan_exposure.py` (about 15 min), then
`ULTRACHAT_JSONL=… python3 build_cohort.py`. The provenance and hashes are in `data/cohort_provenance.json`.

## Cost estimate

The estimates come from completed T1 cohorts with the same evaluator. Timed generation for DFlash math takes
7–10 min per 128 prompts, and chat takes 17–23 min. AR runs at 37.8 tok/s on math and 35.1 tok/s on chat,
over about 90k tokens. Each run also has about 4 min of load, asset hashing and warmup.

| Stage | Jobs | Minutes per job | GPU-hours | Wall time (3 lanes) | Wall time (4 lanes) |
| --- | --- | --- | --- | --- | --- |
| Preflights | 10 | ~6 (limit 30) | 1.0 | ~0.4 h | ~0.3 h |
| Full: mapped + native | 24 | math 15, chat 28 | 8.6 | | |
| Full: AR × 3 passes | 6 | math 47, chat 50 | 4.9 | | |
| **Full total** | 30 | | **13.45** | **4.5 h** | **3.45 h** |
| **Package total** | 40 | | **14.45 GPU-h** | about 5 h including the audit | about 4 h |

Keeping AR at 3 passes costs +3.2 GPU-h, or about +1 h of wall time on 3 lanes. The saving from one AR pass
does not justify it:
- AR is the denominator of every ×AR figure. A single pass would give the ratio uneven timing noise that the
  3-pass arms do not have.
- If the budget is tight, `python3 make_jobs.py --lanes 3 --ar-passes 1` renders 26 full runs, about
  10.2 GPU-h (11.2 GPU-h including preflights).

The Slurm upper bound (every job at its limit) is 41 GPU-h.

## Files

- `scan_exposure.py`, `exposure/`: the exposure inventory.
- `build_cohort.py`, `download_sources.sh`, `sources/`: cohort construction.
- `data/`: the frozen cohorts, provenance and overlap check.
- `cohort_selection.json`: which cohort file each task uses.
- `fresh_eval.py`: the evaluator wrapper.
- `execution_policy.json`: both flags `false`.
- `make_jobs.py`: writes `jobs/*.sbatch` (10 preflights and 30 full runs), `plan.json`, `schedule.json`,
  `submit_preflight.sh` and `submit_full.sh`.
- `build_archive.py`: builds the small job tar. It refuses to run unless the stage is authorized; the full
  stage also requires the audit to have passed.
- `audit_preflights.py`: stages per-contract releases for passes 0/1/2.
- `aggregate.py`: mean TPS ± SD over passes, pooled acceptance, ×native and ×AR.

## Submission order

1. On Turing, confirm that no other jobs from us are running (`squeue -u yashas.kotre`). The last
   p1_code_pairing log is dated 04:42 on 2026-09-25. If anything is still running, prefix step 3 with
   `AFTER=<jobid>`.
2. Locally, after the user authorizes the preflights:
   - Set `evaluation_preflight_authorized: true` in `execution_policy.json`.
   - Run `python3 build_archive.py --stage preflight`.
   - Run `scp dist/fresh_cohort_20260925.tar yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/`.
   - Run `rsync -a jobs submit_preflight.sh submit_full.sh yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/fc_jobs/`.
3. On Turing, run `bash /home/yashas.kotre/spec_decode/fc_jobs/submit_preflight.sh`. This submits 10 jobs in
   3 lanes. It can run alongside LongBench's 1 lane.
4. When all 10 are done:
   - Run `rsync -a turing:/scratch/node08/yashas.kotre/spec_decode/experiments/fresh_cohort_20260925/preflight_eval/ pf_raw/`.
   - Run `python3 audit_preflights.py pf_raw`. It must print `ALL PASSED 30 releases staged`.
   - If a DFlash prefix differs from AR because of a BF16 tie, inspect it and record it in
     `reviewed_exceptions.json` (`{tag: note}`).
5. After the user authorizes the full runs:
   - Set `evaluation_authorized: true`.
   - Run `python3 build_archive.py --stage full`.
   - Copy the tar again (it replaces the old one).
6. On Turing, run `bash fc_jobs/submit_full.sh`. This submits 30 jobs in 3 lanes, about 4.5 h.
7. Fetch `…/fresh_cohort_20260925/evaluations/` into `ev_raw/`, then run `python3 aggregate.py ev_raw`.

## Blockers and risks

1. **Decision needed: the Chat source.** `sharegpt.jsonl` has no fresh cohort comparable to the historical
   one (see above). The default is `ultrachat.jsonl` with identical construction; it needs the user's
   approval. The other options are:
   - (a) the length-skewed ShareGPT cohort, or
   - (b) relaxing the rule so that ShareGPT prompts used only as matched-domain *training* inputs count as
     fresh. None of the evaluated arms saw those prompts. This breaks the stated "never used anywhere" rule
     and is not prepared here.
2. **Not authorized.** Both policy flags are `false`, and the archive builder refuses to run until they are
   set.
3. **The 4-GPU cap applies to everything we run.** Check `squeue` before submitting. The rendered plan
   assumes LongBench takes the 4th GPU.
4. **Node-local assets.** The mapped checkpoints exist only in node08 scratch; the node08 sha256 values are
   pinned in `make_jobs.py:FIT_SHA`, and the canonical contract records them again. The models and the
   upstream DFlash code are hash-identical between the local repo and node08/09. Scratch is not durable, so
   re-verify if much time passes before submission.
5. **Library versions.** Prompt IDs were built locally with transformers 5.3.0 / tokenizers 0.22.2, while the
   node venv has 5.16.1 / 0.23.1. The builder reproduces all 256 historical T1 confirmation token lists
   exactly, and the canonical evaluator consumes the stored IDs, so no difference is expected.
6. **Limits of the exposure check.** It covers text, IDs and token lists in this repository and the Turing
   experiment directories. Collaborators' private inventories are covered only through the
   resume-after-historical-position rule (MATH and ShareGPT). None of this rules out the prompts appearing in
   pretraining data.
