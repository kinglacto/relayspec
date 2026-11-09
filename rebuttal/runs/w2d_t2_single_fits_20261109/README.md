# W2D — T2 (Qwen3-4B ← Qwen3-8B DFlash) single-domain fits (NuminaMath, Chat) on Spec-Bench, pre-registered 2026-11-09 ~15:50 IST

Reviewer item: UbxB W2 (fitting-domain dependence). Companion to E3b (`../e3b_t2_mixed_20261107`, T2 mixed fit, Spec-Bench
×native 0.946). W2D adds the two **single-domain** T2 fits on the same benchmark so that mixed vs. single-domain fitting can be
compared for the reverse transfer pair.

Section 2 was written before any rollout, feature, fit or evaluation output of W2D existed. Results and the execution log are
appended below it; nothing in section 2 is edited after launch (changes go to Amendments).

## 1. Question

For T2 (new target Qwen3-4B, drafter = Qwen3-8B's DFlash drafter), what Spec-Bench throughput relative to the native Qwen3-4B
DFlash drafter (× native, Table 5 protocol, all 480 questions) does RelaySpec reach with
(a) a NuminaMath fit on the paper's T2 NuminaMath fit cohort (16,384 trajectories), and
(b) a Chat fit on the paper's T2 matched Chat fit cohort (16,384 trajectories),
next to E3b's mixed fit (5,462 math + 5,461 CodeAlpaca + 5,461 chat)?

## 2. Pre-registered design

### 2.1 Fitting data (`prepare_w2d.py`, run once, CPU)

| Fit | Cohort (unchanged paper pool) | Reused from E3b (features already captured, E3b contract) | Collected here |
|---|---|---:|---:|
| math | the 16,384 prompts of `experiments/dflash_phase2_remaining_20260915/prompts.json` (paper T2 NuminaMath fits) | 5,462 (`9cf46207…`) | 10,922 |
| chat | `experiments/dflash_matched_domain_20260922/data/frozen/chat_train.json` (UltraFeedback, seed 20260922; paper T2 Chat fit pool) | 5,461 (`2db4f1fe…`) | 10,923 |

* Reused rows = E3b's released final selection of that domain (`e3b…/validation/eligibility_release.json`), i.e. rollouts and
  paired features produced by the identical T2 collector/capture under E3b's contract. The 16 E3b reserve rows per domain had
  rollouts but no features in E3b; they are regenerated here with the other missing rows.
* Rows collected here: every other pool row, pool order (`data/frozen/{math,chat}_train.json`, `data/cohort.json` lists all
  16,384 ids per domain with their source). Each is re-rendered with the pinned Qwen3-4B tokenizer (Qwen chat template,
  `add_generation_prompt=True, enable_thinking=False` = the collector's T2 `chat_ids`) and must equal the pool's stored Qwen IDs
  and satisfy the collector's ≤1,024 / +4,096 ≤ 8,192 contract (all pass).
* Decontamination: E3's report (`rebuttal/runs/e3_t4_mixed_20261107/data/decontamination_report.json`) covers every row of both
  full pools against all evaluation cohorts incl. Spec-Bench (pool hits 0); checked by `prepare_w2d.py`.

### 2.2 Collection = E3b's (the paper's T2) path, unchanged (`w2d_collect.py`)

The unchanged `run_pair_collection.generate/run_capture` and `collect_missing.capture`, with exactly E3b's rebinding (HERE/BASE,
`released_rows`, `artifact_paths`): Qwen3-4B vLLM BF16 greedy, seed 42, TP1, 128 seqs, 8,192 batch tokens, 8,192 context,
prefix cache off, response cap 4,096, target EOS; Transformers BF16 SDPA teacher forcing of Qwen3-4B (target) and Qwen3-8B
(source), layers [1, 9, 17, 25, 33]; 25% prompt + response positions (`dflash_mse25_20260914/sampling.py`), identical for both
sides (identical token IDs, no alignment stage). The contract differs from E3b's only in the data fields (scope, domain, dataset
release, train manifest, selected IDs, count). The only addition: `--shard k --shards K` restricts the row list returned by the
unchanged `prepare()` to rows `i % K == k` **after** the contract/key/folder were computed over all rows, so shards write disjoint
per-row files into the same contract folder (generation and capture are per-row resumable in the collector itself).
Eligibility rule (E3b §2.3, no reserves here): a rollout with < 2 response tokens is unusable; the collector's capture refuses it
and the stage stops. If that happens, the fit is run on the remaining rows only after an Amendment (never silently).

### 2.3 Fits (`w2d_fit.py` → unchanged `fit_cross.py`, exactly E3b's recipe; only data differ)

Five bias-free Xavier-uniform maps 4096×2560 (seed 42) before the frozen Qwen3-8B DFlash fusion; loss = normalized per-stream
feature MSE + normalized fused-context MSE on the 25% positions; 16,384 examples, 3 epochs = 6,144 updates; AdamW LR 1e-3, 5%
warmup + cosine, wd 0, clip 1; global batch 8 = 2 GPUs × 2 micro × 2 accumulation; final checkpoint; one folded BF16
`fc.weight`. Manifest (`build_manifest_w2d.py`): the 16,384 ids in pool order, items `{id, target_path, source_path, fraction
0.25, segment prompt_response}`; reused rows point to byte-identical copies of E3b's feature files (copied from node09 scratch
to this package on node08 by `copy_e3b_features.py`, size + sha256 verified), new rows to this package's collection. Run ids
`T2_subsetw2dmath_20261109_fivew`, `T2_subsetw2dchat_20261109_fivew`.

### 2.4 Evaluation (`w2d_eval.py` → unchanged canonical evaluator, exactly E3b's Spec-Bench cell)

Spec-Bench, 480 questions, the paper's Table 5 shards in place (4 × 128 incl. 8 determinism pads), T2 canonical case
(configs/T2.json), greedy, seed 0, cap 2,048, BF16 SDPA, CUDA-synchronized timer, canonical warmups. Arms: native (Qwen3-4B
DFlash), mapped_math, mapped_chat; passes 0, 1, 2 each (Table 5: native ×3, mapped ×3). Each (arm, pass, shard) is one 1-GPU
job. All W2D arms run on **node08** in one campaign (E3b's node09 is fully occupied by other users today).

### 2.5 Metric (E3b's `aggregate.py` Spec-Bench aggregation, unchanged)

Per pass: request TPS = mean over the 480 questions of output tokens / synchronized seconds (pads excluded; a pass counts only
with all 4 shards); τ = pooled acceptance. **Primary: × native = mean mapped TPS over passes ÷ mean native TPS over passes, both
on node08 in this campaign**, overall and per Spec-Bench category; also ×AR using E3b's AR pass (node09; secondary).
Reporting order fixed now: (i) as soon as pass 0 of native and of a fit exist, the pass-0 ratio is reported as **preliminary**
(native pass-to-pass SD in E3b was 1.1%); (ii) the final value uses all 3 passes. Secondary: mapped TPS ÷ E3b's node09 native
(104.01 TPS) as a cross-node drift check only. Comparison row: E3b mixed fit 0.946 × native (node09, 3 passes).
One fit per domain (no across-fit SD). No thresholds, no tuning, all runs reported.

### 2.6 Gates (every GPU stage: bounded preflight → inspection → manual release → full stage)

| Stage | Preflight | Release written after inspection |
|---|---|---|
| A collection | `a1-preflight`: the collector's own 6 length-stratified prompts per domain with caps 1/16/64/256/1,024/4,096, generate + capture | `validation/pair_collection_T2_<d>_<key>_release.json` (the collector's own gate) |
| B fit | `b1-<d>-fit-pf`: full manifest, 2 updates | `validation/<run_id>_release.json` (fit_cross's own gate, contract from the preflight) |
| C eval | `c1-<arm>-pf`: canonical `--preflight` (8 rows, shard 0, pass 0) | `validation/eval_<key>_release.json` for every (shard, pass) key derived from the preflight contract by swapping only `case.eval`/`eval_sha`/`timing_pass` (E3b rule) |

### 2.7 GPU cap and schedule

At most 3 GPUs of ours on Turing at any moment (all packages), enforced with `--dependency` chains (3 lanes; a 2-GPU fit
occupies two lanes). Order: math first (generation 3 shards, capture 2 shards, fit, evals), chat generation/capture interleaved,
then chat fit and evals. Expected cost (from E3b's sacct on L40S): generation 0.76 s/math rollout, 0.57 s/chat rollout
(≈ 4.2 GPU-h), capture ≈ 1.5 GPU-h, fits 2 × 0.45 GPU-h, Spec-Bench ≈ 26–28 min per (arm, pass) (≈ 4.2 GPU-h for 9 arm-passes)
→ ≈ 11 GPU-h.

## 3. Reused code (unchanged; sha256 in `data/pins.json`, verified on the node under the extraction lock)

`experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py` (597ef943…), `paper_expansion_20260919/
{collect_missing,fit_cross,cross_data,common,evaluate}.py`, mse25/mse50 samplers, `dflash_phase2_20260913/{common,interfaces,
runtime,assets}.py, configs/T2.json, workloads/qwen/warmup.json`, upstream DFlash, Table 5 Spec-Bench shards; E3b's
`aggregate.py` (Spec-Bench aggregation, imported read-only locally).

## 4. Commands

```
python3 prepare_w2d.py                       # local CPU, once
python3 make_jobs_w2d.py                     # renders jobs/*.sbatch
python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/w2d_t2_single_fits_20261109 \
        --package rebuttal/runs/e3b_t2_mixed_20261107       # IMPORT_CHECK_OK; scp to ~/spec_decode/rebuttal/w2d/code_bundle.tar
sbatch --dependency=afterany:<lane predecessor> ~/spec_decode/rebuttal/w2d/jobs/<job>.sbatch
python3 release_w2d.py --stage {collection,fit,eval} ...    # after inspecting each preflight
python3 aggregate_w2d.py <fetched evaluations dir>          # results/
```

## Execution log

(appended during the run; times IST, 2026-11-09)

* 15:44 `prepare_w2d.py`: math 10,922 new rows (E3b reuses 5,462), chat 10,923 new rows (E3b reuses 5,461); all re-render
  identically; prompt tokens max 964 / 1,022.
* 15:47 bundle `177ab556…` (IMPORT_CHECK_OK) → `~/spec_decode/rebuttal/w2d/code_bundle.tar` (sha verified on the login node).
* 15:51 A1 collection preflight submitted: job 62171 (node08, 1 GPU, `--dependency=afterany:62158` = end of a w2c lane; at most
  3 GPUs of ours at any moment). Started 15:55.

* 16:01 A1 62171 COMPLETED (5:14, 0.087 GPU-h): math + chat generate/capture preflights complete; contract = E3b's except the
  4 data fields that differ (dataset_release, train_manifest, selected_ids, selected_count; scope/domain equal); rollouts and
  features inspected (widths 12800/20480 BF16, identical positions/fingerprints, finite). **Finding: node08 does not mount
  node09's scratch** (`ls /scratch/node09/...` fails on node08) → Amendment A1. Collection releases written (math `8bf4ba8d…`,
  chat `13f5d2ae…`); bundle `e940252d…` uploaded.
* 16:06 wave 1 submitted (node08): c1-native-pf 62172 (after A1's lane), a2-math-gen-s0 62173 (after 62172), -s1 62174, -s2 62175
  (after w2c 62156), a3-math-cap-s0of2 62178 / -s1of2 62179 (afterok all math gen), a2-chat-gen-s0 62180 (after 62175),
  b1-math-fit-pf 62181. Copy jobs 62176/62177 were submitted with 4 CPUs; Slurm's billing rule silently added gpu:1 to CPU-only
  jobs with >2 cores, which would have exceeded our 3-GPU cap → cancelled while still PENDING (never started) and resubmitted
  with 2 CPUs (no GPU): a4-copy-e3b-math 62182, a4-copy-e3b-chat 62183; 62181's dependency updated to afterok:62178:62179:62182.

* 16:07 native Spec-Bench preflight 62172 COMPLETED (0:44): 8 rows, caps respected, natural EOS, acceptance 2.3–5.7, texts
  in-distribution → native releases for 4 shards × 3 passes (bundle `6caec7b2…`).
* 16:17 / 16:20 relays COMPLETED: chat 62183 (10:02; 10,922 files, 80.4 GiB) and math 62182 (13:01; 10,924 files, 110.7 GiB);
  every file's size and sha256 equal on both ends; node_reports/copy_e3b_{math,chat}.json.
* `aggregate_w2d.py` checked on E3b's own evaluation outputs (mapped arm relabelled): reproduces E3b's Spec-Bench 0.946 ×native
  and its per-category values exactly.

* 16:52 lead raised our cap; W2D may use all 4 GPUs of node08 (node09 reserved for another package). Chat re-sharded before
  any chat rollout existed: pending 62180 (3-shard chat gen) cancelled (never started); chat generation/capture in 4 aligned
  shards (`i % 4`): gen 62192 (no dep, 4th GPU), 62193 (after math gen 62175), 62194 (after 62192), 62195 (after 62193); capture
  62196 (afterok 62192, after 62194), 62197 (afterok 62194, after 62196), 62198 (afterok 62193, after 62195), 62199 (afterok 62195,
  after 62198); chat fit preflight 62200 (afterok all four chat captures). Lanes: A/B math capture → math fit → evaluations;
  C/D chat generation → chat capture → chat fit.

* 16:54 math generation COMPLETED: 62173/62174/62175 (46:52 / 47:16 / 47:15; 2.35 GPU-h). Audit (login node, read-only):
  10,922 rollouts, 0 ineligible (< 2 tokens) or foreign-contract, finish stop 9,920 / length 1,002 (cap 4,096), mean 1,194.6
  tokens, median 712. Math capture 62178/62179 and chat gen 62193 started 16:54.

## Amendments

* **A2 (16:52): GPU cap 3 → 4 (node08 only), by the lead.** Scheduling only; shard counts changed for chat (4 instead of 3);
  sharding never changes which rows are collected or how.
* **A1 (16:05, before any full-stage output): E3b feature relay.** node08 cannot read node09's scratch, and node09's GPUs are all
  held by other users. The reused E3b feature files are therefore relayed node09 → login node (read-only NFS mount) → node08 by
  `copy_e3b_features.py` (node08 CPU job) pulling `ssh 172.16.0.2 python3 ~/spec_decode/rebuttal/w2d/e3b_sender.py` tar streams;
  the sender hashes each file as it reads it, the receiver hashes what it writes, and sizes + sha256 must agree for every
  file; the received set must equal the 2 × N files of the reused rows. Data, recipe and evaluation are unchanged.
