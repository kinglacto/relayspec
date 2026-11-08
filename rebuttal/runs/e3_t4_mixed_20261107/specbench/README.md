# E3 Spec-Bench stage: T4 (Llama-3.1-8B-Instruct ← Qwen3-4B) on all 480 Spec-Bench prompts (pre-registered 2026-11-07)

**Status: prepared, NOT launched.** Every flag in `execution_policy.json` is `false`. Nothing was submitted, cancelled or
written on Turing. Turing could not be reached from the preparation machine (DNS lookup failed), so this preparation made no
Turing access at all. The node-side facts it relies on come from read-only checks recorded by E2a (2026-11-06:
checkpoint sha256) and node_stage (2026-11-06: staged model hashes). Every job re-checks them on the node
(`node_check.py`), and so does the audit (contract hashes). The pre-registration below was fixed **before** any
output of this stage existed. The only outputs so far are CPU-side: the frozen cohort, pins, local tokenization and
overlap checks, and local CPU tests.

**Why it exists.** On 2026-11-07 the user explicitly asked for Spec-Bench, a mixed-domain benchmark, to be added to E3.
E3 §2.7 had recorded that the paper's Spec-Bench path cannot evaluate T4 unchanged. This subfolder adds that evaluation
as a separate, pre-registered stage. **It changes nothing in E3**: no E3 code, job, policy, data, validation file or
README body is modified. E3's README gets only an appended amendment that points here. This stage reads E3 in two places
only: E3's fit export, and E3's own export release, which binds the export's sha256.

## 1. Reviewer items

| Item | What this stage adds |
|---|---|
| 1TGT Q1, "mixed domain fitting … on the Qwen-to-Llama transfer … does it substantially reduce the gap?" | The E3 mixed fit on a mixed-domain benchmark: the paper's Table 5 (Spec-Bench, T1 only) is transposed to T4. Mixed fit vs native, vs the NuminaMath fits and vs the in-domain Chat fits, overall and per category. |
| 24zd W2, "Llama-3.1-8B chat is only 66.5% of native" | The same arms on Spec-Bench's chat-like categories (MT-Bench, QA, summarization, RAG, translation). |

## 2. Design = `experiments/specbench_t1_20260925` (the paper's Table 5 package), transposed to `--pair T4`

Only four things change from the T1 package: the pair, the target-family prompt rendering, the checkpoints, and the
number of timing passes.

### 2.1 Cohort (`build_cohort.py`, run; deterministic, and a rebuild reproduces every byte)

* **Source.** `data/specbench_question.jsonl` is a byte copy of the T1 package's file: sha256 `4b6d33e79484…`, 480
  questions, `hemingkx/Spec-Bench` `data/spec_bench/question.jsonl`.
* **Turn handling, as in T1.**
  * The first turn is used verbatim as a single user message.
  * The 80 MT-Bench second turns are dropped.
  * There is no system prompt and no suffix.
  * The record schema and key order are the T1 package's. `build_cohort.py` asserts that ids, messages,
    categories and every other field equal the T1 cohort's; only `prompt_token_ids` differ.
* **Llama rendering.** This follows the canonical T4 workload convention: the files `configs/T4.json` names as eval
  and warmup, `experiments/dflash_phase2_20260913/data/workloads/llama/*`. Those were built by
  `build_workload_manifests.py`, Llama family.
  * Llama-3.1 chat template (`chat_template.jinja`, sha256 `e10ca381…`), `add_generation_prompt=True`.
  * `date_string="11 Sep 2026"`. This date is derived from `workloads/llama/math_confirmation.json`, exactly as E2a's
    builder derives it, and is asserted.
  * The template is rendered to text, then encoded with `add_special_tokens=False`.
  * Tokenizer: the pinned revision-4699cc75 files. The byte copy is `../sources/llama_tokenizer`, the same five
    hashes as the staged node directory `model_staging/phase2_llama/llama8-source`; E2a's copy is identical for its
    four files.
  * Self-check: all 1,056 rows of the 13 canonical T4 workload files re-render byte-identically on both the builder
    path and the `tokenize=True` path. All 480 Spec-Bench prompts give identical IDs on both paths.
  * The evaluator always uses the stored IDs. Its fallback (no `date_string`) would render the template default
    `26 Jul 2024`; for all 480 prompts that line is the only difference.
* **Context.** The largest prompt is 1,456 Llama tokens, so 1,456 + 2,048 = 3,504, which fits T4 `max_context` 8,192.
  The limits checked are:
  * Llama `max_position_embeddings` 131,072 and the Qwen3-4B DFlash draft's 40,960;
  * the historical 3,056-token prompt rule: 0 violations;
  * 19 prompts are longer than 1,024 tokens.

  Prompt lengths in Llama tokens:

  | Group | n | min | mean | median | p90 | max |
  | --- | --- | --- | --- | --- | --- | --- |
  | mt_bench | 80 | 47 | 100.7 | 73 | 214 | 384 |
  | translation | 80 | 49 | 76.2 | 74 | 101 | 140 |
  | summarization | 80 | 182 | 752.2 | 688 | 1,286 | 1,456 |
  | qa | 80 | 44 | 46.3 | 46 | 49 | 53 |
  | math_reasoning | 80 | 60 | 92.2 | 87 | 119 | 148 |
  | rag | 80 | 640 | 728.3 | 725 | 781 | 825 |
  | **all** | 480 | 44 | 299.3 | 91 | 758 | 1,456 |
* **Shards, as in T1.** The canonical evaluator asserts 128 rows per file, so the cohort is split into 4 shards.
  * Each shard holds 120 real questions (20 per group) plus 8 pad rows.
  * Pads are exact copies of the first 4 translation and 4 qa questions of the next shard, with id `<id>#pad`.
  * Pads are excluded from every metric and serve only as a cross-job determinism check.
* **Shard-seed rule, re-derived as T1 did.** The Llama token lists change `len(json.dumps(row))` and with it the
  preflight stratification, so the rule was re-run on the Llama-rendered rows.
  * The rule: start at seed 20260925 and advance until the canonical `--preflight` selection of shard 0 is 8 real rows
    covering all six groups.
  * **Result: seed 20260926, the T1 package's seed, so shard membership is identical to T1's.**
  * The shard-0 preflight is: qa ×2 (caps 1 and 16), mt_bench ×2, math_reasoning, translation, rag, and summarization
    (1,451-token prompt, cap 2,048). That is the T1 category pattern; 5 of the 8 rows are T1's.
  * Recorded in `data/cohort_provenance.json`.
* **Frozen files:**

  | File | sha256 |
  | --- | --- |
  | `data/specbench_t4_cohort.json` | `145f1711…` |
  | `data/shards/specbench_t4_shard0.json` | `ed9f047c…` |
  | `data/shards/specbench_t4_shard1.json` | `22bb2619…` |
  | `data/shards/specbench_t4_shard2.json` | `5c6fd88f…` |
  | `data/shards/specbench_t4_shard3.json` | `c2de2345…` |
  | `cohort_selection.json` | `f6d68c77…` |
* **Overlap (`overlap_check.py`, informational).** The texts are T1's, so the T1 text-level report applies unchanged.
  * 272 of 480 questions occur in repository benchmark or eval files.
  * None occurs in any training, fit, rollout or capture file.
  * E3's own decontamination found zero Spec-Bench hits in the mixed-fit pools, at every level including Llama
    tokens and substring containment.

### 2.2 Evaluator (`specbench_eval.py`)

`experiments/paper_expansion_20260919/evaluate.py` is used **unchanged**: imported, with its `main()` executed. The
wrapper rebinds the same four names as the T1 package:

* `resolve_case`: the canonical T4 case from `configs/T4.json` with `eval` swapped to the shard. Everything else is
  canonical: target and tokenizer `llama8-source`, the native draft `llama8-draft` or the source draft
  `dflash_qwen3_4b/draft`, layers [1, 8, 15, 22, 29], the Qwen3-4B source model, and the canonical T4 warmup
  `workloads/llama/math_warmup.json`.
* `HERE`.
* `execution_guard`: the policy, plus `mixed_arm_authorized` for the E3 export, plus the Slurm check. It then takes the
  **shared** extraction lock and verifies `data/pins.json` under it, with retries.
* `source_hashes`: the canonical hashes plus those of the wrapper, `common_sb.py` and `cohort_selection.json`. It
  releases the lock, so the eval rows, `eval_sha`, `upstream_sha` and the code hashes are all read while no
  re-extraction can run.

The wrapper's only extra argument is `--shard K`. `--task chat` is the canonical parser's placeholder. Before anything
runs, the wrapper refuses:

* any pair other than T4, any task other than `chat`, temperature ≠ 0, seed ≠ 0, cap ≠ 2,048;
* the worker, profiling, trace, smoke and relocated-case flags;
* a (method, checkpoint) pair that is not a `plan.json` arm, and an unregistered timing pass.

Settings are the canonical evaluator's, as in every paper T4 cell:

* Transformers BF16 SDPA, greedy, seed 0, 2,048-token cap, natural EOS;
* two 64-token warmups;
* the CUDA-synchronized timer around generation only;
* the source E/H facade and the live T4 tokenizer bridge (`t4/generation.py:cross_generate`, sha256 `1d636fa9…`)
  for mapped arms;
* the pass is part of the contract, and full runs require a per-contract release.

### 2.3 Arms (pre-registered; checkpoint sha256 = E2a's verified values = the `checkpoint_sha` in the paper's T4 contracts)

| Arm | Drafter / checkpoint | sha256 | Passes |
|---|---|---|---|
| `ar` | autoregressive Llama-3.1-8B-Instruct | – | 1 (T1 package default) |
| `native` | Llama-3.1-8B native DFlash drafter (`model_staging/phase2_llama/llama8-draft`) | – | 3 (0/1/2) |
| `mapped_mixed` | Qwen3-4B DFlash + **E3 fit export** `rebuttal/runs/e3_t4_mixed_20261107/fits/T4_subsetmixed_20261107_fivew/export/overrides.safetensors` | bound from E3's `validation/export_release.json` (`make_jobs.py --bind-mixed`), like T1's `--mixed-checkpoint` | 3 |
| `mapped_numina_subset43` | `~/rebuttal_backup_20261006/node09/spec_decode/experiments/paper_expansion_20260919/fits/T4_subset43_fivew/export/overrides.safetensors` | `8226c4b6…190cdc` | 1 |
| `mapped_numina_subset44` | `…/paper_expansion_20260919/fits/T4_subset44_fivew/export/overrides.safetensors` | `9feeb8af…bfdb9d6` | 1 |
| `mapped_chat_s20260922` | `…/dflash_matched_domain_t2_t4_20260923/fits/T4_subsetmatched_chat_20260922_fivew/export/overrides.safetensors` | `b63a65b3…9feb6` | 1 |
| `mapped_chat_s20260923` | `…/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors` | `aae3b91c…e29e` | 1 |
| `mapped_chat_s20260924` | `…/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260924_fivew/export/overrides.safetensors` | `6b3f79e3…10935` | 1 |

The full hashes are in `common_sb.py:REFERENCE_FITS`. The test suite checks each one against E2a's
`checkpoint_sha256.txt` and against the paper's T4 contracts: the subset43/44 hashes in the
`paper_expansion_20260919` T4 evaluations, the Chat hashes in the T2/T4 matched and seed-extension contracts.

### 2.4 Metric (fixed now; `aggregate.py` is the T1 package's aggregation, unchanged in definition)

* **Validity.** A pass counts only when all 4 shards are complete. Pads are excluded.
* **mean TPS.** Mean over the 480 questions of output tokens divided by synchronized request seconds; averaged over
  passes, with the SD over passes.
* **τ.** Pooled acceptance: emitted tokens per verification step, including the bonus token.
* **×native and ×AR.** The pass-averaged mean TPS divided by the pass-averaged native or AR mean TPS, in the same scope.
  For mapped arms, **×native is the mapped/native ratio**.
* **Scopes.** Every metric is reported overall and for each of the six groups.
* **Families.** NuminaMath fits (2) and Chat fits (3) are reported as the mean and SD across fits of each fit's
  pass-averaged value. The mixed fit is a single fit.
* **Also reported:**
  * pooled TPS, mean output length, and cap hits;
  * pass-0 output equality against native (exact and as prefixes), and native vs AR;
  * pad and cross-pass determinism.
* **Outputs.**
  * `results/summary.json`.
  * `results/comparison.md`: T4 side by side with the paper's T1 Table 5, read from
    `experiments/specbench_t1_20260925/summary.json`, which is sha-identical to `ICLR_v2/audit/sources/specbench_summary.json`.
  * The T1 Table 5 categories are reported, plus a per-category ×AR table.
* **Validation.** The test suite replays the paper's T1 raw outputs through this aggregation and reproduces
  `summary.json` exactly: max abs diff < 1e-12; mixed ×native 0.994.
* **Selection and exclusions.** All runs are reported. None is dropped or repeated, except after a documented
  infrastructure failure: then the identical job is resubmitted (it resumes) and the failure is recorded. There are no
  thresholds and no tuning.
* **Qualifications to state with the result:**
  * the mixed fit is one fit;
  * T4 has 2 NuminaMath fits where T1's math row has 3;
  * the reference fits have one pass each and AR has one pass;
  * T1 and T4 differ in target, drafter and rendering, so only within-pair ratios are comparable.

### 2.5 Gates (machine audit, then manual release, then contract diff, then full run, then aggregate)

1. **Bounded preflight per arm.**
   * The canonical `--preflight` on shard 0: 8 rows, caps 1/16/64×5/2,048, all six groups.
   * One CPU-only node tokenization check (`check_tokenization.py`, 2 CPUs, 8G). It re-renders the cohort, the 4 shards
     and the 13 canonical T4 workload files on the staged tokenizer under the node runtime.
2. **`audit_preflights.py`**, the T1 audit plus T4 pins. Per arm it checks:
   * the run: exactly one complete 8-row run, caps, finite timings, acceptance traces (cap 1 empty, AR all 1,
     DFlash 1..16);
   * the rows: exactly the canonical selection, all six groups;
   * the prompts: **IDs identical to the frozen T4 cohort and shards**;
   * the case: canonical T4;
   * the pinned hashes: `eval_sha` equal to the local shard 0, and the warmup (`668f0c19…`), bridge (`1d636fa9…`),
     upstream (`f55b7fe0…`), target config (`ad98082c…`) and draft config (native `a995f926…`, source `2de97cdf…`)
     hashes equal to the paper's T4 values;
   * **every staged model file hash** equal to `rebuttal/runs/node_stage_20261106/expected_model_hashes.json`, and the
     hashed directories equal to the case's;
   * library versions equal to the paper's (torch 2.13.0+cu129, transformers 5.16.1, peft 0.20.0, safetensors 0.8.0);
   * `evaluate.py`/`common.py` pinned, and the wrapper hashes equal to the local files;
   * the checkpoint sha equal to the plan;
   * greedy prefix equality of mapped vs native and native vs AR. BF16 near-ties go to `reviewed_exceptions.json`
     after inspection; T1 had 4.
   * The tokcheck must pass on matching file hashes.

   Releases are staged only if every arm passes. Each derived contract equals the preflight contract with only
   `case.eval`, `eval_sha` and `timing_pass` replaced, and the shard-0/pass-0 key must equal the preflight key.
   Releases are never overwritten. Counts: 36 for the 7 reference arms, plus 12 for `mapped_mixed`.
3. **`verify_contracts.py`**, two field-by-field diffs:
   * **(A) against the paper's T1 Spec-Bench preflight contracts**, same method. Allowed differences: pair (the T4
     case, model, bridge and warmup hashes), prompt, checkpoint, pass, and wrapper identity.
   * **(B) against the canonical T4 contracts**: the paper's T4 runs, plus E2a's and E3's node copies via `--ref-dir`.
     Allowed differences: prompt, checkpoint, pass, and wrapper identity. AR has no paper T4 canonical run, so it is
     compared with the T4 mapped contract, with `method` also allowed.
   * In both, `code.*` entries other than `evaluate.py`/`common.py`/`bridge_profile.py` are auxiliary scripts that
     are never imported; they are listed for information.
4. **Full runs** after explicit user authorization. Each job verifies its releases first (`node_check.py`).
5. **`aggregate.py`.**

## 3. Reused code (unchanged; `data/pins.json`, verified on the node under the shared lock)

| File | sha256 |
|---|---|
| `experiments/paper_expansion_20260919/evaluate.py` (canonical evaluator) | `ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f` |
| `experiments/paper_expansion_20260919/common.py` | `65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20` |
| `experiments/dflash_transformers_20260912/upstream/dflash/model.py` | `f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e` |
| `experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py` | `d19d3c1688768e13783150ce23178fcf2ed4c94d9ad7960e96f50c99d8a9d48f` |
| `experiments/dflash_phase2_20260913/t4/generation.py` (T4 bridge) | `1d636fa9b0d992c3c10e57e56d2c683cb4266e439263b9c311d47653e911b366` |
| `experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/bridge.py` (TextBridge) | `890d3bfb75237ac0b7f9224d7a5e719d07864fc17b9278f76807cc6ccca76331` |
| `experiments/dflash_phase2_20260913/configs/T4.json` | `b590bea58a9a282e4c3584918c7f6d26537d50a82eaa2acd3c4e03f48ee84509` |
| `experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json` (canonical T4 warmup) | `668f0c198cc56a7e2f0ab5515a3e867098b53a41353ab60ab78b24473c4adb73` |
| `experiments/dflash_phase2_20260913/{runtime,assets,common,interfaces}.py`, `t4/paths.py`, `paper_expansion_20260919/bridge_profile.py`, `dflash/__init__.py` | see `data/pins.json` (21 entries incl. this stage's data) |

The design source is `experiments/specbench_t1_20260925/{README.md, specbench_eval.py, build_cohort.py, make_jobs.py,
audit_preflights.py, aggregate.py, check_tokenization.py, overlap_check.py}`. It is mirrored file by file, with the
changes listed in §4. Package files (sha256 prefix):

| File | sha256 | Role |
| --- | --- | --- |
| `specbench_eval.py` | `a3ffe754` | wrapper |
| `common_sb.py` | `453bfdad` | constants, arms, gates, lock |
| `build_cohort.py` | `760d1d3f` | cohort |
| `pin_sources.py` | `db8f620d` | pins |
| `check_tokenization.py` | `536d64cd` | tokcheck |
| `overlap_check.py` | `61a11c75` | overlap report |
| `node_check.py` | `5f4edc47` | per-job node check |
| `make_jobs.py` | `957efcfe` | job renderer |
| `audit_preflights.py` | `a8e5e183` | preflight audit |
| `verify_contracts.py` | `28e08d2a` | contract diff |
| `aggregate.py` | `3806d681` | aggregation |
| `tests/cpu_test.py` | `7885690f` | CPU tests |

**Freeze rule.** `specbench_eval.py`, `common_sb.py` and `cohort_selection.json` are hashed into every contract.
After the first preflight runs, they must not change. A change invalidates every release key, and the preflights
must then be re-run.

## 4. Differences from the T1 package (all forced by the pair or by E3's environment)

1. **Pair T4.** `--pair T4` and the canonical T4 case and warmup, including the live tokenizer bridge for mapped arms.
   This is the paper's T4 path.
2. **Llama rendering** with the fixed canonical T4 date (§2.1). The text, turns and schema are T1's. The shard seed was
   re-derived and equals T1's.
3. **Arms and passes.**
   * The mixed fit gets 3 passes, as T1's mixed arm did.
   * The reference fits get **1 pass each**: subsets 43/44 and the 3 Chat seeds. T1 used 3 per fit.
   * The NuminaMath family has 2 fits: E2a verified only `T4_subset43/44`, and the original T4 NuminaMath export is
     not among the backup checkpoints.
4. **The Chat fits run through the canonical evaluator**, as the T1 package did for T1's Chat fits. The paper's
   Table 3 T4 Chat cell used `evaluate_matched.py`, which differs in seed (42) and date (22 Sep 2026). Decoding is
   greedy, so the seed does not change outputs.
5. **Environment** (E3's):
   * E3's bundle `~/spec_decode/rebuttal/code_bundle.tar` replaces T1's own archive. Built with
     `--package rebuttal/runs/e3_t4_mixed_20261107`, it ships this subfolder automatically; `sources/`,
     `evaluations/` and `preflight_eval/` are excluded by the builder.
   * The lock is `.rebuttal-extract.lock`, and pin, checkpoint and release checks run under the **shared** lock with
     retries (`node_check.py`; the wrapper's guard).
   * The venv is `/home/yashas.kotre/.venv`.
   * Logs go to `~/spec_decode/rebuttal/logs/e3_specbench/`.
6. **Resources.** 1 GPU, 8 CPUs and 64G per GPU job: the T1 package's allocation, also used by E2a's and E3's
   canonical-evaluator jobs. Under u22's ≥1 CPU per 8 GB rule, Slurm raises a 64G job to 9 CPUs (allocated 10), as it
   did for those jobs, so four jobs use at most 40 of node08's 64 CPUs. The CPU tokcheck uses 2 CPUs and 8G.

## 5. Budget (recorded costs) — expected 10.4 GPU-h, Slurm-limit cap 31.7 GPU-h (T1 package: 17.4 + 2.15 with mixed)

**Basis.** These are the recorded generation minutes per 4-shard pass of the paper's T1 Spec-Bench runs: the sum of
synchronized request seconds in `experiments/specbench_t1_20260925/ev_raw`, jobs 37781–37854.

| T1 arm | Generation minutes per pass |
| --- | --- |
| AR | 56.5 |
| native | 25.4 |
| chat fits | 25.3 |
| math fits | 27.2 |
| mixed | 25.5 |

Turing was unreachable, so job wall times could not be read with sacct. The overhead is therefore taken as 10 min per
job for load, asset hashing (≈25 GB per evaluator process, page-cached after the first shard), warmup and the node
check. T1 assumed 8.5 min.

**T4 estimate.** 10 min + 1.3 × the T1 minutes. The 1.3 factor is for the T4 bridge, and it is applied to every arm,
which is conservative for native and AR.

**Cross-check.** On the Table 4 Chat cohort, the T4 NuminaMath-fit pass took 1,113 s against T1's 1,160 s, because
Llama outputs are 29% shorter. The ×1.3 factor is therefore an upper estimate in absolute time.

**Limits.** The per-shard `timeout` is 30 min for DFlash arms and 55 min for AR. The job limit is 4 × shard + 10, that
is 130 and 230 min, about 2.7–3.0× the expected time. A timed-out job resumes on resubmission.

| Stage | Jobs | Expected min per job | Expected GPU-h | Slurm-limit GPU-h |
|---|---|---:|---:|---:|
| Preflights (7 reference arms) + CPU tokcheck | 7 GPU + 1 CPU | 8 | 0.93 | 3.5 |
| `mapped_mixed` preflight (after binding) | 1 | 8 | 0.13 | 0.5 |
| native × 3 | 3 | 43.0 | 2.15 | 6.5 |
| mixed × 3 | 3 | 43.2 | 2.16 | 6.5 |
| NuminaMath fits × 2 × 1 | 2 | 45.4 | 1.51 | 4.33 |
| Chat fits × 3 × 1 | 3 | 42.9 | 2.15 | 6.5 |
| AR × 1 | 1 | 83.5 | 1.39 | 3.83 |
| **Total** | 20 GPU jobs (48 evaluator runs + 8 preflights) | | **10.4** | **31.7** |

**Wall time for the full stage** (rounds by pass, longest first):

| Lanes | Full-stage wall time |
| --- | --- |
| 1 | 9.4 h |
| 2 | 5.0 h |
| 3 | 3.5 h |
| 4 | 2.8 h |

The preflights take about 0.25 h on 4 lanes. If Llama is far more verbose on Spec-Bench than assumed, the worst case is
bounded by the limits.

**Ledger.** Not reserved in `turing_budget.json` (not touched). Reserve 10.4 GPU-h (cap 31.7) before launch.

## 6. Runbook (each step: user authorization, then flag, then rebuild E3's bundle, then copy, then submit; nothing auto-advances)

Conventions:

* Deploy directory on the Turing login node: `~/spec_decode/rebuttal/e3_specbench/`, holding `jobs/`, `schedules/` and
  `submit_*.sh`.
* Node outputs are written to `/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/e3_t4_mixed_20261107/specbench/{preflight_eval,tokcheck,evaluations}`.
  Fetch them into this folder's `sources/node_fetch/specbench/`, which is never shipped.
* Before every submission, run `squeue -u yashas.kotre`, and choose LANES = 4 − the GPUs held by E3, E2b, L1 and
  others, or set `AFTER=<jobid>`.
* Rebuild the bundle (the same command every time):
  ```
  python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/e3_t4_mixed_20261107 [--package <every other active package>]
  ```
  then copy `dist/code_bundle.tar` (and `.sha256`) to `~/spec_decode/rebuttal/code_bundle.tar`. All rebuttal jobs
  extract this one bundle.

| # | When | Local step | Flag | Turing | Gate |
|---|---|---|---|---|---|
| P1 | **now** (independent of E3's fit) | `make_jobs.py --lanes N`, rebuild bundle, copy; `rsync -a jobs schedules submit_preflight.sh submit_full.sh turing:~/spec_decode/rebuttal/e3_specbench/` | `evaluation_preflight_authorized` | `bash submit_preflight.sh N` (tokcheck + 7 preflights) | fetch `preflight_eval/`, `tokcheck/`; `verify_contracts.py sources/node_fetch/specbench [--ref-dir <E2a/E3 node copies>]` → `CONTRACTS CONSISTENT`; `audit_preflights.py sources/node_fetch/specbench --auditor … --note … --dry-run`, review divergences / near-ties (→ `reviewed_exceptions.json`), then without `--dry-run` → `ALL PASSED 36 releases` |
| M1 | after E3's B2 fit **and** E3's `validation/export_release.json` | `make_jobs.py --lanes 1 --bind-mixed --mixed-sha256 <read-only sha256sum of the export on node08> --submit-arms mapped_mixed`, rebuild, copy, rsync | `mixed_arm_authorized` | `bash submit_preflight.sh 1` (mixed preflight only, no tokcheck) | fetch; `verify_contracts.py …`; `audit_preflights.py …` (8 arms, 48 releases: 36 kept + 12 new) |
| F1 | after P1 (+M1) and explicit user authorization | `make_jobs.py --lanes N --bind-mixed` (all arms), rebuild (bundle now carries the releases), copy, rsync | `evaluation_authorized` | `bash submit_full.sh N` (12 jobs × 4 shards; each job's `node_check.py` verifies its releases) | fetch `evaluations/`; `aggregate.py sources/node_fetch/specbench` → `results/summary.json`, `results/comparison.md` |

**Recommendation for F1.** Run one full campaign after M1, so that the mixed arm's ×native denominator (the native
passes) is measured in the same period. The submit order interleaves passes in rounds. If E3's fit is delayed, F1 can
run the 7 reference arms first (`make_jobs.py --lanes N` without `--bind-mixed`) and the mixed arm later
(`--bind-mixed --submit-arms mapped_mixed`). T1 did this, and it must then be stated with the result.

**Stop rules.** The stage stops on any of:

* a failed machine audit;
* any contract difference beyond pair, prompt, checkpoint, pass or wrapper identity;
* a pin or version mismatch;
* a checkpoint sha mismatch.

Nothing is patched in place. An infrastructure failure means an unchanged resubmission, which resumes, and a record of
the failure.

## 7. What was verified (local CPU; `tests/cpu_test.py` → `validation_local/cpu_test_result.json`, 65/65)

* **Constants.**
  * The mixed path equals E3's `common_e3.EXPORT_REL`.
  * The 5 reference fits equal E2a's verified paths and sha256, and appear as `checkpoint_sha(256)` in the paper's T4
    contracts.
  * The T4 config warmup and context limits match.
  * The T1 recorded generation minutes reproduce from `ev_raw`.
* **Build.**
  * A scratch rebuild is byte-identical.
  * The re-derived shard seed is 20260926 and the membership equals T1's.
  * There are 0 context violations, and the pins are current.
  * The local tokcheck passes: 0 mismatches over 2,048 rows (cohort, 4 shards, 13 T4 workload files); every prompt
    differs from the fallback only in the date.
* **Bundle.** The member list of the current builder for `--package <E3>` contains every pinned file and every node
  file of this stage, and excludes `sources/`, `evaluations/` and `preflight_eval/`.
* **Canonical evaluator, end to end up to the contract.** This ran on a mirror of exactly those members with tiny fake
  model directories, through `specbench_eval.py`, with `digest` patched to capture the contract:
  * native, AR, a mapped reference arm and the mixed arm all produce the canonical T4 case with the shard swapped, and
    the pinned eval/warmup/bridge/upstream/config/code hashes;
  * the shared lock is held while the eval file is hashed and free after `source_hashes`;
  * the full-run contract (shard 2, pass 1) differs from the preflight contract only in `case.eval`, `eval_sha` and
    `timing_pass`;
  * the release the audit stages for that shard and pass has exactly the key the evaluator computes.
* **Refusals.** The wrapper refuses when:
  * a flag is false;
  * the mixed flag is false;
  * there is no Slurm allocation;
  * the pair is T1;
  * the checkpoint is unregistered;
  * the pass is unregistered;
  * a preflight is requested on shard 1;
  * a pin mismatches (raised after the lock retries).
* **Gate scripts.** On node-like synthetic outputs:
  * the node-mode tokcheck passes;
  * `verify_contracts.py` reports consistency; for the subset43 arm, diff (B) against the paper's own T4 subset43 MATH
    contract shows only `case.eval`/`eval_sha` (plus wrapper keys and auxiliary scripts);
  * `verify_contracts.py` flags an injected cap change;
  * `audit_preflights.py` passes, stages 48 releases and is idempotent;
  * the audit catches an injected divergence, releases it after a reviewed exception, and catches a prompt mismatch;
  * `node_check.py` passes for preflight and full, and refuses without Slurm;
  * `aggregate.py` reproduces known synthetic ratios and the pad determinism.
* **T1 replay.** `aggregate.py` on the paper's T1 raw outputs reproduces `experiments/specbench_t1_20260925/summary.json`
  (Table 5) exactly.
* **Jobs.** `make_jobs.py` with a bound mixed arm gives 8 arms, 8 preflights and 12 full jobs; `--submit-arms
  mapped_mixed` gives a mixed-only schedule with no tokcheck and a mixed-flag check; every script passes `bash -n`.
* **Final state.** The real plan has 7 arms (unbound), and every flag in the real policy is false.

## 8. Open risks

* **No Turing access during preparation.** Node facts (backup checkpoint sha256, staged hashes, venv versions) rely on
  the read-only records of 2026-11-06. Each job's `node_check.py` re-verifies checkpoint sha256, pins and the staged
  tokenizer before running, and the audit checks the staged model hashes and versions recorded in each contract.
* **Bundle state.** The bundle rebuilt at 10:41 for E3's B2 already contains an intermediate snapshot of this subfolder.
  It is inert: this policy is all-false, and the builder's import check does not import subfolders. Rebuild before P1.
* **Timing.** T4 output lengths on Spec-Bench are unknown, and the ×1.3 bridge factor is an assumption. The T4 bridge
  re-decodes the full target prefix every block, so the long-prompt categories (summarization and rag, about 750
  tokens) cost more CPU per step. Limits are about 2.7–3× expected, and timed-out jobs resume.
* **AR on T4 has never run** through the canonical evaluator; the paper has no T4 AR contract. The code path is T1's AR
  path on the Llama target. Its first execution is the bounded preflight, and contract diff (B) compares it with the T4
  mapped contract.
* **Single-pass reference fits; 2 NuminaMath fits.** Their across-fit SD comes from 2 fits.
* **Timing comparability.** Co-scheduled jobs, E3's own stages included, share node08. Passes are interleaved in rounds
  so that drift affects both sides of ×native. If the mixed arm runs in a later campaign than the natives (fallback
  path), state it.
* **Residual extraction race inside the unchanged evaluator.** After `source_hashes` releases the lock, the evaluator
  still hashes the bridge and warmup and imports bundle modules. A concurrent re-extraction in that window fails closed:
  either an import or file error (resubmit), or a different hash, which gives a key with no release (full) or an audit
  failure (preflight).
* **BF16 near-ties** in the prefix check need manual review; T1 had 4.

## 9. Files

| Path | Contents |
| --- | --- |
| `common_sb.py`, `specbench_eval.py`, `node_check.py`, `check_tokenization.py` | node side |
| `build_cohort.py`, `pin_sources.py`, `overlap_check.py` | already run |
| `make_jobs.py` | writes `jobs/*.sbatch` (16 GPU + 1 CPU, 20 + 1 with mixed), `plan.json`, `schedule.json`, `schedules/`, `submit_preflight.sh`, `submit_full.sh` |
| `audit_preflights.py`, `verify_contracts.py`, `aggregate.py` | local gates and aggregation |
| `reviewed_exceptions.json` | empty |
| `execution_policy.json` | all false |
| `data/` | source copy, frozen cohort and shards, `cohort_provenance.json`, `pins.json`, `overlap_check.json` |
| `tests/cpu_test.py` | CPU tests |
| `validation_local/` | test and tokcheck results |
| `validation/` | releases, written by the audit only |
| `audits/`, `results/` | created by the gates |
