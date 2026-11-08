# E3b — one mixed-domain fit for the reverse same-family transfer T2 (Qwen3-4B ← Qwen3-8B), pre-registered 2026-11-07

**Status: prepared, NOT launched.** Every flag in `execution_policy.json` is `false`. Nothing was submitted, cancelled or
written on Turing. Turing was used read-only (ssh BatchMode): `hostname`, `date`, `squeue -u yashas.kotre`, `sacct`,
`sinfo -N`, `ls`, `df -h`, `cat`, and `python3` one-liners that only `json.load` existing files (E2b's T2 evaluation contracts,
E3's T4 collection contracts and fit manifest) and print fields. Everything below was fixed **before** any rollout, feature,
fit or evaluation output of E3b exists; the only outputs are CPU-side data preparation and local CPU tests.

## 1. Reviewer items

| Item | Text | What E3b measures |
|---|---|---|
| UbxB W2 / Q2 | "fully untouched evaluation cohort for code and at least one additional transfer direction, with the fitting recipe fixed in advance … would materially affect my confidence" | The reverse same-family direction T2 with **one fit whose data and recipe are fixed in advance** (the paper's Table 5 mixed recipe), evaluated on the E2a fresh cohorts (never used anywhere) and on Spec-Bench |
| 24zd W2 / Q3 | "Is fresh-prompt evaluation available for the reverse same-family transfer or the cross-family setting? … would materially affect my confidence" | Same; complements E2b (T2 CodeAlpaca refit, fresh code only) and E3 (T4 mixed fit, same rows) |

Plan: `rebuttal/plan.md` §3.2 (E2a, E2b) and §3.5 (E3). Companions: [`../e2a_fresh_transfer_20261106`](../e2a_fresh_transfer_20261106/README.md),
[`../e2b_t2_refit_20261107`](../e2b_t2_refit_20261107/README.md), [`../e3_t4_mixed_20261107`](../e3_t4_mixed_20261107/README.md).

## 2. Pre-registered design

### 2.1 Fitting data = the Table 5 mixed rows, unchanged (`prepare_package.py`, already run; `--check` reproduces every byte)

| Domain | Selected | Reserve | Pool (original fitting pool) | Qwen prompt tokens (max / mean) |
|---|---:|---:|---|---|
| NuminaMath | 5,462 | 16 | the 16,384 prompts of `dflash_phase2_remaining_20260915/prompts.json` (`042af5b3…`) = the paper's T1/T2/T4 NuminaMath fit prompts | 872 / 112.0 |
| CodeAlpaca | 5,461 | 16 | `dflash_matched_domain_20260922/data/frozen/codealpaca_train.json` (seed 20260922; the paper's T2 CodeAlpaca fit pool) | 277 / 37.4 |
| UltraFeedback chat | 5,461 | 16 | `…/frozen/chat_train.json` (seed 20260922; the paper's T2 Chat fit pool) | 1,021 / 97.0 |

* **Rule (T1 mixed fit's code and salt, unchanged):** rank each pool by ascending `sha256("20260925-mixed:<domain>:<id>")`,
  drop contaminated rows (none), keep the first N as `selected` and the next 16 as `reserve`.
  `prepare_package.py` re-derives the ranking from the pools and requires: selected IDs **= the T1 mixed fit's
  (`experiments/mixed_fit_t1_20260925/data/selection.json`, Table 5)**, and all 16,432 rows (incl. reserves) **= E3's frozen
  T4 rows in the same order**. Consequence, verified read-only on node08: the `selected_ids_sha256` of every E3b collection
  contract will equal E3's T4 collection contract of the same domain (`2349951d…`, `d523f7a8…`, `ab235be5…`,
  `reference/e3_t4_identity.json`), and the fit manifest's ID order equals E3's T4 mixed manifest (`dcde89e6…`) unless a
  reserve row is used.
* **Rendering = the paper's T2 rendering**: Qwen chat template, `add_generation_prompt=True, enable_thinking=False`
  (`run_pair_collection.chat_ids` for T2; the original `rollout_vllm/runner.py` asserted `ids == original_qwen_prompt_ids`
  for T2). Every stored list equals (a) the pool's stored Qwen IDs, (b) E3's stored Qwen IDs, (c) a fresh render with the
  pinned Qwen3-4B tokenizer (byte-identical to the staged node files; the Qwen3-4B and Qwen3-8B tokenizer files are
  identical). All prompts satisfy `run_pair_collection`'s ≤1,024 / +4,096 ≤ 8,192 contract. The node re-renders every row
  with the staged tokenizer before any GPU job (A0) and inside the unchanged `prepare()`.
* **Decontamination**: E3's report (`39442d3d…`: 58 evaluation cohorts incl. Spec-Bench and all E2a fresh cohorts in both
  renderings; zero hits at every level for all 49,152 pool rows) covers every E3b evaluation file (checked by sha256), and an
  independent exact re-check of the 16,432 E3b rows against exactly the E3b evaluation files (IDs, exact text, NFKC,
  aggressive normalization, Qwen token IDs, Spec-Bench substring containment; T1 matcher `prepare_cohort.py` `e090b8cb…`)
  finds **0 hits**; positive controls detect. `data/decontamination_report.json`.
* Frozen artifacts (compact JSON, Qwen tokens only): `data/frozen/{math,codealpaca,chat}_train.json` (`e505dc1e…`,
  `e8d03e09…`, `1db288b2…`), `data/frozen/release_receipt.json`, `data/selection.json` (`3ef5f4cf…`),
  `data/selection_receipt.json`. Same frozen schema as the matched-domain files so that `run_pair_collection.build_contract`
  hashes them unchanged.

### 2.2 Rollouts and capture — the paper's T2 path (all regenerated; nothing reused)

T2 has identical token IDs on both sides (`configs/T2.json: tokenizer_contract identical_ids`; `collect_missing.capture`
asserts equal vocabularies for every pair but T4), so **the paper's T2 pipeline has no alignment stage**: the 25% prompt +
25% response positions (`dflash_mse25_20260914/sampling.py`) are taken directly and are identical for target and source.
E3's A3/A4 alignment stages therefore do not exist here.

* **Generation** (`e3b_collect.py --stage generate` → unchanged `run_pair_collection.generate`): Qwen3-4B target, vLLM BF16
  greedy (T 0, top-p 1, top-k −1), seed 42, TP 1, 128 sequences, 8,192 batch tokens, 8,192 context, prefix cache off,
  `generation_config="vllm"`, target EOS IDs, response cap 4,096. One collection contract per domain (5,478/5,477/5,477
  rollouts). Bounded preflight: the collector's own 6 length-stratified prompts per domain with caps 1/16/64/256/1,024/4,096.
  A resumable second wave follows each first wave (paper T2/T4 pattern).
* **Capture** (`e3b_collect.py --stage capture` → unchanged `run_pair_collection.run_capture` → `collect_missing.capture`):
  Transformers BF16 SDPA teacher forcing of Qwen3-4B (target) and Qwen3-8B (source) over the saved target sequence, layers
  [1, 9, 17, 25, 33]; records `{id, features BF16 N×12800 / N×20480, positions, fingerprint}`. The full capture runs on the
  released final selection only (§2.3).
* **Contract identity**: every field of each E3b collection contract must equal the paper's T2 collection contract
  `61575f88…` (reconstructed and digest-verified by E2b, `reference/paper_t2_collection_contract.json`) except the six data
  fields `scope, domain, dataset_release_sha256, train_manifest_sha256, selected_ids_sha256, selected_count` — i.e. the same
  case, the same 23 artifact hashes (models, tokenizer, T2 config, collector at its original path, capture, samplers, upstream
  DFlash), versions, generator and capture strings, cap and seed. Checked on the node (A1 audit) and locally
  (`verify_contracts.py --stage collection`).
* Only `HERE`, `BASE`, `released_rows`, `artifact_paths` (collector kept at its original path) and, for the full capture,
  `prepare` (filtered to the final selection) are rebound (E3 pattern). The collector's own `main()` restricts `--domain` to
  codealpaca/chat, so the wrapper calls its `generate()`/`run_capture()` directly for all three domains.

### 2.3 Pre-registered handling of unusable rollouts

The canonical T2 capture refuses a training record only when `len(output_ids) < 2`. A rollout is **ineligible** iff
`len(output_ids) < 2`. The **final selection** of a domain is the first N eligible rows in rank order among its N selected +
16 reserve rows (`common_e3b.final_selection`; computed by `audit_eligibility.py`, re-derived and pinned by
`release.py --stage eligibility`). With no ineligible row the final selection equals the T1 mixed selection exactly. More than
16 ineligible rows in a domain stops the package.

### 2.4 Fit (`e3b_fit.py` → unchanged `paper_expansion_20260919/fit_cross.py`, as the paper's T2 fits via `fit_matched.py`)

Five independent bias-free Xavier-uniform maps (seed 42), shape 4096×2560 (52,428,800 trainable parameters), before the
frozen Qwen3-8B DFlash fusion; loss = mean normalized per-stream feature MSE + normalized fused-context MSE on the fixed 25%
positions; 16,384 examples, 3 epochs = 6,144 updates; AdamW, peak LR 1e-3, 5% linear warmup then cosine, weight decay 0,
betas (0.9, 0.999), eps 1e-8, clip 1; global batch 8 = 2 GPUs × 2 microbatches × 2 accumulation; seed-42 epoch shuffles over a
manifest ordered by selection rank (as T1 mixed and E3); final checkpoint, no selection; export = one folded BF16 `fc.weight`
4096×12800. Run id `T2_subsetmixed_20261107_fivew`. Only `HERE`, `execution_guard`, `source_hashes` are rebound. The fit
contract is `fit_cross`'s own digest of (manifest, `configs/T2.json`, sources, `interfaces.py`); config, interface and the
canonical fit sources equal the paper's T2 fit (`reference/paper_t2_fit_reference.json`, `verify_contracts.py --stage fit`).

### 2.5 Evaluation cells, harness per cell, arms, passes

**Harness rule.** Every mixed-fit cell runs on the **canonical evaluator** `experiments/paper_expansion_20260919/evaluate.py`
(`ddc05c57…`, unchanged, via `e3b_eval.py`), because:
1. the paper evaluated its only mixed fit (Table 5) with the canonical evaluator, and the paper's T2 canonical cells (Table 3
   MATH/GSM8K/LiveCodeBench, Table 4 LiveCodeBench/Chat) and E2a/E2b's T2-style fresh LiveCodeBench cells used it;
2. the matched-domain harness (`evaluate_matched.py`) was used by the paper **only** for matched-domain fits on their own
   held-out cohorts (its `checkpoint()` resolves only `<pair>_subsetmatched_<domain>_*` exports); a mixed fit is not a
   matched-domain fit, so E2a's rule "matched harness only where the paper used it" does not select it here;
3. for T2 the two harnesses feed **identical prompt token IDs** (Qwen has no date header; the fresh Chat/CodeAlpaca canonical
   files are token-identical to E2a's matched-format copies, checked) and differ only in the two 64-token warmup prompts and
   the seed (irrelevant under greedy decoding), so the choice does not change any decoded output.
Every cell's ×native denominator is the native drafter on the **same harness, prompts, node and campaign**.

| Cell (tier) | Prompts (128 unless noted) | `case.eval` | Arms × passes | Compared with |
|---|---|---|---|---|
| `specbench` (core) | Spec-Bench, 480 questions, 6 categories, first turn; the paper's **Table 5 shards used in place** (4 × 128 incl. 8 determinism pads) | `experiments/specbench_t1_20260925/data/shards/specbench_t1_shard{0..3}.json` | AR ×1, native ×3, mapped_mixed ×3 (Table 5 passes) | T1 Table 5 (mixed 0.994×native, 2.49×AR); E3 T4 Spec-Bench |
| `fresh_math` (core) | E2a fresh MATH | `fresh/qwen/math_fresh.json` (+`fresh_cohort`) | mapped ×3, native ×3 | Table 3 T2 MATH 0.965 (NuminaMath fits, original prompts) |
| `fresh_gsm` (core) | E2a fresh GSM8K | `fresh/qwen/gsm_fresh.json` | mapped ×3, native ×3 | Table 3 T2 GSM8K 0.960 |
| `fresh_chat` (core) | E2a fresh UltraChat | `fresh/qwen/chat_fresh.json` | mapped ×3, native ×3 | Table 3 T2 Chat 0.903 (Chat fits, matched) / Table 4 0.839 (NuminaMath fits) |
| `fresh_code` (code) | E2a fresh LiveCodeBench | `fresh/qwen/code_fresh.json` (= E2b's copy) | mapped ×3, native ×3 | E2b fresh LCB 0.912 (CodeAlpaca refit); Table 3 0.882 / Table 4 0.757 |
| `fresh_codealpaca` (code) | E2a fresh CodeAlpaca | `fresh/qwen/codealpaca_fresh.json` | mapped ×3, native ×3 | E2b fresh CodeAlpaca 0.929 (matched harness, same token IDs); Table 3 0.905 / Table 4 0.726 |
| `original_code` (original) | configs/T2.json LiveCodeBench | `workloads/qwen/code_confirmation.json` (untouched) | mapped ×3, native ×3 | Table 4 T2 0.757 (same harness); Table 3 0.882; E2b 0.891 |
| `original_chat` (original) | configs/T2.json Chat (= Table 3's chat prompts, identical Qwen IDs) | `workloads/qwen/chat_confirmation.json` | mapped ×3, native ×3 | Table 4 T2 0.839 (same harness); Table 3 0.903 (matched) |
| `original_math`, `original_gsm` (original_numina, **off by default**) | configs/T2.json MATH / GSM8K | `workloads/qwen/{math,gsm}_confirmation.json` | mapped ×3, native ×3 | Table 3 T2 0.965 / 0.960 |

* Spec-Bench rendering: the T2 canonical convention is the configs/T2.json workloads (`workloads/qwen/*`, shared with T1).
  The paper's T1 shards were rendered by exactly that convention with the Qwen3-8B tokenizer; all 512 shard rows re-render
  identically with the Qwen3-4B tokenizer on the T1 builder path and the evaluator's fallback path (checked locally and on the
  node). Shard membership, pads, the shard-0 preflight selection and `eval_sha` are therefore Table 5's own.
* Settings are the canonical evaluator's, exactly as in the paper's T2 cells: Transformers BF16 SDPA, greedy, seed 0, cap
  2,048, natural EOS, the two 64-token warmups of `workloads/qwen/warmup.json`, source (Qwen3-8B) embedding/head facade for
  mapped, CUDA-synchronized timer around generation only, the timing pass inside the contract.
* **Tiers** (fixed before any evaluation output; the default render is `core,code,original`): `original_numina` adds 1.32
  GPU-h and is included only if the lead decides so **before C1** (re-render; all rendered cells are then reported). The
  E2b-covered original CodeAlpaca cohort (matched harness lineage) is not re-run.
* Preflights: the canonical `--preflight` (8 rows, caps 1/16/64×5/2,048) per (cell, arm), Spec-Bench on shard 0 only: 17.
  Full: 49 jobs (Spec-Bench jobs run their 4 shards sequentially; 70 per-contract releases).

### 2.6 Metric (fixed now; `aggregate.py`)

* Per run: request TPS = mean over prompts of output tokens / synchronized seconds; pooled TPS; τ = pooled acceptance
  (emitted tokens per verification step incl. bonus).
* Fresh / original cells: **×native = mean mapped request TPS over its 3 passes ÷ mean native request TPS over its 3
  passes**; τ mapped / native = mean over passes; SD over passes; greedy mapped-vs-native output equality on pass 0
  (informational); secondary for original cells: mapped TPS ÷ the paper's native denominator (drift check only).
* Spec-Bench: the paper's Table 5 aggregation, unchanged in definition (E3 transposition): a pass counts only with all 4
  shards; pads excluded (determinism check only); mean TPS and τ averaged over passes, overall and per category group;
  **×native and ×AR** per scope. Validated: replaying the paper's T1 raw outputs reproduces `experiments/specbench_t1_20260925/
  summary.json` (Table 5) with max abs diff < 1e-12.
* All runs are reported; none is dropped or repeated except after a documented infrastructure failure (identical
  resubmission, recorded below). No thresholds, no tuning, final checkpoint only.

### 2.7 Comparison layout (paper values frozen in `data/paper_reference.json`, each cross-checked against the printed LaTeX)

`results/comparison.md`: (1) Spec-Bench T2 AR / native / mixed (TPS, τ, ×native, ×AR) next to Table 5's T1 rows, per-category
×native (T2 vs T1 mixed) and ×AR, and E3's T4 mixed value when available; (2) fresh cohorts: E3b ×native, τ, output equality
next to E2b (fresh CodeAlpaca 0.929, fresh LCB 0.912) and the paper's T2 cells; (3) original cohorts next to Table 3/4 T2
cells (`0.882/5.50`, `0.757/4.90`, `0.903/3.19`, `0.839/2.83`, and `0.965/7.66`, `0.960/5.98` if run). Qualification: one fit
(the paper's T2 cells average three fits, SD ≤ 0.035).

### 2.8 Gates (every stage: bounded preflight → machine audit → manual release → contract diff → full run → aggregate)

| Stage | Machine audit (node, CPU job) | Contract diff (local) | Manual release (`release.py`, never overwrites) |
|---|---|---|---|
| A1 collection preflight | `node_check.py` (pins under lock, staged hashes, versions, all prompts re-render on the node, disk); `audit_collection_preflight.py` (unchanged `audit_preflight.audit_domain('T2', d)` + contract identity) | `verify_contracts.py --stage collection` | `--stage collection` → `run_pair_collection`'s own `pair_collection_T2_<d>_<key>_release.json` ×3 |
| A2 generation | `audit_eligibility.py` (counts, contracts, prompts, finish, §2.3 rule, decoded samples) | — | `--stage eligibility` (re-derives the rule) |
| A3 capture | `audit_collection_full.py` (every record: keys, fingerprint, widths, BF16, positions = T2 sampler; finiteness 32/domain) | — | `--stage collection_full` |
| B1 fit preflight | `audit_fit.py --stage preflight` (manifest = final selections in rank order, 16 pairs/domain, contract recomputed, maps, fusion, re-fold) | `verify_contracts.py --stage fit` | `--stage fit` (fit_cross's own gate) |
| B2 fit | `audit_fit.py --stage full` | `verify_contracts.py --stage fit` | `--stage export` |
| C1 eval preflight | `audit_eval_preflights.py --dry-run` (rows, prompts, case, hashes, every staged model file, versions, traces) | `verify_contracts.py --stage eval` vs the paper's T2 contracts (R1), E2b's T2 node contracts (R2), Table 5 T1 contracts (R3) | `audit_eval_preflights.py` (stages 70 per-contract releases) |
| C2 eval full | each job's key must have a release (canonical evaluator's own gate) | — | `aggregate.py` → `results/` |

## 3. Reused code (unchanged; sha256 in `data/pins.json`, verified on the node before every stage under the extraction lock)

| File | sha256 |
|---|---|
| `experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py` (paper T2 collector) | `597ef943172c558a61bd9e7b69aebe630f18108fb6d1171cb36652cef5d281d7` |
| `experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py` (`audit_domain` called) | `11681776f5c6b10152fd65ec227d9ba55b6b52bed224c2981c8ecff72a276aa6` |
| `experiments/paper_expansion_20260919/collect_missing.py` (capture) | `b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5` |
| `experiments/paper_expansion_20260919/fit_cross.py` / `cross_data.py` / `common.py` | `14d87939…` / `bbf19094…` / `65187d9d…` |
| `experiments/paper_expansion_20260919/evaluate.py` (canonical evaluator) | `ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f` |
| `experiments/dflash_mse25_20260914/sampling.py` / `dflash_mse50_20260914/sampling.py` | `49f079cb…` / `33bebd63…` |
| `experiments/dflash_phase2_20260913/{common,interfaces,runtime,assets}.py`, `configs/T2.json` | `1f9e3d85…`, `92a297ad…`, `e2b769be…`, `6693d0aa…`, `be19ce9f…` |
| `experiments/dflash_transformers_20260912/upstream/dflash/{model,benchmark,__init__}.py` | `f55b7fe0…`, `d19d3c16…`, `75a274bf…` |
| `experiments/dflash_phase2_20260913/data/workloads/qwen/{math,gsm,code,chat}_confirmation.json`, `warmup.json` | `5200dc46…`, `1169e676…`, `33c32784…`, `403f21f1…`, `0ac2272b…` |
| `experiments/specbench_t1_20260925/data/shards/specbench_t1_shard{0..3}.json` (Table 5) | `b809fee7…`, `4d042016…`, `da65c8b1…`, `4f9b5c1d…` |
| design sources (local): E3 (`common_e3.py`, `e3_collect.py`, `e3_fit.py`, `build_manifest.py`, audits, `release.py`, `verify_contracts.py`, `make_jobs.py`, `specbench/`), E2b (`e2b_collect.py`, `e2b_eval.py`, job header), T1 mixed (`prepare_cohort.py` matcher `e090b8cb…`), T1 Spec-Bench (`aggregate.py`, `specbench_eval.py`) | `data/pins.json["local_only"]` |

The collector, audit, capture, fit and evaluator hashes equal those recorded in the paper's T2 collection contract
(`61575f88…`), the paper's T2 fit sources and the paper's T2 evaluation contracts; `prepare_package.py` refuses otherwise.

**Package files** (all new; thin wrappers rebind only the names listed in their docstrings):

| File | Role |
|---|---|
| `common_e3b.py` | constants, the pre-registered cells, pins, shared-lock helpers, policy/Slurm guards, release checks, final-selection rule |
| `prepare_package.py` | frozen rows, selection, decontamination re-check, fresh copies, Spec-Bench re-render check, paper reference, pins (already run) |
| `node_check.py` | A0 node readiness check (CPU) |
| `e3b_collect.py` | A1/A2/A3 wrapper of `run_pair_collection.py` |
| `audit_collection_preflight.py`, `audit_eligibility.py`, `audit_collection_full.py` | stage A machine audits |
| `build_manifest.py`, `e3b_fit.py`, `audit_fit.py` | stage B manifest, fit wrapper, audit |
| `e3b_eval.py` | stage C wrapper of the canonical evaluator (all cells) |
| `audit_eval_preflights.py`, `verify_contracts.py`, `aggregate.py` | C1 audit + releases, contract diffs (A/B/C), results |
| `release.py` | every manual receipt of stages A/B |
| `make_jobs.py` | renders `jobs/*.sbatch`, `submit_<stage>.sh`, `plan.json`, `schedule.json` (`--node`, `--lanes`, `--after`, `--tiers`) |
| `tests/cpu_test.py` | local CPU tests → `validation_local/cpu_test_result.json` |
| `reference/` | paper T2 collection contract and fit reference (copies of E2b's verified reconstructions), E2b's T2 node contracts, E3 identity fields |

## 4. Deviations from the paper's recipe: none. Design decisions (forced by the request or the data)

1. **Same rows as Table 5 / E3** with the T2 (Qwen, non-thinking) rendering; 16 reserves per domain and the §2.3 rule fixed in
   advance (the paper's T2 collections had no ineligible rollout).
2. **Rollouts regenerated** by the paper's T2 collector for all three shares (the paper's T2 data were purged). Greedy vLLM is
   expected to reproduce the paper's rollouts closely but not byte for byte (batch composition). E2b's released T2 CodeAlpaca
   collection (same contract as the paper) could have supplied the CodeAlpaca share (T1-mixed precedent) but lives on node08
   scratch only; regenerating keeps the three shares in one campaign and lets the package run on either node (cost 0.6 GPU-h).
3. **No alignment stage**: the paper's T2 path has none (§2.2).
4. **Canonical evaluator for every cell** (§2.5) and **fresh native passes** on the same node/campaign (no saved native
   qualifies: the paper's T2 natives mix a historical pass and node09 September passes; E2b's natives are another campaign).
5. **Spec-Bench shards used in place** (identical Qwen rendering), Table 5's arms and passes (AR 1, native 3, mixed 3).
6. **One fit**, as requested.
7. **Node**: all stages on one node (`--node`), because features and the export live on that node's scratch.

## 5. Budget (recorded costs) — expected 16.6 GPU-h (default tiers), Slurm-limit cap 74.4 GPU-h; +1.3 GPU-h with `original_numina`

| Stage | Jobs | Expected GPU-h | Cap GPU-h | Basis (Turing `sacct`, read-only) |
|---|---|---:|---:|---|
| A1 preflight | 6 GPU + 2 CPU | 0.25 | 3.0 | T2 CodeAlpaca generate/capture preflight 2:12 / 0:44 (58485/58486, 36598–36601); E3 A1 0.140 GPU-h |
| A2 generation | 6 GPU + 1 CPU | 2.68 | 12.25 | T2 NuminaMath rollouts 4 workers × ~40 min for 12,288 (34173–34176) = 0.78 s/rollout; T2 chat 2:28:08 for 16,384 (36613) = 0.54 s; T2 CodeAlpaca 1:03:24 (58493) = 0.232 s; wave 2 ≈ 0:40 (36611/36614/58494) |
| A3 capture | 3 GPU + 1 CPU | 1.02 | 2.75 | T1 mixed math capture 25:01 for 5,462 (37791); T2 CodeAlpaca 26:38 (58495) and chat 54:37 (36615) per 16,384; E3 A5 0.928 GPU-h |
| B1 fit preflight | 1 × 2 GPU + CPU | 0.05 | 1.0 | 0:12–0:16 (37826, 58496, 58950) |
| B2 fit | 1 × 2 GPU + CPU | 0.47 | 4.0 | T1 mixed fit 10:53 (37831); E3 12:10 (58988, 0.406 GPU-h); T2 chat fit 11:37 (36697) |
| C1 eval preflights | 17 GPU | 0.42 | 8.5 | canonical preflights 0:40–1:05 (E2b 58575–58579, E3 59112–59136, T1 37781–37788) |
| C2 full: core | 22 GPU | 7.62 | — | Spec-Bench: Table 5 jobs AR 59:20 (37793), native/mixed ≈ 28:00 (37806/37852–37854) scaled by T2/T1 time ratios (native 0.76–0.86, mapped 0.86–0.93 on the shared cohorts) → AR 60, native 25, mixed 27 min; fresh MATH/GSM8K from paper T2 per-pass seconds × the E2a fresh/original length ratios (1.18 / 0.85); fresh chat from E2a's T1 fresh chat jobs 29:11–30:57 (58404/58405) × 0.9 |
| C2 full: code | 12 GPU | 1.48 | — | E2b fresh LCB 9:21–9:59 / natives 8:41–9:09 (58642–58655); fresh CodeAlpaca 5:02–5:14 |
| C2 full: original | 12 GPU | 2.60 | — | paper T2 per-pass seconds (LCB 485/373, chat 1,070/890; `expansion_results.md`) + 1.5 min; E2b original LCB 7:48–8:21 |
| C2 total | 49 GPU | 11.70 | 42.9 | limits max(30, 2.5×) per job; Spec-Bench 4 × (30 or 55) + 10 min |
| **Total** | 89 jobs | **16.59** | **74.43** | `schedule.json`; optional `original_numina` +1.32 → 18.03 (cap 82.4) |

Wall time at 2 lanes (node09): A1 0.13 h, A2 1.35 h, A3 0.55 h, B 0.26 h, C1 0.23 h, C2 5.9 h (≈ 8.4 h of compute plus gates);
at 4 lanes (node08) C2 3.0 h. New node scratch ≈ 245 GB (25% positions: ≈ 1.8 M math, 0.5 M CodeAlpaca, 1.35 M chat ×
66,560 bytes); `node_check.py` requires ≥ 350 GiB free (node08 11 TB, node09 13 TB free on 2026-11-07). CPU audits ≈ 1 core-h.
Not reserved in `turing_budget.json` (not touched): reserve 16.6 GPU-h (cap 74.4) before launch.

## 6. Code bundle — TREES addition (the builder is not edited here)

`rebuttal/runs/node_stage_20261106/build_code_bundle.py` (sha `69bfdfe4…` on 2026-11-07) must contain **one additional
`TREES` entry**:

```python
    # E3b: the paper's Table 5 Spec-Bench shards, evaluated in place for T2 (unchanged)
    ('experiments/specbench_t1_20260925/data/shards', 1, {'.json'}),
```

Everything else E3b needs on the node (T2/T4 package scripts, `paper_expansion_20260919/*.py`, mse25/mse50 samplers,
`dflash_phase2_20260913` configs/workloads/runtime, upstream DFlash, `node_stage_20261106/*.json`) is already in `TREES`; the
frozen data (≈ 22 MB) and fresh copies are package files. `tests/cpu_test.py` proves both directions with the current builder:
with the addition every pinned node file is a bundle member and the builder's own `IMPORT_CHECK` passes on a mirror of exactly
those members (incl. `e3b_eval.py`); without it only the four shards are missing (jobs would then fail closed at
`sha256sum -c required_files.sha256`).

Build: `python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/e3b_t2_mixed_20261107`, then
copy `dist/code_bundle.tar` (verify its `.sha256` immediately: other packages use the same `dist/` path) to
**`~/spec_decode/rebuttal/e3b_code_bundle.tar`** (E3b's own bundle path; every E3b job extracts it into
`/tmp/yashas.kotre/spec_decode` under `flock .rebuttal-extract.lock` and verifies `required_files.sha256` under the same lock).

## 7. Runbook (each step: user authorization → flag → rebuild bundle → copy → submit; nothing auto-advances)

Conventions: render with `python3 make_jobs.py --node {node08|node09} [--lanes N] [--after ID[:ID…]] [--tiers …]` (default
lanes: node08 4, node09 2; node09 refuses N > 2), copy `jobs/` and `submit_*.sh` to `~/spec_decode/rebuttal/e3b/` on the login
node and run the submit scripts there (they append `<tag> <jobid>` to `submitted_<stage>.txt`). Before every submission run
`squeue -u yashas.kotre`; on node09 pass `AFTER=<last job IDs of every other job of ours on node09>` (E4, E9, …) so that our
node09 total never exceeds 2 GPUs (each stage's lanes are dependency chains; `AFTER_KIND=afterany` by default). The B stages
hold 2 GPUs (the fitter asserts `WORLD_SIZE == 2`). Node outputs: `/scratch/<node>/yashas.kotre/spec_decode/rebuttal/runs/
e3b_t2_mixed_20261107/` (read-only from the login node); machine audits also land in `~/spec_decode/rebuttal/logs/e3b/`.
Fetch them into `sources/node_fetch/` (never shipped).

| # | Local step | Flag | Submit | Gate |
|---|---|---|---|---|
| 0 | user approves §2 and §5; lead reserves budget; `python3 prepare_package.py --check`; `python3 tests/cpu_test.py`; review `data/selection.json`, `data/decontamination_report.json` → `release.py --stage selection --auditor … --note … --confirm-zero-unresolved-disagreements`; add the TREES line; render | – | – | `validation/selection_release.json` |
| 1 | rebuild, copy | `collection_preflight_authorized` | `submit_a1_preflight.sh` | `node_check.json` and `collection_preflight_audit.json` PASSED; `verify_contracts.py --stage collection <copy>` → `COLLECTION CONTRACTS IDENTICAL…`; read 18 decoded rollouts → `release.py --stage collection --audit …` |
| 2 | rebuild, copy | `generation_authorized` | `submit_a2_generate.sh` (w1 → w2 → eligibility audit) | `eligibility_audit.json` PASSED (5,478/5,477/5,477; ineligible listed) → `release.py --stage eligibility --audit …` |
| 3 | rebuild, copy | `capture_authorized` | `submit_a3_capture.sh` | `collection_full_audit.json` PASSED (every record's positions) → `release.py --stage collection_full --audit …` |
| 4 | rebuild, copy | `fit_preflight_authorized` | `submit_b1_fit_preflight.sh` | `fit_preflight_audit.json` PASSED; `verify_contracts.py --stage fit <copy>` → `FIT INPUTS MATCH…` → `release.py --stage fit --audit …` |
| 5 | rebuild, copy | `fit_authorized` | `submit_b2_fit.sh` | `fit_full_audit.json` PASSED (loss, maps, fusion, re-fold, export.json); `verify_contracts.py --stage fit` → `release.py --stage export --audit …` |
| 6 | fix tiers (default `core,code,original`); re-render if changed; rebuild, copy | `evaluation_preflight_authorized` | `submit_c1_eval_preflight.sh` (17 jobs) | rsync `preflight_eval/`; `verify_contracts.py --stage eval <copy> [--ref-dir …]` → `CONTRACTS CONSISTENT…`; `audit_eval_preflights.py <copy> --auditor … --note … --dry-run`, review, then without `--dry-run` → `ALL PASSED 70 releases` |
| 7 | rebuild (bundle carries the releases), copy | `evaluation_authorized` | `submit_c2_eval_full.sh` (49 jobs, rounds by pass) | rsync `evaluations/`; `aggregate.py <copy>` → `results/summary.json`, `results/comparison.md`; record sacct GPU-h |

Stop rules: any failed machine audit, any contract difference beyond the pre-registered fields, a pin/version mismatch, a
checkpoint-sha mismatch, or an exhausted reserve stops the package; nothing is patched in place. An infrastructure failure
(crash, node fault, extraction race) is resubmitted unchanged (generation, capture, fit and evaluation all resume) and
recorded under Amendments. If a chained job fails, its dependants stay pending (`DependencyNeverSatisfied`): cancel them, fix
only the infrastructure cause, resubmit the identical scripts.

## 8. What was verified (local CPU; Turing read-only)

* `prepare_package.py` ran; `--check` reproduces every frozen file byte for byte.
* `tests/cpu_test.py` → `validation_local/cpu_test_result.json` (**76/76**): identity with the T1 mixed selection, E3's rows,
  E3's T4 `selected_ids_sha256` and manifest order; pins; bundle membership with/without the TREES addition and the builder's
  IMPORT_CHECK on a mirror; wrappers rebind only the declared names; the unchanged `run_pair_collection.prepare()` through the
  E3b rebinding for all three domains (all 16,432 prompts re-render; preflight caps; preflight key = full key; contract = the
  paper's T2 contract except the six data fields, weights/versions faked locally; non-thinking template); synthetic CodeAlpaca
  generation with two 1-token rollouts → the audit replaces them with the first two reserves, the eligibility release
  re-derives the rule, the capture binding returns exactly the final selection; manifest order/format; full-capture
  per-record check (T2 positions, widths); the audit's re-fold formula = `Interface.folded()`; the canonical evaluator through
  `e3b_eval.py` up to the contract for all 17 arms (canonical T2 case, only eval/fresh_cohort swapped, lock held while hashing
  the eval file, free after `source_hashes`), 12 refusals, derived release keys = the evaluator's full-run keys,
  `audit_eval_preflights.py` passes node-like synthetic preflights and catches a prompt mismatch, `verify_contracts.py --stage
  eval` consistent against the paper's T2 contracts, E2b's T2 node contracts and Table 5's T1 contracts (and flags a cap
  change); the Spec-Bench aggregation replays Table 5 exactly; node08/4-lane and node09/2-lane renders, `bash -n`, and an event
  simulation showing no stage ever holds more GPUs than its lane cap.
* Turing (read-only): node08 and node09 staging receipts for `dflash_qwen3_4b/{target,draft}` and `dflash_qwen3_8b/{target,
  draft}` equal `expected_model_hashes.json` (the paper's T2 records); both nodes' scratch has ≥ 11 TB free; E2b's T2 node
  contracts (Nov 7) equal the paper's September T2 contracts except timing pass and three auxiliary scripts; E3's T4 collection
  contracts carry the same `selected_ids_sha256` as E3b's rows; historical wall times via `sacct` (§5).

## 9. Open risks

* **node09 GPU share**: our node09 total must stay ≤ 2 GPUs including E4/E9 jobs; the renderer caps E3b's own lanes and
  `AFTER` chains the first job of every lane after the given jobs, but the operator must supply those IDs. B stages need both
  node09 GPUs.
* **One node for everything**: features (≈ 245 GB) and the export stay on the chosen node's scratch; do not switch nodes
  between stages (re-running A on the other node would be needed).
* **Bundle**: needs the one TREES addition (§6); otherwise jobs fail closed at the sha check.
* **Cost uncertainty**: T2 Spec-Bench and fresh chat timings are scaled from T1 records (conservative factors); limits are
  2.5× expected (Spec-Bench jobs 3.8–5.2×); all evaluation jobs resume after a timeout.
* **Rollouts are regenerated**, not the paper's; τ/×native of the mixed fit are new measurements, not a reproduction.
* **Harness**: fresh Chat/CodeAlpaca run on the canonical evaluator while E2a/E2b used the matched harness for their matched
  fits; for T2 the prompts are token-identical and outputs greedy, so only the warmup prompts differ (stated with results).
* **Timing comparability**: natives are fresh same-campaign passes on the same node; absolute TPS differ from the paper's
  (node, date); the secondary paper-native ratio is reported as a drift check only.
* **Single fit**: no across-fit SD (the paper's T2 cells average three fits).
* **Residual extraction race** inside the unchanged evaluator after the lock is released (warmup hash, imports): fails closed
  (import/file error → resubmit; hash change → key without release / audit failure).
* **Ineligible rollouts** beyond 16 in a domain stop the package (0 of the paper's 32,768 T2 rollouts were ineligible).

## 10. Layout on the node

`/tmp/yashas.kotre/spec_decode/rebuttal/runs/e3b_t2_mixed_20261107/`: `preflight_pair_collection/T2/<d>/<key>/`,
`pair_collection/T2/<d>/<key>/{contract.json,rollouts/,features/,generation_summary.json,capture_summary.json}`,
`runtime_cache/`, `node_reports/`, `manifests/T2_mixed_20261107.json`, `preflight/` and `fits/T2_subsetmixed_20261107_fivew/
{export/overrides.safetensors,export/export.json,interface.pt,summary.json}`, `preflight_eval/`, `evaluations/`. Releases come
from the bundle (`validation/`).

## Amendments

None.
