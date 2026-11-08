# E3 — mixed-domain fit for the cross-family transfer T4 (Llama-3.1-8B-Instruct ← Qwen3-4B), pre-registered 2026-11-07

**Status: prepared, NOT launched.** Every flag in `execution_policy.json` is `false`. Nothing was submitted, cancelled
or written on Turing; the only Turing access was read-only ssh: `ls`, `cat`, `sha256sum`, `sacct`, `sinfo`, and also the
read-only queries `scontrol show partition u22` / `scontrol show node node08`, `squeue -u yashas.kotre`, `du -sh`,
`test -f`, `hostname`, `date` (disclosed because they go beyond the ls/cat/sha256sum/sacct/sinfo/df list). Everything below was fixed **before** any rollout, feature, fit or evaluation output of E3 exists.
The only outputs that exist are CPU-side data preparation (selection, decontamination, paper reference values) and
local CPU test results.

## 1. Reviewer items

| Item | Text | What E3 measures |
|---|---|---|
| 1TGT Q1 | "Has a mixed domain fitting evaluation been conducted on the Qwen-to-Llama transfer at the same data? Does it substantially reduce the gap in Table 4?" | One T4 fit on the **same mixed cohort** as the paper's T1 mixed (Spec-Bench) fit: the identical 16,384 prompt IDs (5,462 NuminaMath + 5,461 CodeAlpaca + 5,461 UltraFeedback chat), with the canonical cross-transfer recipe unchanged, evaluated on every Table 3 / Table 4 T4 cell. |
| 24zd W2 | "Llama-3.1-8B chat is only 66.5% of native" | The same fit on the Table 3 Chat cell (matched harness, 0.665 with the Chat-only fits) and the Table 4 Chat cell (0.527 with NuminaMath fits). |

Plan: `rebuttal/plan.md` §E3 (reserved 20 GPU-h). Tracker rows T-Q1, Z-W2/Z-Q3.

## 2. Pre-registered design

### 2.1 Fitting data (`prepare_selection.py`, already run on CPU)

| Domain | Rows | Pool (= the paper's T4 single-domain fit cohort) | Llama prompt rendering (= that fit's rendering) |
|---|---:|---|---|
| NuminaMath | 5,462 | The 16,384 prompts of `dflash_phase2_remaining_20260915/prompts.json` (sha `042af5b3…`), *"Original T1 16384 IDs in original order; exact saved user content; re-render target-specific template"*. These are exactly the prompts of the paper's **original T4 NuminaMath fit** (`rollout_vllm/runner.py --pair T4`, `reuse_llama.py`) and of the T1 NuminaMath fit; the T1 mixed fit drew its math rows from the same 16,384 IDs. | `apply_chat_template(…, enable_thinking=False)` with **no** `date_string`, as in `runner.py`, `reuse_llama.py` and `collect_missing.py` (all T4 NuminaMath fits) → template default `Today Date: 26 Jul 2024` |
| CodeAlpaca | 5,461 | `dflash_matched_domain_20260922/data/frozen/codealpaca_train.json` (selection seed 20260922) = the paper's T4 CodeAlpaca fit cohort | stored `prompt_token_ids_by_family["llama"]`, `date_string="22 Sep 2026"` (`run_pair_collection.py:LLAMA_DATE`) |
| UltraFeedback chat | 5,461 | `…/frozen/chat_train.json` (selection seed 20260922) = the paper's T4 Chat fit cohort | same, `22 Sep 2026` |

* **Selection rule (identical code and salt to `experiments/mixed_fit_t1_20260925`)**: rank every pool row by ascending
  `sha256("20260925-mixed:<domain>:<id>")`, drop rows with any contamination hit, keep the first N.
  **Result: the selected IDs are identical to the T1 mixed fit's 5,462/5,461/5,461 IDs in every domain**
  (`data/selection_receipt.json: identical_to_t1_mixed_selected_ids`). E3 additionally freezes the next 16 clean
  rows per domain as `reserve` (§2.3).
* **Decontamination**: the T1 package's matcher functions are imported unchanged (`norm1`, `norm2`, `h`, `keys`,
  `user_texts` from `mixed_fit_t1_20260925/prepare_cohort.py`, sha `e090b8cb…`). Scope: the T1 package's 44
  evaluation files + Spec-Bench (480) + the 14 E2a cohorts created since (fresh MATH/GSM8K/LCB/Chat/CodeAlpaca in
  Qwen and Llama renderings, E2a matched copies): **58 cohorts, 5,658 rows**. Levels: record/source ID, exact text,
  NFKC+whitespace, aggressive normalization, exact Qwen prompt tokens, **exact Llama prompt tokens** (new, because T4
  renders with the Llama template), Spec-Bench substring containment. **Zero hits at every level for all 49,152 pool
  rows.** Positive controls: 128/128, 425/425, 128/128 (T1's three) and 128/128 Llama-token matches.
* Every stored Llama prompt re-renders byte-identically with the pinned template (`chat_template.jinja`, sha
  `e10ca381…`, identical to the staged node file) and the per-domain date; for math, the no-date rendering equals
  `date_string="26 Jul 2024"` for all 5,478 rows (this is how the node re-renders it). Prompt lengths (Llama tokens,
  max): math 867, CodeAlpaca 300, chat 1,024 — all within `run_pair_collection`'s ≤1,024 prompt / 8,192 context
  contract.
* Frozen artifacts: `data/selection.json` (`32bf97e1…`), `data/decontamination_report.json` (`39442d3d…`),
  `data/frozen/{math,codealpaca,chat}_train.json` (`9bd13024…`, `b7375b79…`, `9b19c6bb…`, 5,478/5,477/5,477 rows in
  rank order with roles), `data/frozen/release_receipt.json` (`2e377301…`). The frozen files use the matched-domain
  frozen schema and the `data/frozen/` layout so that `run_pair_collection.build_contract` hashes them unchanged.

### 2.2 Rollouts, alignment, capture — the paper's canonical T4 path (all regenerated; nothing reused)

* **Generation** (`e3_collect.py --stage generate` → unchanged `run_pair_collection.generate`): Llama-3.1-8B-Instruct
  target, vLLM BF16, greedy (temperature 0, top-p 1, top-k −1), seed 42, TP 1, `max_num_seqs` 128,
  `max_num_batched_tokens` 8,192, `max_model_len` 8,192, prefix caching off, `generation_config="vllm"`, EOS stop IDs
  from the target's generation config, response cap 4,096. One collection contract per domain (5,478/5,477/5,477
  rollouts). Bounded preflight: 6 length-stratified prompts per domain with caps 1/16/64/256/1,024/4,096. A second
  resumable wave follows each full wave (T2/T4 package pattern).
* **Alignment** (`e3_align.py`, CPU): the canonical shared-text-prefix alignment
  (`t4/upstream/…/cross/alignment.py:aligned_blocks`, `prompt_length=1`, `candidate_positions=range(1, len−1)`)
  memoized exactly through the unchanged `t4_alignment_cache.py` + `build_t4_alignment_cache.init/work` — the paper's
  final working T4 path (the serial in-capture alignment was cancelled in the T2/T4 package as impractical and replaced
  by this memo; E2's T4 NuminaMath collection used the same memo). Audited by exact recomputation of 4
  length-stratified records per domain.
* **Capture** (`e3_collect.py --stage capture` → unchanged `run_pair_collection.run_capture` →
  `collect_missing.capture`): Transformers BF16 SDPA teacher forcing of target (Llama layers 1/8/15/22/29) and source
  (Qwen3-4B layers 1/9/17/25/33) over the saved target sequence; canonical 25% of eligible aligned prompt endpoints and
  25% of eligible aligned response endpoints (`dflash_mse25_20260914/sampling.py`, nested in the historical half);
  records `{id, features BF16 N×20480 / N×12800, positions, fingerprint}`. In the full capture
  `alignment.aligned_blocks` reads the released memo and `prepare()` is filtered to the released final selection,
  exactly as `capture_t4_cached.py` did for the paper's T4 fits. (The contract's `scope` label reads
  `T4_matched_<domain>`; that is `run_pair_collection`'s fixed format, kept unchanged.)

### 2.3 Pre-registered handling of unusable rollouts

The canonical `collect_missing.capture()` asserts that every training rollout has ≥2 response tokens and at least one
eligible aligned prompt endpoint **and** one eligible aligned response endpoint. The paper's T4 Chat collection hit
this once (a two-token response, quarantined and replaced by a reserve row; `T4_chat_repair_release.json`). E3 fixes
the rule in advance: a rollout is **ineligible** iff `len(output_ids) < 2`, or the canonical `aligned_blocks` raises
(recorded per record by `e3_align.py`), or `not 0 < #aligned prompt endpoints < #aligned endpoints`. The **final
selection** of a domain is the first N eligible rows in rank order among its N selected + 16 reserve rows
(`audit_alignment.py` computes it, `release.py --stage alignment_full` re-derives and pins it). If no row is
ineligible — the outcome for 76,860 of the paper's 76,861 T4 rollouts (original NuminaMath fit 16,384, E2 NuminaMath
collection 27,709, matched CodeAlpaca 16,384, matched Chat 16,383/16,384) — the final selection equals the T1 mixed
selection exactly. Raw ineligible rollouts are kept and listed with decoded
outputs for the manual review.

### 2.4 Fit (`e3_fit.py` → unchanged `paper_expansion_20260919/fit_cross.py`)

Five independent bias-free Xavier-uniform maps (seed 42), shape 2560×4096 (52,428,800 trainable parameters), before the
frozen Qwen3-4B DFlash fusion; loss = mean normalized per-stream feature MSE + normalized fused-context MSE on the fixed
25% positions; 16,384 examples, 3 epochs = 6,144 updates; AdamW, peak LR 1e-3, 5% linear warmup then cosine, weight
decay 0, betas (0.9, 0.999), eps 1e-8, clip 1; global batch 8 = 2 GPUs × 2 microbatches × 2 accumulation; seed-42
epoch shuffles over a manifest ordered by selection rank (as T1 mixed); final checkpoint; export = one folded BF16
`fc.weight` 2560×20480. Run id `T4_subsetmixed_20261107_fivew`. Only `HERE`, `execution_guard`, `source_hashes` are
rebound (as `fit_matched.py`, `fit_mixed.py`).

### 2.5 Evaluation cells, passes, metric

| Cell | Harness (unchanged) | Prompts (original) | Paper cells it is compared with |
|---|---|---|---|
| MATH | `paper_expansion_20260919/evaluate.py` via `e3_eval.py` | `workloads/llama/math_confirmation.json` | Table 3 NuminaMath→MATH |
| GSM8K | same | `gsm_confirmation.json` | Table 3 NuminaMath→GSM8K |
| LiveCodeBench | same | `code_confirmation.json` | Table 4 NuminaMath→LCB; Table 3 CodeAlpaca→LCB |
| Chat (Table 4 cohort) | same | `chat_confirmation.json` (date 11 Sep 2026) | Table 4 NuminaMath→Chat |
| Chat (Table 3 cohort) | `dflash_matched_domain_t2_t4_20260923/evaluate_matched.py` via `e3_eval_matched.py` | matched `chat_confirmation.json` (same 128 prompts, date 22 Sep 2026)¹ | Table 3 Chat→Chat (0.665, the 24zd number) |
| CodeAlpaca | same matched harness | matched `codealpaca_confirmation.json`¹ | Table 3 CodeAlpaca→CodeAlpaca; Table 4 NuminaMath→CodeAlpaca |

¹ The harness reads `BASE/data/frozen/{domain}_{confirmation,warmup}.json`; `BASE` points at `matched/` in this package,
which holds **byte-identical copies** of the original `dflash_matched_domain_20260922/data/frozen` files (sha256 checked
by `pin_sources.py`, `verify_pins()` and `e3_eval_matched.py`; the same E2a precedent), so `eval_sha256`/`warmup_sha256`
in every contract equal the paper's (`cd06fc1f…`, `241a3420…`, `b296114c…`, `3d59b5f1…`). This avoids a data tree in
the shared code bundle.

* Table 4's NuminaMath→CodeAlpaca reference (0.512) was measured with `p1_code_pairing_20260925/eval_codealpaca.py`, a
  documented minimal copy of this matched harness (only `--checkpoint`/pass handling differ); E3 uses the original
  harness file for both CodeAlpaca rows.
* Settings are the harnesses' own: Transformers BF16 SDPA, greedy, cap 2,048, natural EOS, canonical warmups, source
  embedding/head facade, live T4 tokenizer bridge (`t4/generation.py:cross_generate`), CUDA-synchronized timer.
  Temperature 0 only (the T4 sampled bridge is refused by the canonical evaluator for mapped T4).
* **Passes**: mapped = 3 timing passes (paper convention for new mapped checkpoints); native = 3 fresh timing passes
  per cell in the same campaign on the same node. 12 bounded 8-prompt preflights (pass 0), then 36 full runs.
* **Why fresh natives (no reuse)**: "exactly compatible" is taken to mean the same evaluation contract **and** the same
  measurement node, because ×native divides two timings. No saved native qualifies. Canonical cells: the paper's
  native mean combines one historical pass with an older timer boundary and two E2 passes measured on node09 in
  September (`expansion_results.md`, "Timing qualification"; job 36102), and the canonical contract's `code` field
  hashes all `paper_expansion_20260919/*.py`, which differ since (auxiliary `monitor_e2.py`, `test_timing.py`,
  `timing_matrix.py`), so no key can match. Matched cells: the E3 native contract is expected to be key-identical to
  the paper's one-pass T2/T4-harness controls (Chat `36e17a4b…`, job 36844; CodeAlpaca `b30dada6…`, job 36839;
  `verify_contracts.py` checks this field by field), but those ran on node09 in September and Table 3's CodeAlpaca
  denominator came from P1 passes of a *copy* of the harness (`p1_code_pairing/eval_codealpaca.py`, different code
  hash). E3 runs everything on node08. The paper's native denominators are still used for the secondary ratio
  (a drift check), never for the primary one.
* **Metric (fixed now)**: request TPS of a run = mean over the 128 prompts of output tokens / synchronized generation
  seconds. Per cell: **×native = mean mapped request TPS over its 3 passes ÷ mean native request TPS over its 3
  passes**; **τ** = pooled acceptance (sum of emitted tokens per verification step incl. bonus ÷ steps), mean over
  passes. Reported also: pooled TPS, timing SD, cap hits, mapped-vs-native exact-output agreement (informational), and
  — secondary — E3 mapped TPS ÷ the paper's native denominator for the same cell. Descriptive gap closure for Table 4
  cells: (E3 − NuminaMath-fit) ÷ (in-domain-fit − NuminaMath-fit) for LCB (0.653→0.950) and CodeAlpaca
  (0.512→0.761); Chat: Table 4 cohort vs the Table 3 cohort's 0.665 (informational, different harness/date).
  All 36 runs are reported; none is dropped or repeated except after a documented infrastructure failure (crash/node
  fault), in which case the identical run is resubmitted and the failure recorded. No thresholds, no tuning, final
  checkpoint only.

### 2.6 Comparison table (layout fixed now; paper values frozen in `data/paper_reference.json`, cross-checked against `ICLR_v2/generated/{samedomain,crossdomain}_rows.tex`)

| Evaluation cohort | Paper fit (table) | Paper ×native | Paper τ | E3 mixed ×native | E3 τ | Δ | E3 ÷ paper native |
|---|---|---:|---:|---:|---:|---:|---:|
| MATH | NuminaMath ×3 (T3) | 0.946 | 4.63 | — | — | — | — |
| GSM8K | NuminaMath ×3 (T3) | 0.710 | 3.22 | — | — | — | — |
| LiveCodeBench | NuminaMath ×3 (T4) | 0.653 | 3.05 | — | — | — | — |
| LiveCodeBench | CodeAlpaca ×3 (T3) | 0.950 | 4.49 | — | — | — | — |
| Chat (Table 4 cohort) | NuminaMath ×3 (T4) | 0.527 | 2.06 | — | — | — | — |
| Chat (Table 3 cohort) | Chat ×3 (T3) | 0.665 | 2.72 | — | — | — | — |
| CodeAlpaca | CodeAlpaca ×3 (T3) | 0.761 | 3.68 | — | — | — | — |
| CodeAlpaca | NuminaMath ×3 (T4) | 0.512 | 2.38 | — | — | — | — |

`aggregate.py` fills this table (`results/comparison.md`, `results/summary.json`). Qualification to state with the
result: the paper's columns average three fits on different subsets; E3 is one fit (one training subset), so its
across-fit variability is not measured (the paper's across-fit SDs for these cells are ≤ 0.006).

### 2.7 Spec-Bench: not run (the paper's path cannot evaluate T4 unchanged)

`experiments/specbench_t1_20260925/specbench_eval.py:resolve_case` refuses any pair but T1 (*"Spec-Bench package exists
only for --pair T1"*), and its four shards store **Qwen3-8B-rendered** `prompt_token_ids`, which the canonical evaluator
feeds to the target verbatim (`row.get('prompt_token_ids')`), i.e. Qwen token IDs would be fed to Llama. The paper
also reports Spec-Bench only for T1 (Table 5), so there is no T4 Spec-Bench reference cell. Running it would need a new
Llama-rendered cohort, a modified wrapper and new native/AR references — a new evaluation path, not the paper's. If
wanted, it should be a separate pre-registered package (estimate ≈ 10–14 GPU-h: 480 questions × [mapped 3 + native 3 +
AR 1] passes with the T4 bridge).

## 3. Reused code (unchanged; sha256 pinned in `data/pins.json`, re-verified on the node before every stage)

Node-side (35 files):

| File | sha256 |
|---|---|
| `experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py` | `597ef943172c558a61bd9e7b69aebe630f18108fb6d1171cb36652cef5d281d7` |
| `experiments/dflash_matched_domain_t2_t4_20260923/t4_alignment_cache.py` | `b00f1760191c279eeb17e1ae3e7277e80ca02dd79d400eb57bd77adeb2c8ce3c` |
| `experiments/dflash_matched_domain_t2_t4_20260923/build_t4_alignment_cache.py` | `4bfffd117152d546bfc97428683e2991a4a20ab9a2581bd8fab9b1bc2c0cebfa` |
| `experiments/dflash_matched_domain_t2_t4_20260923/capture_t4_cached.py` (pattern mirrored) | `101aceeacfb3839a705f109f4899c7ff1da6358f9b2a1bef867124fe5d5fb311` |
| `experiments/dflash_matched_domain_t2_t4_20260923/audit_t4_alignment_cache.py` (logic mirrored) | `5b5392ec888e800302f8ebaf2225a48b051298c37c2f8e5de65928eced1756bb` |
| `experiments/dflash_matched_domain_t2_t4_20260923/diagnose_t4_eligibility.py` (logic mirrored) | `3834d394a7bd3c2f5ca50b18b4187e8ced2cf8e1bbc654a88653c9e2786a8a72` |
| `experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py` (`audit_domain` called) | `11681776f5c6b10152fd65ec227d9ba55b6b52bed224c2981c8ecff72a276aa6` |
| `experiments/dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py` (format mirrored) | `972dd43f7a52846c3d39f194e6c282211df8c9d19785ab2e0b09f3d971780de1` |
| `experiments/dflash_matched_domain_t2_t4_20260923/fit_matched.py` (pattern mirrored) | `f424bfd29125ba41b85ac1254e6aa76a1ed529f05c3467c3c6efcd6c3eb0d1ab` |
| `experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py` | `b9c7e39c65db3456e2ba527e2e5008e73d21141db992cc9a95cfbc2fb4dc326f` |
| `experiments/paper_expansion_20260919/collect_missing.py` | `b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5` |
| `experiments/paper_expansion_20260919/fit_cross.py` | `14d87939e4aef9e366de0a17d60fa1f4a4f1a836e44780fb7205c481b4671881` |
| `experiments/paper_expansion_20260919/cross_data.py` | `bbf190941848e8ac7ed75ce3548947750925681077ea5148d2ccdfdf9d412148` |
| `experiments/paper_expansion_20260919/common.py` | `65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20` |
| `experiments/paper_expansion_20260919/evaluate.py` | `ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f` |
| `experiments/dflash_mse25_20260914/sampling.py` | `49f079cb1393bc498e52ef415faefc46dd29f3e778221a2c82bf897c6ff6d049` |
| `experiments/dflash_mse50_20260914/sampling.py` | `33bebd6328c96a94af79337b5657a51004f6fff2150538b705c3279dfa48941b` |
| `experiments/dflash_phase2_20260913/common.py` | `1f9e3d858df9aca82e170d87bf0d44b867d6d359d6fb63c8c0cf3dce7b56f719` |
| `experiments/dflash_phase2_20260913/interfaces.py` | `92a297ad646f2e9ab76d17032229787ae2a6970c66b2a01b67ac841f29d54e4e` |
| `experiments/dflash_phase2_20260913/runtime.py` | `e2b769be77ec424d8ab6fd0302420193c54e91168b7a973247e05aca8acef4f4` |
| `experiments/dflash_phase2_20260913/assets.py` | `6693d0aaccf826ac1aade1d33aaba469e7f28d41dadcb9b6effcc5d6649f56a5` |
| `experiments/dflash_phase2_20260913/configs/T4.json` | `b590bea58a9a282e4c3584918c7f6d26537d50a82eaa2acd3c4e03f48ee84509` |
| `experiments/dflash_phase2_20260913/t4/generation.py` (T4 bridge) | `1d636fa9b0d992c3c10e57e56d2c683cb4266e439263b9c311d47653e911b366` |
| `experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py` | `284bd83b35bc192645111e6eabe3aeb6ef2ee5debf26fe297d973f36e80d0941` |
| `experiments/dflash_transformers_20260912/upstream/dflash/model.py` | `f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e` |
| `experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py` | `d19d3c1688768e13783150ce23178fcf2ed4c94d9ad7960e96f50c99d8a9d48f` |
| `experiments/dflash_phase2_20260913/data/workloads/llama/{math,gsm,code,chat}_confirmation.json` | `b78434c0…`, `e8ccb790…`, `1877f44d…`, `5fc799f7…` |
| `experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json` | `668f0c198cc56a7e2f0ab5515a3e867098b53a41353ab60ab78b24473c4adb73` |
| `rebuttal/runs/e3_t4_mixed_20261107/matched/data/frozen/{codealpaca,chat}_{confirmation,warmup}.json` (byte-identical copies of the `dflash_matched_domain_20260922/data/frozen` originals) | `b296114c…`, `3d59b5f1…`, `cd06fc1f…`, `241a3420…` |

The first ten T2/T4 package files were verified read-only to be byte-identical to the copies that produced the paper's
T4 data (`~/rebuttal_backup_20261006/node09/…/dflash_matched_domain_t2_t4_20260923/*.py`). The eval/warmup hashes,
alignment, bridge and upstream hashes equal the values recorded in the paper's T4 contracts. Local-only pins (selection
step, paper reference, related harnesses, the original matched prompt files) are in `data/pins.json["local_only"]` (24 files).

**Package files** (all new; thin wrappers rebind only the names listed in each docstring):

| File | Role |
|---|---|
| `common_e3.py` | constants, pins, policy/Slurm guards, release checks, selection loaders (no side effects on import) |
| `prepare_selection.py` | selection + decontamination (CPU, already run) |
| `paper_reference.py` | frozen paper T4 cells (CPU, already run) → `data/paper_reference.json` |
| `pin_sources.py` | → `data/pins.json` (already run) |
| `e3_node_check.py` | A0 CPU readiness check on node08 (pins, bundle files, staged tokenizer/config hashes, library versions, prompt re-rendering, disk) |
| `e3_collect.py` | A1/A2/A5 wrapper of `run_pair_collection.py` (rebinds `HERE`, `BASE`, `released_rows`, `LLAMA_DATE`, `artifact_paths`; full capture also `aligned_blocks`→memo and `prepare`→final selection) |
| `e3_align.py` | A3/A4 CPU alignment memo (unchanged `init`/`work`; package-local sharding/preflight because the original `main()` hard-codes 16,384 rows and two domains) |
| `audit_collection_preflight.py` | A1 machine audit (calls the unchanged `audit_preflight.audit_domain` + E3 contract checks) |
| `audit_alignment.py` | A3/A4 machine audit: coverage, exact recomputation, eligibility, final selection |
| `audit_collection_full.py` | A5 machine audit: counts, fingerprints, shapes, positions of **every** record recomputed from the memo, finiteness on 32/domain, decoded samples |
| `build_manifest.py` | B manifest (format of `build_fit_manifest.py`; rank order as T1 mixed) |
| `e3_fit.py` | B wrapper of `fit_cross.py` (`HERE`, `execution_guard`, `source_hashes`) |
| `audit_fit.py` | B machine audit (manifest, 48 feature pairs, losses, maps, frozen fusion, CPU re-fold, export.json) |
| `e3_eval.py` | C wrapper of the canonical evaluator (`HERE`, `execution_guard`, `source_hashes`) |
| `e3_eval_matched.py` | C wrapper of the T2/T4 matched harness (`HERE`/`BASE` → `matched/` with the verified prompt copies, `checkpoint`, `guard`) |
| `audit_eval_preflights.py` | C1 audit + staged evaluation releases (E2a pattern) |
| `verify_contracts.py` | C1 field-by-field diff of every E3 contract against the paper's T4 contracts |
| `aggregate.py` | C2 metrics + comparison table |
| `release.py` | every manual release receipt (never overwrites) |
| `make_jobs.py` | renders `jobs/*.sbatch` (103), `submit_*.sh` (9 stages), `plan.json`, `schedule.json` |
| `tests/cpu_smoke.py` | local CPU tests (§8) |

## 4. Deviations from the paper's recipe: none. Design decisions (all forced by the request or the data)

1. **Per-domain prompt date.** Each domain is rendered exactly as in the paper's T4 single-domain fit on that pool
   (math: template default, code/chat: 22 Sep 2026), so every E3 training prompt is token-identical to a prompt of a
   paper T4 fit. This is implemented by rebinding the `LLAMA_DATE` constant per domain; `run_pair_collection.prepare`
   re-renders and refuses any mismatch on the node.
2. **Rollouts regenerated, not reused.** All T4 rollouts/features on node scratch were purged. Greedy vLLM generation
   with identical settings is expected to reproduce the paper's rollouts closely but not byte-for-byte (batch
   composition differs). This is the same recipe, not a change.
3. **16 reserve rows per domain + the ineligibility rule (§2.3)** — the paper's T4 Chat repair, fixed in advance and
   drawn from the same pool and ranking instead of a separate reserve cohort.
4. **Alignment-memo orchestration is package-local** (sharding, 4-record preflight, per-record error capture); the
   computation and memo format are the paper's files unchanged.
5. **Fresh native passes** (§2.5) and **no Spec-Bench** (§2.7).
6. **One fit**, not three: the request is for one mixed fit at the same data.

## 5. Budget (from recorded costs) — expected 15.5 GPU-h, wall-time caps 77 GPU-h; CPU alignment ≈ 21 core-h (no GPU)

| Stage | Jobs | Expected GPU-h | Cap GPU-h | Basis (Turing `sacct`, paper records) |
|---|---|---:|---:|---|
| A1 preflight | 1 CPU + 6 GPU + 1 CPU | 0.5 | 3.0 | T4 matched preflights 2 min generate + 1 min capture (36603–36606) + contract hashing of 24 GB weights |
| A2 generation | 6 GPU (3 waves + 3 resume waves) | 4.4 | 24.0 | 1.26 s/rollout NuminaMath-Llama (27,709 in 9.6 h: 35975/36099/36115; 25% hit the 4,096 cap), 0.47 CodeAlpaca (16,384 in 2:09, 36616), 0.77 chat (3:30, 36619) × 5,478 |
| A3+A4 alignment | 6 + 27 CPU (2 cores, no GPU) | 0 | 0 | math 10.5 worker-s/rollout (36072–36126) → 8 shards ≈ 1 h; CodeAlpaca 8×7.5 min/16,384 (36629–36636); chat 8×25 min/16,384 (36661–36684) |
| A5 capture | 3 GPU + 1 CPU | 1.3 | 12.0 | cached capture 0.32 s/record math (27,709 in 2:30, 36146), 0.11 CodeAlpaca (36640), 0.17 chat (36718) |
| B1 fit preflight | 1 × 2 GPU + CPU | 0.13 | 1.0 | 12 s (36740/36741) |
| B2 fit | 1 × 2 GPU + CPU | 0.5 | 4.0 | T4 NuminaMath fits 19 min (36157/36158), T4 matched 6.6/8.4 min (36747/36748); `ICLR_v2/audit/fit_times.json` cross mean 18 min / 0.60 GPU-h |
| C1 eval preflights | 12 GPU | 0.8 | 6.0 | ≈1 min each + load (E2a 58322–58351) |
| C2 full evaluation | 36 GPU | 7.85 | 27.0 | paper per-pass generation seconds (`expansion_results.md`, T4 math 643/566 s, GSM 296/210, LCB 619/397, chat 1,113/556, matched chat 845/551, CodeAlpaca 429/306 mapped/native) + 3 min load/warmup; NuminaMath-fit speeds used as the slow bound |
| **Total** | 103 jobs | **15.5** | 77.0 | `plan.md` reserved 20 GPU-h |

Critical path ≈ 7 h of compute (A2 math 2.2 h, A4 math 1 h, A5 math 0.7 h, B2 0.3 h, C2 2 h with 4 lanes) plus eight
manual reviews. Peak GPUs: 3 (A1/A2/A5), 2 (B), ≤4 lanes (C). New node-scratch use ≈ 235 GB (features: math ≈ 1.9 M
positions, CodeAlpaca ≈ 0.6 M, chat ≈ 1.0 M, × 66,560 bytes; from the paper's T4 closed-form position counts), checked
≥ 400 GiB free by A0.

## 6. Code bundle — what `rebuttal/runs/node_stage_20261106/build_code_bundle.py` must contain (not edited here)

| `TREES` entry E3 needs | State of the builder at 2026-11-07 01:45 (sha `de10bc27…`) |
|---|---|
| `('experiments/dflash_mse25_20260914', 1, {'.py'})` — canonical 25% sampler (capture, audits) | present (added 01:40 by the E2b preparation) |
| `('experiments/dflash_mse50_20260914', 1, {'.py'})` — historical half sampler loaded by mse25 | present (added 01:40 by the E2b preparation) |
| everything else: T2/T4 package `*.py`, `paper_expansion_20260919/*.py`, `dflash_phase2_20260913` configs/workloads/t4/upstream, upstream DFlash, SpecForge | present since the E2a build |

**No `TREES` edit is needed for E3** as long as the two mse lines stay (if an older builder is used, add exactly those
two lines). Build with `--package rebuttal/runs/e3_t4_mixed_20261107` **together with every other package still in use**
(currently `e2b_t2_refit_20261107` and the L1 package are being prepared), because all rebuttal jobs extract the same
`~/spec_decode/rebuttal/code_bundle.tar`. The matched prompts travel inside this package (`matched/data/frozen/`, see
§2.5 note ¹), and the frozen selection (`data/frozen/*.json`, 61 MB) is a package file (no size filter applies to
packages). Verified by `tests/cpu_smoke.py` T1 with the builder as it stands: all 35 pinned node files are bundle members
and the builder's own import check passes (incl. `e3_eval.py`, `e3_eval_matched.py`). The package's `sources/`
(tokenizer copy, paper-reference copies, test mirror) is excluded by the builder.

## 7. Runbook (each step: user authorization → flag → rebuild bundle → copy → submit; nothing auto-advances)

Conventions: copy this package's `jobs/` and `submit_*.sh` (e.g. from the bundle) to a directory on the Turing login
node such as `~/spec_decode/rebuttal/e3/` and run the submit scripts there (they record job IDs in
`submitted_<stage>.txt`; `CHAIN=1` reads them); every job extracts `~/spec_decode/rebuttal/code_bundle.tar` on node08
itself. Logs and audit copies
land in `~/spec_decode/rebuttal/logs/e3/`; fetch them into this package's `sources/node_fetch/` (never shipped) and
write receipts locally with `release.py` (always `--auditor`, `--note` describing what was inspected, and
`--confirm-zero-unresolved-disagreements`).

| # | Local step | Flag(s) to set | Submit | Gate (machine audit → manual review → receipt) |
|---|---|---|---|---|
| 0 | `release.py --stage selection` after reviewing `data/decontamination_report.json` and `data/selection.json` | – | – | `validation/selection_release.json` |
| 1 | rebuild bundle (§6), copy | `collection_preflight_authorized` | `submit_a1_preflight.sh` (A0 node check → 3×generate pf → 3×capture pf → audit) | `node_check.json` and `collection_preflight_audit.json` pass; review 18 decoded rollouts, date headers, contracts → `release.py --stage collection` (writes `run_pair_collection`'s own release per domain) |
| 2 | rebuild, copy | `generation_authorized` (+ optionally `alignment_preflight_authorized`) | `submit_a2_generate.sh`; optionally then `CHAIN=1 ./submit_a3_align_preflight.sh` | wave-2 logs say `GENERATION_ALREADY_COMPLETE`; `generation_summary.json` 5,478/5,477/5,477 |
| 3 | (if not chained) rebuild, copy | `alignment_preflight_authorized` | `submit_a3_align_preflight.sh` | `T4_<d>_alignment_preflight_audit.json` ×3 → `release.py --stage alignment_preflight --domain d` ×3 |
| 4 | rebuild, copy | `alignment_authorized` | `submit_a4_align_full.sh` (24 CPU shards → 3 audits) | `T4_<d>_alignment_full_audit.json`: 0 missing, 4/4 exact recomputations, eligibility, replaced/reserve lists; review ineligible decoded outputs → `release.py --stage alignment_full --domain d` ×3 |
| 5 | rebuild, copy | `capture_authorized` | `submit_a5_capture.sh` | `collection_full_audit.json`: every record's positions recomputed, 32 finiteness checks/domain, 12 decoded samples/domain → `release.py --stage collection_full` |
| 6 | rebuild, copy | `fit_preflight_authorized` | `submit_b1_fit_preflight.sh` | `fit_preflight_audit.json` → `release.py --stage fit` (fit_cross's own gate) |
| 7 | rebuild, copy | `fit_authorized` | `submit_b2_fit.sh` | `fit_full_audit.json` (losses, maps, fusion, CPU re-fold, export.json) → `release.py --stage export` |
| 8 | rebuild, copy | `evaluation_preflight_authorized` | `submit_c1_eval_preflight.sh` (12 jobs, 4 lanes) | rsync `preflight_eval/` + `matched/preflight_evaluations/` to `sources/node_fetch/e3/`; `verify_contracts.py sources/node_fetch/e3` must print `CONTRACTS IDENTICAL…`; `audit_eval_preflights.py sources/node_fetch/e3 --auditor … --note …` stages 28 releases |
| 9 | rebuild, copy | `evaluation_authorized` | `submit_c2_eval_full.sh` (36 jobs, 4 lanes, ≈2 h) | rsync `evaluations/` + `matched/evaluations/`; `aggregate.py sources/node_fetch/e3` → `results/` |

Stop rules: any failed machine audit, any contract difference other than checkpoint/timing pass, a reserve pool
exhausted, or a version/pin mismatch stops the package; nothing is patched in place. A job that fails for an
infrastructure reason is resubmitted unchanged (all stages are resumable) and recorded.

## 8. What was verified (local CPU, Turing read-only)

* `prepare_selection.py`, `paper_reference.py`, `pin_sources.py` ran locally; outputs above.
* `tests/cpu_smoke.py` (results in `validation_local/cpu_smoke_result.json`) on a mirror built from the exact bundle
  member list (the builder as it stands): every pinned node file is a member, bundle import closure OK; `release.py --stage selection`;
  `run_pair_collection.prepare()` through the E3 rebinding for all three domains (all 16,432 stored prompts re-render
  with the per-domain date, header dates, contract fields, original collector path, preflight caps, preflight key =
  full key); CodeAlpaca end to end on synthetic rollouts with the real tokenizers and real canonical alignment
  (`e3_align` preflight → audit → release → 2 shards → full audit with 4 exact recomputations → rule-checked release;
  three injected 1-token rollouts replaced by the first three reserves; the cached-capture binding returns exactly the
  final selection and the memo equals a fresh `aligned_blocks`); `build_manifest.py` (16,384 items, 5,462/5,461/5,461,
  rank order); evaluation wrappers' guards and rebinding; `verify_contracts.py` on contracts derived from the paper's
  own T4 contracts (identical except allowed fields; a changed cap is flagged); `audit_eval_preflights.py` (12 cells, 28
  releases staged); `aggregate.py` on the paper's own T4 runs reproduces the paper's matched-Chat 0.6635; all sbatch
  and submit scripts pass `bash -n`.
* Turing (read-only): staged T4 model hashes equal those in the paper's T4 collection contract; T2/T4 package scripts
  identical to the backup copies that ran; historical wall times via `sacct`; node08 idle, 64 CPUs, 4 L40S;
  `u22` MaxMemPerCPU 8000M (hence ≤15G for 2-CPU jobs).

## 9. Open risks

* **Bundle**: the shared builder must keep its mse25/mse50 `TREES` entries and the bundle must be built with every
  active package (it is being edited concurrently by other packages); otherwise A1 fails closed (`verify_pins`/A0).
* **Ineligible rollouts** beyond 16 in one domain would stop the package (1 case in the paper's 76,861 T4 rollouts).
* **Generation time**: NuminaMath-Llama rollouts are long (≈25% hit 4,096). Math generation ≈ 2 h fits one 240-min
  wave; wave 2 resumes if needed.
* **Timing comparability**: E3 natives are fresh on node08; paper cells used node09 (Sept). The primary ratio uses
  same-campaign natives; the paper-native ratio is reported as a secondary check of drift.
* **Global 4-GPU cap**: E2b and L1 are being prepared for the same node in parallel. E3 stages A1/A2/A5 hold 3 GPUs,
  B 2, C up to `--lanes` (default 4; re-render with `make_jobs.py --lanes N` to fit what the other packages leave).
  This package did not touch `turing_budget.json`; the 15.5 GPU-h (cap 77) should be reserved there before launch.
* **Single fit**: no across-fit SD for E3 (paper SDs for these cells are ≤ 0.006).
* **Concurrency**: three 16-CPU jobs fill node08's CPUs; a fourth GPU job in a lane waits. Co-scheduled jobs share
  the node's CPUs/PCIe and can perturb timings; mapped and native passes of every cell are spread over the same lanes
  and period (as in the paper and E2a, up to 4 concurrent jobs), so such drift affects both sides of ×native.
* **Not verified on GPU**: vLLM generation, capture, fit and evaluation themselves (they are the paper's unchanged
  code); their first execution is the bounded preflight of each stage.

## 10. Layout on the node

`/tmp/yashas.kotre/spec_decode/rebuttal/runs/e3_t4_mixed_20261107/`: `preflight_pair_collection/T4/<d>/<key>/`,
`pair_collection/T4/<d>/<key>/{contract.json,rollouts/,alignment_cache/,features/,…}`, `runtime_cache/`,
`node_reports/`, `manifests/`, `preflight/` and `fits/T4_subsetmixed_20261107_fivew/`, `preflight_eval/`,
`evaluations/`, `matched/{preflight_evaluations,evaluations}/`. Releases and the matched prompt copies come from the
bundle (`validation/`, `matched/validation/`, `matched/data/frozen/`). Export used by stage C:
`rebuttal/runs/e3_t4_mixed_20261107/fits/T4_subsetmixed_20261107_fivew/export/overrides.safetensors`.

### Amendment (2026-11-07, operational, no effect on any reported quantity)
node08 allocates 18 CPUs per 16-CPU request, so only three 16-CPU jobs fit at once (64 CPUs). To use the fourth GPU, the
pending chat generation jobs (Slurm 58517 w1, 58518 w2) and their dependent chat alignment-preflight jobs (58523, 58524) were
cancelled before they started and resubmitted from copies `jobs/a2_chat_generate_{w1,w2}_cpu8.sbatch` with 8 CPUs and 72G host
memory (u22 enforces >= 1 CPU per 8 GB requested; 72G -> 9-10 CPUs), as 58536/58537, with 58538/58539 re-chained identically.
Generation is not timed and vLLM's greedy outputs do not depend on the number of tokenizer CPU threads; contracts, settings
and code are unchanged. Timing-relevant evaluation jobs keep the paper's CPU allocations.

### Amendment: Spec-Bench stage (user request 2026-11-07)
On 2026-11-07 the user explicitly asked for Spec-Bench, a mixed-domain benchmark, to be added to E3. This supersedes
the "not run" note in §2.7 for that purpose only. Everything for that stage lives in the new subfolder
[`specbench/`](specbench/README.md). It has its own pre-registration, its own `execution_policy.json` (all flags
false), wrapper, cohort, jobs, audit, contract diff and aggregation. Its design is the paper's T1 Spec-Bench package
(`experiments/specbench_t1_20260925`, Table 5) transposed to `--pair T4`: the same 480 questions and shards, the
canonical evaluator unchanged, prompts rendered with the canonical T4 Llama convention, and the T4 tokenizer bridge for
mapped arms. The arms are AR, native, `mapped_mixed` (this package's fit export), the T4 NuminaMath subset 43/44 fits
and the T4 Chat fits (seeds 20260922/23/24). The stage reads exactly two things from this package: the fit export at
`fits/T4_subsetmixed_20261107_fivew/export/overrides.safetensors`, and its sha256 from `validation/export_release.json`
(bound with `specbench/make_jobs.py --bind-mixed`). No other E3 file, job, flag, data or result is changed by the
stage. The shared bundle built with `--package rebuttal/runs/e3_t4_mixed_20261107` ships the subfolder automatically.
Budget: expected ≈ 10.4 GPU-h (Slurm-limit cap 31.7), separate from §5.
