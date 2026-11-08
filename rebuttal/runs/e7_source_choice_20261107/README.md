# E7: choosing the source drafter — two drafters adapted to Llama-3.2-3B, and an early proxy. Pre-registered 2026-11-07, prepared and not launched

Plan item **E7** ([`../../plan.md`](../../plan.md) §3.6). Nothing has been submitted. Turing was **not** contacted while this
package was prepared (VPN off); every node-side fact still to confirm is in §9 *Pending Turing checks*. Every flag in
[`execution_policy.json`](execution_policy.json) is `false`. The design below was fixed before any E7 output existed;
after the first submission nothing in §2 may change except through a dated amendment at the end.

| Reviewer × point | Question | What E7 measures |
|---|---|---|
| **1TGT W3**: "When several drafters are available, what should guide the choice for a new target? Is a drafter trained for the same model family a reasonable default, or does selecting a suitable drafter require adapting and evaluating each candidate?" | Does a cheap proxy computed early in adaptation rank candidate source drafters like their final throughput? Is the same-family drafter the better default here? | Two source drafters adapted to the **same** target with the **same** pipeline, data and recipe; early proxies (context error and loss after 512 of 6,144 updates) locked before evaluation; final mapped throughput and acceptance on the paper's four Llama workloads |

## 1. Candidates and what is reused

| Pair | Target | Source drafter (frozen) | Source model (features, E/H facade) | Tokenizers | Maps | Paper status |
|---|---|---|---|---|---|---|
| **T3** | Llama-3.2-3B-Instruct (`unsloth`, rev `006f5dcd…`, layers 1/7/13/19/25) | z-lab LLaMA3.1-8B-Instruct DFlash (UltraChat, `738b1223…`) | Llama-3.1-8B-Instruct, layers 1/8/15/22/29 | identical ids | 5 × 4096×3072 (62.9 M) | paper Table "llama-transfer": mapped/AR 2.35/2.18/1.88/1.61 (MATH/GSM8K/Code/Chat), τ 4.78/4.16/3.44/2.97, final fit loss 0.4211 |
| **T5** (new) | same | z-lab Qwen3-4B DFlash (`b74e3a32…`) | Qwen3-4B, layers 1/9/17/25/33 | Qwen → Llama: the paper's T4 bridge (shared-text-prefix alignment for capture, `t4/generation.py:cross_generate` for decoding) | 5 × 2560×3072 (39.3 M) | — |

`data/configs/T5.json` is assembled field by field from the paper's own configs: every target field from `configs/T3.json`,
every source/bridge field from `configs/T4.json` (`T5_provenance.json`; `verify_contracts.py` S3).

**Pipeline (the paper's canonical cross-model pipeline, unchanged; E3 is the template):**
- rollouts: `dflash_matched_domain_t2_t4_20260923/run_pair_collection.py:generate`;
- capture: `paper_expansion_20260919/collect_missing.py:capture`;
- T5 alignment memo: `t4_alignment_cache.py` + `build_t4_alignment_cache.work`;
- fit: `paper_expansion_20260919/fit_cross.py` (+ `cross_data.py`, Phase-2 `interfaces.py`);
- evaluation: `paper_expansion_20260919/evaluate.py`.

The paper keys its bridge on the literal pair name `'T4'`, so `paper_bridge.py` compiles `evaluate.py` and
`collect_missing.py` with exactly one AST transformation: `pair == 'T4'` becomes `pair in ('T4','T5')`, and `T3`/`T5` are added
to the `--pair`/`--scope` choices. The inverse transformation reproduces the original AST (`verify_contracts.py` S2).
The paper's T1/T2/T4 behaviour is therefore unchanged (`test_cpu.py` T2). Outside that, only module-level names are rebound
(`HERE`, `BASE`, `execution_guard`, `source_hashes`, `read` → `configs/T5.json`), as in E2a/E3.

## 2. Pre-registered design

### 2.1 Data (identical for both candidates)
- Prompts: the 16,384 NuminaMath prompts of `dflash_phase2_remaining_20260915/prompts.json` (`042af5b3…`), in their original order. These are exactly the paper's T3 fit prompts (and the T1/T4 NuminaMath fit prompts). Copy: `data/frozen/math_train.json`.
- Rendering: the paper's T3 generator (`rollout_vllm/runner_t3.py`: Llama template, `enable_thinking=False`, `date_string='11 Sep 2026'`).
- **One** set of Llama-3.2-3B rollouts, shared by both pairs. The target, prompts and decoding do not depend on the source drafter. Settings: vLLM 0.28 BF16 greedy, seed 42, TP1, 128 sequences, 8,192 batched tokens and context, prefix cache off, cap 4,096, EOS from the generation config. `e7_collect.prepare` = `run_pair_collection.prepare` except for the T3 rendering (`test_cpu.py` T3 proves that the contracts are identical up to the recorded `e7_rendering`).
- Capture per pair, each with its paper rule over the same rollouts (Transformers BF16 SDPA teacher forcing):
  - T3: 25% of prompt/response positions, identical vocabularies asserted;
  - T5: 25% of the eligible aligned endpoints from the memoised alignment.

### 2.2 Fit (canonical, both pairs)
fit_cross recipe = the paper's T3 fit recipe (`dflash_phase2_remaining_20260915/fit.py`: same Interface/Reconstruction,
order, batching, schedule):
- five Xavier maps (seed 42) before the frozen source fusion;
- loss: normalized per-stream feature MSE + normalized fused-context MSE;
- 16,384 examples × 3 epochs = 6,144 updates; AdamW 1e-3, 5% warmup + cosine, clip 1; global batch 8 on 2 GPUs;
- final checkpoint, folded BF16 export.

The manifests list the records in the same order for both pairs, so both fits see the same record at the same update.

### 2.3 Stop rule for unusable rollouts (fixed now)
The canonical capture requires ≥2 response tokens and, for T5, ≥1 aligned prompt and ≥1 aligned response endpoint. The paper's
original T4 fit on these prompts had 16,384/16,384 eligible. If any record is ineligible (audited at G2/G4), the package stops before any capture output exists. The replacement source is then fixed in a dated amendment and applied to **both** pairs.

### 2.4 Proxies and the locked prediction
- **P1 (primary): context error after 512 updates** (8.3% of the fit). This is the normalized fused-context error of the step-512 maps, the paper's context-error measure (the context term of `Reconstruction.forward`, aggregated as in `diagnose.py`).
  - Probe: the first 256 manifest records **not** presented in updates 1–512, determined from fit_cross's seed-42 epoch-0 order. The probe is identical for both pairs.
  - The step-512 maps are copied from the paper's own `resume.pt` (saved every 128 updates) by `snapshot_watch.py`, which runs read-only beside the fit.
- **P2 (secondary): short-fit loss.** Mean logged training objective at updates 420, 430, …, 510.
- Reported but not decisive: P1 at update 256, the per-stream feature error, the final objective and the final errors on the probe.
- **Prediction:** the pair with the lower P1 will have the higher final throughput and acceptance. `release.py --stage proxy` writes it to `validation/proxy_release.json` **before any evaluation output exists**. `e7_eval.py` refuses full mapped runs without this file.
- **Cost of the proxy** relative to a full adaptation: 512/6,144 updates, and 4,352/16,384 captured records (the 4,096 records presented by update 512 plus the 256 probe records); no evaluation.

### 2.5 Outcome, decision rule and interpretation (fixed now)
**Outcome measurement.**
- Harness: mapped generation with each pair's export, using the canonical evaluator.
- Prompts: the paper's Llama workloads `workloads/llama/{math,gsm,code,chat}_confirmation.json`, 128 prompts each (the same files as the paper's T3/T4 cells).
- Decoding: cap 2,048, greedy, seed 0, BF16 SDPA, CUDA-synchronized timer; warmup `llama/warmup.json` for both pairs.
- One timing pass, as in the paper's T3 cells.
- Metrics: the paper's `aggregate.metrics` (mean request TPS, pooled τ).

**Decision rule.**
- **Per workload:** `r_w = TPS_T3 / TPS_T5`; `|r_w − 1| ≤ 3%` → tie (O2 adds passes 1–2 for both pairs on tied workloads, decided before any other text is written).
- **Overall:** harmonic mean of TPS over the four workloads.

| Verdict | Condition |
|---|---|
| **CONFIRMED** | the predicted pair has the higher HM TPS by more than 3% and wins or ties ≥ 3 of the 4 workloads |
| **REFUTED** | the other pair has the higher HM TPS by more than 3% |
| **INCONCLUSIVE** | otherwise |

The same rule is applied to acceptance (mean τ). The proxy targets acceptance, while throughput also includes drafter cost (an 8B-class Llama drafter vs a 4B-class Qwen drafter plus the CPU tokenizer bridge).

**H0, the same-family default:** T3 has the higher HM TPS. It is reported either way.

**Pre-written interpretation.**

| Outcome | Interpretation |
|---|---|
| P1 confirmed on τ **and** TPS | A short 512-update fit (≈8% of the fit and ≈27% of the capture) is enough to rank candidates; adapt only the winner. |
| P1 confirmed on τ, not on TPS | The proxy ranks acceptance; drafter cost must be added (e.g. one native/AR timing per candidate); give the practical rule with both terms. |
| P1 refuted | Report it as found; recommend the same-family default (if H0 holds) and full adaptation of the shortlisted candidates. |

### 2.6 Replication column
The E7 T3 refit is shown next to the paper's T3 cells (`data/reference/paper_t3.json`). Those cells were produced by a different but equivalent harness and fit: the same recipe, the paper's 4,096 reused + 12,288 regenerated rollouts, and `standalone.py` for evaluation. It is a consistency check, not part of the decision.

## 3. Reused code (unchanged; sha256 in `common_e7.PINS`, verified by every job)
| File | sha256 |
|---|---|
| `experiments/paper_expansion_20260919/{collect_missing,fit_cross,cross_data,evaluate,common}.py` | `b4284de4…`, `14d87939…`, `bbf19094…`, `ddc05c57…`, `65187d9d…` |
| `experiments/dflash_matched_domain_t2_t4_20260923/{run_pair_collection,t4_alignment_cache,build_t4_alignment_cache}.py` | `597ef943…`, `b00f1760…`, `4bfffd11…` |
| `experiments/dflash_phase2_20260913/{interfaces,common,runtime,assets}.py`, `configs/T3.json`, `configs/T4.json` | `92a297ad…`, `1f9e3d85…`, `e2b769be…`, `6693d0aa…`, `2e719bff…`, `b590bea5…` |
| `…/t4/generation.py` (bridge), `…/t4/upstream/…/cross/{alignment,bridge}.py` | `1d636fa9…`, `284bd83b…`, `890d3bfb…` |
| `experiments/dflash_mse25_20260914/sampling.py`, `…/dflash_mse50_20260914/sampling.py`, upstream `dflash/model.py` | `49f079cb…`, `33bebd63…`, `f55b7fe0…` |
| `…/data/workloads/llama/{math,gsm,code,chat}_confirmation.json`, `warmup.json` | `b78434c0…`, `e8ccb790…`, `1877f44d…`, `5fc799f7…`, `0aaa7564…` |

## 4. Deviations from the paper's T3 run (none in the recipe)
| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | T3 is refit and evaluated with the canonical paper_expansion pipeline (paper T3: `dflash_phase2_remaining_20260915` data/fit/standalone) | Like-for-like with T5, which needs the bridge (canonical evaluator) | Same recipe; replication column §2.6 |
| D2 | All 16,384 rollouts regenerated with `run_pair_collection.generate` (paper: 4,096 reused + 12,288 by `runner_t3.py`, same vLLM settings except explicit TP1/tokenizer/`generation_config='vllm'`) | Scratch purge; one contract for both pairs | Same prompts and rendering; greedy outputs expected to match closely, not bit-for-bit |
| D3 | T5 uses the T3 warmup file (`llama/warmup.json`, first 2 rows), the paper's T4 used `math_warmup.json` | Same warmup for both candidates | Untimed |
| D4 | One fit and one timing pass per pair | Budget; paper T3 convention | Tie band + O2 |
| D5 | No native or unadapted control | No Llama-3.2-3B DFlash drafter exists (paper: "Native T3 is unavailable"); widths differ | Mapped vs mapped; AR optional (O1) |

## 5. Stages and gates (each: flag → rebuild bundle → submit → machine audit → manual review → `release.py`)
| Gate | Stage (`make_jobs.py --stage`) | Audit (`audit_e7.py --stage`) → receipt |
|---|---|---|
| G0 | `stage` (only if P-E7-1 fails): `stage_llama3b.py` | receipt hashes vs T3 pins; tokenizer hashes vs the paper's T3 records |
| G1 | `a1`: generate preflight (6 prompts, caps 1…4,096) → capture preflight T3, T5 | `collection_preflight` (+ decoded samples `node_reports/generate/preflight_decoded.json`) → `pair_collection_T3_math_<key>_release.json` |
| G2 | `a2`: generate 16,384 (+ resumable wave) | `generation` |
| G3 | `a3`: T5 alignment preflight (4 records) | `alignment_preflight` → `T5_alignment_preflight_release.json` |
| G4 | `a4`: T5 alignment, 16 CPU shards | `alignment_full` (coverage, zero errors) → `T5_alignment_full_release.json` |
| G5 | `a5`: capture T3, capture T5 | `capture_T3`, `capture_T5` → `capture_<pair>_release.json` |
| G6 | `b1`: manifests + 2-update fit preflights + watcher; proxy preflight (CPU) | `fit_preflight` → fit_cross gates `<pair>_subsete7_20261107_fivew_release.json` |
| G7 | `b2`: full fits (2 × 2 GPUs) + watchers | `fit_T3`, `fit_T5` (loss, export, snapshots 256/512) → `export_<pair>_release.json` |
| G8 | `p`: `e7_proxy.py` (CPU) | `proxy` → **`proxy_release.json` (prediction locked)** |
| G9 | `c1`: 6 evaluator preflights (T5 × 4, T3 × math/chat) | `eval_preflight` + `verify_contracts.py <copy>` → 28 `eval_<key>_release.json` (pass 0, O2 passes, O1 AR) |
| G10 | `c2`: 8 full evaluations | `eval` → `aggregate.py <copy>` → `results.md`, `results.json` (decision) |
| O1/O2 | `o1` AR × 4; `o2 --tasks <tied>` passes 1–2 | only with their flags |

Rebuild and copy the bundle after every receipt (`build_code_bundle.py --package rebuttal/runs/e7_source_choice_20261107`
→ `~/spec_decode/rebuttal/e7_code_bundle.tar`); copy `jobs/` to `~/spec_decode/rebuttal/e7/`. **Fetching** (read-only):
`rsync -a --exclude 'features/' --exclude 'alignment_cache/' --exclude 'runtime_cache/' --exclude 'resume.pt' --exclude 'proxy_snapshots/*/step*.pt' turing:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/e7_source_choice_20261107/ <copy>/`
(for G1 include `preflight_pair_collection/**/features/`). After G10: update `plan.md` §9, `tracker.md`, `directory_structure.md`, `experiment_logs/` (not done here).

## 6. GPU-hours (estimates from recorded costs) — core ≈ 9.0 GPU-h; Slurm-limit envelope 33 GPU-h; CPU ≈ 50 core-h
| Stage | Jobs | Expected GPU-h | Limit envelope | Basis |
|---|---:|---:|---:|---|
| a1 preflight | 3 | 0.27 | 1.50 | E3 A1 (2 min generate + 1 min capture per domain) |
| a2 generation | 2 | 2.80 | 12.0 | 0.6 s/rollout assumed for Llama-3.2-3B (E3 measured 1.26 s for Llama-3.1-8B on these prompts); **P-E7-4 refines** |
| a3/a4 alignment (CPU) | 17 | 0 | – | E3/T2T4: 10.5 worker-s per NuminaMath rollout → 16 shards × 2 cores ≈ 1.5 h |
| a5 capture | 2 | 2.73 | 7.0 | E3 cached capture 0.32 s/record (8B+4B); T3 (3B+8B) 0.34, T5 (3B+4B) 0.26 |
| b1 fit preflight | 2 (+1 CPU) | 0.20 | 2.0 | E3 B1 12 s + load |
| b2 fits | 2 × 2 GPUs | 1.40 | 4.0 | paper T3 fit 1,235 s (0.69 GPU-h); T5 smaller maps |
| p proxy (CPU) | 1 | 0 | – | ≈ 10 TFLOP per checkpoint on 2 threads |
| c1 eval preflights | 6 | 0.30 | 2.0 | ≈ 3 min each |
| c2 evaluations | 8 | 1.31 | 3.8 | T3: paper standalone 363.6/169.6/379.4/594.9 s; T5: 0.75 × paper T4 mapped passes 643/296/619/1,113 s; + 2.5 min load |
| **Core** | | **9.01** | 32.3 | |
| O1 AR (4) / O2 passes (≤ 16) | | 1.02 / ≤ 2.61 | 2.75 / 7.67 | optional |

The largest uncertainties are the 3B generation and capture rates. Both come from the paper's own jobs once `sacct` is available (P-E7-4).
b2 holds 4 GPUs when both fits run at once (`make_jobs.py --lanes 2` serialises them).

## 7. Risks
1. **T5 is new.** Its config is assembled from T3/T4, and `evaluate.py` has never run with `--pair T3` (the paper ran T3 with `standalone.py`). The bounded preflights (G1, G6, G9) and the contract diff against the paper's T4 contracts (`verify_contracts.py`: everything identical except pair-specific fields) gate it.
2. **Llama-3.2-3B staging** (P-E7-1): the node09 storage audit (2026-09-23) suggests only the 8B source and drafter were staged. Tokenizer and generation-config hashes for the 3B model are not pinned in the repository; the receipt is compared with the paper's T3 records before G1.
3. **Two candidates give a binary outcome.** E7 answers "does the proxy rank these two like the final throughput", not a general correlation. The paper's existing T1/T2/T4 loss ordering (1TGT draft) is the multi-pair evidence. The rebuttal text states this.
4. **Throughput vs acceptance.** The drafters differ in cost (8B-class vs 4B-class plus the CPU tokenizer bridge). The rule reports both.
5. **The snapshot watcher could miss update 512.** `resume.pt` is overwritten 128 updates later (≈ 25 s). A miss fails the G7 audit; the fit is then re-run unchanged with the watcher, and the miss is recorded.
6. **Concurrency with other packages** on node08 (4-GPU cap): use `--lanes`.

## 8. Code bundle
**No TREES addition is needed.** Every reused file is already a member of `node_stage_20261106/build_code_bundle.py` (paper_expansion, T2T4, phase2 configs/workloads/t4/upstream, mse25/50, upstream DFlash, SpecForge). The prompts, T5 config and references travel inside the package. Verified by `check_bundle.py` (BUNDLE COMPLETE, 2,048 members, 107 MiB; the builder's import check imports `e7_eval.py`).

## 9. Pending Turing checks (read-only; before G1 unless marked)
- **P-E7-1** `model_staging/phase2_llama/llama3-target` on node08: present? sha256 of `config.json` and both shards vs `common_e7.LLAMA3B_PINS` (= configs/T3.json); sha256 of `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `generation_config.json`. Compare them with the paper's T3 records: `~/spec_decode/phase2_shared_audit/T3/`, and the P2R/phase2 validation audits in `~/rebuttal_backup_20261006/node09/…`. If missing, set `stage_authorized` and run `stage_llama3b.py` (network, CPU).
- **P-E7-2** node08 staging of `phase2_llama/{llama8-source,llama8-draft}` and `dflash_qwen3_4b/{target,draft}` = `data/reference/expected_model_hashes.json`.
- **P-E7-3** Python `/home/yashas.kotre/.venv`: torch 2.13.0+cu129, transformers 5.16.1, vllm 0.28.0+cu129, tokenizers version (recorded in the alignment pin).
- **P-E7-4** Timing basis: `sacct -j 34180,34181,34184 --format=JobID,Elapsed,AllocTRES,State` (the paper's T3 rollout workers and feature check). Also the paper T3 fit job, and E3's capture/generation jobs. Update §6 before reserving budget.
- **P-E7-5** (optional) Do the paper T3 `fit/interface.pt` + `fit/export/overrides.safetensors` and its 16,384 rollouts survive (`~/rebuttal_backup_20261006/node09/…/dflash_phase2_remaining_20260915/artifacts/T3/`, `~/spec_decode/phase2_shared_audit/T3/cohort.json`)? If the export survives, an optional harness-equivalence check (canonical evaluator vs `standalone.py` on the paper export, 8 prompts) can be added by amendment. If all rollouts survive, reusing them (saves ≈ 2.8 GPU-h) also needs an amendment written before G2.
- **P-E7-6** node08 scratch free space ≥ 600 GB (features ≈ 350 GB estimated); `squeue -u yashas.kotre` / `sinfo` for lanes.

## Files
| Path | Role |
|---|---|
| `common_e7.py`, `execution_policy.json` | design constants, pins, guards; policy (all false) |
| `prepare_data.py`, `data/` | T5 config + provenance, frozen prompts, paper T3 reference, staged-model hashes (CPU, run) |
| `paper_bridge.py` | the one AST transformation (bridge for T5) + config redirect |
| `e7_collect.py`, `e7_align.py`, `build_manifest.py` | rollouts / capture, T5 alignment memo, fit manifests |
| `e7_fit.py`, `snapshot_watch.py`, `e7_proxy.py` | canonical fit wrapper, read-only step-256/512 snapshots, proxies + prediction |
| `e7_eval.py` | canonical evaluator wrapper (both pairs) |
| `stage_llama3b.py` | Llama-3.2-3B staging with pinned hashes (not run) |
| `node_check.py`, `make_jobs.py`, `jobs/` | node readiness; rendered sbatch + submit + schedules (nothing submitted) |
| `audit_e7.py`, `verify_contracts.py`, `release.py`, `aggregate.py` | machine audits, contract diff, receipts (incl. the locked prediction), decision |
| `test_cpu.py`, `check_bundle.py`, `audit/cpu_tests.json` | CPU tests (11/11), bundle completeness |
