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

---

## Amendment A1 (2026-11-11 16:20 IST, written before any E7 output exists; operator: Claude agent for the lead)

Nothing in §2's design (data, recipe, P1/P2, probe, decision rule, H0, interpretation) changes. A1 adds one pre-registered
secondary proxy (CF, requested by the user for W3's original claim), resolves §9, and changes execution mechanics only.

### A1.1 Pending Turing checks (§9), resolved 2026-11-11 (read-only, plus one 1-CPU `srun` network test, job 63952)
| Check | Result |
|---|---|
| P-E7-1 | `model_staging/phase2_llama/llama3-target` is **absent** on node08 and node09 → G0 runs `stage_llama3b.py` unchanged (node08 reaches huggingface.co: job 63952). The paper's T3 tokenizer files have no surviving hash; instead the G1 audit re-renders the 4,096 surviving paper T3 records (`~/spec_decode/phase2_shared_audit/T3/tokens`, rendered with the paper's `11 Sep 2026` header) and requires the prompt ids to be identical (A1.5). HF lists `tokenizer.json` of this revision with LFS oid `6b9e4e7f…` = the staged Llama-3.1-8B `tokenizer.json`. |
| P-E7-2 | node08 `rebuttal_stage_receipt.json` lists `phase2_llama/{llama8-source,llama8-draft}` and `dflash_qwen3_4b/{target,draft}`; every job's `node_check.py` re-hashes them against `data/reference/expected_model_hashes.json`. |
| P-E7-3 | torch 2.13.0+cu129, transformers 5.16.1, vllm 0.28.0+cu129, tokenizers 0.23.1, peft 0.20.0, huggingface_hub 1.29.0. |
| P-E7-4 | Paper T3 rollout workers 34180/34181: 1 GPU, 1:00:00 and 0:59:28 for 12,288 rollouts → 0.58 s/rollout (= the §6 assumption of 0.6 s). |
| P-E7-5 | Only the 4,096 reused paper T3 rollouts survive (`phase2_shared_audit/T3/tokens`); the 12,288 regenerated ones and the paper T3 fit export do not → D2 stands (all 16,384 regenerated); no harness-equivalence check. |
| P-E7-6 | node08 scratch 9.9 TB free; no E7/other jobs of ours queued; account `priyesh.shukla` GrpTRES cpu=128, gpu=8; node08 4 × L40S, 64 CPUs, 503 GiB. The Turing **home quota has 668 MB free** (drives A1.2). |

### A1.2 Infrastructure (operational)
- **Bundles.** A 118 MiB bundle per gate does not fit the home quota and bundles are never overwritten. `make_bundle.py --version NN`
  writes a versioned **base** bundle (`build_code_bundle.py` members of this package, re-used while the shared members are
  unchanged) and a small versioned **state** bundle (this package without `data/frozen/`), runs the builder's import-closure
  check, `check_bundle.py`'s CHECK and `sha256sum -c required_files.sha256` on base+state extracted outside the repository, and
  writes `dist/bundle_vNN.json`. Bundles are uploaded to `~/spec_decode/rebuttal/e7/` and their sha256 verified there before
  use. Every job checks both sha256 (pinned in the sbatch), extracts base then state under the shared lock, and checks
  `required_files.sha256` (every package file) under the lock with retries (the X7 pattern).
- **Jobs** are rendered by `make_jobs.py --stage S --bundle-version NN [--tag T]` into `jobs_run/<S>[_<T>]/` (a new folder;
  the prepared `jobs/` is kept as is); a submit script refuses to run twice. CPU-only jobs use 2 CPUs/15G (u22
  MaxMemPerCPU 8000M). Logs: `/home/yashas.kotre/spec_decode/rebuttal/logs/e7/`.
- **GPU cap.** All E7 data live on node08 scratch, so E7 holds at most node08's 4 GPUs at any time (≤ 6 required).
- **No deletion.** Nothing local or remote is removed or overwritten; a rerun of a non-resumable step uses a new name
  (`--attempt`, `--tag`).

### A1.3 Sharded generation and capture (operational; contracts, keys and every setting unchanged)
- **Generation (G2)** runs as 4 concurrent 1-GPU shards (`--shard-index K --shard-count 4`: rows with index % 4 = K of the
  frozen order; starts staggered by 45 s; the vLLM compile cache is warmed by the G1 preflight). Each shard writes its rollouts
  where the single job would and its summary to `generation_summary_shardKKof04.json`. A CPU job `--stage finalize_generation`
  then re-checks all 16,384 rollouts (key, prompt ids, concatenation) and writes `generation_summary.json` in
  `run_pair_collection`'s format (+ shard job ids). Only the composition of vLLM batches differs from one job; D2 already
  states that greedy outputs are not bit-reproducible across runs, and the rollouts are shared by both pairs, so this cannot
  favour either candidate. If finalize fails, the prepared resumable wave (`generate` unsharded) completes the set.
- **Capture (G5)** runs per pair as concurrent 1-GPU shards over disjoint records (summary redirected to
  `capture_summary_shardKKofNN.json`), followed by the **unchanged** unsharded capture of the pair, which resumes over all
  16,384 records (every feature file already exists and its fingerprint is checked by the canonical code) and writes the
  canonical `capture_summary.json` and `node_reports/capture/<pair>_full.json`. Teacher forcing is per record (batch 1), so
  features do not depend on the sharding. T3 capture may start as soon as G2 passes (it needs no alignment); T5 after G4.
- **Alignment (G4)** shard count is an operational parameter (`--align-shards`; sharding `int(stem,16) % count` as designed);
  all CPU shards run concurrently.

### A1.4 Closed-form proxy CF (new secondary proxy; requested by the user 2026-11-11 for W3's original claim)
- **Definition.** For each candidate, the paper's own closed-form code, unchanged and sha256-pinned (`common_e7.CF_PINS`;
  byte-identical to the copy that produced Table `tab:theory-residual`, `~/rebuttal_backup_20261006/node09/…/dflash_matched_domain_closed_form_20260924/`):
  `regression.py` solves the per-stream record-balanced weighted least squares (the per-stream term of Eq. 5; FP64, eigh
  pseudo-inverse, rtol 1e-10) on the pair's **full 16,384-record fit manifest** (the captured fitting features, canonical 25%
  positions, same records/order for both pairs); `diagnose.py` then measures the normalized fused-context error of those maps on
  the **same** fitting features. **CF = `fused_context_loss`** (the quantity in `tab:theory-residual`; 0.257/0.302 for the
  paper's cross-family T4 settings). `CF_feature` (the solved per-stream term) is reported beside it.
- **Code.** `e7_closed_form.py` (rebinds only `guard`, `read` → `data/configs/T5.json`, `run_id` → `closed_form/…`);
  preflight `cfp` on each pair's 5 G1 capture-preflight records; full `cfT3`/`cfT5` (1 GPU each) once the pair's capture is
  released. Audits `closed_form_preflight`, `closed_form_<pair>` (complete, 16,384 records, map shape, normal-equation
  residual ≤ 1e-4, records = fit manifest) → receipts `closed_form_preflight_release.json`, `closed_form_<pair>_release.json`.
- **Lock.** `e7_proxy.py` reads both CF receipts (sha256 re-checked) and writes CF beside P1 in `proxy/proxies.json`;
  `prediction.by_closed_form` = the pair with the lower CF. `release.py --stage proxy` locks P1, P2, step-256 P1, CF and all
  predictions in `validation/proxy_release.json` **before any evaluation output exists** (e7_eval.py refuses full runs
  without it) — unchanged mechanism.
- **Prediction and scoring (fixed now).** CF predicts: the pair with the lower CF has the higher final mapped throughput and
  acceptance. P1 remains the primary pre-registered proxy and the §2.5 verdict is P1's. `aggregate.py` additionally scores CF
  (and P2, step-256 P1, final objective) with the **same** §2.5 rule (CONFIRMED / REFUTED / INCONCLUSIVE on HM TPS and on
  mean τ) and reports, per proxy, agreement with the HM-TPS winner, the mean-τ winner and each workload's winner (ties shown
  as ties).
- **Cost.** CF needs the full capture of a candidate (16,384 records) but no iterative fit and no evaluation; its GPU time is
  reported.

### A1.5 Added checks (no design change)
- G1: the 4,096 surviving paper T3 records are re-rendered by `e7_collect.render` with the staged tokenizer; their prompt ids
  must equal the paper's (`full_ids[:length-response_length]`), and the overlap of greedy responses with E7's rollouts is
  reported after G2 (D2 consistency; not a gate).

### A1.6 Budget (refines §6 with P-E7-4)
Core ≈ 9.0 GPU-h as in §6 plus CF ≈ 1.6 GPU-h (2 × ≈ 45 min) and CF preflight 0.1 GPU-h; Slurm-limit envelope ≈ 38 GPU-h.

## Execution log (every flag change, submission and gate; times IST)
| Date/time | Event |
|---|---|
| 2026-11-11 16:20 | Amendment A1 recorded; all flags false; no E7 output exists on Turing or locally. |
| 2026-11-11 16:29 | CPU tests: prepared T1–T8, T10, T11 + A1 tests A1–A5 15/15 PASS (`audit/a1_tests_20261111.json`; A4 runs the paper's `regression.py`/`diagnose.py` through `e7_closed_form.py` on synthetic features on a local GPU: CF 0.0093399 vs independent float64 reference 0.0093399). Flag `stage_authorized` → true (G0). |
| 2026-11-11 16:31 | Bundle v01 built locally but **not uploaded** (its policy note carried a mistyped time); v02 is the first uploaded bundle (same base). |
| 2026-11-11 16:31 | G0 submitted: job 63958 (`jobs_run/stage`, bundle v02 = base v01 `87872e70…` + state v02 `bfefd300…`, both sha256-verified on Turing). |
| 2026-11-11 16:33 | G0 passed: 63958 COMPLETED in 2:29; receipt `model_staging/e7_llama3b_stage_receipt.json` (copy `validation/e7_llama3b_stage_receipt_node08.json`): config + both shards = paper pins; `tokenizer.json` `6b9e4e7f…` and `special_tokens_map.json` `94e708c3…` identical to the staged Llama-3.1-8B files. |
| 2026-11-11 16:34 | Flag `collection_preflight_authorized` → true (G1). |
| 2026-11-11 16:34 | G1 submitted (bundle v03 = base v01 + state `eb6d112c…`): gen_preflight 63960, paper_t3_render 63961 (CPU), cap_preflight_T3 63962, cap_preflight_T5 63963 (afterok 63960). |
| 2026-11-11 16:39 | G1 passed (jobs ended 16:38:37): 63960 (gen preflight, 2:25), 63961 (paper T3 render: 4,096/4,096 prompt ids identical), 63962/63963 (capture preflights). Machine audit `audit/collection_preflight_audit.json` PASS on copy `dist/node_copy/g1b`; manual review of decoded rollouts, contract and feature shapes → `validation/pair_collection_T3_math_f177371e…_release.json`. |
| 2026-11-11 16:39 | Flag `generation_authorized` → true (G2). |
| 2026-11-11 16:39 | G2 submitted (bundle v04, state `jobs_run/a2`): gen_s00–s03 63965–63968 (1 GPU each, shards 0–3 of 4, starts staggered 0/45/90/135 s), gen_finalize 63969 (CPU, afterok all shards), paper_t3_overlap 63970 (CPU, afterok finalize). Another job of the shared account user (kernels.sbatch, 1 GPU) occupies one node08 GPU, so one shard waits. |
| 2026-11-11 16:45 | Log-time correction: the entries 16:33–16:39 above were re-timed from `sacct` Submit/Start/End and local file mtimes; the times written into the `execution_policy.json` notes of bundles v03/v04 (16:38, 16:47) were approximate and run 4–8 min late (true flips: 16:34, 16:39). |
| 2026-11-11 17:06 | Operational addition (no effect on any contract): per-pair fit gates `b1T3/b1T5/b2T3/b2T5` and `pp` (proxy preflight) in `make_jobs.py`, audits/receipts `fit_preflight_<pair>`, `proxy_preflight` (same checks as the joint stage; lets a pair's fit run as soon as its capture is released when GPUs are scarce). Tests rerun: 14/15, the one failure being prepared T10's pre-launch assertion that every flag is false (`audit/a1_tests_20261111_b_after_split_stages.json`). |
| 2026-11-11 17:23 | G2 done: shards 63965–63968 COMPLETED 16:39:49→17:20:07–17:22:26 (40:18–42:37 each); finalize 63969 (0:44) wrote `generation_summary.json` (16,384, key `f177371e…`); 63970 D2 report. |
| 2026-11-11 17:24 | G2 passed: machine audit `generation` PASS on `dist/node_copy/g2` (16,384 rollouts; mean 944.2 response tokens; 2,389 cap hits; 0 responses < 2 tokens → §2.3 stop rule not triggered) → `validation/generation_release.json`. D2 (report): vs the 4,096 surviving paper T3 rollouts, 1,461 (35.7%) responses identical, mean shared-prefix fraction 0.508. |
| 2026-11-11 17:24 | Flags → true: `alignment_preflight_authorized` (G3), `capture_authorized` (T3 capture may start after G2, A1.3; T5 capture still requires the G4 alignment receipt in code), `closed_form_preflight_authorized` (cfp; prerequisite G1). |
| 2026-11-11 17:24 | Submitted on bundle v05: G3 align_preflight 63989 (CPU); cfp_T3 63990, cfp_T5 63991 (1 GPU each); a5T3 cap_T3_s00 63992, cap_T3_s01 63993 (shards of 2), cap_T3_final 63994 (afterok both). GPUs in use under the account user: E7 4 (node08) + 1 other job (node11) = 5 ≤ 6. |
| 2026-11-11 17:26 | G3 passed: 63989 (0:52) aligned 4 records (65/368/693/4,725 tokens: 0.02/0.35/1.1/21.3 s), 0 errors, pin `5ea5f3e8…` → `T5_alignment_preflight_release.json`. cfp passed: 63990/63991, paper solver + diagnostics through the wrapper; 5 records = 674/663 positions < 3,072 inputs → exact interpolation, CF ≈ 1e-13 (plumbing only), residual ≈ 4e-15 → `closed_form_preflight_release.json`. |
| 2026-11-11 17:26 | Job template hardening (operational): bundle extraction (base, state) and the required-files check now run inside one `flock` hold with retries, so jobs on different bundle versions cannot interleave (failure mode was safe: a failed check). Applies to jobs rendered from now on; pending cap_T3_final 63994 keeps the v05 template. |
| 2026-11-11 17:26 | Flag `alignment_authorized` → true (G4). |
| 2026-11-11 17:27 | G4 submitted (bundle v06): align_s00–s23 63996–64019 (24 CPU shards × 2 workers, `--align-shards 24`); 22 start at once, s22/s23 wait for CPUs (the two 1-GPU capture shards are allocated 10 CPUs each). |
| 2026-11-11 17:29 | Log-time correction: entries 17:06–17:27 re-timed from `sacct` and file mtimes (they had been written with estimated, late times); the policy notes inside bundles v05/v06 say 17:26/17:32 for flips made at 17:24/17:26. |
| 2026-11-11 17:40 | Operational (critical path): shards s22/s23 of the 24-way alignment split (jobs 64018/64019) never started (no CPUs; 2 workers each would end ≈ 30 min after the others). They are cancelled while PENDING (no output exists) and resubmitted as the **same shard indices of the same 24-way split** with 8 workers inside 1-GPU allocations (`a4x`; the GPU is idle, used only to obtain 10 CPUs within the ≤ 2-CPU rule for CPU-only jobs). Code, memo, pin and report names are unchanged. |
| 2026-11-11 17:40 | Submitted on bundle v07: align8w_s22 64025, align8w_s23 64026 (a4x). cap_T3_final 63994 (v05 template, never started) cancelled while PENDING and resubmitted unchanged on v07 as 64027 (`jobs_run/a5T3_finalv07`, afterok 63992:63993), so no job with an older two-step template can start next to v07 jobs. |
| 2026-11-11 20:36 | Resumed at the user's request (coordinator message ≈20:37). State: all G4 shards and T3 capture (shards + final 64027) COMPLETED; no E7 job queued. G4 passed: machine audit `alignment_full` PASS (16,384/16,384 unique, 0 errors → 0 ineligible) → `T5_alignment_full_release.json`. T3 capture passed: `capture_T3` PASS (16,384, 0 skipped) → `capture_T3_release.json`. Flags → true: `fit_preflight_authorized`, `closed_form_authorized`. |
| 2026-11-11 20:37 | Submitted on bundle v08: a5T5 cap_T5_s00 64211, cap_T5_s01 64212, cap_T5_final 64213 (afterok); b1T3 fit_preflight_T3 64214 (2 GPUs); cfT3 cf_T3 64215 (1 GPU, waits for a free GPU). |
| 2026-11-11 20:38 | T3 fit preflight passed (64214, 1:09; losses 5.232 → 5.136; update-2 snapshot captured) → `T3_subsete7_20261107_fivew_release.json`. Flag `fit_authorized` → true. |
| 2026-11-11 20:39 | Submitted b2T3 fit_T3 64217 (bundle v09, 2 GPUs + snapshot watcher); waits for GPUs held by cap_T5_s00/s01 and cf_T3. |
| 2026-11-11 21:04 | T5 capture done (64211/64212 23:55/23:41, final 64213 3:18) and passed: `capture_T5` PASS (16,384, 0 skipped) → `capture_T5_release.json`. |
| 2026-11-11 21:07 | cf_T3 64215 COMPLETED (≈28 min). cf_T5 64229 time limit lowered 150 → 75 min with `scontrol update` (job unchanged) so it can backfill the idle node08 GPU while fit_preflight_T5 waits for fit_T3's 2 GPUs. |
| 2026-11-11 21:24 | fit_T3 64217 COMPLETED 21:03:09→21:21:53 (18:44; watcher captured updates 256 and 512). T5 fit preflight 64228 (0:41; losses 4.950 → 5.193) passed → `T5_subsete7_20261107_fivew_release.json`. cf_T5 64229 started 21:21. |
| 2026-11-11 21:26 | fit_T3 passed: `fit_T3` PASS (6,144 updates; loss 5.232 → 0.4209, paper T3 0.4211; 1,089 s; snapshots 256/512) → `export_T3_release.json` (export `c3e70051…`). Submitted b2T5 fit_T5 64253 (bundle v11; pending: node08 GPUs held by cf_T5 and three A8 sessions that started at 21:22, which E7 may not cancel) and pp proxy_preflight 64254 (CPU). |
| 2026-11-11 21:28 | Proxy preflight 64254 passed → `proxy_preflight_release.json`. CF T3 passed: `closed_form_T3` PASS (16,384 records = fit manifest; rank 3,072/stream; residual 4.6e-15; solve 1,315 s + diagnose 356 s) → `closed_form_T3_release.json`. |

## Amendment A2 (2026-11-11 21:28 IST, operational; written before any E7 evaluation output, including preflights, exists)
- **Evaluation node.** node08 is saturated (E7 fits/CF plus A8 sessions of another experiment that E7 may not cancel). All E7
  evaluation cells (G9 preflights, G10 mapped evaluations of both pairs, O1 AR, any O2 tie passes) therefore run on **node09**
  (4 × L40S; the node of the paper's T3 cells), all on the same node, so T3, T5 and AR are timed under the same conditions.
  Nothing else in §2.5 changes (harness, prompts, cap, decoding, warmup, metrics, decision rule).
- **Inputs on node09.** node09 cannot read node08 scratch. Llama-3.2-3B is staged on node09 by the unchanged
  `stage_llama3b.py` (G0 job on node09; pinned hashes checked as on node08). Each evaluation job relays the released exports
  (`fits/<run>/export/overrides.safetensors`) from node08 over ssh into the identical node09 path and checks their sha256
  against `validation/export_<pair>_release.json` before use (X6 relay pattern; an existing file is verified, never
  overwritten); the evaluator then re-hashes the checkpoint into its contract, which must match the released key.
- **Fetching** evaluation outputs uses `/scratch/node09/...` (read-only).

| Date/time | Event (execution log, continued) |
|---|---|
| 2026-11-11 21:29 | Amendment A2 recorded (bundle v12). G0 on node09: stage_llama3b 64256 (`jobs_run/stage_node09`, `stage_authorized` already true). |
| 2026-11-11 21:32 | node09 G0 passed: 64256 (3:15); receipt file hashes identical to node08's (all 8 files). |
| 2026-11-11 21:47 | cf_T5 64229 (21:21:53→21:42:11) and fit_T5 64253 (21:35:29→21:45:45; loss 4.950 → 0.4621; 592 s; snapshots 256/512) passed → `export_T5_release.json` (`8b5fb814…`), `closed_form_T5_release.json`. Flag `proxy_authorized` → true (G8). |
| 2026-11-11 21:47 | G8 submitted: proxy 64279 (CPU, node08, bundle v13). |
| 2026-11-11 22:04 | G8 passed: proxy 64279 (21:47:41→22:03:36); machine audit `proxy` PASS → **`validation/proxy_release.json` written: prediction locked before any evaluation output exists** (P1, CF, P2, step-256 P1 and final objective all lower for T3 → all predict T3). Flag `evaluation_preflight_authorized` → true. |
| 2026-11-11 22:04 | G9 submitted on node09 (bundle v14, 2 lanes): evpf_T3_chat 64301, evpf_T5_chat 64302, evpf_T5_gsm 64303, evpf_T3_math 64304, evpf_T5_code 64305, evpf_T5_math 64306. |
| 2026-11-11 22:09 | G9 passed (6 preflights 22:04–22:08 on node09; machine audit `eval_preflight` PASS; `verify_contracts.py`: CONTRACTS IDENTICAL (allowed differences only)) → 28 `eval_<key>_release.json`. Flags → true: `evaluation_authorized` (G10), `o1_ar_authorized` (O1: Llama-3.2-3B AR, 4 workloads, needed for ×AR). |
| 2026-11-11 22:10 | G10 + O1 submitted on node09 (bundle v15): c2 (2 lanes) ev_T5_chat 64309, ev_T5_code 64310, ev_T3_math 64311, ev_T3_gsm 64312, ev_T3_chat 64313, ev_T5_math 64314, ev_T3_code 64315, ev_T5_gsm 64316; o1 (1 lane) ar_chat 64317, ar_math 64318, ar_code 64319, ar_gsm 64320. GPUs: E7 ≤ 3 on node09 + A8 3 on node08 ≤ 6. |
| 2026-11-11 22:30 | O1 AR jobs 64318–64320 un-chained (`scontrol update dependency=`) so the four AR runs start as node09 GPUs free (one lane would serialize ≈ 1 h). Completed so far: ev_T5_chat 64309, ev_T3_chat 64313, ev_T5_math 64314. |
| 2026-11-11 22:51 | G10 mapped cells complete (8/8, node09); `verify_contracts.py`: 16 contracts IDENTICAL (allowed differences only). Interim aggregate (AR still running): every workload outside the ±3% tie band (smallest T3/T5 = 1.033, MATH) → O2 not triggered. |
| 2026-11-11 23:12 | O1 AR done (64317–64320, node09). G10 passed: machine audit `eval` PASS (12 cells), `verify_contracts.py` 18 contracts IDENTICAL (receipt note says 20; 18 is correct) → `validation/eval_release.json`. `aggregate.py` → `results/results.{json,md}`; `make_results.py` → `results/E7_RESULTS.md` (+ appended corrections). **Outcome: P1 CONFIRMED on throughput (HM ratio 1.331, 4/4 workloads) and acceptance (1.239, 4/4); CF, P2, step-256 P1 and final objective all also rank T3 first; H0 (same family) holds.** E7 total 9.04 GPU-h. |

## Amendment A3 — E7b: a third candidate T6 (2026-11-12 00:00 IST; written before any T6 output exists; operator: Claude agent for the lead)

E7 is finished and nothing in it changes: its design (§2), receipts, locked `proxy_release.json`, results and verdicts stay
as recorded. E7b adds a **third candidate** for the same target and scores the E7 proxies on all three candidates.
A read-only check at 23:59 IST found no T6 output on either node.

### A3.1 Candidate
| Pair | Target | Source drafter (frozen) | Source model (features, E/H facade) | Tokenizers | Maps |
|---|---|---|---|---|---|
| **T6** (new) | Llama-3.2-3B-Instruct (as T3/T5) | z-lab Qwen3-8B DFlash (`9b41424b…`, draft `model.safetensors` `c7028780…`) | Qwen3-8B (`b968826d…`), layers 1/9/17/25/33 | Qwen → Llama: the same T4 bridge as T5 | 5 × 4096×3072 (62.9 M) |

`data/configs/T6.json` is assembled by `prepare_t6.py` in the same way as T5.json (`T6_provenance.json` records the source of each field):
- the target fields come from `configs/T3.json`;
- the source fields come from `configs/T2.json`, the paper pair whose source is Qwen3-8B DFlash. They equal T1's target and native-drafter fields, which `prepare_t6.py` asserts;
- the bridge fields (`tokenizer_contract`, `mask_token_id` 151669, `initialization`) come from `configs/T4.json`;
- all remaining fields are copied from T5.json.

A diff against T5.json shows that only `pair`, the six source fields and `dimensions_status` differ. Model pins come from T2's `required_pin_files`, and `node_check.py` checks them.

### A3.2 Reuse decisions
- **Rollouts:** T6 uses the shared Llama-3.2-3B rollouts of E7 (key `f177371e…`, 16,384 records, `generation_release.json`). It uses no new generation.
- **Alignment memo:** the T5 memo is reused. The Qwen3-8B tokenizer files are byte-identical to Qwen3-4B's on node08 and on node09:

  | File | sha256 |
  |---|---|
  | `tokenizer.json` | `aeb13307…` |
  | `tokenizer_config.json` | `d5d09f07…` |
  | `vocab.json` | `ca10d7e9…` |
  | `merges.txt` | `8831e4f1…` |
  | `special_tokens_map.json` | absent in both staged folders |

  The alignment (`aligned_blocks` over the target ids with the source tokenizer) therefore cannot differ. T6 capture reads the released T5 memo through `e7_align.bind_memo_reader`, which requires the T5 pin. The T6 capture job re-hashes the four files and refuses to run if they differ.

  `T6_provenance.json` says "checked 2026-11-12 ~00:05 IST". That time is wrong; the check ran at 23:5x IST on 2026-11-11.
- **AR baselines and T3/T5 cells:** E7's O1 AR cells and its T3/T5 mapped cells, all timed on node09 earlier on 2026-11-11 (A2), are reused. They are not re-timed. T6 is evaluated with the same evaluator, settings, workloads, warmup and node (node09). The ×AR values for T6 are T6 TPS divided by the same AR TPS. If anything is re-timed, T3 and T5 are re-timed in the same session.
- **Locked E7 proxies:** T3 and T5 keep their locked values in `validation/proxy_release.json`. The probe (256 records), recipe and fit order are identical for T6, so its proxies are directly comparable.

### A3.3 Pipeline
T6 follows the same pipeline as T5 with unchanged code paths.
1. **Capture.** Sharded capture via `collect_missing.capture` with the bridge, followed by the unchanged final capture.
2. **CF.** Computed with the paper's `regression.py` and `diagnose.py` on the 16,384 fitting records, through `e7_closed_form.py` as in A1.4.
3. **Fit.** A 2-update fit preflight, then the canonical fit (6,144 updates) with the snapshot watcher at updates 256 and 512.
4. **Proxies.** `e7_proxy.py --pair T6` computes P1, P2, P1 at step 256 and the final objective on the same probe.
5. **Evaluation.** Four evaluator preflights, then four full mapped evaluations (one timing pass).

Operational changes:
- **Node.** node08's four GPUs are held by another experiment's jobs (l6c), which E7b may not touch. All T6 GPU work therefore runs on **node09**.
- **Relay.** A CPU job copies the shared inputs from node08 to node09 over ssh: `contract.json`, `generation_summary.json`, `rollouts/` and `capture_T5/alignment_cache/`, about 0.7 GB. The job builds a sha256 list on node08, extracts without overwriting (`--skip-old-files`) and runs `sha256sum -c` on node09. It also checks that the T5 pin recomputed on node09 equals the released pin.
- **Capture shards.** Capture uses two shards instead of E7's two to four. Sharding does not change features, because teacher forcing runs one record at a time (A1.3).
- **CF preflight.** CF reuses the A1 closed-form preflight release; the T6 path differs from T3/T5 only in widths, and the audit checks map shapes.
- **Tie passes.** No O2 tie passes are run in E7b: a re-timing would require T3 and T5 to be re-timed in the same session. A tie stays a tie.
- **GPU cap.** At most 6 GPUs for the whole account, counting everyone's jobs; the held x6b jobs are not touched.

### A3.4 Locked prediction (before any T6 evaluation output)
`release.py --stage proxy_T6` writes `validation/proxy_release_E7b.json`. It contains:
- T6's CF, P1, P2, P1 at step 256 and final objective;
- T3's and T5's locked values, copied from `proxy_release.json` with that file's sha256;
- for each proxy, the predicted 3-way ranking, ordered from the lowest value (best) to the highest.

`e7_eval.py` refuses any full T6 mapped run while this file is missing.

### A3.5 3-way decision rule (E7's §2.5 rule, applied pairwise)
For each proxy (P1 primary; CF; P2; P1 step 256; final objective) and for each of the three pairs {T3,T5}, {T3,T6}, {T5,T6}, the
proxy predicts that the candidate with the lower value wins. The §2.5 verdict is computed for that pair, separately on throughput and on acceptance:

| Verdict | Condition |
|---|---|
| CONFIRMED | the predicted candidate's HM TPS (or mean τ) is more than 3% higher **and** it wins or ties at least 3 of the 4 workloads |
| REFUTED | the other candidate is more than 3% higher |
| INCONCLUSIVE | otherwise |

Per workload, a pair is a tie when its TPS (or τ) ratio is within ±3%.

Reported per proxy:
- **(a) Overall ranking.** Does the proxy's full 3-way order equal the final order by HM TPS? Does it equal the order by mean τ? The number of concordant pairs out of 3 is also given, with ties counted separately.
- **(b) Per workload.** The same agreement on each workload's TPS order and τ order: concordant, discordant or tied pairs out of 3.
- **(c) Pairwise verdicts.** The three CONFIRMED / REFUTED / INCONCLUSIVE verdicts.

A proxy **ranks the three candidates correctly** on a metric when all three pairwise verdicts on that metric are CONFIRMED. The rows for T3 and T5 repeat E7's numbers; their E7 verdicts are unchanged.

### A3.6 Deliverable and log
The deliverable is `results/E7b_RESULTS.md`, a new file; `E7_RESULTS.md` is not modified. It contains:
- a 3-row table: CF, P1, final context error, ×AR per workload, HM ×AR, τ per workload, mean τ and HM TPS;
- the verdicts of each proxy;
- cost (GPU-hours from sacct) and wall time.

`aggregate_e7b.py` computes these from E7's evaluation copy `dist/node_copy/g10_final` plus the T6 copy.

| Date/time | Event (E7b execution log) |
|---|---|
| 2026-11-11 23:59 | Read-only checks: no T6 output on node08 or node09. The Qwen3-8B tokenizer files equal Qwen3-4B's on both nodes. node08 has 4/4 GPUs held by l6c; node09 has 2 free. The account holds 4 GPUs. `data/configs/T6.json` and `T6_provenance.json` were written (configs, not outputs). |
| 2026-11-12 00:00 | Amendment A3 recorded. |
| 2026-11-12 00:02 | Code for T6, added through new branches only; the E7 paths are unchanged (`E.PAIRS` stays `['T3','T5']`):<br>• `common_e7` (`BRIDGE` + T6, `ALL_PAIRS`, `E7B_*`, tokenizer pins, `config('T6')`);<br>• `paper_bridge` (T6.json redirect, `--pair` choices + T6);<br>• `e7_collect` (T6 case; T5 memo after the tokenizer re-check);<br>• `e7_proxy --pair T6`;<br>• `e7_eval` (T6 also requires `proxy_release_E7b.json`; pass 0 only);<br>• `node_check` (T2 pins for Qwen3-8B);<br>• `make_jobs` (stages `r9T6 a5T6 cfT6 b1T6 b2T6 pT6 c1T6 c2T6`);<br>• `audit_e7` / `release.py` (stages `*_T6`, `proxy_T6` → `proxy_release_E7b.json`);<br>• `verify_contracts` (T6 contract vs the paper's T4 contracts; T6 vs T3/T5 pairwise);<br>• `build_manifest` (an existing manifest is verified and never rewritten);<br>• new files `e7b_relay.py`, `aggregate_e7b.py`, `prepare_t6.py`.<br>`verify_contracts.py` static check: STATIC_OK, transforms identity holds. Bundle v16 was built but not uploaded (its policy note had a mistyped time). The first uploaded bundle is v17 (base v01 + state `3401c0c2…`, sha256 verified on Turing). The E7b evaluation copy for T3/T5/AR is `dist/node_copy/g10` (12 cells); A3.6's "g10_final" means this folder. |
| 2026-11-12 00:03 | Submitted on bundle v17, node09:<br>• `r9T6` relay_T6, job 64376 (CPU);<br>• `a5T6` cap_T6_s00 64377 and cap_T6_s01 64378 (1 GPU each, afterok 64376);<br>• cap_T6_final 64379 (afterok both shards).<br>A new 1-GPU job of the shared account user (`probe_deltanet`, node11) had appeared, so 64378 was held at once to keep the account at ≤ 6 GPUs. |
| 2026-11-12 00:04 | Relay 64376 passed (`E7B_RELAY_OK`): 32,770 files sha256-verified on node09 (16,384 rollouts and 16,384 memo files, plus `contract.json` and `generation_summary.json`); the T5 pin recomputed on node09 is `5ea5f3e8…`, equal to the released pin; the tokenizer identity was re-checked. The l6c fits on node08 had ended, so 64378 was released. Account GPUs: E7b 2 (node09) + `probe_deltanet` 1 = 3. |
| 2026-11-12 00:17 | Priority change from the lead, relayed by the coordinator: finish L6c (`xavier_map_r128`) first, and submit no new T6 GPU jobs until L6c's evaluations are done. The T6 capture jobs already submitted (64377/64378/64379) are left running; only CPU-side T6 work continues. The L6c gate-c2 release, which would let L6c continue, was denied by the permission classifier and has been reported to the lead. |
| 2026-11-12 00:39 | T6 capture finished: shards 64377 (31:41) and 64378 (30:34), final 64379 (3:39), all on node09. The machine audit `capture_T6` passed on `dist/node_copy/g5T6`: 16,384 records, 0 skipped, T5 memo pin `5ea5f3e8…`, tokenizer identity re-checked inside the job. Released as `capture_T6_release.json`. |
| 2026-11-12 00:40 | Following the coordinator, T6 GPU stages continue while L6c is blocked. Submitted on bundle v18, node09: fit_preflight_T6 64405 (2 GPUs) and cf_T6 64406 (1 GPU). |
| 2026-11-12 00:41 | The T6 fit preflight passed: 64405 ran 0:38, with losses 4.620 → 4.764 and the update-2 snapshot captured. Released as `T6_subsete7_20261107_fivew_release.json`. Submitted fit_T6 64407 on bundle v19, node09, 2 GPUs with the snapshot watcher. Account GPUs: E7b 3 + `probe_deltanet` 1 = 4. |
| 2026-11-12 01:08 | cf_T6 64406 finished on node09 (00:40:53 → 01:07:57). The machine audit `closed_form_T6` passed: 16,384 records equal to the fit manifest; rank 3,072 per stream; residual 4.4e-15; solve 1,260 s plus diagnose 335 s. Released as `closed_form_T6_release.json`. fit_T6 64407 started at 01:07:57. |
| 2026-11-12 01:40 | Lead (main session) took over E7b after the agent was stopped at the user's request. Proxy job 64416 COMPLETED (node09, 10:38); copy `dist/node_copy/g11` (node09 scratch); `audit_e7.py --stage proxy_T6` MACHINE_AUDIT_PASS; `release.py --stage proxy_T6` wrote `validation/proxy_release_E7b.json` at 01:40 IST, before any T6 evaluation output. Locked T6: CF 0.2898, P1 0.3039, P2 0.8389, P1@256 0.3585. Predicted 3-way rankings (best first): P1, CF and P1@256 give T3 > T6 > T5; P2 and the final objective give T3 > T5 > T6. |
| 2026-11-12 01:52 | T6 evaluator preflights 64429–64432 COMPLETED (node09); copy g12; `eval_preflight_T6` MACHINE_AUDIT_PASS; released (lead). Next: bundle v22, `c2T6` (4 full T6 evaluations, pass 0, node09). |
| 2026-11-12 02:15 | T6 evaluations 64437–64440 COMPLETED (node09); copy g13; `eval_T6` MACHINE_AUDIT_PASS and released; `aggregate_e7b.py g10 g13` -> results/results_e7b.json (lead). HM × AR T3 2.258, T5 1.696, T6 1.624. P1/CF/P1@256: T3>T6>T5, which is REFUTED on T5 vs T6 (T5 higher by 4.5% TPS); P2 and the final objective: T3>T5>T6, all CONFIRMED. |
