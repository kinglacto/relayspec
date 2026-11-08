# E2b: T2 refit with the frozen recipe, evaluated on fresh prompts (pre-registered 2026-11-07)

Answers **UbxB W2/Q2** ("an untouched evaluation cohort for code and at least one additional transfer direction, with
the fitting recipe fixed in advance") and **24zd W2/Q3** ("fresh-prompt evaluation for the reverse same-family transfer").
Plan: [`../../plan.md`](../../plan.md) section 3.2, row E2b. Companion: [`../e2a_fresh_transfer_20261106`](../e2a_fresh_transfer_20261106/README.md)
(T1 and T4 on the same fresh cohorts with existing checkpoints).

**Status: prepared, not launched.** Every flag in `execution_policy.json` is false. No job was submitted. Turing was used
read-only (ls, cat, sha256sum, sacct, sinfo, df).

## 1. Why a refit is needed

T2 is Qwen3-4B target ← Qwen3-8B DFlash drafter (`experiments/dflash_phase2_20260913/configs/T2.json`). The paper's
T2 checkpoints, rollouts and features lived on node08 scratch and were purged (the node08 backup of
`dflash_matched_domain_t2_t4_20260923` holds an empty `validation/`). E2b re-runs, **unchanged**, the paper's T2
CodeAlpaca matched-domain fit: selection seed 20260922, the released frozen manifest
`experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_train.json` (16,384 examples), through the pipeline
that produced it (`experiments/dflash_matched_domain_t2_t4_20260923`). Rollouts are regenerated with the Qwen3-4B target
(vLLM, same settings), features captured, and the canonical five-map recipe fitted. The refit is then evaluated on the
fresh E2a cohorts and, as a reproduction check, on the paper's own prompts.

## 2. The paper's T2 run is reconstructed exactly from local records (verified, CPU)

`prepare_package.py` rebuilds the paper's identities and refuses to proceed unless they match the released records:

| Identity | Value | Verified against |
|---|---|---|
| Collection contract (every field: case, 23 pinned artifact hashes, frozen-manifest hash, 16,384 selected ids, cap 4,096, seed 42, versions torch 2.13.0+cu129 / transformers 5.16.1 / vllm 0.28.0+cu129 / peft 0.20.0, generator/capture/sampling strings) | `61575f88914d…` | the released key in `experiments/dflash_matched_domain_t2_t4_20260923/validation/pair_collection_T2_codealpaca_61575f88…_release.json` (digest reproduced exactly) |
| Paper fit manifest (16,384 items, order, paths, qualification, collection key) | digest `63d6d55988aa…` | the E3 closed-form contract `a8bbdc32e851…` (`ICLR_v2/audit/sources/e3/T2_matched_codealpaca_summary.json`), which hashed that manifest: recomputed exactly |
| Fit contract formula + sources (`fit_cross.py`, `cross_data.py`, `common.py`, `fit_matched.py`, `build_fit_manifest.py`, `run_pair_collection.py`, `interfaces.py`) | paper T2 fit contract (derived) `1f46ba366e2b…` | the same formula on the backed-up T4 manifest reproduces the paper T4 fit contract `13413a00ce1e…` (streamed read-only from `~/rebuttal_backup_20261006/node09/…/manifests/T4_matched_codealpaca.json`) |
| Paper seed-20260922 checkpoint | sha256 `b315bae29490…` | `experiments/temp1_domain_pairing_20260925/plan.json`, `experiments/p1_code_pairing_20260925/pf/lcb_T2_codealpaca20260922.json` |
| Paper 25% positions over the 16,384 rollouts | 1,447,062 | E3 summary `selected_positions` |
| Paper collection preflight (6 records: ids, caps, decoded outputs) | 6 records | `experiments/dflash_matched_domain_t2_t4_20260923/validation/T2_preflight_machine_audit.json` |

The current venv (`/home/yashas.kotre/.venv`) carries exactly those package versions (dist-info checked on Turing), so
an unchanged collection reproduces the paper's contract digest **61575f88…** on node08. The fit/evaluation scripts are
byte-identical to the copies in the shipped September fit/eval archive (`dflash_matched_domain_t2_t4_fit_eval_20260923.tar.gz`,
all members compared); the hashes of `run_pair_collection.py`, `collect_missing.py`, the sampler and the pair config are
fields of the reproduced collection contract, and the fit sources are fields of the reproduced T4 fit contract.

## 3. Pre-registered design (fixed before any E2b output exists)

**Fit (unchanged).** Generation: vLLM greedy BF16, TP1, seed 42, 4,096-token response cap, 8,192 context, 128
sequences, 8,192 batched tokens, prefix cache off, target's own EOS ids; runtime-tokenizer check against the frozen
prompt ids. Capture: Transformers BF16 SDPA teacher forcing of target (Qwen3-4B) and source (Qwen3-8B) over the saved
target sequence, layers [1, 9, 17, 25, 33], 25% of prompt and 25% of response positions (deterministic, fixed across
epochs). Fit: five Xavier-initialized maps (seed 42), loss = mean per-stream normalized MSE + fused-context normalized
MSE, 3 epochs, 6,144 updates, global batch 8 on 2 GPUs, AdamW lr 1e-3 wd 0, 5% warmup + cosine, clip 1, final
checkpoint, no selection. Nothing about objective, loss, positions, LR, schedule, init, epochs, batch, seeds, rendering,
generation, capture or evaluation is changed.

**Cohorts (4 x 128 prompts).**

| Cohort | Prompts | Harness (the one that produced the paper cell) |
|---|---|---|
| `codealpaca_fresh` | E2a fresh CodeAlpaca (publisher test split), matched format: `fresh_matched/data/frozen/codealpaca_confirmation.json` = byte copy of `e2a…/matched/data/frozen/codealpaca_confirmation.json` (`5b8769c0…`); warmup = original matched warmup (`3d59b5f1…`) | `experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py` (`b9c7e39c…`) |
| `code_fresh` | E2a fresh LiveCodeBench: `fresh/qwen/code_fresh.json` = byte copy of `e2a…/data/qwen/code_fresh.json` (`f48a7224…`) | canonical `experiments/paper_expansion_20260919/evaluate.py` (`ddc05c57…`), as in `p1_code_pairing_20260925/plan.json` |
| `codealpaca_original` | the paper's CodeAlpaca heldout `experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_confirmation.json` (`b296114c…`) | matched harness (same file) |
| `code_original` | the paper's LiveCodeBench cohort `experiments/dflash_phase2_20260913/data/workloads/qwen/code_confirmation.json` (`33c32784…`) | canonical evaluator |

Fresh prompts share no normalized text, Qwen token list or source id with the 16,384 fitting prompts, nor with the
original cohorts (`fresh/provenance.json`, all overlap counts 0). They were frozen by E2a on 2026-11-06 and are not used
for any choice in E2b.

**Arms.** Per cohort: refit mapped drafter, timing passes 0/1/2 (the paper's convention for a new mapped checkpoint), and
the native Qwen3-4B DFlash drafter, timing passes 0/1/2 (same session). 24 full runs, 8 bounded preflights. Transformers
BF16 SDPA, greedy, 2,048-token cap, harness timers unchanged.

**Primary result (fresh prompts).** Per fresh cohort: x_native = mean mapped request TPS over passes / mean native
request TPS over passes; τ (pooled acceptance) for both arms; mapped-vs-native output identity (128/128 expected,
greedy). Shown next to the paper cells (three-fit means: CodeAlpaca 0.905 ± 0.011, τ 4.92; LiveCodeBench 0.882 ± 0.011,
τ 5.50), the paper's seed-20260922 values, and the refit's own same-session ratio on the original prompts.

**Reproduction check (original prompts; refit vs the paper's seed-20260922 fit).** Proposed bands, to be confirmed by
the user before launch:

| | CodeAlpaca (paper) | LiveCodeBench (paper) | Criterion |
|---|---|---|---|
| R1 τ | 4.9171 | 5.5025 | \|τ_refit − τ_paper\| ≤ 0.05 on both, and mapped outputs = native outputs on 128/128 for both |
| R2 x_native with the paper's denominators | 156.811 / 171.262 = 0.9156 | 155.788 / 179.225 = 0.8692 | \|Δ\| ≤ 0.03 on both (denominators: P1 three native passes 172.81/169.96/171.01; E2 three native passes 171.68/181.29/184.71) |

Verdict: *reproduced* (R1 and R2), *τ reproduced, throughput outside band* (R1 only), or *not reproduced*. The
same-session x_native and the native drift relative to the paper's denominators are always reported. R1 is primary
because τ does not depend on timing noise (the paper's own native LiveCodeBench passes span 171.7–184.7 TPS).

**Informational, recorded but not gates:** checkpoint bit-identity with `b315bae2…`; first/final logged loss vs
5.28823 / 0.27001; the 6 preflight outputs vs the paper's preflight; Σ selected positions vs 1,447,062.

**Reporting rules.** All 24 runs are reported; none is dropped or repeated because of its value. An infrastructure
failure (crash, node fault, extraction race) is resubmitted with the identical script and recorded here. No recipe,
setting or cohort is changed after any output exists; a failed gate stops the run until an amendment is written below.

## 4. Thin wrappers (only HERE / BASE / paths / guards / source-hash bindings change)

| Wrapper | Runs (from its original path, `main()` unchanged) | Rebound |
|---|---|---|
| `e2b_collect.py` | `dflash_matched_domain_t2_t4_20260923/run_pair_collection.py` (`597ef943…`) | `HERE` → package; `artifact_paths` → the original function evaluated with the original `HERE`, so the contract (incl. the pinned path of `run_pair_collection.py`) is the paper's. Guard added: `collection_preflight_authorized` / `collection_authorized`. |
| `e2b_build_manifest.py` | `…/build_fit_manifest.py` (`972dd43f…`) | `HERE` → package (`BASE` stays the original frozen cohort). Guard: fit flags. |
| `e2b_fit.py` (torchrun, 2 ranks) | `…/fit_matched.py` (`f424bfd2…`) → canonical `paper_expansion_20260919/fit_cross.py` (`14d87939…`) | `fit_cross.HERE` → package; `fit_cross.execution_guard` → package policy; `source_hashes` stays `fit_matched.sources` (paper sources). |
| `e2b_eval_matched.py` | `…/evaluate_matched.py` (`b9c7e39c…`) | `HERE` → package (its own guard then reads this policy; its own `checkpoint()` resolves to `fits/T2_subsetmatched_codealpaca_20260922_fivew/export/overrides.safetensors`, where the refit is written); `BASE` → `fresh_matched/` for the fresh cohort only. |
| `e2b_eval.py` | `paper_expansion_20260919/evaluate.py` (`ddc05c57…`) | `HERE`, `execution_guard`; `resolve_case` swaps `eval` (+ `fresh_cohort` marker, E2a convention) for `code_fresh` only. `source_hashes` not rebound. |

Each wrapper writes `provenance/<stage>_<job>.json` (wrapper and original sha256, argv, rebinds, bundle/supplement
sha256) once its gate has passed. Every job first runs `sha256sum -c required_files.sha256` (all reused code, data and
fresh copies) so a stale or modified file aborts before Python starts.

Audits and gates: `e2b_audit_collection.py` (calls the original `audit_preflight.audit_domain('T2','codealpaca')` + paper
contract identity + preflight selection/outputs vs the paper), `e2b_audit_fit.py` (the original `audit_fit` checks,
mirrored because that function derives the config path from `HERE.parent`, + manifest identity to the paper modulo
output root + contract recomputation + fresh disjointness + rollout statistics), `e2b_release.py` (collection release
in the original schema; fit release through the ORIGINAL `release_fit_eval_preflight.py`), `e2b_fit_receipt.py`,
`e2b_audit_eval.py` (E2a-style audit + the original acceptance-trace checks, stages per-contract releases),
`e2b_verify_contracts.py` (contract diff vs the paper: collection, fit and evaluation; adapted from E2a
`verify_contracts.py`), `e2b_aggregate.py`, `e2b_fetch.py` (node scratch → Turing home, small files + checkpoint backup).

## 5. Reused files (sha256, verified locally; every job re-verifies them on the node)

| File | sha256 |
|---|---|
| `experiments/dflash_matched_domain_t2_t4_20260923/README.md` | `8c8e675da08d5e1a9a087996e5a97dd840ad3bf3e1a0e82f6b825f6b1db27143` |
| `…/run_pair_collection.py` | `597ef943172c558a61bd9e7b69aebe630f18108fb6d1171cb36652cef5d281d7` |
| `…/audit_preflight.py` | `11681776f5c6b10152fd65ec227d9ba55b6b52bed224c2981c8ecff72a276aa6` |
| `…/release_preflight.py` (schema reused) | `1a69e40bafbe50f9ef32815e12740bb22f8e4e11eb7c800274ed53f5e6ef1d4a` |
| `…/render_jobs.py` (resources copied) | `e91c4b66fc989c7efa344431a3e627f92d48f63ae675a706614ab2773443c649` |
| `…/build_fit_manifest.py` | `972dd43f7a52846c3d39f194e6c282211df8c9d19785ab2e0b09f3d971780de1` |
| `…/fit_matched.py` | `f424bfd29125ba41b85ac1254e6aa76a1ed529f05c3467c3c6efcd6c3eb0d1ab` |
| `…/render_fit_eval_jobs.py` (resources copied) | `d6b1ee27ff4d5cb3100327430133988da21e7c6a907f9e07e7cb4083bad4a307` |
| `…/evaluate_matched.py` | `b9c7e39c65db3456e2ba527e2e5008e73d21141db992cc9a95cfbc2fb4dc326f` |
| `…/audit_fit_eval_preflight.py` | `1969381e4ee5c179e267996b1ad7b6fd188557b6b49e687b808c53374d635513` |
| `…/release_fit_eval_preflight.py` | `9a92a02d613db85b032b0a51f838edb66d1d3aad16cec12772f9106319b36600` |
| `…/results/summary.json` | `37faf0d4549d8fb040508f70ef451961c9c939a71f4b32c6239313504395825a` |
| `experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md` | `c4f34d2be1772ff1d0b8e6860d52b0b1cbcf6f4b9b108f122e56260da8b5ab46` |
| `experiments/paper_expansion_20260919/evaluate.py` | `ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f` |
| `…/common.py` | `65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20` |
| `…/collect_missing.py` (capture) | `b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5` |
| `…/fit_cross.py` | `14d87939e4aef9e366de0a17d60fa1f4a4f1a836e44780fb7205c481b4671881` |
| `…/cross_data.py` | `bbf190941848e8ac7ed75ce3548947750925681077ea5148d2ccdfdf9d412148` |
| `experiments/dflash_phase2_20260913/interfaces.py` | `92a297ad646f2e9ab76d17032229787ae2a6970c66b2a01b67ac841f29d54e4e` |
| `…/common.py` / `assets.py` / `runtime.py` | `1f9e3d85…` / `6693d0aa…` / `e2b769be…` |
| `…/configs/T2.json` | `be19ce9f2bd1b2b8065638a09affaf4ee432759bc2734e6db0882d2cee1f3bfb` |
| `experiments/dflash_transformers_20260912/upstream/dflash/model.py` | `f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e` |
| `experiments/dflash_mse25_20260914/sampling.py` / `dflash_mse50_20260914/sampling.py` | `49f079cb…` / `33bebd63…` |
| frozen `release_receipt.json` / `codealpaca_train.json` / `_confirmation.json` / `_warmup.json` | `98a04a7d…` / `9f32b03aff1e0e3f87973144a28ffcff7fe756e98925ebbd10f64e08d40cdb26` / `b296114c…` / `3d59b5f1…` |
| E2a `e2a_eval.py` / `e2a_eval_matched.py` / `make_jobs.py` / `verify_contracts.py` / `audit_preflights.py` (patterns adapted) | `2e841ed6…` / `0dd54715…` / `be08722e…` / `75b5cb83…` / `8afc07d0…` |
| `rebuttal/runs/node_stage_20261106/build_code_bundle.py` (not edited) | `954dde73beca229dfe1a9d95b96a5aa3911dc68749362f864b0335ace7cc422a` |
| `experiments/p1_code_pairing_20260925/plan.json` | `b4d049527d6712a3453eef852468b135c31abbfb6f176966c8aed1c6133c992b` |

Full 64-character values for every file a job depends on are in `required_files.sha256`.

## 6. Deviations

**Scientific: none.** Operational adaptations, none of which can change a rollout, feature, fit or timing:

1. Outputs, releases and the policy live in this package (HERE rebinding); the original package is never written.
2. The collection audit/release covers one domain (6 preflight records) because only CodeAlpaca is refit; the original
   per-domain function is called unchanged (the original `main()`/release expect both domains, 12 records).
3. The fit-preflight audit mirrors `audit_fit` instead of calling it (config path derived from `HERE.parent`).
4. Stricter gates than the original: a policy flag for collection (the original had none), collection-contract identity
   with the paper, manifest identity, contract recomputation, required-file hashes in every job.
5. Python `/home/yashas.kotre/.venv` (moved from `~/opsd/.venv` on 2026-10-06; identical versions, see section 2).
6. Code ships as the shared rebuttal code bundle plus `dist/e2b_supplement.tar` (frozen cohort files; the 43 MB train
   manifest exceeds the bundle's 8 MiB file limit), instead of the original per-package archives.
7. CPU-only audit/receipt/fetch jobs use 2 CPUs and no GPU (the September audit job used 16 CPUs and was billed a GPU).
8. Evaluation jobs carry `timeout` (E2a convention). Same-session native passes on the original prompts are an added
   control; no AR control is run (not needed for x_native).
9. The fit job uses **2 GPUs**, unlike the generic one-GPU rule: the unchanged fitter asserts `WORLD_SIZE == 2` and the
   global batch of 8 is 2 ranks x 2 micro-batches x 2.

## 7. Cost (from recorded runs; `schedule.json`)

| Stage | GPU jobs | Basis (sacct, node08) | GPU-h |
|---|---|---|---|
| collection preflight | generate_pf, capture_pf (1 GPU) | 36598 2:12, 36599 0:49 | 0.05 |
| collection | generate_w1, generate_w2, capture (1 GPU) | 36610 1:08:59, 36611 0:44, 36612 27:09 | 1.61 |
| fit preflight | fit_pf (2 GPUs) | 36691 0:12 + manifest build | 0.03 |
| fit | fit (2 GPUs) | 36696 6:54 (training 405 s, 0.225 GPU-h; `results/summary.json`) | 0.23 |
| eval preflights | 8 (1 GPU) | 36753/36755/36756 0:38–0:54; E2a 58322–58351 0:38–1:04 | 0.13 |
| eval full | 24 (1 GPU) | CodeAlpaca mapped 36797/36806/36799 5:19–5:30, native 36804 4:49 and P1 37613/37614/37635 4:50–4:55; LiveCodeBench mapped P1 37619/37620/37599 7:49–8:11; fresh LiveCodeBench ~9 min (E2a T1 fresh 11:16–11:39 vs ~10 original) | 2.74 |
| **total** | 39 GPU jobs + 8 CPU-only jobs (2 CPUs) | | **4.8 (6.0 with 25% contingency)** |

Consistent with plan.md (E2b: 6 GPU-h) and the recorded costs in `ICLR_v2/audit/cost_data.json` (T1 NuminaMath
end-to-end 5.04 GPU-h with longer responses) and `fit_times.json` (cross-model fit 0.60 GPU-h for NuminaMath).
Wall time ≈ 2.7 h of compute plus review gates. Peak use: 2 GPUs (fit), 4 GPUs (eval lanes; lane 3 runs only 8-CPU
canonical jobs, so at most three 18-CPU allocations share node08).

## 8. Shipping

**Code bundle (lead agent).** Add to `TREES` in `rebuttal/runs/node_stage_20261106/build_code_bundle.py`:

```python
    # E2b: 25% position sampler used by collect_missing.capture / audit_preflight, and the half sampler it loads
    ('experiments/dflash_mse25_20260914', 1, {'.py'}),
    ('experiments/dflash_mse50_20260914', 1, {'.py'}),
```

then `python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/e2b_t2_refit_20261107`
(the import check covers `e2b_eval.py`, `e2b_eval_matched.py`, `e2b_audit_eval.py`). Already covered by the existing
TREES: the t2_t4 and matched-domain package scripts (depth 1), `paper_expansion_20260919`, `dflash_phase2_20260913`
(+ configs, workloads), the pinned upstream DFlash. **Not** coverable by TREES: the frozen cohort files
(`codealpaca_train.json` is 43 MB > `MAX_BYTES`), shipped as `dist/e2b_supplement.tar` (sha256
`5adfe1bc1dea71416e3313a6fb486eaafece98594015bb77a013d56a8e4a64af`; `dist/` is excluded from the bundle).
`test_cpu.py` simulates exactly this bundle (with and without the additions) and runs the builder's own IMPORT_CHECK.

**Turing layout.** `~/spec_decode/rebuttal/e2b/{code_bundle.tar, e2b_supplement.tar, jobs/, submit_*.sh, fetch/}`;
logs in `~/spec_decode/rebuttal/logs/e2b-*`. Node: `/tmp/yashas.kotre/spec_decode` (models already staged and
hash-verified; every job checks `model_staging/rebuttal_stage_receipt.json`).

## 9. Runbook (ordered; each gate must pass before the next flag is set)

Common step **S(flag)**: set that flag to `true` in `execution_policy.json` (append date + approval to `note`), rebuild
the bundle, upload it to `~/spec_decode/rebuttal/e2b/code_bundle.tar`, verify its sha256 on Turing. Fetched outputs
appear in `~/spec_decode/rebuttal/e2b/fetch/rebuttal/runs/e2b_t2_refit_20261107`; pull them to a directory outside the
repository (e.g. `~/rebuttal_fetch/e2b/`), called `<copy>` below.

0. **Before anything:** user approves sections 3 (incl. the R1/R2 bands) and 7; record the reservation in
   `turing_budget.json`. Locally `python3 prepare_package.py --check` and `python3 test_cpu.py --slow` (27/27). Add the
   TREES lines, build, upload bundle + `dist/e2b_supplement.tar` + `jobs/` + `submit_*.sh`; check sha256 on Turing.
   Confirm our other rebuttal jobs leave the needed GPUs free (4-GPU share).
1. **S(collection_preflight_authorized)** → `bash submit_collection_preflight.sh` (generate_pf → capture_pf → CPU audit →
   CPU fetch). The job logs print `/tmp` free space; the full collection needs ≥ 130 GB (features ≈ 96 GB).
2. **Gate G1:** `python3 e2b_verify_contracts.py --stage collection <copy>` must print IDENTICAL (digest 61575f88…);
   the audit log must say `G1_MACHINE_AUDIT_PASSED`; read the 6 decoded outputs and their comparison with the paper in
   `<copy>/validation/T2_codealpaca_collection_machine_audit.json`; then
   `python3 e2b_release.py --stage collection --machine-audit <copy>/validation/T2_codealpaca_collection_machine_audit.json --auditor NAME --note "..." --confirm-zero-unresolved-disagreements`
   (add `--acknowledge-output-differences` only after reviewing any difference from the paper's preflight text).
3. **S(collection_authorized)** (optionally also `fit_preflight_authorized`) → `bash submit_collection_full.sh`
   (generate_w1 → generate_w2 afterany → capture afterok; disk guard aborts before work if `/tmp` is short).
4. **Fit preflight:** S(fit_preflight_authorized) if not set → `AFTER=<capture job id> bash submit_fit_preflight.sh`
   (manifest build checks the complete 16,384-record collection, then 2 updates; CPU audit; fetch).
5. **Gate G2:** `python3 e2b_verify_contracts.py --stage fit <copy>` (manifest identical to the paper modulo output root,
   collection key 61575f88…, contract formula reproduced); review `<copy>/validation/T2_codealpaca_fit_machine_audit.json`
   (`G2_MACHINE_AUDIT_PASSED`; informational Σ positions vs 1,447,062); then
   `python3 e2b_release.py --stage fit --machine-audit <copy>/validation/T2_codealpaca_fit_machine_audit.json --note "..." --confirm-zero-unresolved-disagreements`.
6. **S(fit_authorized + evaluation_preflight_authorized)** → `bash submit_fit_full.sh` (fit → receipt → fetch, which
   backs the checkpoint up to home) and `AFTER=<fit_receipt job id> bash submit_eval_preflight.sh` (8 bounded runs in
   lanes, then fetch).
7. **Gate G3:** `python3 e2b_audit_eval.py <copy> --dry-run`; review; then
   `python3 e2b_audit_eval.py <copy> --reviewer NAME --note "..." --confirm-zero-unresolved-disagreements` (stages 16
   releases: 4 matched + 12 canonical per-pass) and `python3 e2b_verify_contracts.py --stage eval <copy>` (must print
   CONTRACTS IDENTICAL…; allowed differences only prompt file, checkpoint, timing pass, the P1-copy harness hash).
8. **S(evaluation_authorized)** → `bash submit_eval_full.sh` (24 runs, 4 lanes; re-render with
   `python3 make_jobs.py --node node08 --lanes N` if fewer GPUs are free).
   If a chained job fails, its `afterok` dependants stay pending with `DependencyNeverSatisfied`; the operator cancels
   them, fixes only the infrastructure cause, and resubmits the identical script (recorded under Amendments). Node
   outputs are never deleted.
9. **Report:** pull the `eval_fetch_full` output, `python3 e2b_aggregate.py <copy>` → `summary.json` (cells, reproduction
   verdict, missing/stray runs). Record GPU-hours from sacct in `turing_budget.json`; add an `experiment_logs/` entry and
   a completion section here (job ids, checkpoint backup path, verdict).

## 10. Files

`e2b_common.py` (constants, paper identities, helpers) · wrappers `e2b_collect.py`, `e2b_build_manifest.py`,
`e2b_fit.py`, `e2b_eval_matched.py`, `e2b_eval.py` · gates `e2b_audit_collection.py`, `e2b_audit_fit.py`,
`e2b_release.py`, `e2b_fit_receipt.py`, `e2b_audit_eval.py`, `e2b_verify_contracts.py` · `e2b_fetch.py`,
`e2b_aggregate.py` · `prepare_package.py` (fresh copies, `reference/`, `required_files.sha256`, `dist/e2b_supplement.tar`)
· `make_jobs.py` → `jobs/*.sbatch` (47), `submit_{collection_preflight,collection_full,fit_preflight,fit_full,eval_preflight,eval_full}.sh`,
`plan.json`, `schedule.json` · `test_cpu.py` · `execution_policy.json` (all false) · `fresh/`, `fresh_matched/`,
`reference/`.

## Amendments

None.

### Amendment (2026-11-07, operational)
Three full evaluation jobs and one fetch job failed within 1 s at the `required_files.sha256` check: another job was
re-extracting the same supplement at that moment (GNU tar unlinks and recreates files). All job scripts now run that check
under the shared extraction lock with up to 6 retries; the failed jobs were resubmitted unchanged otherwise. No evaluation
output was produced by the failed attempts.
