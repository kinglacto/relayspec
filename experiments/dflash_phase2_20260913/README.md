# Phase 2 — section 6 implementation

**Full runs prepared, not launched. Small GPU preflights completed:** see [audit and blockers](validation_audit/README.md). Scope is [phase2.md](../../phase2.md), section6 P1–P5. T1/T3 saved cohorts and available model paths have been audited; full Transformers feature extraction is still unrun. T2 rollouts are now complete. T4 has a separate [sequence-bridge implementation and readiness receipt](t4/README.md). Full extraction and fits remain unlaunched.

## Exact scope

| Part | Implemented manifest scope |
|---|---|
| P1 | T1/T2/T3: five-W MSE/AUF/decay7; **native-drafter body-only r128** AUF/decay7. 15 fits, four128-prompt tasks per fit. AR/native/initializer controls |
| P2 | **T1 and T3 only**: direct fusion, BA28/56/128, joint W × AUF/decay7. 20 additional fits, math/code128 each |
| P3 | T1 five-W AUF: N4096 at anchors8/24/32/64/128; A32 at N8192/12288/16384. Seven additional fits, reused4096/A32 base |
| P4 | Training-only three-loss geometry; 13 T1 +3 T3 interventions, with two additional hook controls. Two optional extra-rank slots remain unallocated |
| P5 | T1 AR/native/mapped, clients1/4/8/16/32,512 mixed requests. Real vLLM loopback HTTP streaming. Separate scope/runtime gate; no router training |

Default manifest: **42 fits**, 250 executable stages including extraction, controls, probes/exports and serving. These are stage records and generated shell scripts, **not submitted Slurm jobs**. T4 is excluded by default. `plan.py --include-t4` describes its five P1 fits, but execute them with **`t4/launch.py`**, not the generic identical-vocabulary runner. The dedicated launcher includes the tested sequence bridge. P2 never expands to T2/T4.

Body-only uses the target-compatible native drafter, with frozen native fusion and no five-W interface. It trains only q/k/v/o and gate/up/down LoRA, r128/alpha256/dropout0. Width-changing transfer and body-only therefore use different backbones, explicitly identified in results. There is no hybrid option.

## Files

- `plan.py`, `setup/manifest.json`, `scripts/*.sh`: deterministic scope, deduplication and dependencies.
- `configs/T1.json`…`T4.json`: explicit asset/model/layer/data contracts. Known Qwen paths/revisions are populated from existing provenance; unresolved fields are null, not guesses.
- `prepare.py`: import saved IDs from JSONL with an explicit field schema; preserve raw provenance; no decoding or retokenization.
- `adopt_cache.py`: explicit tensor-field adapter for complete audited Transformer caches. Rejects sparse context and mixed backends. No source mutation.
- `readiness.py`: inventory missing paths, cohort count, overlap and pins. Does not create approval receipts.
- `capture.py`, `data.py`: Transformers paired prefill; one dense target context, source vectors only at32 selected positions. Equal native/transfer feature streams share tensor storage. A small mmap LRU reads training records.
- `interfaces.py`, `assets.py`, `train.py`: rectangular five-W/BA/joint/fusion, body-only PEFT, MSE and pinned AUF/CE wrapper; two-GPU fitting, one epoch, batch8, final export, resumable optimizer state.
- `runtime.py`, `evaluate.py`: unchanged pinned upstream DFlash generation/verification with an explicit target facade for source draft embeddings/head. Real target forward uses its own head. Folded overrides do not replicate frozen draft weights per checkpoint.
- `probes.py`: source/context geometry, SVD/energy, cached leading singular directions, source-alignment diagnostics, rank/branch/subspace exports and RMS hooks. Probe geometry uses training positions only.
- `serve_export.py`, `vllm_runtime.py`, `serve_server.py`, `serve.py`, `counters.py`: folded transfer export, source E/H ownership, canonical vLLM engine/verifier, cold-JIT exclusion, streaming latency/throughput and canonical acceptance counters. Small GPU serving checks passed for AR/native/mapped at all five client counts.
- `scheduler.py`, `worker.py`, `run.py`: generated Slurm allocation scripts and bounded ready-job queue; no code submits allocations. Two workers with four GPUs each, guarded by shared-file locks. Completed stages are not repeated. Failed/stale claims need inspection before explicit reset.
- `collect.py`, `report.py`: scientific JSON snapshots only, conflict preservation, completed128-prompt rows, mean request TPS and matching native/AR ratios with paired bootstrap intervals, acceptance, parameters and separate fit times. Once measured rows exist, report.py writes the detailed Phase2 experiment log; no scientific run log is created for preparation alone.
- `bundle.py`: source-only staging archive, excluding model weights, features and runtime logs.

## Training and inference contract

N4096,32 anchors,one epoch,512 optimizer updates; batch8 =2/GPU ×2GPUs ×2 accumulation. AdamW1e−4,wd0,clip1,5% warmup/cosine,seed42. Scaling changes only N or anchors. No hidden continuation, dev selection or extra epochs. MSE selects32 response positions; AUF/CE use32 **blocks**, so supervision and compute are deliberately different and must be disclosed.

Decay uses the existing pinned upstream implementation, gamma7. AUF imports `experiments/dflash_auf32_20260912/objectives.py` unchanged. It includes the first error and ignores later labels, with detached support. MSE is per-layer relative error plus post-fusion/RMSNorm relative context error, equal example weighting. Full formulas are in phase2.md.

Full W uses seeded rectangular Xavier initialization; direct fusion starts at the same folded function; joint W starts block-diagonal. BA is a truncated-SVD **replacement**, scale1, no identity/residual path. Deployment folds linear mappings into fusion. Train and export retain the source fusion normalization. Model/body kernels come from the existing pinned source tree, not a new draft-network implementation.

Standalone: Transformers BF16 SDPA,greedy,nonthinking,128 prompts/task,cap2048. Target-native body control uses native features/head/embeddings; transferred draft uses source E/H but **never a live source transformer**. P5: vLLM compile3,graphs/default async support,warmed,capacity32,clients1/4/8/16/32. Prefix cache is reset before timing. Compilation during measurement preserves a cold diagnostic and fails timing release; it is not silently reported.

The dense body-only PEFT CPU test disables the unused torchao quantization dispatcher because local torchao0.15 is below the installed PEFT requirement. Production code does not patch PEFT or torchao. Local tests do not certify remote kernel compatibility. The local environment differs from the pinned remote one. Before the first large run, complete and manually audit the real model gates under that environment.

## Prepare and inspect, without launching

From the repository root:

```bash
python3 experiments/dflash_phase2_20260913/plan.py
python3 experiments/dflash_phase2_20260913/readiness.py
python3 -m pytest -q experiments/dflash_phase2_20260913/tests
python3 experiments/dflash_phase2_20260913/run.py --job T1_fivew_auf_n4096_a32 --show-command
python3 experiments/dflash_phase2_20260913/scheduler.py --account priyesh.shukla --partition u22 --nodes node08 node09
python3 experiments/dflash_phase2_20260913/bundle.py
```

`readiness.py` writes machine-readable missing-asset reports. Reconcile Qwen checkpoint revisions with the saved rollout revisions before selecting a cohort. T2's target4B cohort and T3's full draft/cache contract are not established by the inventory. T4 needs the existing tokenizer bridge code, its revisions and an audited alignment/verification contract; there is intentionally no generic vocabulary-ID fallback.

A normalized cohort is JSON with `target_revision` and ordered `rows`, each containing `id`, `token_hash` and `tokens_file`. A token file holds `full_ids` and `prompt_length`. Token hash is canonical compact-JSON SHA256 of the full ID list. Evaluation files are lists of128 `{id,messages}` records; warmup is a separate disjoint list. IDs must retain the shared dataset/split identity, not per-run renumbering. Raw-file hashes and generation metadata remain with the cohort.

Example explicit JSONL field schema (replace names with audited actual fields):

```json
{
  "target_revision": "PINNED_TARGET_REVISION",
  "response_cap": 4096,
  "id_key": "id",
  "full_ids_key": "full_ids",
  "prompt_length_key": "prompt_length"
}
```

`adopt_cache.py` accepts an audited manifest with backend/model revisions/layers and per-record `fields`. Each field declares `{file,sha256,path}`; `path` is a list of dictionary keys/list indices into the tensor payload. Required fields: full_ids,prompt_length,positions,target_context,native_context,paired_target,paired_source. This makes schema conversion reviewable instead of guessing co-author field names.

## GPU gates before any later launch

All full stages require a receipt at `validation/T*/{capture,train,eval,probe,serve}.json` with `passed`, `manual_audit`, current `contract_sha256`, current `code_sha256`, and the actual evidence/review notes. **No receipt is generated automatically.** Configuration/code changes invalidate receipts. Fill `required_pin_files` with the exact canonical model/source manifests and hashes, not just mutable model names.

The `--preflight` entry points run small checks only, once assets are staged. Capture persists8 examples under `cache/T*/preflight`; train performs one global8-example update at the production schedule's initial learning rate, in `validation_fits/`; eval uses short/mid/long prompt representatives and compares greedy output with the real target's AR reference. Probe geometry/exports additionally need audited folded-function, projection and hook controls. Audit all materially distinct architectures/losses and all observed disagreements. An all-pass unit test is not the large-run gate.

The queue also requires `authorization.json` in a **shared** `PHASE2_SHARED_QUEUE` with an explicit `launch_authorized` flag and current manifest hash. Serving additionally needs `serve_authorized` and the pair's `scope_serve_authorized`. None are supplied now. Before any future submission, reconcile the existing600GPU-hour ledger and other assistant jobs; reserve the allocations without exceeding the total8GPU cap. The worker cap alone cannot account for unrelated allocations.

Set `SPEC_DECODE_ROOT` to the project root on each node, activate its verified environment, and share the queue directory across nodes. Jobs have explicit pair affinity: T1 on node08, T2/T3 on node09. The worker refuses jobs assigned elsewhere, so training, dependent exports/probes and evaluations use the same node-local artifacts. Stage the required immutable inputs once per pair. Changing affinity later requires synchronizing that pair's dependency artifacts first; a `.done` file alone is not evidence of local checkpoint availability. This preparation does not copy large caches or modify current jobs.

## Remaining release work

1. Resolve T2's full training cohort and T3's missing native-drafter controls; T1/T3 saved cohorts are audited and staged.
2. Preserve completed GPU preflight evidence and its BF16 numerical qualifications; perform the still-unrun full feature extraction only after authorization.
3. The earlier T4 singleton/target-token audit is superseded by the actual sequence-bridge/source-token contract in [t4/README.md](t4/README.md).
4. P5 full-run scope acceptance. The small pinned vLLM transfer checks passed; no routing training is needed.
5. Before submission, fit/eval-rate calibration and budget reservation; before paper reporting, collect all complete rows and source/per-run costs.

The requested preparation includes runnable entry points and unit-tested core math. These remaining data/runtime checks are real prerequisites, not assumed successes or launched work.


## Required T1 EAGLE-3 extension

The current generated manifest predates this added requirement. EAGLE-3 must be included in T1 standalone (four tasks ×128 prompts, Transformers) and P5 vLLM serving (clients1/4/8/16/32). P5 now has20 configurations across AR/native DFlash/mapped DFlash/EAGLE-3. Reuse `model_staging/eagle3_qwen3_8b/download_manifest.json` and existing EAGLE integrations, keeping the same base Qwen3-8B target and workload. Nine additional evaluation cells, no fitting. The dedicated T1 EAGLE integration and preflight are **pending**, not covered by completed DFlash/T4 gates; do not describe the entire expanded phase2 suite as launch-ready yet. Full scope and reporting contract are in section6 of `phase2.md`.
