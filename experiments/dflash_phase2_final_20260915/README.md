# Final Phase 2 execution package

Prepared for the approved five-map recipe and the 15 September client-count change. **No jobs have been submitted by this package.** CPU tests and syntax checks are complete; new GPU validation and manual sample review remain required. The presence of scripts is not a claim that all runtime combinations have passed.

## Scope

| Transfer | Serving clients | Methods | Datasets | Full cells |
|---|---|---|---|---:|
| T1 | 1, 8, 16, 32 | AR, native DFlash, mapped DFlash | Math, GSM8K, Code, Chat separately | 48 |
| T2 | 16 | AR, native DFlash, mapped DFlash | All four separately | 12 |
| T3 | 16 | AR, mapped DFlash; native unavailable | All four separately | 8 |
| T4 | 16 | AR, native DFlash, mapped DFlash | All four separately | 12 |

80 serving cells, 10,240 requests at 128 per cell. Standalone Transformers cohorts and preflights are additional. Client counts are concurrent requests, not GPU counts. Each serving arm uses one GPU and one persistent vLLM engine across its cells. Data generation uses Transformers with batches of eight; capture uses causal Transformers teacher passes. MSE fitting uses two GPUs, not vLLM.

Recipe: 16,384 unique original training prompts, response cap 4,096, fixed 25% prompt/response supervision, five Xavier-seed42 rectangular maps, normalized layer+context MSE, 3 epochs, final checkpoint, AdamW LR0.001, global batch8 (2 GPUs × 2 examples × 2 accumulation microbatches), clip1, zero weight decay, 5% warmup/cosine. The imported original `Interface` and `Reconstruction` implement the maps and loss. T1 reuses `T1_mse25_n16384_e3_lr0.001` exactly; it is never retrained here.

`prompts.json` contains the original 16,384 T1 group IDs in their original order and exact saved user text, extracted from the original NuminaMath training JSONL and matched against the original T1 manifest. It preserves the original Qwen prompt IDs as a template check for T2. No train examples are selected by model outcome. Each different target renders its own pinned chat template; no thinking is requested. Original source data SHA is retained. Existing compatible target rollouts can be imported with `reuse.py`; generation fills only missing records. Do not silently use a different prompt suffix or source teacher rollout as a new target's trajectory.

## Files

- `contract.py`, `manifest.json`: recipe, source fingerprints, 80-cell inventory, validation gates.
- `prepare.py`: asset audit, Slurm script creation and manually reviewed gate release; never submits or cancels jobs.
- `prompts.json`, `reuse.py`, `data.py`: exact prompt cohort, optional validated trajectory reuse, generation and paired feature persistence.
- `fit.py`: resumable two-GPU original-objective MSE optimization and folded export.
- `export.py`: materialize the chosen draft body, frozen source embedding/head and effective fusion for vLLM.
- `standalone.py`, `check_standalone.py`: Transformers inference and complete raw-token agreement audit.
- `bootstrap/sitecustomize.py`, `server.py`, `serving.py`: worker integration, streaming service and per-dataset closed-loop client.
- `audit.py`, `report.py`: raw output/finish-reason comparison, counter extraction and comparable serving tables.
- `test_contract.py`: CPU regression tests for scope, gate concurrency, counter subtraction, original cohort uniqueness and recipe.
- `artifacts/T*/scripts/*.sh`: 66 generated stage scripts. Nodes are placement defaults, not reservations; regenerate for the actual staged node. Stage outputs stay under that node's own `spec_decode` directory.

## Before execution

Stage this package, its original upstream dependencies, pinned model snapshots and existing T1 checkpoint on the chosen node. All runtime paths are inside the own `spec_decode` workspace; `/home/yashas.kotre/opsd/.venv/bin/python` is used read-only. T3/T4 assets absent locally must be audited on the remote execution node. No other user's jobs may be changed.

Generate scripts and perform the actual asset hash audit on the execution node:

```bash
python experiments/dflash_phase2_final_20260915/prepare.py --pair T2 --node node08 --prompts experiments/dflash_phase2_final_20260915/prompts.json
```

Repeat for the other pairs. `--scripts-only` skips weight hashing and is only for source preparation; its receipt is not a passed asset audit. Check resource availability, charge estimated GPU-hours and reserve against the existing budget before any `sbatch`. Scripts are deliberately not auto-submitted. Do not submit every arm simultaneously without enforcing the global eight-GPU assistant cap and the current group cap.

## Stage order

For T2–T4:

1. Audit compatible cached rollouts/features and stage assets. If importing trajectories, use `reuse.py` with an explicit target revision, cap and original IDs. Existing feature tensors are not accepted by filename alone.
2. Run `generate-small.sh`. Manually inspect the short/medium/long template, response and cap cases, then release `generation`. Run `generate.sh` to complete only missing trajectories.
3. Run `capture-small.sh` on the saved small trajectories. Audit layer indices, source/target positions, alignment and finite features. Release `capture`, then run `capture.sh`.
4. Run `fit-small.sh` (two GPUs). Audit the original loss, finite gradients and folded versus explicit map agreement. Release `fit`, then run `fit.sh`. It resumes its own immutable checkpoint, saves every128 steps and exports only the final epoch. It does not start from a co-author checkpoint.
5. Run `export.sh`.

For T1, begin with `export.sh` using the completed selected checkpoint; no generation/capture/fit stages are created.

For each pair after export:

6. Run all `standalone-*-small.sh` arms, then `check_standalone.py --pair Tn --preflight`. Manually investigate every disagreement; release `standalone` only when the declared contract is resolved. Run full standalone arms and the same checker without `--preflight` if those cohorts are required; reuse existing T1 standalone measurements instead of scheduling unnecessary repeats after confirming their contracts.
7. Run all `serving-*-small.sh` arms, then `audit.py --pair Tn --preflight`. The gate includes caps1/16/64/2048 and up to32 simultaneous requests using distinct request IDs. Repeated source prompts exercise recycling of request slots across all four workloads. T4's existing bridge/unit tests must also pass, and inspect tokenizer split/merge, Unicode tail, early EOS and interleaved-history cases. This is not established by a same-tokenizer check.
8. Release `serving` only after manual audit, then run full `serving-*.sh`. All methods in a comparison must use the same node/GPU class and engine settings. Finally run `audit.py --pair Tn` and `report.py --pair Tn`.

Release example (replace the note with the actual audit):

```bash
python experiments/dflash_phase2_final_20260915/prepare.py --pair T2 --node node08 --release serving --audit-note 'Actual reviewed examples and disagreement resolutions'
```

The command requires a passed checks file with the current source/config fingerprint. It cannot turn failed checks into passed checks. Updating the implementation invalidates old releases. Historical BF16 AR differences are not automatically waived by this package; unexplained differences stop the corresponding new full stage.

## Runtime and measurement contract

The existing pinned DFlash Transformers generator/verifier is reused. T4 uses the existing explicit cross-tokenizer port; its code is custom, not an official upstream feature. The vLLM service reuses our source embedding/head isolation and the archived T4 sequence bridge. Their runtime API compatibility still needs GPU confirmation on the installed vLLM. No new singleton token-ID approximation is introduced.

All serving methods use BF16, FLASH_ATTN, batch invariance, synchronous scheduling, compilation mode0 and FULL_DECODE_ONLY CUDA graphs, max32 active sequences, 8,192-token batch budget, target config context limit, greedy temperature0/top-p1/top-k−1, 2,048 output cap and the same target stop IDs. This graph profile is explicit and differs from some historical FULL graph cells; those cells are not silently reused. Llama native/source drafts were pretrained with block10; this campaign's common block16 is an explicit deviation that must remain in the paper.

Warmup uses disjoint prompts and exercises the requested concurrency. The prefix cache is reset before every measured cell. JIT events during timing invalidate a cell; invalid raw output is preserved for inspection, never silently overwritten or presented as a result. Engine metadata and raw counter snapshots remain attached. Source/checkpoint hashes identify every mapped arm.

Aggregate TPS = returned target tokens / workload wall time, including drain. Mean request TPS and pooled request TPS are separate. Request latency starts when a client slot is acquired, excluding semaphore wait; TTFT is the first nonempty streamed chunk; TPOT divides the remaining elapsed time by remaining tokens, so it is a client-observed streaming statistic. Report p50/p95 latency and TTFT/TPOT explicitly. Counters retain positional acceptance lists; the reported proxy is `1 + num_accepted_tokens / num_drafts`. It is not automatically identical to committed tokens per step at EOS/cap boundaries. Compare full token IDs and finish reasons against the same engine's matched AR arm; missing/disagreeing controls produce no comparative headline ratio.

## Cross-tokenizer coverage qualification

T4 reuses the archived conservative shared-prefix alignment: round-trip-stable prefix text, matching source token prefix and source labels. It selects a fixed quarter of **eligible shared prefix endpoints**, separately within prompt and response. It excludes the first position/final position and endpoints rejected by the upstream alignment contract. This is not literally25% of all Llama tokens. Save the eligible population and selected positions to make this difference visible. No interpolation or independent source generation is used. Full-prefix alignment/tokenization can be expensive; measure that one-time cost before full collection.

## Validation status

CPU tests and Python/shell syntax checks pass. New generation/capture/fit and concurrency GPU gates have **not** run. The T3/T4 assets and runtime integration must pass the listed audits before claiming launch readiness or correctness. No experimental results or new speedups are generated by code preparation.
