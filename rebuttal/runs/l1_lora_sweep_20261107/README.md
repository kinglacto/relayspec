# L1–L3: tuned drafter-LoRA vs. maps (with S1 data regeneration). Pre-registered 2026-11-07, prepared and not launched

Plan items **S1, L1, L2, L3** ([`../../plan.md`](../../plan.md) §3.0/§3.3). The package answers:

| Reviewer × point | Question | Item |
|---|---|---|
| **aBh8 W1** (weak reject): "LoRA-tuning the drafter is the comparison that matters" | After *each* method gets its own learning rate, how do the five per-stream maps compare with drafter-body LoRA at several ranks? Is the Table 21 gap (maps HM 1.445 vs. body LoRA 1.418) an LR artifact? | L1 |
| aBh8 W1 ("the frozen drafter does not buy much") | At equal trainable parameters (rank-128 maps, 3.28 M, vs. body LoRA r11, 3.15 M), which adapts better? | L2 |
| aBh8 W1 | Do the maps add anything when they are trained together with a drafter LoRA? | L3 |
| **UbxB W1/Q1**, **24zd W1/Q1** | Was the direct fusion-projection update (`fusion_delta`, Table 21 HM 1.263) tuned with its own learning rate? | L1 |

Nothing has been submitted. Turing was used read-only: `ls`, `cat`, `sha256sum`, `sacct`, `sinfo` and `df`, plus `find`, `du`, `squeue` and one `python3` call that only read JSON files. Every flag in
[`execution_policy.json`](execution_policy.json) is `false`. The design below was fixed before any S1, L1, L2 or L3 output existed.
After the first job is submitted, nothing in §2 may change. Any later change must go in an amendment section that records its date and reason.

## 1. What Table 21 used, and what has to be regenerated

Table 21 is `ICLR_v2/generated/placement_rows.tex`, rendered by `ICLR_v2/build_expansion.py` from
`experiments/paper_expansion_20260919/results/<d>_architecture_greedy.json`. Its setup was:

- **Fits:** the E2 placement study, `experiments/paper_expansion_20260919/fit_lora.py`.
  - Kinds: `maps_full`, `fusion_delta`, `body_r128`, `joint_auf` and `maps_r128`.
  - Data: the two training subsets 43 and 44, 4,096 examples each.
  - Recipe: AUF loss, 32 anchors, 512 updates, global batch 8 (2 GPUs × microbatch 2 × accumulation 2), AdamW with LR 1e-4 and weight decay 0, 5% warmup then cosine, gradient clipping 1, seed 42, final checkpoint.
- **Evaluation:** `experiments/paper_expansion_20260919/evaluate.py`.
  - 128 Table-2 prompts, from `experiments/dflash_auf32_20260912/setup/<d>_eval.json`.
  - Transformers BF16 with SDPA attention, greedy decoding, **2,048-token cap for all three targets** (KiCad included: 111/128 cap hits). Two 64-token warmups.
  - Timing passes: `maps_full` 3 per checkpoint, every other placement 1. Native: 3 passes.
  - ×native = mean request TPS ÷ mean native TPS. HM is the harmonic mean over the three targets.
  - The KiCad 8,192-token results come from older placement runs and the EAGLE evaluation, not from Table 21.

**Lost (scratch purged):** the 30 Table 21 fits, every E2 LoRA feature tensor, the E2 manifests, and the newly collected
E2 rollouts for math and NanoCoder.

**Preserved, and exactly recoverable** (all checks below run locally with `prepare_reference.py`):

| Asset | Source | Verification |
|---|---|---|
| The six E2 fit manifests (item order, IDs, lengths, prompt hashes) | rebuilt from `prompt_data/4b_<d>_subset{43,44}.json`, `validation/cache_reuse_4b_<d>_approved.json`, the 21-Sep cleanup audits (lengths of every new record) and the tokenizers | `digest()` equals the `manifest_contract` in every E2 fit summary, **6/6** |
| Token IDs of the records E2 reused from the original cohort (math 3,267, NanoCoder 1,658, KiCad 1,848) | `experiments/eagle_repeats_20260925/tokens/<d>_reused.json.gz` | verified 2026-09-25 against the historical EAGLE paired token hashes |
| Token IDs of **all** KiCad subset-43/44 records, in E2 order | `~/rebuttal_backup_20261006/node09/.../eagle_repeats_20260925/sources/kicad_subset{43,44}` (256 shards) | all 256 SHA-256 equal the 2026-09-25 staging audit (`data/reference/kicad_sources_remote_sha256.txt`) |
| E2 collection contracts | the bounded preflight `contract.json` (local `validation/remote_audit/…`) with `code` set to the current `collect_missing.py` | the digest equals the **released** keys `b71ac776…` (math), `415003e9…` (KiCad), `457c49a2…` (NanoCoder), **3/3** |
| E2 fit contracts | summary fields plus the evaluation-time code map (KiCad: plus the two `restore_t4_*` scripts) | **30/30** digests equal |
| Target LoRA adapters | HF pinned revisions (below); KiCad and NanoCoder are also local | SHA-256 equal the paper evaluation contracts' `artifact_sha256` |
| Evaluation and warmup prompt files | `~/spec_decode/transfer_staging/full_maps_nano/family/setup/` | six SHA-256 equal the contracts' `eval_sha`/`warmup_sha` |

**Must be regenerated:** the 2,705 math and 5,618 NanoCoder rollouts that E2 newly collected, and the features of every record.

## 2. Pre-registered design

### 2.1 Arms

These are the only variables. Learning-rate grid: {3e-5, 1e-4, 3e-4, 1e-3}.

| Arm | `--kind` | Trainable params | Study | How it is built |
|---|---|---:|---|---|
| Five per-stream maps (identity init) | `maps_full` | 32,768,000 | L1, L3 | paper code |
| Rank-128 whole maps | `maps_r128` | 3,276,800 | L1, L2 | paper code; PCA source D2 |
| Direct fusion-projection update | `fusion_delta` | 32,768,000 | L1 | paper code |
| Drafter body LoRA r16 | `body_r16` | 4,587,520 | L1 | paper `build()`, `VARIANTS` extended |
| Drafter body LoRA r64 | `body_r64` | 18,350,080 | L1 | paper `build()`, `VARIANTS` extended |
| Drafter body LoRA r128 (the paper's `body_r128`) | `body_r128` | 36,700,160 | L1, L3 | paper code |
| Drafter body LoRA r256 | `body_r256` | 73,400,320 | L1 | paper `build()`, `VARIANTS` extended |
| Drafter body LoRA r11 (parameter-matched to `maps_r128`) | `body_r11` | 3,153,920 | L2 | paper `build()`, `VARIANTS` extended |
| Maps + body LoRA r128, trained jointly | `mapsfull_body_r128` | 69,468,160 | L3 | one added build branch (§4) |

All counts were checked on the meta device with the unchanged historical classes (`test_cpu.py` T3).

- Body LoRA trains q/k/v/o/gate/up/down in all 5 draft layers, with alpha = 2r as in the paper's `body_r128`. That is 286,720 parameters per rank.
- **L2 rank choice:** r11 is the integer rank closest to `maps_r128`: 3,153,920 parameters, which is −122,880 (−3.75%). r12 would be 3,440,640 (+5.0%).
- **L3 learning rate:** the joint arm uses one LR for all of its parameters, on the same grid.

### 2.2 Fixed recipe

This is the paper's placement recipe: the code of `fit_lora.py`, unchanged.

- Data: the S1 data for subsets 43 and 44, 4,096 examples each, in the E2 manifest item order. Response cap 4,096.
- Loss and anchors: AUF loss (`dflash_auf32_20260912/objectives.py`), 32 anchors.
- Optimization: 512 updates (one epoch); global batch 8 on 2 GPUs (DDP), microbatch 2, gradient accumulation 2. AdamW with weight decay 0, linear warmup over 5% of steps, then cosine to 0, gradient clipping at 1.
- Seeds and checkpoint: seed 42 for initialization, shuffle and anchors (`42000 + rank·3000 + microbatch`); final checkpoint.
- Export: folded into a standard drafter `model.safetensors` by the paper's `export()`.

The only quantities that vary are the learning rate and the arm.

### 2.3 Sweep design (budget-driven, fixed now)

- All 9 arms × 4 LRs × 3 targets are fitted on **subset 43**: 108 fits.
- The LR is selected on the dev split (§2.4) for each **(arm, target)**, using the subset-43 fits.
- **Subset 44** is fitted only at the selected LR: 27 fits.
- The selected configuration is then evaluated on the 128 Table-2 prompts for both subsets (§2.5).

The full four-LR dev table is reported for every arm.

### 2.4 Dev split and selection rule

**Dev split** ([`build_dev_split.py`](build_dev_split.py), files `data/dev/<d>_dev.json`). No frozen dev split exists for these LoRA targets.

Each target's original evaluation builder is re-run and must reproduce the 128 Table-2 prompts exactly, in order (checked):

| Target | Builder | Table-2 rule |
|---|---|---|
| GSM8K | `dflash_lora_rank_20260907/prepare_confirmation.py` | GSM8K test, `Random(20260907)`, pilot train/eval hashes excluded |
| KiCad | `dflash_kicad_mapping_20260908/prepare_data.py` | publisher 2% validation split, `Random(20260908)`, `quality.json` order |
| NanoCoder | `dflash_nanocoder_20260909/prepare_data.py` | CodeAlpaca test, `Random(20260909)`, ≤3,072 prompt tokens, not in train |

Selection then works as follows:

1. **Candidates** are the items that follow the 128th Table-2 item, in the same order.
2. **Exclusion.** A candidate is skipped if its source ID, template group, normalized prompt or rendered token list appears in any repository JSON/JSONL. The E2a scanner's key functions are used unchanged; the E2a and E2b cohorts are included. The only exceptions are enumerated candidate lists and raw source files:
   - the matched-domain candidate lists;
   - KiCad `quality.json` and its copy;
   - the KiCad publisher `train.jsonl` that both splits come from. GSM8K and CodeAlpaca sources are parquet files, which the scanner never reads.
3. **Selection.** The first **64** survivors are the dev split. The next 64 are a sealed reserve, never evaluated.

The file interleaves dev and reserve rows, so `evaluate.py --workers 2 --worker 0` evaluates exactly the dev rows (`rows[0::2]`). The unchanged evaluator requires 128 rows.

The bounded `--preflight` of `evaluate.py` samples the whole file. It is therefore **not** run on the dev file. The dev contract is derived from the audited test preflight by replacing `case.eval`, `case.l1_split` and `eval_sha` (§6, G5).

| Target | Inspected | Skipped as exposed (main sources) | Dev / Table-2 mean prompt tokens | File SHA-256 |
|---|---:|---|---|---|
| GSM8K | 235 | 107 (cross-model GSM dev/confirmation, E2a fresh GSM, Spec-Bench) | 95.6 / 98.1 | `8ce8babc…` |
| KiCad | 138 | 10 (E2 training pools/subsets, other KiCad train sets, probes) | 298.4 / 299.7 | `4b7f80bc…` |
| NanoCoder | 152 | 24 (matched-domain CodeAlpaca dev/confirmation, E2a/E2b CodeAlpaca cohorts) | 56.7 / 57.0 | `682ffb26…` |

All the evidence is in `data/dev/dev_provenance.json` and `exposure_attribution.json`. The dev split overlaps neither the Table-2 prompts nor the training subsets (`test_cpu.py` T4).

**Selection rule** ([`select_lr.py`](select_lr.py)). It is applied separately to each (arm, target), on one timing pass over the 64 dev prompts of the subset-43 fit:

1. Score each LR by its dev **mean request TPS**, computed with the paper's `aggregate.metrics`.
2. Every LR within **2%** of the best TPS counts as tied. Single-pass timing noise is 1–3% (Table 21 passes).
3. Among tied LRs, the higher pooled acceptance **τ** wins (τ is deterministic under greedy decoding). If τ is equal, the higher TPS wins; if that is also equal, the smaller LR.
4. Diverged or failed fits are not retried. They are recorded and excluded. Infrastructure failures (node fault or preemption) are resumed from `resume.pt` with the identical contract.

Test prompts are never used for selection.

### 2.5 Test evaluation and reporting

Every evaluation uses the canonical evaluator with its own contract:

- the 128 Table-2 prompts;
- Transformers BF16 SDPA, greedy, seed 0, cap 2,048, the paper's warmup;
- node08 L40S.

| Item | Rule |
|---|---|
| Timing passes | Paper convention: `maps_full` 3 passes per checkpoint, every other arm 1 |
| Native drafter | Re-measured in the same campaign: test passes 0/1/2, dev pass 0. The paper's native (one imported historical pass plus two passes from 7 weeks ago, partly on node09) is shown only as a drift check |
| Per-target figure | ×native per subset; the mean over subsets 43/44 is reported with both values |
| Summary | HM over the three targets (Table 21 format) |
| Other metrics | τ, cap hits and parameters for every arm |

Every run is reported: the full dev sweep, every test cell, and any failure. The paper's Table 21 numbers (LR 1e-4,
original E2 data) are printed beside the arms for reference only.

For arms whose selected LR is 1e-4, the fit loss curves are compared step by step with the paper's E2 fits
(`audit_fits.py --stage check`). This is the replication check on regenerated data.

**Optional extensions.** These are not run by default; any decision to run them is made before test outputs exist and is recorded here:

- **O1:** 3 timing passes for every selected arm, as in plan.md ground rule 4 (+13.7 GPU-h).
- **O2:** test evaluation at LR 1e-4 of the paper arms not selected at 1e-4 (≤ +10 GPU-h).

## 3. S1: regenerating the LoRA-target data exactly as E2 produced it

1. **KiCad (no decoding).** The 5,215 newly collected and 1,848 reused token sequences are staged from the backup shards and the token bundle.
2. **Math and NanoCoder rollouts.** [`s1_generate.py`](s1_generate.py) runs the **unchanged** E2 collector `collect_missing.py` (`b4284de4`, the collector of the released E2 contracts) in its generate stage.
   - Settings: vLLM 0.28.0 greedy, seed 42, TP 1, 128 sequences, 8,192 batch tokens, prefix cache off, live target LoRA.
   - The missing-ID set is identical to E2's, because it is computed from the same cohort and inventory files.
   - Its contract key must equal E2's released key: the gate in `audit_s1.py`.
   - Source substitutions: only two lines, both output locations.
3. **Features for every record** (union of subsets 43/44: math 5,972, KiCad 7,063, NanoCoder 7,276). [`s1_capture.py`](s1_capture.py) calls the **unchanged** `capture_lora4b.capture_dense()`:
   - original vLLM pooling `CaptureQwen3ForCausalLM`, live LoRA, taps 2/10/18/26/34;
   - 12,800-wide dense BF16 output, `VLLM_BATCH_INVARIANT=1`.

   This is the path E2 used for its new records. Every record is checked against the reconstructed E2 manifest: ID, prompt hash, and the exact E2 length for preserved sequences.
4. **Manifests.** [`s1_bind.py`](s1_bind.py) writes them with E2's item order and length rule. All bind_selected/prepare_subsets checks are re-run on every feature file.
5. **PCA bases for `maps_r128`.** [`s1_pca.py`](s1_pca.py) runs the unchanged `dflash_five_ba32_20260912/pca.py` (D2).

**Bounded gates before the full S1:**

- 4 regenerated rollouts per target must be **token-identical** to the paper's E2 preflight rollouts.
- 3 recaptured preflight tensors per target must be **bit-identical** to the paper's preflight features. Both references are stored as hashes in `data/reference/paper_preflight_<d>.json`.

A divergence blocks the release unless the reviewer accepts it with a written reason (`--accept-divergence`). The
full gate reports the fraction of regenerated records whose E2 length is reproduced.

Storage on node08 `/scratch` is about 0.75 TB of features: KiCad ≈ 0.66 TB. About 14 TB is free.

## 4. Code reuse

All reused code is unchanged and SHA-256-pinned in [`pinned.py`](pinned.py); every wrapper refuses to run on a mismatch.

| Reused file | SHA-256 | Used by |
|---|---|---|
| `experiments/paper_expansion_20260919/fit_lora.py` | `ffda0371…` | `l1_fit.py` (AST transform below) |
| `…/paper_expansion_20260919/evaluate.py` | `ddc05c57…` (= every 4B Table 21 contract) | `l1_eval.py` |
| `…/paper_expansion_20260919/common.py` | `65187d9d…` | all |
| `…/paper_expansion_20260919/collect_missing.py` | `b4284de4…` (released E2 collector) | `s1_generate.py` |
| `…/paper_expansion_20260919/capture_lora4b.py` | `7bf2dae8…` | `s1_capture.py` |
| `…/paper_expansion_20260919/aggregate.py` | `69a00fc2…` | `select_lr.py`, `aggregate.py` (metrics) |
| `experiments/dflash_auf32_20260912/{model,objectives,common}.py` | `05c2ff57…`, `0e148eeb…`, `7ab8b573…` (= E2 fit pins) | fits |
| `experiments/dflash_five_ba32_20260912/{model,objectives,common,pca}.py` | `40c7a57d…`, `0e148eeb…`, `7ab8b573…`, `f558f26d…` | `maps_r128`, PCA |
| `experiments/dflash_lora_pilot_20260906/{capture_runtime,sampling}.py` | `d65f1baa…`, `2b8935ff…` (= E2 collection pins) | capture |
| `experiments/dflash_transformers_20260912/upstream/dflash/model.py` | `f55b7fe0…` | evaluation, capture pin |
| SpecForge `modeling/draft/dflash.py`, `algorithms/common/dflash_family_model.py` | `97af112a…`, `92cee15b…` | fits |
| `experiments/eagle_repeats_20260925/tokens/{math,kicad,nanocoder}_reused.json.gz` | `03945c56…`, `2f3c832f…`, `ec7d2ebf…` | S1 tokens |

**How the recipe stays the paper's.** The contract diff tooling is [`verify_contracts.py`](verify_contracts.py): the static part runs now; the run-time part takes node copies.

- **`fit_lora.py`: one AST transformation.** The LR is not a CLI option: it is the literal `1e-4` in four places (lines 103 contract, 119 AdamW, 162 schedule peak, 203 summary).
  - Those four literals become the name `LR`, and the `--kind` choices literal (line 79) becomes `KINDS`.
  - Substituting them back gives an AST identical to the original. This is proved in `verify_contracts.py` S1 and `test_cpu.py` T1/T2.
  - At LR 1e-4 the code is the paper's code.
- **Rebound module-level names** (the `e2a_eval.py` pattern):
  - `HERE` → this package;
  - `execution_guard` → this policy;
  - `source_hashes` → canonical + wrapper + PCA hashes;
  - `identity` → `…_lr<tag>`;
  - `load_model` → **calls the original**. For new kinds it first imports the same historical `model` module with the same environment, then:
    - `body_rN` appends the kind to `VARIANTS`, so the unchanged `build()` parses the rank;
    - `mapsfull_body_r128` (**the minimal L3 wrapper**) runs `build('body_r128')` unchanged, then sets `draft.fc = MapProjection(fc.weight, 0)`, the unchanged `maps_full` projection. Doing it in this order matters: PEFT's injection freezes all non-adapter parameters (T3 demonstrates this). The LoRA init consumes the same RNG draws as the `body_r128` arm, and the identity maps consume none. Loss, loop and `export()` (which already merges LoRA layers *and* `MapProjection`) are unchanged;
    - `maps_r128` points the module's `R` at the S1 PCA directory.
  - The existing code has **no** combined maps+body placement. `joint_auf` is a different arm: one full map over the concatenated streams.
- **`collect_missing.py`: exactly 2 output-location substitutions** (`verify_contracts.py` S2):
  - the rollout folder base;
  - the vLLM/inductor/triton cache base.

  `__file__` is the original path, so the contract's `code` hash is the paper's.
- **`evaluate.py`** runs via its own `main()`. The wrapper rebinds `resolve_case` (dev: the eval file only), `HERE`, `execution_guard` and `source_hashes`.

**Contract diff, expected outcome.**

- **Collection:** identical to E2's (same key).
- **Fits:** differ from the paper's fit contract of the same target and kind only in `manifest` (S1 data), `lr`, `kind` (new kinds) and `implementation` entries. Those entries are `l1/*` (wrapper and PCA hashes) and five never-imported auxiliary scripts that exist in the directory today. `pins`, `epochs`, `batch` and `anchors` must be identical.
- **Evaluations:** differ from the paper's 4B evaluation contracts only in `checkpoint_sha`, `timing_pass` and `code[l1/*]`/auxiliary entries, plus, for dev, `case.eval`, `case.l1_split` and `eval_sha`. Artifact hashes (target, draft, adapter, tokenizer), versions (torch 2.13.0+cu129, transformers 5.16.1, peft 0.20.0), cap, warmup, timer and seed must be identical.

## 5. Deviations (all forced by lost data or by budget; none changes the recipe)

| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | Features of the records E2 *reused* are recaptured with `capture_lora4b` | E2 read them from older `dflash_decay32` caches (original pipeline), which are deleted | One capture provenance for all records. The token IDs are exactly E2's |
| D2 | `maps_r128` PCA bases come from the unchanged `pca.py`, run on the target's **subset-43** S1 features. One basis per target serves both subsets and all LRs | The original `five_ba32/setup/<d>_pca.pt` and the seed-42 cohort features are lost. Math and KiCad seed-42 tokens are only partly recoverable (3,267 and 1,848 of 4,096). No `*_pca.pt` exists anywhere locally or on Turing (searched) | `maps_r128` at 1e-4 is not a bit-level replication of Table 21. The algorithm, ranks and parameter count are the paper's |
| D3 | 2,705 math and 5,618 NanoCoder rollouts are regenerated | The scratch purge | Same collector, contract key and software versions. Token identity is gated on the preflight records and the length match is reported for all |
| D4 | The subset-44 fit is made only at the selected LR | Budget (§7) | The selection uses subset 43 only, and the test uses both subsets |
| D5 | The 64-prompt dev split is newly constructed | None existed | Built with the original builders' rules (§2.4) |
| D6 | Native is re-measured in the same campaign | Hardware/time drift, 7 weeks | The paper's native is reported beside it |
| D7 | No bounded preflight runs on the dev file | It would touch the sealed reserve | The dev contract is the audited test contract with 3 substituted fields (`test_cpu.py` T8) |
| D8 | All jobs run on node08; Table 21 KiCad ran on node09 | Single staged node | Every L1 arm is timed on the same node, so the comparison within L1 is unaffected |

## 6. Runbook (ordered; each gate must pass before the next submission)

Each GPU stage has its own policy flag. The user sets it only after the previous gate.

### Preparation

**G0: Local preparation (done).**

- `python3 prepare_reference.py`, which ends with REFERENCE_OK;
- `python3 build_dev_split.py`, which ends with DEV_SPLIT_OK;
- `python3 test_cpu.py`: 8/8 tests pass;
- `python3 verify_contracts.py`: the static part passes;
- `python3 check_bundle.py --out <tmp>`: BUNDLE COMPLETE (2,247 members with the current TREES, 105 MiB).

**Before G1:**

1. Reserve GPU-hours in `turing_budget.json`.
2. Add these six `TREES` entries to `rebuttal/runs/node_stage_20261106/build_code_bundle.py` (exactly the `EXTRA_TREES` in `check_bundle.py`):
   ```
   ('experiments/dflash_auf32_20260912', 1, {'.py'}), ('experiments/dflash_five_ba32_20260912', 1, {'.py'}),
   ('experiments/dflash_lora_pilot_20260906', 1, {'.py'}), ('experiments/paper_expansion_20260919/prompt_data', 1, {'.json'}),
   ('experiments/paper_expansion_20260919/cache_inventory', 1, {'.json'}), ('experiments/eagle_repeats_20260925/tokens', 1, {'.gz'}),
   ```
3. Build and copy the bundle:
   ```
   python3 build_code_bundle.py --package rebuttal/runs/l1_lora_sweep_20261107
   scp dist/code_bundle.tar turing:~/spec_decode/rebuttal/l1_code_bundle.tar
   ```
   Repeat this after **every** gate, because releases live in `validation/`.
4. Copy `jobs/` to `~/spec_decode/rebuttal/l1/` on Turing.
5. Render later stages with `python3 make_jobs.py --stage <s> --node node08`.

### Staging and S1

**G1: stage.** Set `stage_authorized`, then run `bash jobs/submit_stage.sh`. This is a 2-CPU job (`stage_assets.py`) that:

- downloads the three adapters at their pinned revisions and checks every SHA-256 against the paper contracts;
- copies the six prompt files and the 256 KiCad shards;
- re-hashes the staged 4B target and draft;
- writes `model_staging/l1_stage_receipt.json`.

**G2: S1 preflight.** Set `s1_preflight_authorized`, then run `submit_s1_preflight.sh`: 5 jobs, 0.33 GPU-h.

1. Fetch a node copy read-only (command under "Fetching a node copy" below; `s1/preflight_capture` keeps its 9 tensors, ≤ 0.2 GB).
2. Run `python3 audit_s1.py --stage preflight <copy>`.
3. Run `python3 verify_contracts.py <copy>`. **Gate:**
   - the collection key equals E2's;
   - the capture contract equals E2's;
   - tokens and tensors are identical (otherwise the reviewer must decide).

   On a pass, the audit writes `collection_*` and `s1_capture_*` releases.

**G3: S1 full.** Set `s1_authorized`, then run `submit_s1.sh`.

- The DAG is: `gen_math`, `gen_nanocoder` and `cap_kicad` (3 GPUs) → captures → `bind` (CPU) → `pca`. Wall time ≈ 1.1 h; 2.2 GPU-h.
- Fetch without `features/`, then run `audit_s1.py --stage full <copy>`. This writes `validation/pca_sha256.json` and `s1_receipt.json`, and reports how many regenerated records reproduce their E2 length.

### Preflights

**G4: fit preflights.** Set `fit_preflight_authorized`, then run `submit_fit_preflight.sh`: 27 two-update fits, every kind × target at LR 1e-3; 1.8 GPU-h.

- Run `audit_fits.py --stage preflight <copy>`. It checks completion, finiteness, frozen parameters, parameter counts, recipe, pins, and the exact contract reconstruction (27/27). On a pass it stages the **108 sweep releases**.
- Run `verify_contracts.py <copy>`: C3.

**G5: evaluation preflights.** Set `eval_preflight_authorized`, then run `submit_eval_preflight.sh`: 6 bounded test-split runs; 0.15 GPU-h.

- Run `audit_evals.py --stage preflight <copy>`. It checks the prompt token IDs against the paper's own Table-2 evaluation records, and checks artifact hashes, versions and evaluator code. It writes the templates (dev = test with 3 fields substituted) and the native releases.
- Run `verify_contracts.py <copy>`: C4.

### Sweep, selection and test

**G6: sweep.** Set `fit_sweep_authorized`, then run `submit_sweep.sh`.

- 108 fits in 2 lanes of 2 GPUs: ≈ 5 h wall, 20.0 GPU-h.
- Then 3 CPU `export_index` jobs: independent FP64 export audit and SHA-256.
- Run `audit_fits.py --stage check <copy>` and `audit_evals.py --stage dev <copy>`, which stages the dev releases.

**G7: dev.** Set `eval_dev_authorized`, then run `submit_dev.sh`: 108 + 3 runs in 4 lanes; ≈ 2.9 h wall, 11.3 GPU-h.

- Run `select_lr.py <copy>` to write `selection.json`, the pre-registered rule.
- Run `make_jobs.py --stage final_fit`.
- Run `audit_fits.py --stage final <copy>`.

**G8: final fits.** Set `fit_final_authorized`, then run `submit_final_fit.sh`: 27 subset-44 fits + export audits; 5.0 GPU-h.

- Run `audit_evals.py --stage test <copy>`.
- Run `make_jobs.py --stage test`.

**G9: test.** Set `eval_test_authorized`, then run `submit_test.sh`: 66 mapped + 9 native runs; 11.4 GPU-h.

- Run `aggregate.py <copy>` to produce `results.md` and `results.json`.
- Run `verify_contracts.py <copy>`.

After G9, update `plan.md` §9, `tracker.md`, `directory_structure.md` and `experiment_logs/` (repo policy). This package does not edit them.

**Fetching a node copy.** This is read-only; the node scratch is visible from the login node as `/scratch/node08/…`. Run it from the laptop:
```
R=yashas.kotre@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/
rsync -a --include 's1/preflight_capture/***' --exclude 'features/' --exclude 'kicad_sources/' --exclude 'pca_root/features/' \
      --exclude 'runtime_cache/' --exclude 'resume.pt' --exclude 'model.safetensors' "$R" <copy>/
```
The audits read the summaries, contracts, rollouts, manifests, `fits_index/` and evaluation JSONs. Feature tensors other
than the 9 preflight tensors, checkpoints and `resume.pt` stay on the node. `export_index.py` audits them there.

`submit_*.sh` uses dependency lanes, so the package never holds more than 4 GPUs. 2-GPU fits run in 2 lanes and 1-GPU evaluations in 4. Before every submission, check `squeue -u yashas.kotre` for other assistant jobs (E2b runs alongside).

## 7. GPU-hour estimate

Unit costs come from `sacct` of the historical jobs:

| Unit | Measured cost |
|---|---|
| E2 fits, math/NanoCoder | 3.5 min × 2 GPUs |
| E2 fits, KiCad | 8.4 min × 2 GPUs |
| `body_r256` / joint fits | +25% assumed |
| E2 collection | math 5:00, NanoCoder 32:42 |
| E2 capture | math 2:21 (2,705), NanoCoder 5:20 (5,618), KiCad 45:17 (5,215) |
| Evaluation load overhead | ≈ 1.2 min |
| Generation per 128 prompts | math ≈ 112–154 s, NanoCoder ≈ 167–276 s, KiCad mapped ≈ 830–1,290 s, KiCad native ≈ 1,750 s |

| Stage | Jobs | GPU-h (estimate) |
|---|---:|---:|
| stage (CPU) | 1 | 0 |
| S1 preflight | 5 | 0.33 |
| S1 (2 generations, 3 captures, 3 binds on CPU, PCA) | 9 | 2.2 |
| fit preflights | 27 | 1.8 |
| evaluation preflights | 6 | 0.15 |
| sweep fits, subset 43 (+3 CPU export audits) | 111 | 20.0 |
| dev evaluations | 111 | 11.3 |
| final fits, subset 44 (+3 CPU export audits) | 30 | 5.0 |
| test evaluations | 75 | 11.4 |
| **Total** | | **≈ 52 GPU-h**: S1 ≈ 2.5 (plan: 8); L1–L3 ≈ 49.7 (plan: 45) |

The overrun of L1–L3 is covered by S1 being 5.5 GPU-h cheaper than planned, because the KiCad tokens survive.

Time limits: fits 60 min, evaluations 90 min (dev 60), KiCad capture 240 min. In the worst case, if every job hit its time limit, the cost would be far higher (sweep 216 GPU-h). That would only happen with a systematic fault, which the bounded gates are designed to catch first.

## 8. Risks

1. **Regeneration may not be bit-identical.** If vLLM greedy decoding on node08 diverges from E2's (node09, September), the math and NanoCoder training data differ from E2 for some records. The arms remain fairly compared, because every arm uses the same S1 data. Only the "replication of Table 21" claim weakens. This is gated at G2 and quantified at G3.
2. **Tuned body LoRA may match or beat the maps.** Plan §8 lists the fallbacks: L4, L5, L6, L9. The result is reported as it comes.
3. **High LRs may diverge**, for example 1e-3 for 73 M-parameter LoRA. Diverged fits are excluded by rule. If all four LRs fail for one (arm, target), that cell is reported as "no stable configuration".
4. **KiCad dominates the cost** (fits 8.5 min; evaluations 13–30 min). A poor arm at native-level speed still fits within the 60/90-minute limits.
5. **The bundle grows to 105 MiB.** It is extracted under `flock` at each job start, which takes a few seconds.
6. **`maps_r128` uses a different PCA source** (D2). Its 1e-4 point is not a replication of Table 21's 1.028.

## Files

| Path | Role |
|---|---|
| `common_l1.py`, `pinned.py`, `execution_policy.json` | constants and arms, pinned source hashes, policy (all false) |
| `prepare_reference.py` → `data/reference/` | exact reconstructions of E2 manifests and contracts, paper preflight references, Table 21 inputs, KiCad shard hashes, 4B model hashes |
| `build_dev_split.py` → `data/dev/` | the dev split with provenance and exposure attribution |
| `stage_assets.py`, `local_meta/` | node staging (adapters, prompt files, KiCad shards) |
| `s1_generate.py`, `s1_capture.py`, `s1_bind.py`, `s1_pca.py` | S1 wrappers |
| `l1_fit.py`, `l1_eval.py`, `export_index.py` | fit and evaluation wrappers; independent export audit |
| `make_jobs.py` → `jobs/<stage>/*.sbatch`, `jobs/submit_<stage>.sh`, `jobs/schedule_<stage>.json` | rendering only, nothing submitted |
| `audit_s1.py`, `audit_fits.py`, `audit_evals.py`, `verify_contracts.py`, `select_lr.py`, `aggregate.py` | gates, contract diff, pre-registered selection, results |
| `test_cpu.py`, `check_bundle.py`, `audit/cpu_tests.json` | CPU tests and the bundle-completeness check |

### Amendment (2026-11-07, operational)
The S1 `pca` job (Slurm 58559) stopped in 1 s at `pinned.verify('pca')`: the `GROUPS` patterns used `five_ba32/…`, which
never matches the pinned paths `experiments/dflash_five_ba32_20260912/…`. The patterns now use
`dflash_five_ba32_20260912/…`; as a result the `fit` group additionally verifies the five_ba32 model/objectives/common
files (all match their pins). No pinned hash or source file changed. Only the `pca` job was resubmitted; all other S1 jobs
had completed.

### Amendment (2026-11-07, operational)
Sweep fit jobs' Slurm time limit lowered from 60 to 25 minutes before submission (the paper's LoRA-target fits took 4.6 min
on average, 8.0 min for KiCad; `ICLR_v2/audit/fit_times.json`), so the budget reservation (GPUs x time limit) fits the
user-approved 200 GPU-h. A fit that exceeded the limit would end as TIMEOUT and be rerun; it cannot change any result.

### Amendment A2 (2026-11-07, export-audit tolerance; before any dev evaluation)
The three `exportidx_s43_*` jobs (58813–58815, CPU) completed for all 108 fits, but marked 96 exports as failed: every kind with
a matrix product (maps_full, maps_r128, body_rN, mapsfull_body_r128). All 12 fusion_delta exports (elementwise add only)
passed with 0 mismatches. In the failed runs, the mismatch fraction is at most 1.3e-4 of elements (limit 1%), every frozen
tensor is bit-identical and every summary/contract/key check passed. The only failing rule was "each mismatch <= 1 BF16
ulp". That rule is wrong for elements whose value nearly cancels: the export composes in FP32 on GPU (the paper's own
`model.export`, unchanged), and an FP32 sum of n terms has absolute error up to gamma_n * sum|terms|, which can be many
BF16 ulps of a near-zero result. The paper's own audit (`validation/ops/audit_full_exports.py`) avoided this by
recomputing in FP32 on GPU and demanding bit equality. We keep the CPU-only FP64 audit and replace the per-mismatch rule
with the deterministic FP32 forward-error bound: every element must satisfy |export - x64| <= g*S*(1 + 2^-8) +
2^-8*|x64|, where x64 is the FP64 recomputation, S the same composition on absolute values and g = gamma_n over the FP32
inner dimensions (2,560 for maps_full; 2,560 + 128 for maps_r128; r + 2 for body LoRA; 1 for fusion_delta). This bound
holds for any summation order and FMA. On synthetic checks it accepts an FP32 composition, and it rejects a TF32-style
composition and a 3-ulp corruption of 0.5% of the elements. The 1%-mismatch limit stays. `export_index.py --recheck` (jobs 58956–58958)
re-audits the 96 runs. Each new index entry keeps the earlier entry under `v1_strict` and records the old rule's verdict
(`v1_one_ulp_rule`) and the worst error/tolerance ratio. No fit, export, contract or evaluation input changes.

### Amendment (2026-11-07, operational)
Dev-evaluation Slurm limits lowered before submission so the budget reservation stays proportionate: KiCad 60 → 45 min
(estimates 13–16 min), math/NanoCoder 60 → 15 min (estimates 2.3–3 min); the in-job `timeout` is lowered with them
(limit − 60 s). Reservation 46.25 GPU-h instead of 111. Nothing else in the jobs changes.

### Amendment (2026-11-07, operational)
G7 done: 111/111 dev evaluations completed; `select_lr.py` wrote `selection.json` by the pre-registered rule (unchanged).
Final-fit (subset 44) GPU jobs' Slurm limit lowered from 60 to 25 minutes before submission (sweep fits took 2.5–6 min),
in-job timeout lowered with it; reservation 27 x 2 GPUs x 25 min = 22.5 GPU-h. Nothing else changes.

### Amendment (2026-11-07, operational)
G8 done: 27/27 subset-44 fits completed, 27/27 exports pass the A2 export audit (max mismatch fraction 3.2e-4),
`audit_fits.py --stage check` 135 fits / 0 problems, `audit_evals.py --stage test` staged releases for 54 checkpoints.
Test-evaluation Slurm limits lowered before submission (KiCad 90 → 50 min, estimates 19.5 min; math/NanoCoder 90 → 20
min, estimates 3.4/4.3 min), in-job timeout lowered with them; reservation 37.5 GPU-h instead of 112.5. Nothing else changes.

### Amendment A3 (2026-11-08, learning-rate grid extended to 3e-3; approved by the user; written before any 3e-3 output exists)
**Reason.** The dev-selected LR is the top of the grid (1e-3) for `fusion_delta` on GSM8K and KiCad and for 9 of the 12
drafter-LoRA cells (`body_r16` 3/3, `body_r64` 2/3, `body_r128` 3/3, `body_r256` 1/3); the maps' selected LRs are mid-grid.
A reviewer can object that those baselines are under-tuned. On 2026-11-08 the user approved adding **3e-3** to the grid.
No 3e-3 output exists: node08 holds no `*_lr3e-3` fit or preflight directory (read-only check, 2026-11-08), and the 18
incumbent subset-43 exports below exist and passed the A2 export audit.

**Arms.** The six L1 arms `maps_full`, `fusion_delta`, `body_r16`, `body_r64`, `body_r128` and `body_r256`
(`common_l1.A3_KINDS`). The maps are extended too, so the extension is symmetric. Not extended: `body_r11` (L2),
`maps_r128` and `maps_full+body_r128` (L3); they keep the original grid and their existing results.

**Unchanged.** The data (S1), objective (AUF, 32 anchors), schedule (512 updates, 5% warmup then cosine, global batch 8,
clipping 1), updates, initialization, seeds, subsets 43/44, the 64 dev and 128 Table-2 prompts, the canonical evaluator
and its settings, the timing-pass convention and the selection rule (`select_lr.choose`: 2% tie band, then higher τ,
then higher TPS, then smaller LR). Only the grid gains 3e-3. `fit_lora.py` and `evaluate.py` are not edited: the LR is
substituted through the existing AST transformation, exactly as for the original four values.

**Timing-fair dev comparison.** One A3 dev campaign (stage `a3_dev`). For each of the 18 (arm, target) cells:
- the **incumbent** LR of `selection.json` is re-measured from its existing subset-43 sweep export (no refit);
- the new subset-43 fit at 3e-3 is measured;
- both run once on the 64 dev prompts, back to back in the same lane (which one runs first alternates by arm).

The native drafter is also measured once per dev split, for the A3 dev table's ×native only; the rule does not use it.
The unchanged rule is applied to these two candidates. **The incumbent stays unless 3e-3 wins under the rule.** The
original-campaign dev values are not mixed in; they are reported for reference only. `selection.json` is not modified;
the A3 decision is written to `selection_a3.json` (`select_lr.py --a3`).

**Cells whose selection changes.** Each changed cell gets:
- a subset-44 fit at 3e-3. Its subset-43 fit is the A3 sweep fit, as in §2.3 and D4;
- test evaluation of both subsets on the 128 Table-2 prompts, with the paper's pass convention (`maps_full` 3 passes, others 1);
- three same-campaign native test passes for every affected target, so ×native keeps its same-campaign definition (§2.5).

Unchanged cells keep their existing results (`results.md`).

**Reporting.** `aggregate.py --a3` writes `results_a3.md` and `results_a3.json` with both tables:
- the original-grid table (identical to `results.md`);
- the extended-grid table, which is **primary**. Its A3 cells are marked, and their ×native uses the A3 native of that target.

The full A3 dev comparison and the native TPS of both campaigns are also reported.

**Instability.** `fit_lora.py` already asserts a finite loss at every microbatch, and gradient clipping raises on a
non-finite norm. A 3e-3 fit that stops this way is not retried. Its last logged step is recorded and reported as that
cell's 3e-3 result. In the dev comparison it is excluded (rule step 4), so the incumbent stays. If the subset-44 fit of
a changed cell stops, that cell is reported with the completed subset and the stop; it does not fall back to the
incumbent, because selection uses dev only. Infrastructure failures (node fault, preemption, time limit) are resumed
from `resume.pt` with the identical contract, as before.

**Preflight.** The user asked for a bounded 3-update preflight at 3e-3. The canonical bounded preflight of `fit_lora.py`
runs exactly 2 updates: `steps = 2 if a.preflight`, on its 16 shortest and longest records, which make exactly 2
updates of global batch 8. A 3-update preflight would need an edit to the paper trainer. A3 therefore uses the
unchanged 2-update preflight, for every A3 arm × target (18 runs, which covers each arm family). Both updates fall in
warmup (LR ≤ 2.4e-4), so the preflight checks plumbing, contracts, memory, parameter counts and frozen parameters, not
stability at the peak LR. Stability is reported from the sweep fits.

**Code and configuration changes.** Copies and SHA-256 of every pre-A3 file are in `audit/pre_a3/`.

| File | Change |
|---|---|
| `common_l1.py` | adds `A3_LRS`, `ALL_LRS`, `A3_KINDS`, `A3_CAMPAIGN`; `lr_tag()` reads `ALL_LRS`. `LRS` (the original grid) is unchanged |
| `l1_fit.py` | `--lr` accepts 3e-3 for the A3 kinds only; 3e-3 runs need the `a3_fit_*` flags |
| `l1_eval.py` | optional `--campaign a3`, which adds `case.l1_campaign = 'a3'` and selects the `a3_eval_*` flags. Every A3 key is therefore new, including a re-measured existing export, and no original output can be reused or overwritten |
| `export_index.py` | uses the A3 flags when an audited run is at 3e-3 |
| `audit_fits.py` | adds stages `a3_preflight` and `a3_final`. Original-grid contracts are reconstructed with the pre-A3 hashes of `l1_fit.py`/`common_l1.py` (`PRE_A3`); 3e-3 contracts use the current ones |
| `audit_evals.py` | adds `a3_preflight`: the A3 contract must equal the audited template with exactly `case.l1_campaign` and `code[l1/l1_eval.py]` (and, for mapped runs, `checkpoint_sha`) replaced, and its digest must equal the run key. Also adds `a3_dev` and `a3_test` |
| `select_lr.py` | adds `--a3`. The last tie-break of `choose()` reads `ALL_LRS`, which gives the same order on the original grid (T12 reproduces all 27 original selections) |
| `make_jobs.py` | adds six `a3_*` stages. The lane schedule keeps each incumbent/3e-3 pair consecutive (unchanged for the existing stages), and `--root` lets tests render elsewhere |
| `aggregate.py` | adds `--a3` (both tables) |
| `verify_contracts.py` | C4 allows `case.l1_campaign` for A3 contracts |
| `test_cpu.py` | adds T9–T13. T6 now renders into a temporary directory instead of rewriting `jobs/`. Results go to `audit/cpu_tests_a3.json` |
| `execution_policy.json` | adds six flags, all **false**: `a3_fit_preflight`, `a3_eval_preflight`, `a3_fit_sweep`, `a3_eval_dev`, `a3_fit_final`, `a3_eval_test` (`_authorized`) |

Nothing else changes: the pinned sources, `fit_lora.py`, `evaluate.py`, objectives, S1 data, manifests, PCA bases, dev
split and evaluator are untouched. The bundle needs no new `TREES` entry.

**Local checks (2026-11-08).**
- `test_cpu.py`: 12 of 13 tests pass. T2 fails only at its state-only assertion: the original `fit_*` flags have been
  true since G4–G8, so the guard refuses on the missing Slurm allocation instead of on the policy flag. T2's other
  checks pass.
- A scratch dry run of the whole A3 chain on the real node copy with fabricated A3 outputs passed. It ran all the A3
  audits, `select_lr.py --a3`, `aggregate.py --a3` and `verify_contracts.py`. In that run the original-grid table equals
  `results.json`, and the original `selection.json`/`results.md` are reproduced byte for byte.

**A3 runbook.** Each gate must pass before the next submission. The user sets each flag only after the previous gate.

Before A3-1 and after every gate:
- Rebuild and upload the bundle with `build_code_bundle.py --package rebuttal/runs/l1_lora_sweep_20261107` (releases live in `validation/`).
- Copy `jobs/a3_*` and `jobs/submit_a3_*.sh` to `~/spec_decode/rebuttal/l1/`.
- Fetch node copies with the §6 `rsync`.
- Check `squeue` before each submission.

Before A3-1 only: reserve GPU-hours in `turing_budget.json`.

| Gate | Flag | Submit | Then (local, on the fetched copy) |
|---|---|---|---|
| A3-1 fit preflights | `a3_fit_preflight_authorized` | `bash submit_a3_fit_preflight.sh` (18 two-update fits) | `audit_fits.py --stage a3_preflight` (18/18 PASS → 18 A3 sweep releases); `verify_contracts.py` |
| A3-2 eval preflights | `a3_eval_preflight_authorized` | `bash submit_a3_eval_preflight.sh` (6 bounded test runs, `--campaign a3`; mapped runs use the `maps_full` 3e-3 preflight export) | `audit_evals.py --stage a3_preflight` (6/6 → `eval_templates_a3.json` + 12 A3 native releases); `verify_contracts.py` |
| A3-3 sweep | `a3_fit_sweep_authorized` | `bash submit_a3_sweep.sh` (18 fits + 3 CPU export audits of exactly those runs) | `audit_fits.py --stage check`; record any stopped fit; `audit_evals.py --stage a3_dev` (`a3_dev_plan.json`, 36 A3 dev releases) |
| A3-4 dev | `a3_eval_dev_authorized` | `bash submit_a3_dev.sh` (36 mapped + 3 native) | `select_lr.py --a3` → `selection_a3.json`. If no cell changed, go to A3-7. Otherwise run `make_jobs.py --stage a3_final_fit --node node08` and `audit_fits.py --stage a3_final` |
| A3-5 final fits | `a3_fit_final_authorized` | `bash submit_a3_final_fit.sh` (subset 44 at 3e-3 for the changed cells + CPU export audits) | `audit_fits.py --stage check`; `audit_evals.py --stage a3_test`; `make_jobs.py --stage a3_test --node node08` (renders only the released runs) |
| A3-6 test | `a3_eval_test_authorized` | `bash submit_a3_test.sh` (changed cells × 2 subsets + 3 native passes per affected target) | — |
| A3-7 aggregate | — | — | `aggregate.py --a3` → `results_a3.md`/`.json`; `verify_contracts.py` |

**GPU-hour estimate.** The estimates use the measured L1 wall times: `sacct` of the G4–G9 jobs, which match the
experiment-log totals (sweep 14.2, dev 7.6, final fits 3.7, test 9.2 GPU-h). Fits take 3.0–3.6 min (math/NanoCoder)
and 5.3–6.3 min (KiCad) on 2 GPUs. Dev evaluations take 1.2/2.2/8.6 min per mapped run and 1.5/2.3/15.7 min per native
run (math/NanoCoder/KiCad). Test evaluations take 2.4/3.4/13.9 min per mapped pass and 2.9/3.7/30.1 min per native pass.

| Stage | Jobs | GPU-h | Slurm-limit envelope |
|---|---:|---:|---:|
| A3-1 fit preflights | 18 | 0.23 | 12.0 |
| A3-2 eval preflights | 6 | 0.06 | 3.0 |
| A3-3 sweep (+3 CPU) | 21 | 2.4 | 15.0 |
| A3-4 dev | 39 | 2.7 (3.4 if every KiCad 3e-3 run is native-speed) | 16.25 |
| A3-5 final fits, per changed cell | 1 (+CPU) | math 0.10, NanoCoder 0.11, KiCad 0.18–0.23 | 0.83 |
| A3-6 test, per changed cell | 2 (`maps_full` 6) | math 0.08, NanoCoder 0.11, KiCad 0.46 (`maps_full`: 0.24/0.34/1.41) | — |
| A3-6 native, per affected target | 3 | math 0.15, NanoCoder 0.18, KiCad 1.5 | — |
| **Unconditional (A3-1 to A3-4)** | 84 | **≈ 5.4** | 46.25 |
| **Worst case (all 18 cells change)** | +18 fits, +57 evaluations | **+2.4 final, +7.1 test → ≈ 14.9 in total** | +15.0, +28.5 |

#### A3 execution log (2026-11-08, lead agent)

- **A3-1.** 18/18 fit preflights PASS (`audit_fits --stage a3_preflight`); `verify_contracts` IDENTICAL.
- **A3-2 and A3-3** were authorized together. The sweep needs only the A3-1 releases; the eval preflight gates the dev stage, not the sweep.
  - A3-2: 6/6 PASS. Diffs: only `case.l1_campaign`, the `l1_eval.py` hash and `checkpoint_sha`.
  - A3-3: 18/18 fits finished with no problems; the 18 exports were indexed.
- **A3-4.** 38 of 39 dev jobs completed.
  - `kicad body_r256 3e-3` (job 61101) was stopped by its own 44-minute limit at 47/64 prompts. That adapter collapsed: partial 34.8 TPS and τ 1.27, against 323.3 TPS and τ 11.37 for the re-measured incumbent. On math and NanoCoder, r256 at 3e-3 also collapsed (τ 1.24 and 4.08).
  - `select_lr.py --a3` asserted on the incomplete evaluation file. `main_a3` now treats an incomplete evaluation like a missing one: a failed candidate under rule step 4, with its partial rows recorded and not used. Rule, metric, tie band and the original-grid code path are unchanged. The incumbent is kept.
  - **Result: 5 changed cells:** maps_full kicad, fusion_delta kicad, body_r16 math, body_r16 kicad and body_r64 kicad (`selection_a3.json`).
- **Operator slip.** Running `python3 select_lr.py -h` executed the original-grid selection on a non-existent path (the script has no `-h`) and overwrote `selection.json`. The file was restored byte-for-byte from git commit `be39173` (sha256 `de216138…`) before any further step. The bundles uploaded before and after carry the original file.
- **A3-5.** `make_jobs --stage a3_final_fit` rendered 5 subset-44 fits plus 2 export-index jobs; `audit_fits --stage a3_final` released 5. Submitted as jobs 61182–61188.
- **A3-6.** 5/5 final fits completed; `audit_fits --stage check` reported 0 problems (158 fits). `audit_evals --stage a3_test` staged 10 checkpoints. `make_jobs --stage a3_test` rendered 20 jobs (4.5 GPU-h expected) and submitted them.
- **A3-7 (19:30).** All 20 test jobs completed. `aggregate.py --a3` wrote `results_a3.md`/`.json`; `verify_contracts` IDENTICAL. A3 KiCad native 141.39 TPS vs 143.89 original (−1.7%); math 127.48 vs 129.22.
  - Extended-grid HM (primary per A3): maps_full 1.440 (KiCad 2.191 at 3e-3 vs 2.198 at 3e-4), **fusion_delta 1.443** (KiCad 2.341 at 3e-3 vs 2.088 at 1e-3), body_r16 1.484, body_r64 1.460, body_r128 1.464 and body_r256 1.495 (both unchanged).
  - Original-grid table unchanged (`results.md`).

### Amendment A4 (2026-11-09, equal timing passes for `fusion_delta`; approved by the user; written before any A4 output exists)
**Reason.** The rebuttal compares the five per-stream maps (`maps_full`) head to head with the direct fusion-projection
update (`fusion_delta`). Under the paper's pass convention (§2.5) every `maps_full` checkpoint is the mean of 3 test
timing passes, but every `fusion_delta` checkpoint is a single pass. On 2026-11-09 the user approved equalizing the
passes for this comparison: every selected `fusion_delta` test checkpoint gets timing passes 1 and 2, so both arms are
3-pass means. No other arm changes.

**Cells.** 8 checkpoints × passes {1, 2} = **16 test evaluations** on the 128 Table-2 prompts. Pass 0 of each
checkpoint already exists and is reused.

| Campaign | Target | LR | Pass 0, subset 43 (job, day) | Pass 0, subset 44 (job, day) | Natives reused |
|---|---|---|---|---|---|
| original (G9) | GSM8K | 1e-3 | 59460, 2026-11-07 | 59444, 2026-11-07 | original natives, 3 passes, 2026-11-07 |
| original (G9) | KiCad | 1e-3 | 59486, 2026-11-07 | 59469, 2026-11-07 | original natives, 3 passes, 2026-11-07 |
| original (G9) | NanoCoder | 3e-4 | 59454, 2026-11-07 | 59438, 2026-11-07 | original natives, 3 passes, 2026-11-07 |
| A3 (A3-6, `--campaign a3`) | KiCad | 3e-3 | 61226, 2026-11-08 | 61215, 2026-11-08 | A3 natives, 3 passes, 2026-11-08 |

The cells are `selection.json` (`fusion_delta`: math 1e-3, KiCad 1e-3, NanoCoder 3e-4) and the one changed
`fusion_delta` cell of `selection_a3.json` (KiCad 3e-3). `audit_evals.py` re-derives them from the two files and
refuses if they differ from this table.

**Unchanged.** The prompts, evaluator (`evaluate.py`, `common.py`), decoding (greedy, cap 2,048, BF16 SDPA, seed 0,
warmup), checkpoints and exports (the audited `export_sha256` of `fits_index/`), metric definitions (`aggregate.metrics`),
selection rule and selections, node (node08) and job resources. No new fit is made.

**Natives are reused, not re-run.** ×native keeps the denominator of each cell's campaign: the 3 original native passes
(2026-11-07) for the original cells and the 3 A3 native passes (2026-11-08) for KiCad 3e-3.
*Disclosure:* the new passes 1–2 run on a later day (2026-11-09 or after) than these natives and than the `maps_full`
passes they are compared with. A day-to-day shift in node speed therefore enters the 3-pass `fusion_delta` mean
through passes 1–2 only. For reference, the A3 KiCad native measured 1.7% below the original one a day later. The day
split below makes any such shift visible.

**Contracts.** Each A4 contract is the completed pass-0 contract of the same checkpoint with `timing_pass` set to 1
or 2:
- **A3 campaign:** nothing else changes. The wrapper `l1_eval.py` is the one that ran pass 0.
- **Original campaign:** `code['l1/l1_eval.py']` also changes, from `6cce7165…` (pre-A3) to `029c050c…` (the current
  wrapper). The current wrapper is the pre-A3 wrapper plus the optional `--campaign` argument, which these jobs do not
  pass, so the case, guard and evaluator code are identical (`diff audit/pre_a3/l1_eval.py l1_eval.py`). The pre-A3
  wrapper cannot run from the bundle, because A3 replaced it.

Every A4 key is new. No existing contract, release, plan or evaluation is changed or reused.

**Why not edit `TEST_PASSES`.** `common_l1.py` is not edited, so the 3-pass list for `fusion_delta` lives separately
(`audit_evals.A4_PASSES`), and `common_l1.TEST_PASSES` stays as it is:
- `common_l1.py`'s SHA-256 is part of every fit contract (`implementation['l1/common_l1.py']`). The 23 A3 fits
  (3e-3) are reconstructed with the current hash by `audit_fits`/`verify_contracts` C3, so any edit would break those
  reconstructions.
- `TEST_PASSES` also defines the existing `test_plan.json`/`a3_test_plan.json` (`audit_evals --stage test/a3_test`)
  and the rendered `test`/`a3_test` stages.

For the same reason, `l1_eval.py`, `l1_fit.py` and `pinned.py` are not edited.

**Gate.** The new policy flag `a4_test_authorized` starts **false**. The evaluator's own flags are already true and are
not reused for A4: `eval_test_authorized` since G9, `a3_eval_test_authorized` since A3-6. Each `jobs/a4_test/*.sbatch`
therefore first runs `common_l1.guard('a4_test_authorized')` (policy flag plus Slurm allocation) from the extracted
bundle and stops if it fails. A job-level guard is used because changing `l1_eval.py` would change the wrapper hash in
every A4 contract. The 16 A4 releases (`validation/eval_<key>_release.json`, `validation/a4_test_plan.json`) are staged
by `audit_evals.py --stage a4` before submission. The evaluator refuses any other key.

**Reporting.**
- `aggregate.py` (original grid, `results.md`) and `aggregate.py --a3` (both grids, `results_a3.md`) report each A4
  checkpoint as the mean of all its available timing passes (3 when A4 is complete). Under each table, a note line
  states this.
- `aggregate.py --a4` writes `results_a4.md`/`.json`. For each of the 8 checkpoints it shows:
  - every pass's TPS, τ, ×native, Slurm job and file day;
  - the **day split**: pass 0 vs. the mean of passes 1–2, and its relative change;
  - the 3-pass mean.

  It also shows the `fusion_delta` HM of both grids three ways (pass 0 only = the pre-A4 value, passes 1–2 only, all
  passes) next to the `maps_full` HM.
- A missing or incomplete A4 pass is listed, never silently replaced.
- The pre-A4 `results.{md,json}` and `results_a3.{md,json}` are kept in `audit/pre_a4/`.

**Code and configuration changes.** The pre-A4 copies and their SHA-256 are in `audit/pre_a4/` (`SHA256SUMS`), together
with hash lists of `validation/` and `jobs/` taken before any A4 file was written (`validation_SHA256SUMS`,
`jobs_SHA256SUMS`).

| File | Change |
|---|---|
| `audit_evals.py` | adds `A4_KIND`, `A4_PASSES = [1, 2]`, `A4_CELLS`, and two stages. `--stage a4` checks pass 0 (plan entry, export index, complete evaluation, contract = audited template + checkpoint, bundle code map), then derives and releases the 16 keys. `--stage a4_check` audits the completed A4 evaluations against the plan and against pass 0 (same prompts and input IDs; output-token and τ identity reported) |
| `make_jobs.py` | adds stage `a4_test`, which renders only the 16 released A4 jobs, 4 lanes: same 1-GPU/8-CPU/64G resources, account, partition, QoS and node as the test jobs, and the same lowered limits (KiCad 50, others 20 min). Estimates are each checkpoint's measured pass-0 wall time. `sbatch()` gains an optional `guard` line, off by default, so every existing stage renders byte for byte as before |
| `aggregate.py` | `main()` and `cell()` add the completed A4 passes of a checkpoint to its keys; adds `--a4` |
| `test_cpu.py` | adds T14–T17. Results go to `audit/cpu_tests_a4.json` (`cpu_tests_a3.json` is kept) |
| `execution_policy.json` | adds `a4_test_authorized: false` |

Not changed: `common_l1.py`, `l1_eval.py`, `l1_fit.py`, `pinned.py`, `export_index.py`, `select_lr.py`,
`verify_contracts.py` (C4 already allows `timing_pass` and `code[l1/*]`), all existing plans, templates and releases.

**A4 runbook.** The gates, in order:
1. **Flag.** Set `a4_test_authorized` to true and record it in the policy note.
2. **Upload.** Rebuild and upload the bundle with `build_code_bundle.py --package rebuttal/runs/l1_lora_sweep_20261107`
   (to `~/spec_decode/rebuttal/l1_code_bundle.tar`; the flag and the A4 releases travel in it). Copy `jobs/a4_test/`
   and `jobs/submit_a4_test.sh` to `~/spec_decode/rebuttal/l1/`.
3. **Submit.** Check `squeue`, then run `bash submit_a4_test.sh`: 16 jobs in 4 lanes, at most 4 GPUs.
4. **Check.** Fetch a node copy with the §6 `rsync`, then run `audit_evals.py --stage a4_check <copy>` (expect
  `A4 CHECK PASSED`, 16/16) and `verify_contracts.py <copy>`.
5. **Aggregate.** Run `aggregate.py <copy>`, `aggregate.py --a3 <copy>` and `aggregate.py --a4 <copy>`.

**GPU-hour estimate.** The measured pass-0 wall times (`sacct`) are, in seconds:

| Cell | Subset 43 | Subset 44 |
|---|---:|---:|
| GSM8K | 141 | 148 |
| NanoCoder | 199 | 208 |
| KiCad 1e-3 | 902 | 875 |
| KiCad 3e-3 | 803 | 811 |

That is 4,087 s per pass, and two passes take 8,174 s, so **≈ 2.3 GPU-h**. Wall time is ≈ 35–40 min on 4 lanes. The
Slurm-limit envelope is 9.3 GPU-h (8 × 50 + 8 × 20 min).

#### A4 execution log (2026-11-09, lead agent)

- **Runs.** The 16 A4 passes (jobs 61602–61617) completed. `audit_evals --stage a4_check` PASSED 16/16, with outputs identical to pass 0 on 128/128 prompts each. `verify_contracts` IDENTICAL.
- **Results.** `aggregate.py`, `--a3` and `--a4` were written. 3-pass `fusion_delta`: original-grid HM 1.431 vs maps 1.441; extended-grid HM 1.470 vs maps 1.440.
- **Day drift.** It is visible in the day split. The same math checkpoints, with identical outputs, ran 6–7% faster in passes 1–2 (2026-11-09) than in pass 0 (2026-11-07). KiCad changed −2% to +0%, NanoCoder −1% to +5%.
- **User decision (2026-11-09).** The A4 3-pass numbers are not used in the rebuttal for now, because the day drift makes them unreliable. The user's research partner will run additional training seeds to average out the noise and will update the rebuttal from those runs. The rebuttal keeps the pass-0 comparison (extended grid 1.440 vs 1.443). The A4 results remain recorded here and in `results_a4.md`.

### Amendment A5 (2026-11-09, same-GPU re-measurement of the tuned `maps_full` vs `fusion_delta` comparison; requested by the user through the lead; written before any A5 code or output exists)
**Reason.** The rebuttal's tuned comparison (extended grid, `selection_a3.json` `chosen_extended`) mixes sessions and
GPUs. The `maps_full` passes ran on 2026-11-07/08. `fusion_delta` pass 0 ran on 2026-11-07/08 and its A4 passes 1–2 ran
on 2026-11-09 on two other lanes. A4 showed a day drift of up to 7% for identical outputs. A5 re-measures both arms and
their native **on one GPU per target, inside one Slurm job, interleaved by pass**, so that every ×native ratio and every
arm-to-arm comparison within a target shares GPU, node, session and day. This is evaluation only: no fit, no selection,
no new checkpoint.

**Cells (fixed; `audit_evals.py` re-derives them from `selection_a3.json` and refuses if they differ).**

| Target | `maps_full` LR (campaign of pass 0) | `fusion_delta` LR (campaign of pass 0) | Native pass-0 source |
|---|---|---|---|
| GSM8K (math) | 1e-4 (original, `test_plan.json`) | 1e-3 (original, `test_plan.json`) | original `native_math_p0` |
| KiCad | 3e-3 (A3, `a3_test_plan.json`) | 3e-3 (A3, `a3_test_plan.json`) | A3 `native_kicad_p0` |
| NanoCoder | 1e-4 (original, `test_plan.json`) | 3e-4 (original, `test_plan.json`) | original `native_nanocoder_p0` |

Each arm uses both training subsets (43 and 44): 4 checkpoints + 1 native per target, × 3 timing passes = **15
evaluations per target, 45 in total**, on the 128 Table-2 prompts.

**Contracts.** Each A5 contract is the completed pass-0 contract of the same checkpoint (or native) with exactly:
- `case.l1_campaign` = `'a5'` (absent in the original campaign, `'a3'` in the A3 campaign);
- `code['l1/l1_eval.py']` = the A5 wrapper hash;
- `timing_pass` = 0, 1 or 2.

Every A5 key is therefore new; no existing contract, release, plan or evaluation is changed or reused. The evaluator,
prompts, decoding (greedy, cap 2,048, BF16 SDPA, seed 0, warmup), checkpoints (the audited `export_sha256` of
`fits_index/`), metric definitions (`aggregate.metrics`) and selections are unchanged.

**Wrapper change.** `l1_eval._pop_campaign` accepts `a5` besides `a3`. With `--campaign a5` the case gains
`l1_campaign = 'a5'` and the guard reads `a5_eval_test_authorized` (an A5 preflight or dev run needs flags that do not
exist, so it is refused). Without `--campaign` or with `--campaign a3` the case and guard are as before. The wrapper's
SHA-256 changes (pre-A5 `029c050c…`, kept in `audit/pre_a5/`). The A3/A4 release stages and `a4_check` reconstruct
their contracts with the current wrapper hash, so they are tied to the pre-A5 wrapper; their recorded audits
(`audit/a3_*`, `audit/a4_*`) stand and are not re-run.

**Gate.** New policy flag `a5_eval_test_authorized`, **false** until `audit_evals.py --stage a5` passes on a fresh node
copy. The flag is read by the evaluator's own guard (`l1_eval.execution_guard`, plus the Slurm allocation check). The 45
releases (`validation/eval_<key>_release.json`, `validation/a5_test_plan.json`) are staged by `--stage a5`; the
evaluator refuses any other key.

**Jobs (fixed design).** Three Slurm jobs on node08, one per target, 1 GPU each (8 CPUs, 64G, account/partition/QoS as
the test jobs). Inside a job everything runs sequentially on that one GPU, in this order:
for pass in 0, 1, 2: native, `maps_full` s43, `maps_full` s44, `fusion_delta` s43, `fusion_delta` s44.
- At job start, before each evaluation and at job end the job logs `CUDA_VISIBLE_DEVICES`, `SLURM_JOB_GPUS` and
  `nvidia-smi --query-gpu=index,uuid,name,clocks.max.sm --format=csv`. At start and end it also logs the UUID that torch
  sees for its device 0. The log goes to `a5_gpu/<job name>_<job id>.log` in the node package and to the Slurm `.out`.
- An evaluation that fails is recorded (`rc`) and the job continues with the next one; the job exits non-zero if any
  evaluation failed.
- Lanes: KiCad alone in one lane; math then NanoCoder (`afterany`) in a second lane. A5 never holds more than 2 GPUs.
  This respects the 5-GPU cap while W2F holds 3, and does not lengthen the critical path (KiCad).
- *Order disclosure:* within a pass the order is fixed (native first, `maps_full` before `fusion_delta`), not
  randomised.

**Time limits (from `sacct` of the existing evaluations of exactly these checkpoints, `ElapsedRaw`).**

| Target | Native | `maps_full` s43 / s44 | `fusion_delta` s43 / s44 | Per pass (max) | 3 passes | Slurm limit | Per-evaluation timeout |
|---|---:|---:|---:|---:|---:|---:|---|
| GSM8K | 171–190 s | 136–144 / 137–146 s | 135–146 / 139–148 s | 774 s | 38.7 min | 75 min | 10 min |
| KiCad | 1,771–1,937 s | 820–884 / 875–895 s | 802–806 / 790–848 s | 5,370 s | 268.5 min | 375 min | native 45, mapped 25 min |
| NanoCoder | 215–227 s | 205–214 / 195–207 s | 198–208 / 195–208 s | 1,056 s | 52.8 min | 90 min | 10 min |

**Estimate:** ≈ 5.8 GPU-h (KiCad 4.3, NanoCoder 0.9, math 0.6) and ≈ 4.4 h wall. The Slurm-limit envelope is 9.0 GPU-h.

**Analysis (`aggregate.py --a5` → `results_a5.md`/`.json`).** Defined before any output:
- **Every evaluation:** TPS (`mean_request_tps`), τ (`average_acceptance`), ×native = its TPS / the native TPS of the
  **same pass in the same job**, GPU UUID (from the job's GPU log), Slurm job id.
- **Per checkpoint:** the 3-pass mean of the per-pass ×native.
- **Per target and arm:** the mean over subsets 43/44 (both shown).
- **HM** over GSM8K/KiCad/NanoCoder for `maps_full` and `fusion_delta`.
- **Shown beside the A5 numbers:**
  - the current rebuttal table (pass-0 `fusion_delta`; `maps_full` 3 passes): maps 1.386/2.191/1.105, HM 1.440; direct 1.326/2.341/1.113, HM 1.443;
  - the A4 3-pass `fusion_delta` (`results_a4.md`, extended grid): 1.371/2.335/1.132, HM 1.470.
- **Secondary (JSON only):** the paper-convention ratio (3-pass mean TPS / 3-pass mean native TPS).
- **τ parity:** decoding is deterministic greedy, so every A5 evaluation must have exactly the τ of the earlier
  evaluations of the same checkpoint/native. These are the pass-0 contract source plus every other completed pass:
  `maps_full` passes 1–2, A4 passes 1–2, and the 3 native passes of the campaign. Any mismatch is reported loudly.
  `audit_evals.py --stage a5_check` also counts output-token identity with pass 0.
- **Same-GPU check:** each job's logged UUIDs must be identical at start, before every evaluation and at end. Any
  difference is reported as a failure of the A5 design for that target.
- A missing, incomplete or failed evaluation is listed, never replaced.

**Code and configuration changes** (pre-A5 copies and SHA-256 in `audit/pre_a5/`, with hash lists of `validation/` and
`jobs/` taken before any A5 file was written):

| File | Change |
|---|---|
| `l1_eval.py` | `_pop_campaign` accepts `a5` |
| `audit_evals.py` | adds `A5_CELLS`, `A5_PASSES = [0, 1, 2]` and stages `a5` (derive and stage the 45 releases from the completed pass-0 contracts → `validation/a5_test_plan.json`, `audit/a5_release_audit.json`) and `a5_check` (→ `audit/a5_check.json`) |
| `make_jobs.py` | adds `--stage a5_test` (separate renderer: 3 multi-evaluation jobs + `submit_a5_test.sh`); existing stages render byte for byte as before |
| `verify_contracts.py` | C4 allows `case.l1_campaign` for `a5` as for `a3` |
| `aggregate.py` | adds `--a5`; `main()`, `--a3` and `--a4` are unchanged and never read A5 evaluations |
| `test_cpu.py` | adds A5 tests; results go to `audit/cpu_tests_a5.json` |
| `execution_policy.json` | adds `a5_eval_test_authorized: false` |

Not changed: `common_l1.py`, `l1_fit.py`, `pinned.py`, `export_index.py`, `select_lr.py`, all existing plans, templates,
releases and evaluations.

**A5 runbook.**
1. Run `audit_evals.py --stage a5 <fresh node copy>`; expect 45 releases for 15 contract sources. Run `verify_contracts.py`.
2. Set `a5_eval_test_authorized` and record it in the policy note.
3. Run `make_jobs.py --stage a5_test`. Rebuild the bundle with `build_code_bundle.py --package rebuttal/runs/l1_lora_sweep_20261107`,
   upload it to `~/spec_decode/rebuttal/l1_code_bundle.tar` and check its SHA-256 on Turing. Copy `jobs/a5_test/` and
   `jobs/submit_a5_test.sh` to `~/spec_decode/rebuttal/l1/`.
4. Check `squeue`, then run `bash submit_a5_test.sh`.
5. Fetch a node copy, then run `audit_evals.py --stage a5_check <copy>`, `verify_contracts.py <copy>` and `aggregate.py --a5 <copy>`.


### Amendment A6 (2026-11-10, timing passes 1–2 for the tuned drafter LoRA r128; requested by the user; written before any A6 output exists)

**Reason.** Under the paper convention, `maps_full` has 3 timing passes per test checkpoint and every other arm 1; A4
equalised `fusion_delta`. The tuned drafter-LoRA r128 (`body_r128`, the rank of the paper's Table 21 row) is still single
pass, and the partner rebuttal compares it with the maps. A6 adds passes 1 and 2 for its 6 selected test checkpoints
(dev-selected LR 1e-3 on every target; subsets 43 and 44), so body_r128 becomes a 3-pass mean like maps_full and fusion_delta.
Evaluation only. Construction identical to A4 (`a6.py`, reusing `audit_evals.a4_expected`): pass-r contract = the completed
pass-0 contract with `timing_pass = r` and the current wrapper hash; × native as in A4 (the same-campaign native passes 0–2).
Separate files: `audit/a6_release_audit.json`, `validation/a6_test_plan.json`, `jobs/a6_test/`, `jobs/submit_a6_test.sh`.
Flag `a6_test_authorized`, false until the A6 release audit passes. node08, at most 3 GPUs.


### Amendment A9 (2026-11-11 20:57 IST, new arm `mapsfull_body_r64_split`: maps + drafter-body LoRA r64 trained jointly with one learning rate per parameter group; requested by the user through the lead; written before any A9 output exists)

Numbering: A6 is the body_r128 timing amendment above, A7 is `results_a7.md` (spectra) and A8 is the sibling package
`../a8_lowrank_truncation_20261111`; this is therefore A9. Code: `a9_joint_r64/` (new files only). No existing L1 file,
release, plan, fit or evaluation is edited or reused as an output location.

**Question.** The L3 arm (`mapsfull_body_r128`, one shared LR on the original grid, HM 1.433) is below both of its parts
tuned alone (`maps_full` 1.441, `body_r64` 1.460, extended grid). Hypothesis: one LR is wrong for two parameter groups
whose tuned LRs differ by up to 10x. A9 trains the joint placement with each group at its own already-selected LR.

**Arm (fixed).** Kind `mapsfull_body_r64`: exactly the L3 wrapper (`l1_fit.build_joint`) with rank 64: the unchanged
`build('body_r64')` (rank appended to `VARIANTS` as for every `body_rN` arm; LoRA on q/k/v/o/gate/up/down of the 5 draft
layers, alpha = 2r, LoRA in FP32, base frozen), then `draft.fc = MapProjection(fc.weight, 0)` (identity maps), same order
as L3. Trainable parameters 32,768,000 (maps) + 18,350,080 (LoRA) = 51,118,080.

**Split-LR rule (fixed; no LR sweep, no dev selection).** AdamW (weight decay 0, fused) with two parameter groups:
maps parameters (`draft_model.fc.A.*`) at the `maps_full` LR and LoRA parameters (`*lora_*`) at the `body_r64` LR, both
taken from `selection_a3.json` `chosen_extended` (extended grid, the primary L1 table):

| Target | maps group LR (`maps_full`) | LoRA group LR (`body_r64`) |
|---|---|---|
| GSM8K (`math`) | 1e-4 | 1e-3 |
| KiCad | 3e-3 | 3e-3 |
| NanoCoder | 1e-4 | 3e-4 |

Each group follows the paper schedule with its own peak: lr_g(k) = peak_g · min(1, k/25.6) · ½(1 + cos(π·max(0, (k−25.6)/486.4))),
k = 1..512 (5% warmup, cosine to 0). Gradient clipping at 1 on the **total** norm over both groups, as before.
**Control (secondary, run only after the primary arm):** `mapsfull_body_r64_shared`, the same build with one shared LR
equal to the `body_r64` LR (both groups at that peak). On KiCad the two LRs are equal (3e-3), so the KiCad control is
the primary KiCad fit itself (identical configuration); only GSM8K and NanoCoder control fits are made.

**Unchanged (L1 §2.2).** S1 data and manifests (subsets 43 and 44, 4,096 examples, cap 4,096), AUF loss, 32 anchors,
512 updates, global batch 8 (2 GPUs × microbatch 2 × accumulation 2), seed 42 and anchor seeds, final checkpoint,
`export()` (merges LoRA layers and `MapProjection`). Implementation: `a9_fit.py` compiles the unchanged `fit_lora.py`
with L1's AST transformation (`l1_fit.transformed_tree`, imported, not edited) plus three A9 substitutions, each asserted
to occur exactly once: the `AdamW(parameters, …)` argument becomes the two groups (partition asserted: maps = the fc
`MapProjection` parameters, LoRA = all other trainable parameters, all named `lora_`); the schedule peak becomes 1 (the
logged `lr` is the schedule multiplier); `g['lr'] = lr` becomes `g['lr'] = g['peak'] * lr`. The contract and summary
`lr` field records `{maps, lora}`. The canonical 2-update bounded preflight (`fit_lora.py --preflight`) is used; a
1-update preflight would need a trainer edit (as in A3).

**Evaluation (L1 §2.5, unchanged).** The canonical evaluator through L1's `l1_eval.py` (imported, not edited), test
split, the 128 Table-2 prompts, greedy, cap 2,048, BF16 SDPA, seed 0, warmup; one timing pass per checkpoint (the L1
convention for every arm except `maps_full`, as for L3). Contract gate: every A9 evaluation contract must equal L1's
audited test template of the same target and method (`validation/eval_templates.json`) except `case.l1_campaign = 'a9'`,
`case.a9_session`, `timing_pass`, `code['l1/l1_eval.py']` (current wrapper), the added `code['a9/a9_eval.py']` and
`checkpoint_sha` (must equal the audited A9 export SHA-256).
**Native in the same session.** One 1-GPU Slurm job per target on node08, sequential on one GPU, GPU UUID logged before
every evaluation: native (pass 0), the A9 checkpoints (s43, s44; then control s43, s44 where they exist), native (pass 1).
× unadapted = TPS / mean of the two same-job native passes. Also reported: × L1 native (the L1 original-campaign native
TPS, 3 passes: 129.22 / 143.89 / 147.34), for reading beside the existing rows, as L1b did.

**Reporting.** `results_a9_joint_r64.md`: per target the mean over subsets 43/44 (both shown) of × unadapted, τ, HM over
the three targets; parameter counts; the existing rows (`maps_full`, `body_r64`, `body_r128`, L3 r128 joint) reprinted
from `results_a3.md` (extended grid) beside it; the control if run; every failure, divergence or stopped fit reported.
A fit that stops on a non-finite loss/gradient is not retried and is reported as such.

**Gates.** Policy `a9_joint_r64/execution_policy.json` (on Turing: `~/spec_decode/rebuttal/a9j/`), flags
`preflight_authorized`, `fit_authorized`, `control_fit_authorized`, `eval_authorized`, all false at writing. Order:
(G0) local CPU tests of the AST transform, the parameter-group construction and the export audit; (G1) preflight job:
three 2-update preflights (one per target, split LRs) + CPU audit (parameter partition and counts, frozen parameters,
per-group LR in the saved optimizer state, contract, export audit) → releases; (G2) 6 primary fits (2 GPUs, one lane),
CPU export audit per target; (G3) evaluation sessions; control fits run after the primary fits in the same lane.
Jobs are named `a9j-*`, run on node08, `--nice=500`, and never hold more than 3 GPUs; the account total stays ≤ 6 GPUs.
Outputs: node08 `/tmp/yashas.kotre/spec_decode/rebuttal/runs/l1_a9_joint_r64_20261111/`.

**2026-11-11 23:01 IST — Amendment A9 cancelled (user instruction via the lead).** The `mapsfull_body_r64` joint arm is not run: no A9 job was ever submitted (no preflight, relay, fit or evaluation), and no A9 output exists. The files already written under `a9_joint_r64/` are kept as written.
