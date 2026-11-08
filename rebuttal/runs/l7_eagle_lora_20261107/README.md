# L7: maps vs drafter LoRA on a second drafter family (EAGLE-3). Pre-registered 2026-11-07, prepared and not launched

Plan row **L7** ([`../../plan.md`](../../plan.md) §3.3). Nothing has been submitted. Turing was used read-only (`ls`, `cat`,
`find`, `du`, `sha256sum`, `squeue`, and one `python3` that read a safetensors header). Every flag in
[`execution_policy.json`](execution_policy.json) is `false`. No file outside this folder was created or changed. The design
below was fixed before any L7 output existed; after the first submission §3 may not change (dated amendments only).

| Reviewer × point | Question |
|---|---|
| **aBh8 W1** ("LoRA-tuning the drafter is the comparison that matters") | Does the maps-vs-drafter-LoRA comparison of L1 hold on a different drafter architecture (EAGLE-3: one decoder layer, fused 3-stream input, recurrent drafting with a reduced vocabulary)? |
| **aBh8 W2** ("does the map approach only work on particular tasks?") | On EAGLE-3 the paper's maps give 1.67× / 2.05× / 1.47× on GSM8K / KiCad / NanoCoder (Table 13). Is that a property of the maps or would a drafter LoRA do the same on the same data? |

## 1. What Table 13 used, and what exists now

* **Fit** (`experiments/phase1_eagle_auf_20260916/train.py`, sha `0635e73b…`): three identity-initialised 2,560 × 2,560 maps in
  front of the frozen EAGLE-3 `fc` (19,660,800 parameters), custom recurrent AUF over up to 8 draft predictions (first error
  inclusive, OOV stops the path), 32 response anchors per example (`random.Random(42+ix)`), 4,096 trajectories shuffled with
  `random.Random(42)`, one epoch = 512 updates, global batch 8 (2 GPUs × 4 sequential), AdamW 1e-4, wd 0, 5 % warmup + cosine,
  clip 1, seed 42, TF32 off; export = `F_i W_i` folded into `fc.weight`.
* **Features** (`phase1_extensions_20260916/capture_eagle.py`, `57e54bab…`): Transformers prefill of the saved LoRA-target token
  IDs, LoRA active and disabled, HF hidden-tuple taps [2, 18, 33], every prompt + response position.
* **Evaluation** (`phase1_eagle_auf_20260916/evaluate.py` → `phase1_extensions_20260916/evaluate.py`, `9e5f6ade…`/`be04ddb0…`):
  128 held-out prompts per target, BF16 greedy, thinking off, caps 2,048 / 2,048 / **8,192** (GSM8K / NanoCoder / KiCad), tree
  60/7/10, two excluded warmups, CUDA-synchronised request timing. Table 13 = the seed-42 fit, **three timing passes**
  (`eagle_seed42_passes_20260925/summary.json`); denominator = the saved **single-pass** unadapted EAGLE-3 control
  (`dflash_ready_20260913/measurements/qwen4b_<d>_eagle3_full_part0.json`, `eagle_benchmark.py`): 71.19 / 73.82 / 81.77 TPS,
  τ 3.347 / 3.794 / 3.852.
* **What survives.** The seed-42 maps exports (math, NanoCoder) + receipts: `~/spec_decode/eagle_seed42_stage` (sha256 =
  `sha256.txt`, checked). The seed-42 training cohort is only partly recoverable (math 3,267 / 4,096, KiCad 1,848 / 4,096
  token sequences), its EAGLE features are purged; the seed-42 KiCad export is not on Turing (only eagle_repeats' 2-update
  KiCad gate on E2 subset 43). **node08 has no EAGLE stack**: no `experiments/dflash_ready_20260913` (no `.venv-eagle`, no
  compat checkout), no `model_staging/eagle3_qwen3_4b`, and the home copy `~/spec_decode/ready_stage_20260913/eagle3_qwen3_4b`
  lost its `model.safetensors` (only config/README/license/download manifest remain). The original offline wheels survive
  (`ready_stage_20260913/wheels`, sha256 pinned) and `setup_eagle_env.sh` (= local, `e24b45ed…`).
* **Data.** L1's S1 regenerated the E2 subset-43/44 trajectories for all three targets (node08, `rebuttal/runs/
  l1_lora_sweep_20261107/manifests/4b_<d>_subset43.json`, contracts in L1's S1 receipt). L1's features are DFlash taps
  (HF indices 2/10/18/26/34, vLLM capture); EAGLE needs index 33 and the paper's EAGLE capture path, so **features must be
  re-captured; the token sequences are reused**.

## 2. Pre-registered design

### 2.1 Data (both arms identical)
E2 subset 43 = L1's S1 subset-43 records (math and NanoCoder regenerated rollouts, KiCad original E2 tokens), 4,096 per target,
L1 manifest order, cut at the manifest length (`l7_sources.py`; KiCad additionally token-identical to the E2 KiCad shards of
eagle_repeats). These are the same token sequences every L1/L4/L5 DFlash arm trains on. Features: the unchanged EAGLE capture.

### 2.2 Arms

| Arm | Trainable part | Parameters | LR | Status |
|---|---|---:|---|---|
| `maps` | three identity-initialised maps before the frozen `fc` (the paper arm; trainer = paper code with two location substitutions) | 19,660,800 | 1e-4 | core |
| `lora_r128` | LoRA r128 (alpha 256) on the EAGLE-3 decoder layer (q/k/v/o/gate/up/down); `fc` and everything else frozen | 8,323,072 | 1e-4 | core |
| `lora_r302` | same, equal parameters to the maps (−0.12 %) | 19,637,248 | 1e-4 | O1 |
| O2 arms | `maps` / `lora_r128` at the LR L1 selected on dev for `maps_full` / `body_r128` on the same target (only where ≠ 1e-4) | | L1-selected | O2 |
| unadapted EAGLE-3 | — | 0 | — | saved control (Table 13 denominator) |

* LoRA = the paper's body-LoRA config (`assets.body_only`, `auf32 build('body_r128')`): alpha 2r, dropout 0, bias none, the
  seven projections of the (only) decoder layer, injected after the paper froze every drafter parameter, LoRA tensors FP32;
  merge = auf32 `export()` formula (`base.float() + get_delta_weight().float()` → BF16). Per rank 65,024 parameters
  (q/k/v read 2 × hidden = 5,120; from the released config).
* Everything else is the paper trainer for both arms: objective, anchors, data order, batching, DDP, schedule, clipping,
  precision, export layout (`verify_contracts.py` S3 prints the substitutions).
* r128 is the paper/L1 body-LoRA rank (Table 21 `body_r128`); on EAGLE-3 it has 42 % of the maps' parameters, hence O1.
* O1/O2/O3 are decided by the lead before any L7 **evaluation** output exists (amendment here).

### 2.3 Evaluation
The Table 13 evaluator chain, unchanged except one loading line (§4): same prompts, caps, tree, warmups, timer. Timing passes
as Table 13: **3 passes per checkpoint for GSM8K and NanoCoder; KiCad pass 0** (cap 8,192; one KiCad pass costs
1.2–2.4 GPU-h; the paper's three KiCad passes differ by < 0.7 % in TPS with τ and all 128 outputs identical,
`tab:x-eaglepasses`); KiCad passes 1–2 are O3. Denominator: the saved unadapted control, exactly as Table 13.

### 2.4 Environment-reproduction gate (repro)
Before any capture result is used: `l7_loadcheck.py` proves on GPU that the L7 loading (`load_state_dict(export,
strict=False)`) gives a bit-identical drafter to the paper's fc-only copy for the Table 13 math export, and the Table 13 math
and NanoCoder exports are re-evaluated with the L7 evaluator (pass 0): all 128 outputs and τ must equal the paper's pass-0
records (τ 5.695 / 5.668), TPS is reported beside Table 13's node08 passes (117.36–119.83 / 120.01–120.26).

### 2.5 Metrics and reading (fixed now)
Throughput = mean per-request tokens/s; τ = pooled accepted tokens / verification steps (upstream counter), as Table 13;
×unadapted = mean throughput over passes / saved control; τ ratio; outputs equal across passes; HM over targets. Per target,
LoRA **matches** maps if |TPS_LoRA / TPS_maps − 1| ≤ 0.02 and |τ_LoRA / τ_maps − 1| ≤ 0.02, else maps **lead**/**trail**.
Replication check: maps refit (subset 43) vs Table 13 (seed 42). Every planned cell is reported; diverged fits are results;
infrastructure failures are resumed with identical scripts.

## 3. Staged execution (parts)
* **Part A** = GSM8K + NanoCoder: staging, repro gate, captures, fit gates, fits, evaluations (≈ 3.6 GPU-h).
* **Part B** = KiCad (flag `kicad_authorized`): capture gate, capture (13.7 M response tokens), fit gate (includes the
  replication of eagle_repeats' E2-subset-43 KiCad maps gate: supervised/OOV counts must be identical), fits, pass-0
  evaluations at cap 8,192 (≈ 5.9 GPU-h).
Both parts are pre-registered now; B can follow A once A's gates pass.

## 4. Code reuse (unchanged; sha256 in `common_l7.PINS`/`LOCAL_PINS`, compat tree digest `COMPAT_TREE_SHA`)

| Reused file | SHA-256 | Used by |
|---|---|---|
| `experiments/phase1_eagle_auf_20260916/train.py` | `0635e73b…` | `l7_train.py` |
| `experiments/phase1_eagle_auf_20260916/evaluate.py`, `phase1_extensions_20260916/evaluate.py`, `modules.py`; `dflash_extensions_20260916/modules.py` | `9e5f6ade…`, `be04ddb0…`, `6db8cf9e…`, `4d6770de…` | `l7_evaluate.py` |
| `experiments/phase1_extensions_20260916/capture_eagle.py`, `dflash_reconstruction_20260913/common.py`, upstream `dflash/model.py` | `57e54bab…`, `b049e4c4…`, `f55b7fe0…` | `l7_capture.py` |
| `experiments/dflash_ready_20260913/setup/qwen4b.json`, `setup_eagle_env.sh`, `compat/EAGLE` (51 `.py`; `cnets.py` `367186a8…` = the patch recorded in `setup/eagle_compat.json`) | `a8c20b58…`, `e24b45ed…`, tree `ef4a26a0…` | all EAGLE jobs, `l7_stage.py` |
| Table 13 records: seed-42 pass-0 measurements, `eagle_seed42_passes_20260925/summary.json`, unadapted controls, paper fit/gate summaries | `LOCAL_PINS` | audits, aggregate |
| L1 `export_index.py` (`compare`, `gamma`) | `534b3998…` | `l7_export_audit.py` (node copy from L1's bundle) |

**Substitutions (all exact, single-occurrence; `verify_contracts.py` → `audit/static_contract_diff.txt`).**
* `capture_eagle.py`: output root `R=HERE/'eagle'` → `capture/`; token source `dflash_decay32…/features/{d}` → `sources/{d}`
  (the eagle_repeats `capture.py` pattern).
* `train.py`: `E` → `fit/<arm>/`; paired cache → `capture/paired/`. **`maps` stops here (= the paper trainer).** LoRA arms add
  eight substitutions that only swap the trainable part (build, optimizer/clip parameter lists, gradient-norm log, adapter
  save, export merge, parameter count, initializer/arm summary fields). O2 only: the three `1e-4` literals → `LR` (AST;
  identity at 1e-4).
* Evaluator: `E` → `eval/<arm>/pass<P>/` (runs/validation symlinks; the eagle_seed42_passes pattern), and the inner line
  `model.ea_layer.fc.weight.data.copy_(state['fc.weight'])` → `L7_LOAD(model.ea_layer, state)` = EaModel's own
  `load_state_dict(…, strict=False)` on the export. Needed because the paper evaluator loads only `fc.weight` and would
  silently ignore a drafter LoRA; for maps exports the loaded drafter is bit-identical (repro gate).

**Expected contract diffs.** Fit summaries vs the paper's `runs/<d>/summary.json`: timing/history; LoRA arms also
`trainable_parameters`, `initializer`, `arm` (O2: `lr`). Measurement headers vs the paper's pass-0 headers: `export_sha256`,
`worker`/`workers` (math/NanoCoder run as 1 worker, KiCad as 2; sharding does not change per-request timing).

## 5. Deviations (none changes an objective, schedule, init of the paper arm, prompt, capture or generation)

| ID | Deviation | Why | Effect |
|---|---|---|---|
| D1 | Training data = E2 subset 43 (L1 S1), not the seed-42 cohort of Table 13 | seed-42 cohort partly lost, features purged; L1 data = the DFlash comparison data | `maps` refit is also a replication of Table 13 on another subset |
| D2 | One evaluator line changed (fc-only copy → full-state load) | a LoRA export changes midlayer weights | bit-identity for maps exports proved (loadcheck + repro) |
| D3 | EAGLE venv rebuilt from the original wheels, EAGLE-3 weights re-downloaded at the pinned revision | node08 scratch purged; home copy lost the weights | versions = ENVIRONMENT.md overlay; weights sha256 = 2026-09-13 manifest; repro gate |
| D4 | KiCad 1 timing pass (Table 13: 3) | cost of cap-8,192 decoding | τ/outputs deterministic; O3 adds passes 1–2 |
| D5 | Unadapted = saved control (not re-measured) | Table 13's own denominator | same convention as Table 13 |
| D6 | Captures keep the paper's LoRA-disabled `base` features (unused by AUF) | unchanged capture code | ≈ 2× capture time/storage, as eagle_repeats |
| D7 | All jobs on node08 (Table 13 pass 0 on node07/09, passes 1–2 on node08) | single staged node | maps and LoRA timed on the same node |

## 6. Runbook (one flag at a time; each gate passes before the next submission)

**G0 local (done).** `python3 -B test_cpu.py` → 10/10 (`audit/cpu_tests.json`); `python3 -B verify_contracts.py` →
STATIC_CONTRACTS_OK; `python3 -B make_jobs.py --stage all`.

**Before G1.** (1) Lead decides O1/O2/O3 → amendment. (2) Reserve GPU-h. (3) Add to `TREES` in
`rebuttal/runs/node_stage_20261106/build_code_bundle.py` (all needed; `test_cpu.py` T2 shows they are necessary):
```
('experiments/phase1_eagle_auf_20260916', 1, {'.py'}), ('experiments/phase1_extensions_20260916', 1, {'.py'}),
('experiments/dflash_extensions_20260916', 1, {'.py'}), ('experiments/dflash_reconstruction_20260913', 1, {'.py'}),
('experiments/dflash_ready_20260913/setup', 1, {'.json'}), ('experiments/dflash_ready_20260913', 1, {'.sh'}),
('experiments/dflash_ready_20260913/compat/EAGLE', None, {'.py'}),
```
(4) `python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/l7_eagle_lora_20261107`;
`scp …/dist/code_bundle.tar turing:~/spec_decode/rebuttal/l7_code_bundle.tar` (after every gate). (5) Copy `jobs/` to
`~/spec_decode/rebuttal/l7/`. (6) `squeue -u yashas.kotre`; submit with `AFTER=<jobid>` so all packages stay ≤ 4 GPUs.

**G1 stage** (`stage_authorized`; CPU, network): `submit_stage_A.sh` (venv, EAGLE-3 weights, gate ids, seed-42 exports;
math/NanoCoder sources), `submit_stage_B.sh` with `kicad_authorized` (KiCad sources).

**G2 repro + capture gates** (`repro_authorized`, `capture_preflight_authorized`): `submit_gate1_A.sh` (`_B` for KiCad).
Fetch, `audit.py --stage gate1 <copy>` (dry run), review the capture-gate audit records and the repro comparison, then
`--auditor … --note … --confirm` → capture approvals (`capture/validation/<d>_approved.json`) + `capture_preflight_*` releases.
**Gate:** loadcheck passed, repro outputs 128/128 and τ equal to the paper's pass 0.

**G3 captures** (`capture_authorized`): `submit_capture_A.sh` / `_B`. `audit.py --stage capture <copy> --domain d --confirm …`
→ `capture_<d>_release.json`.

**G4 fit gates** (`fit_preflight_authorized`): `submit_fitgate_A.sh` / `_B` (maps + LoRA gate fits, evaluator preflights,
CPU export audits). `audit.py --stage fitgate <copy> --domain d --confirm …` → fit releases (+ paper-format
`fit/<arm>/validation/<d>.json`). NanoCoder/KiCad releases follow their own gates.

**G5 fits** (`fit_authorized`): `submit_fit_A.sh` / `_B` (+ CPU export audits). `audit.py --stage fit <copy> --arm <arm>
--domain d --confirm …` per cell → evaluation releases (export sha256 bound).

**G6 evaluations** (`eval_authorized`): `submit_eval_A.sh` / `_B` (O3: `submit_o3_kicad_passes_B.sh`).

**G7 aggregate.** `python3 -B aggregate.py <copy>` → `results.md`, `results.json`; `verify_contracts.py <copy>`.

**Fetching a node copy** (read-only):
```
R=yashas.kotre@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l7_eagle_lora_20261107/
rsync -a --exclude '*.safetensors' --exclude '*.pt' --exclude 'sources/' "$R" <copy>/
```

## 7. GPU-hour estimate (expected; envelope = GPUs × limit)

Unit costs: paper seed-42 fits 164 / 184 / 1,149 s (math / NanoCoder / KiCad, 2 GPUs) + ≈ 3 min load/export; paper generation
per 128 prompts: maps 162 / 234 / 4,187 s, unadapted 269 / 336 / 8,518 s; eagle_repeats capture estimates 11 / 12 / 70 min and
8-min capture gates; +2 min model load per evaluation run.

| Stage | Part A (GSM8K + NanoCoder) | Part B (KiCad) |
|---|---:|---:|
| stage (CPU) | 0 | 0 |
| repro + capture gates | 0.55 | 0.13 |
| captures | 0.38 | 1.17 |
| fit gates (+ CPU audits) | 0.53 | 0.30 |
| fits (2 arms, + CPU audits) | 0.95 | 1.53 |
| evaluations (A: 2 arms × 3 passes; B: 2 arms × pass 0, 2 workers) | 1.15 | 2.73 |
| **Total** | **≈ 3.6** | **≈ 5.9** |
| Envelope | 11.6 | 20.3 |
| O1 `lora_r302` | +1.2 | +2.4 |
| O3 KiCad passes 1–2 | — | +5.5 |

Core A + B ≈ 9.4 GPU-h, above the 6 GPU-h target (plan: 5): KiCad's cap-8,192 decoding (≈ 1.2–2.4 GPU-h per pass) and its
13.7 M-token two-prefill capture dominate. Part A alone is ≈ 3.6. New scratch ≈ 0.65 TB (KiCad capture ≈ 0.5 TB).

## 8. Risks
1. **Environment rebuild.** The venv/weights are rebuilt (D3); the repro gate catches any drift before data are used.
2. **HF download from node08** (L1's stage job downloaded adapters the same way); if blocked, stage the four files from a
   machine with access into `model_staging/eagle3_qwen3_4b` and re-run (sha256 enforced).
3. **KiCad LoRA evaluation time** if the LoRA drafter is near unadapted speed: 71 min per worker (limit 180).
4. **Memory** of the LoRA arm on long KiCad sequences: the maps fit peaked at 24.6 GB; the LoRA gate on the length extremes
   (the paper gate puts the shortest/longest records first) runs before any full fit.
5. **L1 dependency**: L7 reads L1's S1 manifests/records (contracts pinned, checked on the node); O2 needs L1's selection.

## 9. Pending Turing checks (VPN down at the end of preparation; run read-only when access returns)
Done before the outage: node08 lacks the EAGLE stack; `~/spec_decode/ready_stage_20260913/eagle3_qwen3_4b` has no weights;
wheels + `setup_eagle_env.sh` sha256 recorded; `eagle_seed42_stage` sha256 = pins; backup holds only eagle_repeats' KiCad
subset-43 gate (summary copied to `data/reference/`); L1 S1 manifests/captures/kicad_sources present; EAGLE export key names
read from a safetensors header; 13 TB free.
1. `ls /scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/s1/kicad_sources/kicad_subset43 | wc -l` → 128.
2. `/home/yashas.kotre/.venv/bin/python -c "import venv, ensurepip, sys; print(sys.version)"` (venv creation by `setup_eagle_env.sh`).
3. `curl -sI https://huggingface.co/AngelSlim/Qwen3-4B_eagle3/resolve/fd331e59626c8e95c392381a16ee59d518727fbb/config.json | head -1`
   from the login node (revision still served; node08 network is exercised by the stage job).
4. `ls /scratch/node08/yashas.kotre/spec_decode/experiments/dflash_auf32_20260912/setup/` (eval/train files staged by L1 still present).
5. `squeue -u yashas.kotre` before every submission (4-GPU cap shared with L1, L4/L5, t1o, E3, E9).

## 10. Pending checks resolved (2026-11-07)

Read-only from the Turing login node (`ssh -o BatchMode=yes -o ConnectTimeout=10 yashas.kotre@turing.iiit.ac.in`, 23:05–23:20 IST);
node08 scratch read as `/scratch/node08/yashas.kotre/spec_decode` (= `$N`). Commands: `ls`, `du`, `sha256sum`, `squeue`, `sacct`,
`curl -sI` (headers to stdout only), and stdlib-only `python3 -` scripts on stdin (hashlib/json). Nothing written, submitted or
cancelled. Amendment A1 (lead decisions) was recorded before any L7 output (no L7 job has ever run; these checks are not L7 outputs).

| # | Check | Command (abridged) | Result |
|---|---|---|---|
| 1 | KiCad E2 shards | `ls $N/rebuttal/runs/l1_lora_sweep_20261107/s1/kicad_sources/kicad_subset43 \| wc -l` | **128** (`00000.pt`…, 80 MB) — PASS |
| 2 | venv/ensurepip | `PYTHONNOUSERSITE=1 /home/yashas.kotre/.venv/bin/python -c "import venv, ensurepip, sys; print(sys.version); print(ensurepip.version())"` | `3.12.13 (main, Jun 23 2026) [Clang 22.1.3]`, ensurepip pip **25.0.1** — PASS (base = uv CPython 3.12.13 on NFS home, same path on node08) |
| 3 | HF revision | `curl -sI https://huggingface.co/AngelSlim/Qwen3-4B_eagle3/resolve/fd331e59…/config.json` | `HTTP/2 307` → `/api/resolve-cache/…` → `HTTP/2 200`, `x-repo-commit: fd331e59…`, 800 bytes (= the pinned config); `model.safetensors`: `302` to the Xet CDN, `x-linked-etag` **`58ac5bbf…` = pinned sha256**, `x-linked-size` 436,899,680; README.md / License also 307 → 200 at `fd331e59` — PASS (login node) |
| 4 | prompt files on node08 | `ls -la $N/experiments/dflash_auf32_20260912/setup/` + sha256 | the 6 eval/train files staged by L1 present, **6/6 = `SETUP_FILES`**; the 3 `*_gate_ids.json` are absent on node08 (the stage job copies them) and their sources in `~/spec_decode/transfer_staging/full_maps_nano/family/setup/` are **3/3 = pins** — PASS |
| 5 | queue | `squeue -u yashas.kotre` (23:02) | node08 4/4 GPUs busy (l6 ×2, l45 ×2), e4 on node09; ≈125 pending (l6, e4, l45, t1o, e3, e3sb, e3b); node08 24 idle CPUs → the CPU G1 jobs can start now; GPU stages queue |

Further read-only checks of everything the G1 jobs read:
- **Wheels** `~/spec_decode/ready_stage_20260913/wheels/*` 5/5 = `WHEEL_SHA`; **seed-42 stage** `~/spec_decode/eagle_seed42_stage/…` 6/6 = `SEED42_FILES`.
- **L1 S1 manifests** `$N/rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_{math,kicad,nanocoder}_subset43.json`: contract = `L1_MANIFEST`
  and = digest of the body (3/3), 4,096 items each, `(domain, 43, 4096, 4096)`, 4,096 distinct record files each, **0 missing**.
- **L1 `export_index.py`** on node08 sha256 `534b3998…` (the `export` node check pin); `model_staging/{l1,rebuttal}_stage_receipt.json` present.
- **EAGLE stack on node08:** `experiments/dflash_ready_20260913` now exists but holds only `setup/` (the `.json` files other packages'
  bundles extract, E9/L8 TREES); **no `.venv-eagle`, no `compat/`, no `model_staging/eagle3_qwen3_4b`** — the stage job builds them
  as planned. `rebuttal/runs/l7_eagle_lora_20261107` does not exist on node08 (nothing launched). Home copy
  `~/spec_decode/ready_stage_20260913/eagle3_qwen3_4b`: `config.json`, `README.md`, License = pins; `model.safetensors` still missing.
- **Main-venv Hub client** (used by `l7_stage.stage_eagle`): huggingface-hub 1.29.0, hf-xet 1.6.0, requests 2.34.2; no proxy variables set.

**Open risk (cannot be closed read-only): Hub access from node08.** E9's README (D10) states "node08 has no Hub access" and stages
Hub files through the login node; on the other hand node_stage's `rb-stage-models` job 58242 on node08 (COMPLETED, 40 min, after the
scratch purge) fetched the 4B/8B models from `huggingface.co` with `requests`. The G1 `stage_env` job is the first L7 job that needs
the network (CPU only, 0 GPU-h; a failure costs minutes). Minimal fixes if it fails at the download: (a) re-run with
`export HF_HUB_DISABLE_XET=1` added to `jobs/stage_A/stage_env.sbatch` (plain HTTPS redirect path, as the node_stage downloads);
(b) if node08 has no egress at all: the E9 two-step staging — download `model.safetensors` (436,899,680 bytes, sha256 `58ac5bbf…`)
on the login node into `~/spec_decode/ready_stage_20260913/eagle3_qwen3_4b/` and add a sha256-checked copy-from-home branch to
`l7_stage.stage_eagle` (needs the lead's approval; a home write). The other G1 steps (venv from offline wheels, gate ids,
seed-42 exports, all sources jobs) need no network.

### 10.1 GPU-hours with Amendment A1 (Part B yes, O1 yes, O2 yes, O3 no)
From `make_jobs.stage_jobs` (expected = Σ est × GPUs; envelope = Σ limit × GPUs):

| Stage | Part A expected / envelope | Part B expected / envelope |
|---|---:|---:|
| stage (CPU, G1) | 0 / 0 | 0 / 0 |
| gate1 (repro + capture gates) | 0.55 / 1.58 | 0.13 / 0.42 |
| capture | 0.38 / 1.50 | 1.17 / 3.00 |
| fitgate | 0.53 / 1.50 | 0.30 / 0.83 |
| fit (maps, lora_r128, O1 lora_r302, O2 arms; 2 GPUs + CPU audits) | 2.02 / 6.00 | 3.97 / 10.00 |
| eval (A: passes 0–2; B: pass 0, 2 workers) | 2.35 / 8.00 | 6.97 / 30.00 |
| **Total** | **5.83 / 18.58** | **12.54 / 44.25** |

**L7 total 18.37 GPU-h expected, 62.83 GPU-h envelope** (core 9.42 / 31.83; O1 adds 3.57 / 11.50; O2 adds 5.38 / 19.50 — mostly the
two extra KiCad cells at cap 8,192). Wall (2 lanes): fits B ≈ 2.0 h on one 2-GPU lane, evaluations B ≈ 3.5 h.

### 10.2 TREES additions for `rebuttal/runs/node_stage_20261106/build_code_bundle.py` (not edited here; the lead adds them)
Six of the seven entries of §6 are still missing; `('experiments/dflash_ready_20260913/setup', 1, {'.json'})` is already in TREES (E9/L8):
```
('experiments/phase1_eagle_auf_20260916', 1, {'.py'}), ('experiments/phase1_extensions_20260916', 1, {'.py'}),
('experiments/dflash_extensions_20260916', 1, {'.py'}), ('experiments/dflash_reconstruction_20260913', 1, {'.py'}),
('experiments/dflash_ready_20260913', 1, {'.sh'}), ('experiments/dflash_ready_20260913/compat/EAGLE', None, {'.py'}),
```
`test_cpu.py` t2 builds the member list with these additions and checks that every pinned source, the 51-file compat tree and the
package files are members (PASS) and that the additions are necessary (PASS).

### 10.3 G1 (stage) launch: CPU only (2 CPUs/16G per job, 0 GPU-h); rendered with `make_jobs.py --stage <s> --part AB --lanes 2 --o1 --o2`
```
# laptop, repository root (lead)
#  1. add the six TREES entries of 10.2 to rebuttal/runs/node_stage_20261106/build_code_bundle.py
#  2. in rebuttal/runs/l7_eagle_lora_20261107/execution_policy.json set "stage_authorized": true and "kicad_authorized": true
#     (o1_equal_params_authorized / o2_l1_lr_authorized can be set now or before the fitgate audit; both decided in A1)
python3 rebuttal/runs/node_stage_20261106/build_code_bundle.py --package rebuttal/runs/l7_eagle_lora_20261107
scp rebuttal/runs/node_stage_20261106/dist/code_bundle.tar yashas.kotre@turing.iiit.ac.in:~/spec_decode/rebuttal/l7_code_bundle.tar
rsync -a rebuttal/runs/l7_eagle_lora_20261107/jobs/ yashas.kotre@turing.iiit.ac.in:~/spec_decode/rebuttal/l7/
# Turing login node
squeue -u yashas.kotre
bash ~/spec_decode/rebuttal/l7/submit_stage_A.sh   # stage_env (venv + EAGLE-3 download + gate ids + seed-42), sources_math, sources_nanocoder
bash ~/spec_decode/rebuttal/l7/submit_stage_B.sh   # sources_kicad (needs kicad_authorized)
```
Expected outputs: `stage/l7_stage_receipt.json` and `L7_STAGED_OK`; `audit/sources_{math,nanocoder,kicad}.json` (4,096 records,
128 shards; KiCad `identical_to_e2_kicad_shards` 4096). These are read by `audit.py --stage gate1` at G2. Next GPU stage: G2
`submit_gate1_A.sh` / `_B.sh` (0.68 GPU-h expected) after a bundle rebuild with `repro_authorized` + `capture_preflight_authorized`.
`dist/code_bundle.tar` is shared by all packages: copy it right after building.

**Files changed (2026-11-07):** README (A1, this section), `validation/o2_lr_binding.json` (`audit.py --stage bind_o2 --confirm`),
`jobs/` (stage…eval re-rendered with `--lanes 2 --o1 --o2`; the G1 `stage_A`/`stage_B` sbatch files are byte-identical to the
earlier rendering; `o3_kicad_passes_B` left as rendered by the tests and not used, O3 = no), `audit/cpu_tests.json` (10/10),
`audit/static_contract_diff.txt` (STATIC_CONTRACTS_OK, rewritten by t9), `package_sha256.txt`. No code file changed.
`aggregate.py` still needs the KiCad O2 tuned-pair row (A1) before G7.

## Files
| Path | Role |
|---|---|
| `common_l7.py`, `execution_policy.json` | constants, arms, pins, gates; policy (all false) |
| `l7_stage.py`, `l7_sources.py` | CPU staging (venv, weights, gate ids, seed-42 exports; subset-43 trajectories) |
| `l7_capture.py`, `l7_train.py`, `l7_evaluate.py`, `l7_loadcheck.py` | wrappers (capture, trainer, evaluator) and the loading proof |
| `l7_export_audit.py`, `node_check.py` | node-side CPU export audit (FP64) and prerequisites |
| `audit.py`, `verify_contracts.py`, `aggregate.py` | gates/releases, contract diff, results |
| `make_jobs.py` → `jobs/<stage>_<part>/`, `jobs/submit_*.sh`, `jobs/schedule_*.json` | rendering only |
| `test_cpu.py`, `audit/cpu_tests.json`, `audit/static_contract_diff.txt` | CPU tests, static diff |
| `validation/o2_lr_binding.json` | O2 arms bound from L1's `selection.json` (Amendment A1) |
| `data/reference/` | EAGLE-3 config (sha = manifest), eagle_repeats KiCad subset-43 gate summary |

## Amendments

### Amendment A1 (2026-11-07, lead decisions on Part B / O1 / O2 / O3; recorded before any L7 output)
State when recorded: nothing submitted for L7; `rebuttal/runs/l7_eagle_lora_20261107` does not exist on node08 (checked
read-only, §10); no L7 capture, fit or evaluation output exists anywhere. The decisions below were made by the lead; every
flag in `execution_policy.json` is still `false` here — the lead sets the flags at release time.
* **Part B (KiCad) = YES.** Part B runs as pre-registered (§3) after Part A's gates; flag `kicad_authorized` (set by the lead).
* **O1 (equal-parameter drafter LoRA `lora_r302`, 19,637,248 parameters) = YES**, all three targets (Parts A and B), LR 1e-4,
  same evaluation passes as the core arms (math/NanoCoder passes 0–2, KiCad pass 0). Flag `o1_equal_params_authorized`.
* **O2 (each arm also at L1's dev-selected LR of its DFlash counterpart) = YES.** Bound from L1's final `selection.json`
  (sha256 `de216138…`; the node08 copy is identical) by `audit.py --stage bind_o2 --confirm` → `validation/o2_lr_binding.json`.
  As pre-registered (§2.2, `common_l7.O2_KINDS`), O2 covers the two arms that have an L1 DFlash counterpart
  (`maps` ↔ `maps_full`, `lora_r128` ↔ `body_r128`) and adds a cell only where the selected LR ≠ 1e-4:
  `maps_full` selected 1e-4 / 3e-4 / 1e-4 (math / KiCad / NanoCoder) → one extra arm `maps_lr0.0003` (KiCad);
  `body_r128` selected 1e-3 / 1e-3 / 1e-3 → `lora_r128_lr0.001` on all three targets. 4 extra fit + evaluation cells (O2
  trainer = the paper trainer with the three `1e-4` literals bound to `LR`, identity at 1e-4, `test_cpu.py` T4).
  `lora_r302` has no L1 counterpart (L1 ranks 11/16/64/128/256) and runs at 1e-4 only. Flag `o2_l1_lr_authorized`.
  **Reading of the O2 cells** (implied by the definition, fixed now so that it precedes any output): the tuned pair per
  target is each arm at its L1-selected LR — math `lora_r128_lr0.001` vs `maps`, NanoCoder `lora_r128_lr0.001` vs `maps`,
  KiCad `lora_r128_lr0.001` vs `maps_lr0.0003` — read with the §2.5 rule (±2 % TPS and τ). The core (1e-4 vs 1e-4) reading
  stays the primary Table 13-recipe comparison; both are reported. (`aggregate.py` currently compares every non-`maps` arm
  with `maps` at 1e-4; the KiCad tuned-pair row must be added before G7 — no evaluation output is needed to do so.)
* **O3 (KiCad timing passes 1–2) = NO.** KiCad stays pass 0 only (D4); `jobs/submit_o3_kicad_passes_B.sh` is not used.
* GPU-h with these decisions (`make_jobs.stage_jobs`, §10): core A+B 9.42 + O1 3.57 + O2 5.38 = **18.37 GPU-h expected**,
  Slurm-limit envelope 62.83 GPU-h.

### Lead review (2026-11-07)
The O2 comparison rule recorded by the preparing agent (each arm at its L1-selected LR) is approved. Pending checks pass.
G1 (stage A + B, CPU, network) authorized; if node08 cannot reach the Hub, the job fails in minutes and the copy-from-home
fallback needs a separate amendment.

### Operational note (2026-11-08)
The math/NanoCoder fit-gate releases were confirmed before `o1_equal_params_authorized` / `o2_l1_lr_authorized` were set,
so their O1/O2 fit releases were not staged and the four O1/O2 fits (lora_r302, lora_r128_lr0.001 × math, nanocoder) stopped
at the release check within ~4 s (no training). The fit gates were re-confirmed with the flags set and the four fits plus
their audits resubmitted unchanged.
