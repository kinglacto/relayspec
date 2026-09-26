# EAGLE-3 LoRA-target repeat fits (E2 subsets 43/44) — prepared, NOT launched

Goal: add two more fits per LoRA target (GSM8K `math`, NanoCoder, KiCad) to the single-fit EAGLE-3 AUF
result (paper Table `tab:eagle-main`; `ICLR_v2/sections/experiments.tex:52`, `controls.tex:48`,
`evidence_detail.tex:72`). Use the fresh training subsets with selection seeds 43 and 44 that the DFlash E2
study already used, keep the recipe, and give each new fit 3 timing passes. The existing single-pass
unadapted EAGLE-3 and AR controls are reused unchanged.

Status: prepared on 2026-09-25. Nothing was submitted and nothing was written on Turing; all Turing
access was read-only (`ls`/`cat`/`sha256sum`/`find`). The reused-record token bundle has been built and
fully verified. All six subsets passed a dry run of staging against the real node rollouts.

## 1. Existing recipe (the seed-42 fit), with evidence

| Item | Value | Evidence |
|---|---|---|
| Trainable interface | 3 independent 2560×2560 maps, identity init, applied before the frozen EAGLE `fc`; 19,660,800 params | `phase1_eagle_auf_20260916/train.py:22-29`, `runs/*/summary.json` |
| Frozen parts | target (Qwen3-4B + merged domain LoRA), all drafter weights, reduced vocab head | `train.py:19-21` |
| Feature taps | HF hidden-tuple indices [2,18,33], every prompt+response position, active LoRA | `phase1_extensions_20260916/capture_eagle.py:20,33,45-46` |
| Objective | custom recurrent AUF, up to 8 predictions, loss through first wrong token inclusive, OOV stops the path with no CE, example-normalized | `train.py:32-54` |
| Anchors | up to 32 response anchors per example, `random.Random(42+ix)` | `train.py:90-91` |
| Data | 4,096 saved trajectories (128 shards × 32), shuffled with `Random(42)`; 4,096-token response cap | `train.py:57-60` |
| Optimization | 1 epoch = 512 updates, global batch 8 (2 GPUs × 4 sequential), AdamW 1e-4, wd 0, 5% warmup + cosine, clip 1, seed 42, TF32 off | `train.py:17,84-101`; `worker.sh:12` (torchrun, 2 procs) |
| Export | `F_i W_i` folded into `fc.weight` (BF16) → unchanged EAGLE architecture | `train.py:107-109` |
| Evaluation | 128 heldout prompts/domain, Transformers BF16 greedy, thinking off, caps 2048/2048/8192, EAGLE tree 60/7/10, 2 excluded 64-token warmups, CUDA-synced request timing, raw-tail counter | `phase1_extensions_20260916/evaluate.py:15,18,35-38,46,48,51-53`; wrapper `phase1_eagle_auf_20260916/evaluate.py:1-10` |
| Shards / nodes | math & nanocoder 2×64 (node07), kicad 4×32 (node09); fits 34672–34674 (2 GPUs), evals 34675–34682 | `phase1_eagle_auf_20260916/launches.json` |
| Controls | native EAGLE-3 and EAGLE-runtime AR, single pass: `dflash_ready_20260913/measurements/qwen4b_<d>_{eagle3,eagle_ar}_full_part0.json` | `eagle_auf_results.md` |

`aggregate.py --self-test` reproduces the paper's seed-42 numbers exactly from the saved files:
math 120.35 TPS, τ 5.6951, 1.6906×; nanocoder 119.30, 5.6677, 1.4588×; kicad 151.86, 7.3632, 2.0570×.

**Where the seed-42 training data came from.** `capture_eagle.py:19` read token IDs from
`dflash_decay32_20260912/features/<d>/*.pt`. These are rsync copies (see `dflash_decay32_20260912/stage_assets.py`)
of the original active-LoRA vLLM rollouts: math from `dflash_lora_pilot_20260906/rollouts/full`, nanocoder from
`dflash_nanocoder_20260909/.../full`, kicad from `dflash_kicad_mapping_20260908/.../full`. The script then ran
fresh Transformers prefills (LoRA active and LoRA disabled) to get the EAGLE taps. It did no new decoding. The
paired cache survives at `phase1_extensions_20260916/eagle/paired`: math and nanocoder on node07 (27G and 36G),
kicad on node09 (428G). It covers only the seed-42 cohort.

## 2. State of the E2 seed-43/44 data (verified 2026-09-25)

E2 manifests `paper_expansion_20260919/manifests/4b_<d>_subset{43,44}.json`: math and nanocoder on node08,
kicad on node09. Their sha256 values are pinned in `plan.json`. Each manifest mixes records newly collected
for E2 with records reused from the original cohort.

| Subset | new E2 records | reused original | response tokens |
|---|---:|---:|---:|
| math 43 / 44 | 1882 / 1853 | 2214 / 2243 | 546k / 545k |
| nanocoder 43 / 44 | 3156 / 3171 | 940 / 925 | 974k / 1015k |
| kicad 43 / 44 | 3050 / 2999 | 1046 / 1097 | 13.65M / 13.69M |

- **New E2 raw rollouts still exist.** `ls` of `collection/4b_math/b71ac776…/rollouts` gives 2705 on node08 (a
  copy is also on node09). `collection/4b_nanocoder/457c49a2…/rollouts` gives 5618 on node08. `collection/4b_kicad/415003e9…/rollouts`
  gives 5215 on node09. Each `features/` directory holds only `CACHE_REMOVED.json`. The E2 LoRA feature
  tensors were removed on **21 Sep** (`maintenance/cache_cleanup_20260921/README.md`, "Completed E2 LoRA cleanup").
  The 23 Sep cleanup removed T1/T2/T4 and matched-domain features.
- **Blocker found and resolved: the reused records' token source is gone.** The manifests point reused items at
  `/tmp/…/dflash_decay32_20260912/features/<d>/NNNNN.pt`. That directory is now **empty** on node08 and node09;
  node08's copy has mtime 23 Sep 06:28, and no deletion receipt was found. The upstream copies are also gone
  from node06/07/08/09. The same original cohort survives only as follows:
  - node12 `dflash_auf512_20260912/features/{math,kicad}/*.pt`: sampled sha256 values matched their sidecar JSONs.
    node12 has known I/O errors, and most `dflash_lora_pilot` JSON rollouts there failed to read.
  - the local repo `experiments/dflash_nanocoder_20260909/rollouts/full/*.json` (128 files).

  `build_token_bundle.py` has already been run. It streamed only each `.pt`'s first ZIP member (`data.pkl`) via
  `ssh cat | head`, never the tensors. It wrote `tokens/<d>_reused.json.gz` (3.8 MB total). **All 3267/1658/1848
  unique reused records pass**: id, prompt hash, E2 length, prefix, and `sha256(str(full_ids))` equal to the
  `token_hash` in the historical EAGLE paired cache (`audit/token_bundle_audit.json`). So the jobs never depend
  on node12.
- Dry run: `build_sources.py --check-only` passed on all 4,096 records of every subset, run against the real
  node rollouts fetched read-only. No record needed truncation (`audit/dryrun_stage_*.json`).

## 3. What must be recaptured

All 6 × 4,096 EAGLE paired features. EAGLE reads HF tuple indices [2,18,33]. The deleted E2 LoRA tensors held
DFlash taps (draft `target_layer_ids` [1,9,17,25,33], captured as 5×2560 = 12,800 wide), so they could not have
been reused anyway. The historical EAGLE paired cache covers only the seed-42 cohort. The reused records could
in principle be copied from it, but everything is recaptured so that all features share one provenance.
Expected storage (adapted + base, as the unchanged capture writes): about 28 GB per math subset, about 37 GB
per nanocoder subset and about 0.5 TB per kicad subset. That is ~1 TB on node09 and ~130 GB on node08.

## 4. Code reused unchanged, and the thin wrappers

Pinned sources (sha256 in `pinned.py`, identical locally and on node09):
`phase1_eagle_auf_20260916/{train.py,evaluate.py}`, `phase1_extensions_20260916/{capture_eagle.py,evaluate.py,modules.py}`,
`dflash_reconstruction_20260913/common.py`. The wrappers read the pinned file and replace a path string only if
it occurs exactly once, then `exec` the result with the original `__file__`. `python3 test_wrappers.py` prints
the full diff:

| Wrapper | Historical entry | Substituted locations only |
|---|---|---|
| `capture.py` | `capture_eagle.py` | `R=HERE/'eagle'` → `capture/subset<s>`; token source `dflash_decay32…/features/<d>` → `sources/<d>_subset<s>` |
| `train_fit.py` | `phase1_eagle_auf/train.py` | `E` → `fit/subset<s>`; paired cache → `capture/subset<s>/paired` |
| `evaluate_pass.py` | `phase1_eagle_auf/evaluate.py` (→ `phase1_extensions/evaluate.py`) | `E` (NEW_E) → `fit/subset<s>` (preflight) or `fit/subset<s>/pass<P>` (full; `runs/`, `validation/` symlinked) |

`build_sources.py` is the only new data step. It is CPU-only and writes the E2 manifest records into the
historical row format (`rows[j].{group_id,prompt_token_ids,output_ids,full_ids}`), in manifest order.
Interpreters are the historical ones: the opsd venv for capture and the pinned `.venv-eagle` for training and
evaluation (`worker.sh`). The historical manual-release receipts are still required: `capture/…/validation/<d>_approved.json`
and `fit/…/validation/<d>.json`. They are written only by `make_release.py`, after review, and are never fabricated.

## 5. Placement, lanes and concurrency

- node08: math and nanocoder, where both rollouts, manifests, `.venv-eagle` and the native math/nanocoder
  controls are. The package archive adds the pinned phase1 code on node08, which lacks it; the jobs use
  `tar --skip-old-files` and then `sha256sum -c`.
- node09: kicad, with its rollouts, manifests, native kicad control and the seed-42 kicad fit and evaluation.
- Two 1-GPU lanes per node, and 2-GPU fits take a node's whole pair. In wave C, node08's two slots pass to node09
  (`afterany`) once node08's evaluations finish, so kicad then runs on 4 lanes. At most 4 GPUs are used at any time.
- Account priyesh.shukla, partition u22, qos high. Every job unpacks `/home/yashas.kotre/spec_decode/eagle_repeats_20260925.tar`.
  Full jobs also unpack `…_releases.tar`. Logs go to `/home/yashas.kotre/spec_decode/eagle_repeats_logs/`.

## 6. Estimate (from seed-42 wall times, scaled by token counts)

| Wave | Jobs | Expected GPU-h | Time-limit envelope GPU-h | Expected wall |
|---|---|---:|---:|---|
| A: staging (CPU) + 6 capture gates | 8 | 0.8 | 2.5 | ~30 min |
| B: 6 full captures + 6 fit gates | 12 | 4.3 | 9.0 | ~80 min (kicad capture ~70 min dominates) |
| C: 6 fits (2 GPUs) + 54 eval shards (3 passes) | 60 | 12.8 | 44.0 | ~3.3 h (kicad timing ~8.2 GPU-h dominates) |
| **Total** | **80** | **≈18 (±30%)** | **55.5** | **≈5 h compute + 2 review gaps + queue** |

The ledger shows 116.66 GPU-h remaining, with 20.0 already reserved for other work. Reserve the envelope
manually: these scripts do not touch `turing_budget.json`. If the new fits accept less than seed 42 did, kicad
evaluation takes longer: at native-level acceptance a 32-request shard would take ~35 min, still inside its
60-min limit.

## 7. Submission order (all runs on the Turing master, by the user)

1. Local: `bash pack.sh`. Copy `release/eagle_repeats_20260925.tar` to `/home/yashas.kotre/spec_decode/`. Unpack
   `release/eagle_repeats_jobs.tar` into `/home/yashas.kotre/spec_decode/eagle_repeats_jobs/` together with
   `submit_wave{A,B,C}.sh`. Check `squeue -u yashas.kotre` so that other assistant jobs do not push the total past 4 GPUs.
2. `bash submit_waveA.sh`: stage_node08/09 (CPU), then 6 `capgate_*` (4 records each).
3. Local: `python3 audit_gates.py --stage capture`. Review the result, then run `python3 make_release.py --stage capture --evidence "…"`
   and copy `release/eagle_repeats_20260925_releases.tar` to home.
4. `bash submit_waveB.sh`: `capture_*` (full), then `fitgate_*` (a 2-update fit plus a cap-64 evaluation with
   posterior audit, compared with the native and seed-42 gate outputs).
5. Local: `python3 audit_gates.py --stage fit`. Review, including any output disagreements as in the seed-42
   `diagnose.py` step, then `make_release.py --stage fit --evidence "…"` and re-copy the releases tar.
6. `bash submit_waveC.sh`: `fit_*` (2 GPUs), then `eval_<d><s>_p{0,1,2}_w*`.
7. Copy `fit/subset*/{runs/*/summary.json,pass*/measurements/*.json}` back read-only and run
   `python3 aggregate.py --results <dir>`. It reports per-pass and three-pass mean TPS, pooled TPS, τ and SD,
   and ratios against the native, AR and seed-42 controls.

## 8. Blockers and uncertainties

1. **The decay32 token source was deleted, so the E2 manifests cannot be consumed as written.** This is resolved
   by the verified token bundle (Section 2). If anyone rebuilds the bundle, node12 I/O errors could recur. The
   committed bundle removes that dependency.
2. Controls are single-pass: native EAGLE-3 and AR, as in the seed-42 row, and the seed-42 fit itself. E2's
   DFlash protocol re-timed native 3×. Extra native EAGLE passes are **not** prepared: they would use the separate
   `dflash_ready_20260913` benchmark runner, which was not audited here. Estimated cost if added is ~5–6 GPU-h,
   mostly kicad.
3. Timing node: new math and nanocoder evaluations run on node08, where the native controls are. The seed-42
   math and nanocoder evaluations ran on node07. All GPUs are L40S, but cross-node timing may differ slightly.
   Seed-42 is compared as saved.
4. The unchanged capture also stores LoRA-disabled `base` features (~2× storage and time). AUF does not use them.
   Keeping them preserves an unchanged capture path.
5. Seeds 43/44 change only the training subset. Init, shuffle and anchor seeds stay 42, exactly as in E2.
   The shard order follows the E2 manifest order and train.py's `Random(42)` shuffle is applied to it, so the
   example order is not bit-identical to E2's DFlash batching. The two trainers never shared a batching scheme anyway.
6. Nothing in these scripts has run on a GPU. The Slurm scripts are untested until the wave A gates, which are
   bounded by design. The `.venv-eagle`, EAGLE compat checkout, target, adapters and eval/warmup JSONs were
   confirmed present on both nodes with `ls`.

## Files

`build_token_bundle.py` (already run) · `tokens/` · `build_sources.py` · `pinned.py` · `capture.py` · `train_fit.py` ·
`evaluate_pass.py` · `worker.sh` · `test_wrappers.py` · `make_jobs.py` → `jobs/*.sbatch`, `submit_wave{A,B,C}.sh`,
`schedule.json` · `audit_gates.py` · `make_release.py` · `aggregate.py` · `pack.sh` → `release/` · `plan.json` · `audit/`.
