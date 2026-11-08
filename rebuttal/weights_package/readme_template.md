# RelaySpec trained weights (ICLR 2027 submission + rebuttal)

Built {BUILT} by `build_plan.py` + `copy_job.py` (sources in the local repo `rebuttal/weights_package/`). Location on Turing:
node08 scratch `/tmp/yashas.kotre/shared/relayspec_trained_weights_20261108/` (inside node08 jobs) =
`/scratch/node08/yashas.kotre/shared/relayspec_trained_weights_20261108/` (read-only view from the login node).

Every **trained** weight that survives, each next to the records that say how it was trained. Weight files are byte-identical
to the evaluated artifacts (sha256 of every copy re-checked against its source and, where a record names one, against the
recorded export sha256). Facts only: every training field in `INDEX.csv`/`TRAINING.md` carries its source record; a field
no record states is written `not recorded`.

## Contents

{COUNTS}

## Layout

```
README.md            this file
INDEX.csv            one row per weight FILE (provenance columns repeated per run; see column list below)
index.json           one object per run: files (role, format, bytes, recorded sha256), records, fields {value, source}
SHA256SUMS           sha256 of every copied file (weights + records), paths relative to this directory
verification.json    copy/verification log of the latest build (+ history of earlier builds)
paper/<experiment>/<run_id>/       ICLR-era weights (the experiment dir name of the original repo)
rebuttal/<package>/<run_id>/       rebuttal-era weights (rebuttal/runs/<package> in the repo)
  <weight files>                   same relative names as in the original run dir (export/, parameters.pt, ...)
  TRAINING.md                      the training facts table for this weight, with sources, and its provenance gaps
  SHA256SUMS                       sha256 of the files of this run
  training_record/                 original records copied verbatim (summary/progress/receipts/audits/contracts,
                                   package README = pre-registration, package code manifest, results files)
```

`INDEX.csv` columns: {COLUMNS}

## How to load each weight type

All DFlash weights are for the released drafters: `z-lab/Qwen3-4B-DFlash-b16` (hidden 2,560; reads target layers 1/9/17/25/33
of Qwen3-4B; fusion `fc` maps 5 x 2,560 -> 2,560) and, for T2, `z-lab/Qwen3-8B-DFlash-b16`. EAGLE-3 weights are for
`AngelSlim/Qwen3-4B_eagle3`. Load the base drafter with its own code (`auto_map` -> `dflash.DFlashDraftModel`), then:

* **Folded `fc.weight`** (`export/overrides.safetensors`; key `fc.weight`, BF16). Replace the drafter's `fc.weight`, e.g.
  `sd = safetensors.torch.load_file('export/overrides.safetensors'); drafter.load_state_dict(sd, strict=False)`
  (this is what `experiments/dflash_phase2_20260913/runtime.py` does). Cross-model exports (T1/T4) have shape 2,560 x 20,480
  (5 blocks of 4,096 = the new target's hidden width) and must be paired with the target layers listed in
  `export/export.json` (`layers`); T2 exports are 4,096 x 12,800. The Sep-12 LoRA-target assets (`paper/dflash_transformers_20260912/`)
  are 2,560 x 12,800 folded `fc.weight` files for the same Qwen3-4B drafter (same target layers).
* **Full drafter export** (`export/model.safetensors` + `export/config.json`). A complete drafter state dict with the trained
  tensors already merged (LoRA merged into the body / maps folded into `fc`); same keys as the released drafter. Load it in
  place of the released drafter weights (the L7 EAGLE evaluator uses `load_state_dict(export, strict=False)`, L7 README D2).
* **Map tensors**: `parameters.pt` = `{name: tensor}` of the parameters that had `requires_grad` (FP32; for map fits the five
  maps, for L6 the LoRA factors); `interface.pt` = `{'initial': maps at init, 'fusion': the frozen fc, 'maps': trained maps}`
  (`maps` shape [5, d_drafter_target, d_new_target]); folded block i of `fc.weight` = `fusion_i @ maps_i`
  (`experiments/dflash_phase2_20260913/runtime_audit/export_check.py`). Closed-form fits add `stream_<i>.pt` =
  `{'W': map i (FP64), 'diagnostics'}` (`experiments/dflash_matched_domain_closed_form_20260924/regression.py`).
  Load with `torch.load(path, map_location='cpu', weights_only=True)`.
* **LoRA adapter / mapper** (L7 `adapter.pt`, `mapper.pt`; local exploration `final.pt`): torch state dicts of the trained
  module; their merged/folded form is the export next to them where one exists. See each run's `training_record/summary.json`.
* **Serving bank and router** (`paper/dflash_peak_deployment_20260912/`): `triple_bank.pt` is the Figure 4 bank; its weight
  storage is byte-identical to the three Sep-12 `maps_full` `fc.weight` tensors concatenated (L9 README, P-L9-7).
  `router.npz` is the learned target router used by that runtime (numpy arrays; see the training record).

## Glossary

* **Maps W_i** — five per-stream linear maps, one per tapped target layer, applied to the target hidden states before the
  drafter's frozen fusion projection `fc = [F_1 ... F_5]`. LoRA-target maps are 2,560 x 2,560 (identity-initialized
  `maps_full`); cross-model maps project the new target's width onto the drafter's (e.g. 2,560 x 4,096 for T1/T4).
* **Folded fc.weight** — `F_i W_i` composed into one drop-in `fc.weight`, so the deployed drafter has the original shape and cost.
* **Drafter LoRA** — LoRA on the drafter body (q/k/v/o/gate/up/down of every draft layer; alpha = 2r), the comparison arm
  of L1/L4/L5/L6/L7 (`body_r<r>`).
* **ΔF (`fusion_delta`)** — a direct trainable update of the fusion projection `fc` itself (Table 21 placement arm).
* **Low-rank maps** — `maps_r<r>`: W_i = B_i A_i (PCA-initialized, paper kind); `mapsdelta_r<r>`: W_i = I + 2 B_i A_i (B = 0 at
  init, identity at step 0; L1b).
* **AUF** — accept-until-fail cross-entropy: the token objective that supervises each anchor block up to and including the
  first drafted error (Eq. 3; `experiments/dflash_auf32_20260912/objectives.py`). 32 anchors per example unless stated.
* **Eq. 5 reconstruction** — the cross-model objective: per-stream normalized MSE between mapped new-target features and the
  original target's features plus the fused-context normalized MSE through the frozen fusion, at the canonical 25%
  prompt+response positions (`MSE25`). `MSE32` = the same loss at 32 response positions. Closed-form fits solve the
  feature term only by weighted least squares.
* **Pairs** — T1 = Qwen3-8B target <- Qwen3-4B DFlash drafter; T2 = Qwen3-4B target <- Qwen3-8B DFlash drafter;
  T4 = Llama-3.1-8B target <- Qwen3-4B DFlash drafter (cross-family, tokenizer bridge). LoRA targets = Qwen3-4B with the
  GSM8K (witcheer/qwen3-4b-gsm8k-grpo), KiCad (AbijahKaj/qwen3-4b-kicad-netlist) and NanoCoder (usernamebetter/nanocoder-v1) adapters.

## Not included

**Lost in the September scratch purge (no copy exists anywhere inventoried):** all T2 fits; the T1 NuminaMath fits
(original / subsets 43 / 44); the Table 21 placement fits (subsets 43/44); all rollouts and paired features of those
studies; the original KiCad full exports; the 15 Figure 4 runtime snapshots (`rebuttal/plan.md` s2 "Lost"; L1 README s1;
L9 README). Rebuttal packages regenerated the data they needed (S1, S2) and refit some cells (E2b = one T2 refit,
T1o `e6_both` = the canonical T1 cell, L1 = the Table 21 arms at four LRs). Note: 23 runtime snapshots of the client-sweep
gate jobs (`setup/runtime_*.json`, configs, not weights) do survive inside `~/spec_decode/ready_stage_20260913/peak_node08.tar`.

{NODE09}

**Excluded on purpose** (by rule: final trained exports only):

{EXCLUDED}

Also not included: base models and drafters (download from HF at the pinned revisions in `model_staging/`), the third-party
target LoRA adapters (GSM8K, KiCad, NanoCoder, E9 targets), PCA bases, SVD truncations computed from included weights, MoE/bank
exports derived from included modules, analysis tensors (geometry/mechanism/probe statistics), and all rollouts/feature caches.

## Provenance gaps

{GAPS}

## Re-running / appending (e.g. the remaining T1o fits)

```
# local machine: refresh staged local records, then on Turing rebuild the plan and copy (copies only what is new;
# everything already present is re-verified from the ledger and never overwritten)
cd /home/yashas/spec_decode/rebuttal/weights_package && ./stage_local.sh
ssh yashas.kotre@turing.iiit.ac.in 'cd ~/spec_decode/rebuttal/logs/weights_package && python3 build_plan.py && sbatch copy_job.sbatch'
```
A T1o fit is picked up as soon as it has a `validation/fit_<arm>_receipt.json` (stage `fit_full`) or a passed
`audit/fit_full_<arm>.json`. `copy_job.sbatch` re-applies the read ACLs for aryama.murthy and mukund.hebbar on this directory.
