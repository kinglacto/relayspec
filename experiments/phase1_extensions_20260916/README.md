# Phase 1 extensions — launched after GPU preflight

Scope: GSM8K (`math`), KiCad and NanoCoder. All target generation/evaluation keeps the existing domain LoRA active. Existing EAGLE controls used the published, unadapted drafter; they were not EAGLE mapper training results.

| Pilot | Interface and initialization | Training recipe | Existing comparator |
| --- | --- | --- | --- |
| DFlash MLP | Five 2560→2560 maps: W h + B SiLU(A h), bottleneck256; W=I, A Xavier, B=0; original fusion/RMSNorm frozen | Exact AUF32 parent loop: 4,096 examples, one epoch, 32 anchors/example, block16, LR1e-4, global batch8 over2 GPUs, warmup5%+cosine, AdamW wd0, clip1, seed42, final checkpoint | Phase1 five-linear-map AUF checkpoint, same data and optimizer settings |
| EAGLE3 mapper | Three 2560→2560 identity-initialized linear maps; no MLP; frozen fusion and midlayer context RMSNorm | 4,096 examples, one epoch, dense100% prompt+response paired-feature normalized layer+context MSE, LR1e-4, global batch8 over2 GPUs; same schedule/optimizer as dense Phase1 MSE controls | Original EAGLE3 under the same active target LoRA |

These are intentionally different objectives. EAGLE's autoregressive feature predictor does not have the DFlash masked-block contract; this code does not relabel DFlash AUF as an EAGLE training objective. EAGLE MSE is a first adaptation pilot, not a claim that MSE is the best Phase1 loss or a loss-matched DFlash/EAGLE comparison. A token-loss EAGLE experiment needs a separately audited upstream training integration.

## Data and runtime

DFlash reuses `dflash_decay32_20260912/features/<domain>` and the `dflash_auf32_20260912` training code/objective. Training prefixes were generated with active domain LoRAs. EAGLE reuses those exact saved token IDs but captures features at HF hidden-tuple indices [2,18,33], matching the pinned EAGLE Qwen3 target implementation. Run both active-LoRA and disabled-LoRA teacher-forced passes on each same sequence; no new rollouts. Disabled-LoRA passes supply source feature labels only; they are never the evaluated target.

DFlash feature taps, attention masks, anchor selection and hard-token AUF weighting remain those of the existing pinned SpecForge wrapper. EAGLE generation reuses SafeAILab/EAGLE cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b with the already documented Qwen3 head-width compatibility patch, and AngelSlim/Qwen3-4B_eagle3 fd331e59626c8e95c392381a16ee59d518727fbb. These interfaces are custom additions, not official upstream features.

Standalone evaluation: existing128 heldout prompts per domain, greedy nonthinking Transformers, 2048 output cap for Math/NanoCoder and8192 for KiCad, excluded two training-prompt warmups, synchronized full-request timings. Preserve each existing runner's output-count/acceptance convention; EAGLE's raw final-block overshoot is retained to match its old controls. Report mean request TPS, pooled TPS, latency, acceptance, output counts and fit/extraction cost. Reuse matching saved controls; any contract mismatch must be disclosed, not silently normalized away.

The MLP inference projection folds its linear path and F_i B_i terms once; the small nonlinear branches remain live. EAGLE folds its three linear maps into fc with no added inference layer. Targets and draft bodies remain frozen.

## Entry points

- `modules.py`: identity interfaces, dense EAGLE reconstruction objective, efficient MLP inference module.
- `train_mlp.py`: calls the existing AUF trainer with a replaced fc and isolated output/export locations.
- `capture_eagle.py`: paired three-tap features on existing LoRA-generated trajectories, resumable32-example shards.
- `train_eagle.py`: dense reconstruction with final folded EAGLE export.
- `evaluate.py`: active-LoRA Transformers evaluation for either new interface; no native or AR benchmark path.
- `worker.sh`: stages `train_mlp`, `capture_eagle`, `train_eagle`, `eval_mlp`, `eval_eagle`, followed by domain.
- `audit_assets.py`: read-only required-asset and source-provenance audit on the intended node.
- `validate_interfaces.py`: small CPU algebra checks, not permission to launch at scale.
- `manifest.json`: explicit recipes and implementation-source hashes.

For a Slurm allocation, the stage command is `bash experiments/phase1_extensions_20260916/worker.sh STAGE DOMAIN`. Add `--preflight` for training/evaluation checks; add `--gate` for the capture check. Full stages refuse missing validation receipts. Do not run these GPU commands on the login node.

## Readiness and remaining validation

CPU tests passed: identity mapping, equality to original fused projection at initialization, zero self-reconstruction loss, finite gradients, zero-initialized residual gradient behavior. Python compilation and shell syntax checks passed.

Before launching: audit remote data/model availability and pinned source hashes; budget the six fits, three new EAGLE captures and six evals; run small GPU captures/training and domain-specific inference checks (short/long, EOS/cap, KiCad structured output, NanoCoder tokenizer). Audit all discrepancies and save receipts. Do not fabricate these receipts from successful syntax tests.

Required receipts: `validation/<domain>_mlp_train.json` and `validation/<domain>_<kind>_eval.json` require passed/manual_audit. Dense EAGLE capture/training inherits its explicit manual-release file `eagle/validation/<domain>_approved.json`; create it only after reviewing its paired features and tiny-fit checks. Confirm base feature labels and active-target features differ as expected while IDs and positions match.

GPU preflights completed for all domains (34597/34599/34605); all 15 full-stage jobs are submitted (34600–34604 KiCad,34606–34610 Math,34611–34615 NanoCoder). Small paired captures/fits, canonical short/long inference and NanoCoder EOS behavior passed manual review against saved controls. Current Phase2 jobs remain unchanged. Track results in root `new_phase1.md`, then integrate actual results into Phase1 results/probes and phase1.pdf, keeping Phase2 results separate.
