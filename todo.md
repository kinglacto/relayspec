## Small-data scaling extension — submitted

See [small_scaling.md](small_scaling.md): canonical Phase1 AUF and Phase2 T1 MSE, five additional sizes,20 fits/35 evaluation cohorts. Execution receipts in `experiments/dflash_small_scaling_20260916/launches.json`.

## EAGLE LoRA AUF rerun — launched 16 September

The previously completed EAGLE LoRA extension used MSE. It is **not** the requested AUF comparison. A separate AUF rerun is now launched for Math, KiCad and NanoCoder; no new performance results are available yet.

Three identity-initialized linear maps, frozen original EAGLE fusion/body/head and active LoRA target; 4,096 saved domain examples, one epoch, LR 1e-4, 32 response anchors, first-error-inclusive recurrent AUF through eight draft predictions. Reduced-vocabulary unsupported labels terminate the path without a CE term. Global batch eight; equal-example loss averaging. Saved dense features are reused. The exact recipe and upstream deviations are in `experiments/phase1_eagle_auf_20260916/README.md`.

| Domain | Two-GPU training job | Evaluation jobs | Evaluation cohort/cap |
|---|---|---|---|
| Math | 34672 | 34675–34676 | 128 / 2,048 |
| KiCad | 34673 | 34679–34682 | 128 / 8,192 |
| NanoCoder | 34674 | 34677–34678 | 128 / 2,048 |

All evaluations use the matched existing Transformers EAGLE settings and saved native/AR controls. Small training/export/live-verifier checks passed; receipts are saved in the experiment directory. Old MSE measurements remain labeled MSE pending the separate AUF results.

## KiCad probes stopped — 16 September

Stopped all eight running and eight queued resume jobs34625–34640 at user request; monitor stopped. Raw partial outputs preserved and `incomplete.md` updated. No automatic restart is authorized. No GPUs remain allocated to these jobs.

## Latest extensions — 16 September

- **Phase2 complete:** both MLP/EAGLE fits and all eight 128-prompt evaluations. See [new_phase2.md](new_phase2.md), `phase2_results.md` and `papers/phase2.pdf`.
- **Phase1:** all three MLP and all three EAGLE evaluations complete, including merged KiCad EAGLE (128 unique prompts; eight successful shards). See [new_phase1.md](new_phase1.md), `phase1_results.md` and `papers/phase1.pdf`.
- Both reports specify training/evaluation recipes and include saved 5W AUF comparisons, TPS, pooled TPS, acceptance, latency, token counts and fitting time.


## Historical priority changes — superseded by the current checklist

> **Current priority, 14 September:** Run MSE100 on T1 4k/8k (3 epochs) and GSM8K/KiCad/NanoCoder LoRA (4k, 1 epoch). All prompt + response tokens; reuse rollouts. Preserve MSE50 results. No new 16k MSE100 run; choose the loss for 16k after 4k/8k comparison. P2 is T1 only; other transfer pairs stay paused. Eight-GPU cap.

> **Latest priority:** T1 MSE50 sweep and the three LoRA MSE50 reruns ONLY. T2/T3/T4 stopped; do not resume them. All 16k T1 feature records are extracted and audited. The 4k and 8k three-epoch fits are complete; the 16k fit is running. The active controller now allows eight concurrently active GPUs (user authorized all 8 on 14 September), four per existing allocation. Seven active fits total. Results: `experiments/dflash_mse50_20260914/results/table.md`.

> **Historical broader authorization — superseded by the priority above:** rerun the three LoRA reconstruction fits and every completed Phase2 MSE configuration with 50% of prompt positions and 50% of response positions, sampled separately and fixed across epochs. Ten distinct fits (including separate T4) after collapsing old 8/24/32-position variants that become identical. Preserve original results; keep other training paused and let existing evaluations finish. Manifest/code: `experiments/dflash_mse50_20260914/`. Earlier pause and sweep status below are historical.

> **User pause — 14 September:** stop training and audit current T1 against the historical cross-size MSE study. Existing evaluations may finish. Sweep coordinator stopped; training step33960.17 cancelled; do not restart training or later phases until this audit is resolved.

> **Historical continuation before MSE50 reprioritization:** pruned nine-cell T1 sweep is running under allocations33960(node08)/33961(node09), eight GPUs maximum. Seven fits are complete; decay8192 is running and decay16384 is pending. All twelve MSE workload evaluations are complete. Current results: `experiments/dflash_phase2_20260913/results/t1_sweep.md`. The active coordinator is the T1 sweep driver; the older full-phase coordinator stays paused until recipe selection and manifest reconciliation. Historical allocation IDs and one-epoch readiness statements below are not current status. All20 earlier P2 architecture fits are saved; verify recipe compatibility before reuse.

> **Historical priority before MSE50 reprioritization:** T1 five-W,4096/8192/16384 examples × AUF/MSE/DFlash decay CE,32 anchors,3 epochs. Nine training configurations, four128-prompt workloads each. Reuse matching completed/running fits. Stop12k and all other anchor counts. Choose one common P1 recipe after these results, then decide whether any extra configurations are needed.

> **Recipe selection:** select one common recipe from this sweep to complete P1. Broader Phase2 remains paused. Earlier unmatched runs remain separate; three total epochs is the current cap.

## Reconstruction-loss ablation launched

Three five-W fits: GSM8K/KiCad/NanoCoder,4096 examples,32 paired response positions,one epoch,512updates. Transformers paired prefill on existing saved IDs; no new decoding. Each domain has capture → two-GPU fit → eight16-prompt Transformer eval shards, with no cross-domain dependencies. Reuse existing AR/native/AUF controls. Scripts and job IDs: `experiments/dflash_reconstruction_20260913/`; detailed results log: `experiment_logs/2026-09-13_dflash_reconstruction.md`.

## Current backend policy — 2026-09-13

Transformers for all standalone work, including feature reconstruction, training feature extraction, baselines and probes. vLLM is reserved for mixture-of-LoRAs, target-router/MoE serving, and the explicitly requested T1 production concurrency comparison (including EAGLE-3). Do not mix feature backends within a paired reconstruction loss.

# Remaining work

The earlier L40S experiment suite and paper update were completed before the current T1 sweep. That statement does not mark the current checklist complete. Completed controls, recipes and result locations: [completed.md](completed.md). Stopped studies: [incomplete.md](incomplete.md).

## Historical full Phase2 plan — superseded by the current T1 scope

Implementation: [experiments/dflash_phase2_20260913/README.md](experiments/dflash_phase2_20260913/README.md). Scientific contract: [phase2.md](phase2.md). **45 available full fits including T4, plus controls/probes/serving.** User authorized full execution with8GPUs. Allocations33942(node08) and33943(node09) are active; initial feature capture and AR stages launched. EAGLE/probe gates finish independently before those full stages are released. [Readiness/audit report](experiments/dflash_phase2_20260913/validation_audit/README.md).

- [x] **Available-path preflights:**40 one-update fits,28 probe variants,15 small vLLM serving configurations; all20 observed standalone AR/spec differences diagnosed as target BF16 argmax changes. No universal bitwise-agreement claim.
- [ ] **Readiness:** T2 base-Qwen4B rollouts are complete. T3 mapped experiments versus Llama3B AR are ready; unavailable native/body-only controls are not prerequisites. T4 uses the validated sequence-bridge/source-label contract in `experiments/dflash_phase2_20260913/t4/README.md`; use its dedicated launcher. Shared feature capture is running; fits are released as each pair becomes ready.

- [ ] **Asset/readiness gate:** T1's16,384 and T3's4,096 unique saved rollouts are audited and staged; confirmation IDs are disjoint. Full Transformers feature extraction is still needed; older vLLM features cannot be silently mixed in. Use Transformers for missing feature extraction. No new rollout generation without reporting the missing data first. T4 bridge integration has a dedicated preflight; full Transformers target capture and sampled source-reference capture are prepared, not yet executed.
- [ ] **P1:** T1/T2/T3 five-W **MSE/AUF/DFlash decay CE**; target-compatible native **body-only r128**, no mapper or fusion adaptation, under AUF/decay CE. The original4096/32/one-epoch rows are historical; finish the matched table using the common recipe selected from the active T1 sweep. AR/native/initializer controls. T4 P1 is prepared through its dedicated launcher and readiness receipt; source-token AUF contract is explicit. No T4 P2.
- [ ] **Required T1 EAGLE-3 baseline:** reuse pinned `AngelSlim/Qwen3-8B_eagle3`; same base Qwen3-8B target, four unchanged tasks ×128 prompts, greedy/nonthinking, cap2048. Transformers standalone plus peak vLLM at clients **1/4/8/16/32**. Compare against matching AR/native DFlash/five-W; record TPS, speedups, acceptance, latency/memory and external-checkpoint provenance. **Nine extra evaluation cells, zero fits. Scripts are prepared under `experiments/dflash_phase2_20260913/t1_eagle/`; standalone and serving have separate readiness gates. Full-run status must be read from the live coordinator rather than inferred from this checklist.**
- [ ] **P2:** architecture/loss ablation on **T1 and T3 only**, never T2/T4: direct fusion, BA28/56/128 and joint W × AUF/decay CE,20 additional fits.
- [ ] **P3:** T1 five-W AUF and MSE scaling: N4096 × anchors32/64/128; A32 × N8192/12288/16384; three epochs throughout. Twelve cells, nine non-reused fits; reuse only matching fresh three-epoch endpoints. See active sweep manifest.
- [ ] **P4 — required mechanisms:** three-loss geometry, delta-SVD ranks1/2/32/128, RMS radial/perpendicular, fusion/random subspace removal, five branch restorations, selected T3 confirmations. Record actual speed/acceptance with matched hook controls; do not substitute energy percentages for inference measurements.
- [ ] **P5:** T1 production vLLM AR/native/mapped/**EAGLE-3**, clients1/4/8/16/32 (**20 configurations**), fixed four-task workload; no router training. Scope and runtime gates remain required. All standalone work stays Transformers.
- [ ] **Release and reporting:** complete manual GPU gates, reserve budget within8 concurrent assistant GPUs, stage dependencies on both nodes, execute under the full authorization already given. Produce detailed loss/recipe/provenance and result reports, including per-fit time/parameters and matching native/AR speedups. Use the completed GPU evidence and component-specific code hashes; none of it authorizes full runs yet.

## Deferred hardware evaluation — do not launch until reauthorized

- [ ] **A100 on node10:** evaluation only; reuse existing checkpoints and frozen routers. Cover 4B GSM8K/KiCad/NanoCoder and 8B math/CodeAlpaca: standalone AR/native DFlash/five-W/EAGLE, explicit-ID mixture at clients **1/4/8/16/32** (capacity 32 where supported), and frozen target-router serving at **12 clients**. Transformers standalone; vLLM serving. Preserve prompts, caps and active target adapters; measure matching baselines on this hardware and disclose unsupported settings.
- [ ] **DGX Spark:** same evaluation scope after A100, once the user provides access. No training. Record actual accelerator/software configuration; do not assume identical support or performance.

## Paused backup — do not restart until instructed

- [ ] Finish deduplicated node06 → node12 rollout/feature-cache backup and relevant raw checkpoint/provenance coverage. Preserve sources, reuse identical content, hash-verify copied files and record coverage. No transfer cap; no GPU allocation. Driver/status: `/home/yashas.kotre/spec_decode/backup_jobs/20260912_deduplicated`.

## Final submission preparation — user decisions first

- [ ] User chooses final central framing and main-paper/appendix allocation from the expanded [paper](paper/main.pdf). Then apply that decision, final author/anonymization and venue-format checks. The current draft has the complete result tables; no publication is authorized.

KiCad probes and optional scaling timing repeats were stopped, **not queued for resumption**. Old 512-anchor/other superseded jobs are not pending work. Historical todo notes are archived under `documentation_archive/`.

**One-time T2 generation exception (2026-09-13):** user authorized peak vLLM to generate the missing 4,096 base-Qwen3-4B responses, 4,096-token response cap, original saved nonthinking prompts, eight GPUs on nodes08/09. Transformers remains the default for feature extraction, training and standalone evaluation; existing vLLM deployment exception remains. Job33939 generates data only.

**T2 rollout completion:** job33939 completed successfully (11m01s; eight GPUs). All eight shards contain512 responses; final ordered cohort has4,096 unique prompts at `~/spec_decode/phase2_shared_audit/T2/cohort.json`. The missing-rollout blocker is resolved. Full Transformers feature extraction and transfer fitting/evaluation remain unlaunched.
