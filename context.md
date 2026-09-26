# RelaySpec repository context

Updated: **24 September 2026**. This is the current handoff document for the
repository. It summarizes what was studied, which results are complete, where
the evidence lives, and what remains. Exact per-run values and historical
recipes remain in the linked result reports and experiment logs.

## Current state

| Area | Status | Canonical evidence |
|---|---|---|
| Phase 1: adapting a drafter to target LoRAs | Complete core study, scaling, probes, and serving study | [phase1_results.md](phase1_results.md), [phase1_probe.md](phase1_probe.md), [Phase 1 paper](papers/phase1.pdf) |
| Phase 2: cross-model drafter transfer | Complete core T1--T4 study, selected-recipe scaling, probes, and serving study | [phase2_results.md](phase2_results.md), [phase2_probe.md](phase2_probe.md), [Phase 2 paper](papers/phase2.pdf) |
| Paper expansion E2 | Complete: 40/40 fits and all declared LoRA, placement, and cross-transfer timing groups | [expansion_results.md](expansion_results.md), [E2 log](experiment_logs/2026-09-21_expansion_e2.md) |
| T1 same-domain CodeAlpaca/Chat robustness | Complete: six fits and 18 mapped timing passes | [matched_domain_robustness.md](matched_domain_robustness.md), [experiment log](experiment_logs/2026-09-23_dflash_matched_domain_robustness.md) |
| T2/T4 same-domain Chat/Code controls | Complete: four fits, 12 mapped timing passes and six required one-pass controls | [experiment log](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md), [machine summary](experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json) |
| Expansion E2c confirmation cohort | Protocol and cost are not frozen; not launched | [expanion_plan.md](expanion_plan.md) |
| Expansion E3 same-domain closed-form feature baseline | Six solver/export, six objective-diagnostic and six mapped-evaluation preflights passed; full solves not launched | [plan](expanion_plan.md), [implementation and gate](experiments/dflash_matched_domain_closed_form_20260924/README.md) |
| Expansion E4 tokenizer-bridge profiling | Instrumentation and bounded checks complete; full profiling not launched | [expanion_plan.md](expanion_plan.md) |
| Expansion E5 long-output vLLM evaluation | Bounded serving checks complete; full cohorts not launched | [expanion_plan.md](expanion_plan.md) |

No T2/T4 matched-domain job remains: target rollout generation, paired feature
capture, all four fits and all eighteen evaluations completed. Dated budget or
Slurm snapshots in execution receipts are historical evidence and must not be
read as live scheduler state.

## Core research question

DFlash consumes selected hidden states from its target model through a learned
fusion interface. RelaySpec asks whether the expensive draft model can be
reused when the deployed target changes. Two settings were studied:

1. **Target-LoRA adaptation (Phase 1).** The base model width is unchanged, but
   a deployed LoRA changes the target distribution. The selected method learns
   five square interface maps with acceptance-until-first-error (AUF) token
   supervision.
2. **Cross-model transfer (Phase 2).** The target and the model for which the
   drafter was trained may have different widths or families. The selected
   method learns five rectangular interface maps with hidden-state and
   fused-context reconstruction MSE.

For five selected target streams $h_i$, frozen DFlash fusion blocks $F_i$, and
frozen RMSNorm $N$, the deployed context is

$$
c = N\!\left(\sum_{i=1}^{5} F_i W_i h_i\right).
$$

Each $W_i$ is linear and bias free. At export, $F_iW_i$ is precomputed, so the
separate maps do not require additional inference kernels. Cross-model transfer
can change the folded fusion matrix width; this is a different claim from
having no additional runtime operation.

## Canonical recipes

| Phase | Architecture | Fitting data | Objective | Optimization | Standalone evaluation |
|---|---|---|---|---|---|
| Phase 1 | Five square identity-initialized maps; target, drafter, fusion, RMSNorm, embedding and head frozen | 4,096 task-specific examples | AUF hard-token CE; up to 32 response anchors/example | One epoch, global batch 8, LR $10^{-4}$; final checkpoint | Transformers BF16 SDPA, 128 fixed heldout prompts, 2,048-token maximum unless a study explicitly states another cap |
| Phase 2 | Five rectangular Xavier-initialized maps; all original target/drafter components frozen | 16,384 examples | Normalized per-stream reconstruction MSE plus normalized fused-context MSE, sampling 25% of prompt and response positions | Three epochs, 6,144 steps, global batch 8, AdamW LR $10^{-3}$, 5% warmup/cosine; final checkpoint | Transformers BF16 SDPA, 128 fixed heldout prompts, greedy, 2,048-token maximum |

Offline rollout generation uses vLLM. Standalone scientific comparisons use
Transformers. Concurrent serving is a distinct vLLM experiment and must not be
pooled with standalone timing. Training examples and evaluation prompts are
disjoint in the audited studies.

## Cross-transfer definitions

| ID | Drafter origin and deployed target | Map shape per stream | Native control |
|---|---|---:|---|
| T1 | Qwen3-4B DFlash drafter transferred to Qwen3-8B | $2560 \times 4096$ | Qwen3-8B native DFlash |
| T2 | Qwen3-8B DFlash drafter transferred to Qwen3-4B | $4096 \times 2560$ | Qwen3-4B native DFlash |
| T3 | Llama-3.1-8B drafter transferred to Llama-3.2-3B | $4096 \times 3072$ | None available |
| T4 | Qwen3-4B drafter transferred to Llama-3.1-8B | $2560 \times 4096$ | Llama-3.1-8B native DFlash; cross-tokenizer bridge required |

The matrix notation is output width by input width: the new target stream is
projected into the feature width expected by the frozen drafter interface.

## Evaluation and metric contract

- **Request TPS** is the arithmetic mean of each request's output tokens divided
  by its synchronized generation time.
- **Pooled TPS** is total output tokens divided by total synchronized generation
  time. It is reported separately from request TPS.
- **Acceptance length** is the pooled verifier convention, including the bonus
  or correction token where recorded by the upstream engine.
- Speedup ratios use the same TPS convention, prompts, cap, backend, precision,
  and active target.
- Model loading, compilation, and warmup are excluded from standalone timed
  generation. The synchronized timer includes prefill, drafting, and
  verification.
- Training-subset repeats hold the 128 evaluation prompts fixed. Their seed
  changes the selected fitting subset, not the test cohort.

## Main completed evidence

### Phase 1 LoRA headline, E2 three-checkpoint aggregate

These are the greedy, 2,048-cap headline rows. Each aggregate contains the
original checkpoint and two new fitting-subset checkpoints. The original
checkpoint retains its saved single pass; each new checkpoint has three timing
passes. Native timing is shared across checkpoints.

| Target/workload | Native request TPS | RelaySpec request TPS | RelaySpec/native | Mean acceptance |
|---|---:|---:|---:|---:|
| Qwen3-4B + GSM8K LoRA | 127.485 | 180.384 | 1.4149 | 5.985 |
| Qwen3-4B + NanoCoder LoRA | 153.341 | 167.907 | 1.0950 | 5.526 |
| Qwen3-8B + math LoRA | 128.876 | 175.356 | 1.3607 | 6.341 |
| Qwen3-8B + CodeAlpaca LoRA | 154.387 | 161.857 | 1.0484 | 5.635 |
| Qwen3-4B + KiCad LoRA | 145.049 | 302.925 | 2.0884 | 10.071 |

Temperature-1 results, placement variants, fitting times, and per-checkpoint
uncertainty are in [expansion_results.md](expansion_results.md).

### Phase 2 standalone transfer

The selected five-map MSE recipe has complete 128-prompt Transformers results
for all T1--T4 workload rows. T3 lacks a native drafter and is compared only
with AR. The full 16-row AR/native/mapped table is in
[phase2_results.md](phase2_results.md). Core findings are:

- T1 preserves native performance on Math/GSM8K and loses more on Code/Chat
  when fitted on NuminaMath.
- T2 shows the same workload dependence with a larger loss on Code/Chat.
- T3 remains faster than AR on all four tasks, but has no native-drafter
  denominator.
- T4 remains faster than AR but loses substantial native-drafter throughput;
  tokenizer bridging and family mismatch are confounded in ordinary timing.

The optimized serving study is also complete: **80/80 method cells and 10,240
requests**. T1 was evaluated at 1/8/16/32 clients; T2--T4 at 16 clients. Its
vLLM configuration and every cell are recorded in
[phase2_results.md](phase2_results.md).

### Expansion E2

E2 adds two fitting-subset repeats to the original checkpoint, temperature 1,
and the declared Table 1/Table 3 placement coverage. It completed **40/40
fits**, **315 new timing passes**, and **24/24 complete cross-transfer
checkpoint comparisons**. This is a training-subset robustness study with a
fixed evaluation set and fixed optimizer/initialization seeds, rather than
three fully independent training runs.

### T1 matched-domain robustness

This post-E2 control uses the canonical T1 recipe but changes the fitting
corpus to match CodeAlpaca or Chat evaluation. It adds six fits: two domains
times three fitting-subset seeds. Only mapped DFlash is repeated; compatible AR
and native controls are reused.

| Domain | Three-checkpoint request TPS | Native request TPS | RelaySpec/native | Pooled TPS | Pooled/native | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| CodeAlpaca | 150.639 ± 0.194 | 161.310 | 0.9338 | 134.100 ± 0.208 | 0.9443 | 4.9003 ± 0.0057 |
| Chat | 89.072 ± 0.533 | 89.680 | 0.9932 | 87.141 ± 0.396 | 0.9925 | 3.2330 ± 0.0027 |

The three 16,384-example subsets overlap substantially because the eligible
pools contain only 18,019 CodeAlpaca and 19,350 Chat prompts. All 2,304 full
evaluation trajectories agree across checkpoint seeds and timing passes. The
result shows that domain matching nearly closes the Chat gap but does not close
the CodeAlpaca gap. The later T2/T4 controls establish how far this observation
extends beyond T1.

### T2/T4 matched-domain controls

T2 uses the Qwen3-4B target and Qwen3-8B source feature model. T4 uses the
Llama-3.1-8B target, Qwen3-4B source model, and the audited shared-text-prefix
alignment contract. Each pair/domain uses three released 16,384-example CodeAlpaca or Chat
fitting subsets, target-specific greedy rollouts, paired teacher-forced
features, and the canonical five-map MSE fit. The heldout
evaluation is the fixed disjoint 128-prompt Transformers BF16 cohort with a
2,048-token maximum. Each of the three mapped checkpoints has three timing passes; compatible
controls are shared across fitting subsets.

| Pair / domain | Mapped request TPS | $\times$ native | $\times$ AR | Acceptance |
|---|---:|---:|---:|---:|
| T2 / CodeAlpaca | 155.073 $\pm$ 1.843 | 0.8941 | 3.8957 | 4.9151 |
| T2 / Chat | 93.947 $\pm$ 1.082 | 0.9030 | 2.3209 | 3.1892 |
| T4 / CodeAlpaca | 114.036 $\pm$ 0.373 | 0.7598 | 2.7829 | 3.6767 |
| T4 / Chat | 77.287 $\pm$ 0.346 | 0.6652 | 1.8915 | 2.7243 |

All twelve fits, thirty-six mapped timing passes and six shared controls are
complete. Every full artifact has 128/128 rows, and mapped/native trajectories
agree exactly on all 512 pair/domain prompts. Full recipes, pooled metrics,
fit times, cap hits and validation qualifications are in the
[experiment log](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md)
and [original-checkpoint summary](experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json) and
[three-checkpoint robustness summary](experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json).

## Mechanistic and negative-result evidence

- [phase1_probe.md](phase1_probe.md), [interp.md](interp.md), and
  [wmech.md](wmech.md) collect low-rank fusion, constant/context-dependent
  correction, steering, AUF, and causal intervention evidence.
- [phase2_probe.md](phase2_probe.md) explains why reconstruction MSE is the
  selected cross-transfer objective and records the identity-initialization
  control. AUF/decay improve under the changed initialization/LR in some rows
  but remain below MSE acceptance across all four T1 workloads.
- [new_phase1.md](new_phase1.md), [new_phase2.md](new_phase2.md), and
  [eagle_auf_results.md](eagle_auf_results.md) record MLP and EAGLE extensions.
- [small_scaling.md](small_scaling.md) records the 16/128/512/1024/2048-example
  extension; larger-size studies remain in their original result reports.
- [incomplete.md](incomplete.md) is the explicit boundary for stopped probes.

## Pending expansion work

| ID | Purpose | Current status | Required retained input |
|---|---|---|---|
| E2c | Fresh shared confirmation cohort after recipes are frozen | Not launched; scope and budget unresolved | Frozen methods, unseen prompt IDs, fixed analysis plan |
| E3 | Same-domain weighted feature-only LS for T1/T2/T4 × CodeAlpaca/Chat | CPU tests and all six real solver/evaluation preflights passed; full solves disabled | Released same-domain cohorts; T2/T4 matched features; T1 features must be recaptured from retained same-domain rollouts |
| E4 | Separate T4 tokenizer-bridge overhead from drafter/target work | Not launched | T4 alignment cache, exported models, fixed evaluation assets |
| E5 | One-seed vLLM evaluation at 8,192 and 16,384 output caps | Not launched | Serving exports, models, and fixed prompts; no training-feature cache |

The T2/T4 matched-domain campaign is complete. Canceled no-cache attempts
produced no scientific result and are not represented as completed experiments.

## Artifact map

- Full repository catalogue: [directory_structure.md](directory_structure.md)
- Expansion plan and tracker: [expanion_plan.md](expanion_plan.md)
- Expansion results: [expansion_results.md](expansion_results.md)
- E2 implementation/evidence: [experiments/paper_expansion_20260919](experiments/paper_expansion_20260919/README.md)
- Matched-domain implementation/evidence: [experiments/dflash_matched_domain_20260922](experiments/dflash_matched_domain_20260922/README.md)
- T2/T4 matched-domain implementation and evidence: [experiments/dflash_matched_domain_t2_t4_20260923](experiments/dflash_matched_domain_t2_t4_20260923/README.md)
- Same-domain closed-form E3 implementation and bounded gate: [experiments/dflash_matched_domain_closed_form_20260924](experiments/dflash_matched_domain_closed_form_20260924/README.md)
- Scientific logs: [experiment_logs/README.md](experiment_logs/README.md)
- Environment reconstruction: [ENVIRONMENT.md](ENVIRONMENT.md)
- Repository cleanup receipts: [maintenance/repository_cleanup_20260918](maintenance/repository_cleanup_20260918/README.md)
- E2 cache-cleanup receipts: [maintenance/cache_cleanup_20260921](maintenance/cache_cleanup_20260921/README.md)
- E2 and matched-domain feature cleanup: [maintenance/cache_cleanup_20260923](maintenance/cache_cleanup_20260923/README.md)

## Scratch state and deletion boundaries

The 23 September read-only audit found:

| Node | RelaySpec project usage | Filesystem free space |
|---|---:|---:|
| node08 | 5.459 TB | 9.410 TB |
| node09 | 5.109 TB | 10.025 TB |
| Total project usage | 10.568 TB | — |

The pre-cleanup audit outputs are under
[`node_inventory/storage_audit_20260923`](node_inventory/storage_audit_20260923/).
The audit itself was read-only. A later authorized cleanup on the same date
deleted only the seven audited feature directories described below.

The following original cross-domain caches remain present, but the revised E3
does not consume them:

- node08 `experiments/dflash_mse50_20260914/cache/prompt_response/T1`
  (approximately 717.8 GB);
- node08 `experiments/dflash_phase2_remaining_20260915/artifacts/T2/features`
  (approximately 357.9 GB);
- node09 `experiments/dflash_phase2_remaining_20260915/artifacts/T4/features`
  (approximately 417.6 GB).

The final dependency check confirmed that **1.916 TB** of E2 new-subset feature
tensors and **0.426 TB** of completed T1 matched-domain feature tensors could
be regenerated from preserved rollouts. On 23 September, those seven exact
`features/` directories were deleted: **2,341,650,653,184 bytes across 240,826
files**. Their raw rollouts, manifests, fitted checkpoints, exports, results,
and validation evidence remain. The exact allowlist, compressed file
inventories, hashes, active-job check, and filesystem before/after records are
in [maintenance/cache_cleanup_20260923](maintenance/cache_cleanup_20260923/README.md).
Those three caches and all E4 tokenizer-bridge dependencies were rechecked
after deletion and remain present. Any later deletion still requires a fresh
dependency audit because analyses outside revised E3 may reference them.

The post-cleanup project trees occupy **3.814 TB on node08** and **4.413 TB on
node09**, or **8.227 TB combined**. The filesystems have **11.055 TB** and
**10.721 TB** free, respectively. These are dated measurements recorded in the
cleanup receipt, not quota guarantees.

## Interpretation limits

- Training-subset repeats share one fixed evaluation cohort and fixed optimizer
  seed. They measure sensitivity to the sampled fitting corpus.
- Matched-domain subsets overlap heavily, so their small variance is not three
  independent-dataset evidence.
- T3 has no native-drafter control.
- T4 timing includes a tokenizer bridge; E4 is needed to isolate its cost.
- Historical T2/T4 greedy timings and E2 timings have a documented GPU-input
  copy-boundary difference. Use the qualification in
  [expansion_results.md](expansion_results.md) when quoting those ratios.
- A saved file or directory name is not proof that a cohort completed. Use the
  scientific result JSON, validation receipts, and experiment log together.
