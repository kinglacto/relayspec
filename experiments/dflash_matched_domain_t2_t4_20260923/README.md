# T2/T4 matched-domain collection, fitting and evaluation

This package extends the released T1 matched-domain Chat and CodeAlpaca
cohorts to the two remaining transfer pairs requested on 23 September 2026.
It contains collection, fitting, evaluation and audit code. The introductory
sections below preserve the original collection-stage contract; the final
completion section records the subsequently completed scientific run.

| Pair | Source drafter/model | Target model | Training domains |
|---|---|---|---|
| T2 | Qwen3-8B | Qwen3-4B | Chat, CodeAlpaca |
| T4 | Qwen3-4B | Llama-3.1-8B-Instruct | Chat, CodeAlpaca |

The input manifests are the immutable, manually audited 16,384-example files
under `experiments/dflash_matched_domain_20260922/data/frozen/`. Training and
held-out prompts are disjoint under the checks recorded in that release. Each
target generates its own greedy BF16 response with vLLM (seed 42, maximum
4,096 response tokens, 8,192-token context, no prefix cache, 128 active
sequences, and an 8,192-token batch budget). Transformers BF16 SDPA then runs
teacher-forced target and source passes over the saved target sequence.

T2 has identical token IDs across source and target. T4 uses the repository's
existing shared-text-prefix alignment implementation; its 25% coverage is over
eligible aligned prompt and response endpoints. The selected five layers are
those pinned in the canonical T2/T4 Phase 2 configurations. No T1 feature
tensor or target response is reused.

`run_pair_collection.py` performs generation and capture. `audit_preflight.py`
checks every bounded preflight record, feature shape, finite values, prompt
contract, sampling selection, and T4 alignment. `release_preflight.py` records
the separate manual review required before full collection. `render_jobs.py`
creates Slurm scripts without submitting them.

Full collection is resumable per rollout and per feature file. A second
generation wave is queued after the first so a four-hour wall-time boundary
does not silently leave a partial Chat cohort. Capture starts only after the
second generation wave exits successfully.

## Historical collection launch — 23 September 2026

The bounded gate passed: 24 records were machine-checked and 12 representative
outputs were manually reviewed, with zero unresolved discrepancies. Full T2
and T4 Chat/Code generation then ran on nodes08/09, followed by the resumable
second waves and feature-capture jobs. Exact scheduler IDs and release files
are recorded in `launch_receipt.json`. This receipt describes the collection
launch only; later fit/evaluation execution is recorded separately.

## Fitting and evaluation implementation

The run used the following gated path. `execution_policy.json` preserves the
pre-launch disabled state and subsequent release provenance; it is historical,
not the current completion status.

1. `build_fit_manifest.py` accepts only a complete 16,384-record generation
   and capture, checks every feature pair, and verifies the released cohort.
2. `fit_matched.py` invokes the unchanged canonical Phase 2 five-map MSE loop:
   25% prompt-plus-response positions, three epochs, 6,144 updates, global
   batch eight, AdamW at peak LR $10^{-3}$, 5% warmup plus cosine decay, and
   Xavier initialization. Only the five rectangular maps are trained.
3. `evaluate_matched.py` uses Transformers BF16 SDPA, greedy decoding, the
   fixed 128 held-out prompts, and a 2,048-token maximum. New mapped checkpoints
   receive three timing passes. T2 Chat reuses exact compatible AR/native
   controls. One-pass AR/native controls are prepared for T2 CodeAlpaca and
   both T4 domains because their heldout prompts or Llama prompt-token contract
   differ from the old Phase 2 controls. T4 mapped inference uses the canonical
   custom shared-prefix tokenizer bridge.
4. `audit_fit_eval_preflight.py` machine-checks bounded fit/evaluation outputs.
   `release_fit_eval_preflight.py` requires a separate explicit manual review
   and zero unresolved disagreements before writing either full-run release.
5. `render_fit_eval_jobs.py` rendered 36 Slurm scripts, which were subsequently
   submitted after release:
   four fit preflights, four full fits, ten evaluation preflights, twelve
   mapped timing jobs, and six necessary one-pass controls.

`build_fit_eval_archive.py` creates a separate source-only archive so the
active collection archive and its recorded digest remain unchanged.

## Final completion status — 24 September 2026

All four 16,384-example fits and all eighteen full evaluations are complete:
twelve mapped timing passes and six necessary one-pass controls. Every full
artifact contains 128/128 rows and passed the final artifact audit. The exact
training/evaluation recipe, aggregate metrics, fit times and validation notes
are in [`results/summary.json`](results/summary.json) and the
[experiment log](../../experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md).
`fit_eval_plan.json` is the scheduler-level completion inventory.
