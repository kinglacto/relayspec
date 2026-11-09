# X4: learning-rate sweep on the two E9 LoRA targets, maps vs direct update (pre-registered 2026-11-09, user-approved; written before any output)

**Question (UbxB W1).** Does the learning-rate picture of the three paper LoRA targets (L1) hold on two more Qwen3-4B LoRA targets? That picture is:
- the maps peak at 1e-4;
- the direct update peaks at a learning rate about 10× larger.

The targets are E9's NACHA and medical. E9 selected them with a mechanical rule before any E9 output existed, and both are included whatever the outcome.

## 1. Design

**Arms.** `maps_full` and `fusion_delta`, the paper's kinds, as in L1. Grid {3e-5, 1e-4, 3e-4, 1e-3, 3e-3}, the L1 grid. 2 kinds × 5 learning rates × 2 targets = **20 fits**.

**Training.** The paper's `fit_lora.py`, through E9's wrapper (`e9_fit.fit_tree` + `install`, which handles the new domains), unchanged: AUF, 32 anchors, 512 updates, AdamW wd 0, 5% warmup + cosine, clip 1, seed 42.
- **Learning rate:** L1's single learning-rate transform (four literals → `LR`).
- **Data:** E9 subset 43, the S1 features on node09.

**Dev split.** `build_dev_split.py`, fixed before any output, mirrors L1's layout.
- **Source:** 128 prompts from E9's training pool, excluding (by group id and by rendered messages) training subsets 43 and 44, the 128 test prompts and the 8 warmups. Selected by `Random(20261109)`.
- **Layout:** interleaved dev/reserve. `--workers 2 --worker 0` evaluates exactly the 64 dev prompts; the reserve is never evaluated.
- **Candidates after exclusion:** NACHA 576, medical 103,822.

**Evaluation.** The canonical evaluator through E9's wrapper (`e9_eval.build_module` + `install`), with `case['eval']` set to the dev file and `x4_split='dev'`. Greedy, timing pass 0.
- **Metric:** dev τ, the paper's `aggregate.metrics` `average_acceptance`, as in L1.
- **Reported:** every cell, the geometric mean over the two new targets, and the geometric mean over all 5 targets, which adds L1's dev τ for GSM8K, KiCad and NanoCoder.

## 2. Predictions (fixed now)

1. **Maps:** the best learning rate (geometric mean over the 2 new targets) is 1e-4, or one grid step from it.
2. **Direct update:** the best learning rate is about 10× the maps' (1e-3, or one grid step from it).
3. **All 5 targets:** both statements hold for the geometric mean over all five targets.

## 3. Gates (node09)

Each gate: the lead sets the flag, rebuilds the bundle (`--package x4 --package e9`), uploads it with a hash check, and submits.
1. `x4_fit_preflight_authorized`: 2 bounded fits (NACHA, @1e-3, 2 updates). Then `x4_audit.py --stage preflight <copy> --confirm`, which writes 20 fit releases.
2. `x4_fit_authorized`: 20 fits, 1 lane of 2 GPUs. Then `x4_audit.py --stage fit <copy> --confirm`, which writes eval releases (export sha256; exports hashed in place).
3. `x4_eval_dev_authorized`: 20 dev evaluations, 2 lanes. Then `x4_audit.py --stage results <copy>`.

**Cost.** E9 measured 8 / 4 min per fit (NACHA / medical, 2 GPUs) and 24 / 5.5 min per 128-prompt mapped evaluation.
- Fits: 10 × 12 min × 2 GPUs ≈ 4 GPU-h.
- Dev: 10 × (14 + 4) min ≈ 3 GPU-h.
- **≈ 7 GPU-h in total.** Wall time ≈ 3.5 h on node09's 2 GPUs.
