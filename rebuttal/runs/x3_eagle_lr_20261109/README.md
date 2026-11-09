# X3: learning-rate sweep on a second drafter, EAGLE-3 (pre-registered 2026-11-09, user-requested; written before any output)

**Question (UbxB W1, practical advantage of the maps).** Is the maps' best learning rate the same on a second drafter
whose fusion has a very different scale? Does the direct update's best learning rate move with that scale, as
Proposition A predicts?

**Drafters.**
- **Reference:** Qwen3-4B DFlash, swept in L1 (UbxB table). Mean fusion-block gain ‖F_i‖_F/√d = 9.4 (blocks 4.1–14.4).
- **New:** Qwen3-4B EAGLE-3 (AngelSlim @ fd331e59). Mean gain 1.4 (blocks 1.70, 1.72, 0.79), 6.7× smaller.

## 1. Design

**Arms.** 2 kinds × 5 learning rates × 3 targets (GSM8K, KiCad, NanoCoder) = **30 fits**.
- **`maps_lr*`:** the paper's EAGLE-3 maps. Three identity-initialized 2560×2560 maps in front of the frozen `fc`: 19,660,800 parameters.
- **`direct_lr*`:** the direct fusion update fc = F + ΔF, with ΔF ∈ ℝ^{2560×7680} zero-initialized: the same 19,660,800 parameters.
- **Grid:** {3e-5, 1e-4, 3e-4, 1e-3, 3e-3}, the L1/UbxB DFlash grid.

**Training.** The paper's EAGLE-3 trainer (`phase1_eagle_auf_20260916/train.py`, pinned), as L7 compiles it:
- recurrent AUF, 32 anchors, 4,096 trajectories (E2 subset 43, L7's paired EAGLE capture), 512 updates;
- AdamW wd 0, 5% warmup + cosine, clip 1, seed 42.

Changes from the paper trainer:
- **Learning rate:** L7's literal-to-`LR` transform.
- **Direct arm only:** one substitution, `Maps` → `X3_DELTA`, which keeps the Maps interface (`W`, `folded()`, FP32 forward).
- **CPU check:** at initialization the two arms have bit-identical forward and export.

**Evaluation.** The Table 13 evaluator chain, exactly as L7 runs it, with one substitution: the 128 test prompts are replaced by the L1 dev file of the same target.
- **Prompts:** run as `--workers 2 --worker 0`, i.e. the same 64 dev prompts as every DFlash learning-rate result.
- **Disjointness:** checked against the 128 test prompts: 0 shared group ids or messages on all targets.
- **Settings:** greedy, BF16, caps 2,048 / 2,048 / 8,192 (math / NanoCoder / KiCad), tree 60/7/10, one pass.
- **Metric:** τ = pooled accepted tokens / verification steps (L7 `audit.stats`, Table 13). τ is compared within a drafter only, because EAGLE-3 and DFlash count τ differently.
- **Best learning rate:** per kind and target and for the geometric mean over targets, the argmax of dev τ. All cells are reported.

## 2. Predictions (fixed now)

1. **Maps:** EAGLE-3's best learning rate (geometric mean) is at, or one grid step from, DFlash's best, 1e-4.
2. **Direct update:** its best learning rate moves down relative to DFlash's 1e-3, toward the maps' value. By the gain argument the ratio between the two drafters is about 6.7, so the predicted optimum is ~1.5e-4, i.e. 1e-4 or 3e-4 on the grid.
3. Under either kind, the EAGLE-3 maps and direct curves peak at about the same learning rate, since EAGLE-3's gain is ≈1.

## 3. Gates (node08 only: features, EAGLE venv and adapters live there)

Each gate: the lead sets a flag, rebuilds the bundle (`--package x3 --package l7`), uploads it with a hash check, and submits.
1. `x3_gate_authorized`: 2 jobs, 1 GPU each. A gate fit (2 updates, math) of `maps_lr1e-3` and of `direct_lr1e-3`, then a dev evaluation of that gate export (plumbing check; its receipt is pre-written). Then `x3_audit.py --stage gate <copy> --confirm`, which writes 30 fit releases plus the paper-format receipts.
2. `x3_fit_authorized`: 30 fits, 2 lanes of 2 GPUs. Then `x3_audit.py --stage fit <copy> --confirm`, which writes the eval releases (export sha256).
3. `x3_eval_dev_authorized`: 30 dev evaluations, 4 lanes. Then `x3_audit.py --stage results <copy>`.

**Cost** (L7 unit costs). Fits ≈ 355 min × 2 GPUs ≈ 11.8 GPU-h; dev ≈ 480 GPU-min ≈ 8 GPU-h; gate ≈ 0.3. **≈ 20 GPU-h.** Wall time ≈ 5 h.
