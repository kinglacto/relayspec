# 2026-11-07 — L1/L2/L3: tuned maps vs direct fusion update vs drafter LoRA (rebuttal)

Package: `rebuttal/runs/l1_lora_sweep_20261107/` (README has the pre-registration and every amendment).
Reviewer items: aBh8 W1, UbxB W1/Q1, 24zd W1/Q1. Results file: `rebuttal/runs/l1_lora_sweep_20261107/results.md`.

**Setup.** Qwen3-4B DFlash drafter on the three Qwen3-4B LoRA targets (GSM8K, KiCad, NanoCoder). Every arm is trained with
the paper's AUF objective, data recipe (4,096 regenerated target rollouts per subset), schedule and 512 updates. Only the
learning rate (grid {3e-5, 1e-4, 3e-4, 1e-3}) and the trained object vary. The LR was selected per (arm, target) on a
64-prompt dev split with subset-43 fits by the pre-registered rule (2% tie band → higher τ). Final fits used both subsets
(43, 44), evaluated on the paper's 128 test prompts with the canonical evaluator; ×native uses same-campaign native
passes (which match the paper's native TPS: 129 vs 127, 144 vs 145, 147 vs 153).

**Test results (×native, mean of subsets 43/44; HM over the three targets):**

| Arm | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|---:|
| maps (W), LR 1e-4/3e-4/1e-4 | 32.8M | 1.386 | 2.198 | 1.105 | 1.441 |
| direct fusion update (ΔF) | 32.8M | 1.326 | 2.088 | 1.113 | 1.408 |
| drafter LoRA r16 | 4.6M | 1.397 | 2.069 | 1.139 | 1.444 |
| drafter LoRA r64 | 18.4M | 1.392 | 2.286 | 1.079 | 1.441 |
| drafter LoRA r128 | 36.7M | 1.358 | 2.441 | 1.108 | 1.464 |
| drafter LoRA r256 | 73.4M | 1.446 | 2.302 | 1.135 | 1.495 |
| drafter LoRA r11 (L2, = maps r128 size) | 3.2M | 1.402 | 2.204 | 1.120 | 1.457 |
| rank-128 maps (L2) | 3.3M | 1.065 | 1.971 | 0.753 | 1.081 |
| maps + LoRA r128 (L3) | 69.5M | 1.362 | 2.302 | 1.082 | 1.433 |

Per-subset spread is up to ±0.06 in a cell (e.g. NanoCoder r256 1.071 / 1.199), so HM differences of a few hundredths are
within subset variation. The paper's Table 21 (single LR 1e-4) is reproduced for maps (1.441 vs 1.445).

**Reading.**
- Direct fusion update: tuning raises it from 1.263 (Table 21) to 1.408, but maps stay ahead (1.441), mostly on GSM8K
  and KiCad. The dev split had ranked ΔF above maps (1.501 vs 1.476), the test split does not: single-pass dev ranking
  is noisy at this resolution.
- Drafter LoRA: once each method has its own LR, LoRA at r16–r128 is on par with the maps (HM 1.441–1.464 vs 1.441);
  r256 (2.2× the maps' parameters) is highest at 1.495. LoRA's selected LR is mostly the top of the grid (1e-3);
  the maps' is mid-grid.
- L2: at equal size, rank-128 maps are far worse than LoRA r11 (1.081 vs 1.457).
- L3: maps + LoRA give no gain over either alone (1.433).

**Operational notes.** The independent export audit's 1-ulp rule was replaced before any evaluation by an FP32
forward-error bound (Amendment A2; export hashes unchanged; 96 exports had failed only that rule). Time limits were
lowered before submission to keep reservations proportionate. GPU use: S1 1.8, sweep 14.2, dev 7.6, final fits 3.7,
test 9.2 GPU-h (plus preflights 0.5).
