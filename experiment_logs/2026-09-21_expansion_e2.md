# E2 — training-subset repeats and temperature evaluation

Updated: **2026-09-21 20:26 UTC**. **Status: complete.**

This expansion tests the selected five-map recipes on two new training subsets while retaining the original trained checkpoint. It also evaluates temperature 1 on all three checkpoints; completed greedy original measurements are reused. The same 128 heldout prompts and 2,048-token output cap are used throughout.

The complete recipes, metric definitions, fitting costs, per-checkpoint results, placement tables, per-pass metrics and pending coverage are maintained in [expansion_results.md](../expansion_results.md). This log records scientific results; scheduler checks are not separate experiments.

Observed full-fit completion: **40/40**. Five LoRA headline cases and all
predeclared cross-transfer groups have complete three-checkpoint comparisons
at each required temperature. A later same-domain CodeAlpaca/Chat robustness
extension is reported separately in
[2026-09-23_dflash_matched_domain_robustness](2026-09-23_dflash_matched_domain_robustness.md).

## Completed headline results

| Target / workload | Temp | Native TPS | RelaySpec TPS | × native | Gain % | Across-checkpoint SD (×) | Avg acceptance |
|---|---|---|---|---|---|---|---|
| 4B + GSM8K LoRA | 0 | 127.485 | 180.384 | 1.4149 | 41.49 | 0.0390 | 5.985 |
| 4B + NanoCoder LoRA | 0 | 153.341 | 167.907 | 1.0950 | 9.50 | 0.0325 | 5.526 |
| 8B + math LoRA | 0 | 128.876 | 175.356 | 1.3607 | 36.07 | 0.0132 | 6.341 |
| 8B + CodeAlpaca LoRA | 0 | 154.387 | 161.857 | 1.0484 | 4.84 | 0.0079 | 5.635 |
| 4B + KiCad LoRA | 0 | 145.049 | 302.925 | 2.0884 | 108.84 | 0.0262 | 10.071 |
| 4B / math | 1 | 119.825 | 155.906 | 1.3011 | 30.11 | 0.0599 | 5.189 |
| 4B / kicad | 1 | 111.340 | 191.046 | 1.7159 | 71.59 | 0.0483 | 6.515 |
| 4B / nanocoder | 1 | 107.344 | 113.760 | 1.0598 | 5.98 | 0.0478 | 3.595 |
| 8B / math | 1 | 104.179 | 132.275 | 1.2697 | 26.97 | 0.0423 | 4.620 |
| 8B / codealpaca | 1 | 123.251 | 127.709 | 1.0362 | 3.62 | 0.0270 | 4.366 |

Original checkpoint: one timing pass; each new headline checkpoint: three. Native is shared across seeds. Means weight checkpoints equally. Across-checkpoint SD contains timing noise. Other placement variants have one timing pass per new checkpoint. These are training-subset repeats with fixed optimizer seed, not independent initialization seeds.

LoRA fits: 4,096 examples, one epoch, AUF, LR 1e-4, up to 32 response anchors, five square identity-initialized maps. Cross-transfer fits: 16,384 examples, three epochs, normalized feature-plus-context MSE, LR 1e-3, 25% prompt/response positions, five rectangular Xavier-initialized maps. Both use global batch 8 and two training GPUs, and select the final checkpoint. Training generation cap is 4,096. Standalone inference is Transformers BF16/SDPA on L40S; offline rollout generation is vLLM.

Every completed cross-transfer pass and its full source provenance are in the
linked main report. E3–E5 remain separate stages and are not claimed here.
The later T1 same-domain CodeAlpaca/Chat extension is also separate from E2's
40-fit accounting; it adds six fits and is reported only in its linked
23 September log and robustness report.
