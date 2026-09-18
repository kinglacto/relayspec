# Qwen3 transfer pilot:128-prompt evaluation

One16,384-example context-only mapper fit; vLLM0.28.0+cu129, thinking disabled, greedyBF16,512-token cap, concurrency1. Native4B/native8B and cached naive transfer included.

| Pipeline | tok/s | Wall speedup |95% paired CI | Token-normalized speedup |
|---|---:|---:|---:|---:|
| ar4 | 82.54 | 1.000x | 1.000–1.000 | 1.000x |
| native4 | 427.68 | 5.178x | 4.959–5.404 | 5.182x |
| ar8 | 46.38 | 1.000x | 1.000–1.000 | 1.000x |
| native8 | 241.52 | 5.197x | 4.960–5.433 | 5.207x |
| naive | 175.88 | 3.792x | 3.628–3.965 | 3.792x |
| mapped | 247.72 | 5.338x | 5.104–5.582 | 5.340x |

Native4 uses AR4 as reference; other speculative pipelines use AR8. AR controls reuse the first128 completed measurements from the interrupted larger evaluation; aggregate setup/memory measurements are unavailable for those two controls.

The five linear context maps are folded into one fusion at export. Targets, drafter, source embeddings/head and source norm remain frozen. Best dev loss: 0.30642394721508026.

BF16 outputs are not bitwise identical across separate executions. Independent greedy verifier audits passed; no math-accuracy equivalence is claimed.

Total allocated GPU-hours including cancelled work: 3.7666666666666666. Stage costs and the larger-plan forecast are in pilot_summary.json. H-state capture and new serving variants remain unmeasured.

Artifacts: /tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905. Code is mirrored in the local repository. Runtime data/checkpoints remain node12 scratch.
