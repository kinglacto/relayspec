# Historical versus current cross-size MSE audit

The old main cross-size result and the recent T1 sweep are not matched experiments. Both use five bias-free linear context maps before the frozen source fusion and retained source RMSNorm, source embeddings/head and frozen draft body. Both use relative per-layer squared error plus relative post-normalization context squared error.

The reduced-width CPU check in `math_check.json` supplied identical weights and inputs to both implementations: loss difference zero, maximum gradient difference 1.49e-8, folded-weight difference zero. This checks the mathematical implementation, not full inference equivalence or the complete production pipeline.

| Setting | Historical main sweep | Recent T1 MSE sweep |
|---|---|---|
| Supervised positions | 25% separately within prompt and response | At most 32 response positions; final position excluded |
| Sampling across epochs | Fixed | Fixed |
| Positions/epoch at 16k | 5,416,257 | At most 524,288 |
| Batching | 2,048 positions, inverse-example-position weights | Eight examples, mean positions per example |
| Updates at 16k, three epochs | 7,935 | 6,144 |
| Forward arithmetic | BF16 autocast | FP32, TF32 disabled |
| Initialization | Xavier, CPU RNG seed42 | Xavier, CUDA RNG seed42; same seed does not imply identical weights |
| Training rollouts | Historical saved NuminaMath responses | Reproduction corpus; not identical saved response stream |
| Evaluation | 128 held-out NuminaMath problems | 128 each: MATH test, GSM8K, LiveCodeBench, UltraFeedback |
| Inference backend | vLLM | Transformers SDPA |
| Primary speed statistic | Total tokens / summed request time | Arithmetic mean of per-request TPS |

Historical C-only 16k achieved 1.027× native throughput on its cohort, with acceptance 7.078 versus native 7.274. That result cannot be compared directly to the later multiworkload percentages.

A separate historical rollout-cap study used 32 positions across prompt plus response and still achieved approximately 1.014× native throughput. Thus sparse sampling alone is not a proven explanation for regression. Dense MSE supervision is not mathematically mandatory, but a fixed sparse recipe must not be treated as equivalent without evidence.

The original GSM8K LoRA MSE pilot used 25% prompt/response sampling. The September13 three-domain reconstruction study used at most32 response positions and one epoch. CE/AUF anchor counts denote masked draft blocks, not the same number of feature-reconstruction labels.

User-directed next experiment: repeat completed MSE configurations using50% of prompt and response positions, preserving other per-fit settings. This changes both coverage and segment inclusion. New results live separately in `experiments/dflash_mse50_20260914/`; they do not overwrite or retroactively invalidate old measurements. Other training stays paused pending these results.
