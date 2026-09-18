#512-prompt speculative confirmation

Evidence of a mapped speed advantage on this workload.

384 new prompts through four speculative pipelines, plus128 retained observations. Two one-GPU workers; same prompt on the same GPU for every new comparison. Frozen mapper; vLLM; thinking disabled; greedy BF16;512-token cap; concurrency1. No autoregressive reruns.

| Pipeline | New384 tok/s | Combined512 tok/s |
|---|---:|---:|
| native4 | 425.48 | 426.03 |
| native8 | 235.42 | 236.91 |
| naive | 171.46 | 172.54 |
| mapped | 246.15 | 246.54 |

Primary native8/mapped wall ratio: 1.0498;95% CI [1.0367652363754036, 1.06265389937321]. Values above1 favor mapped.
Token-normalized ratio: 1.0456;95% CI [1.033351949740352, 1.0574493871870523].
Reverse-order repeat128 wall ratio: 1.0441;95% CI [1.0200040682910836, 1.0681231406035272].

The historical128 and new384 are distinguished in summary.json. Native4 uses a different target and is a throughput reference, not an equivalent8B quality comparison.

BF16 token outputs can differ; this run does not establish task-accuracy equivalence or a broad/model-independent advantage.

GPU-hours: 1.1333333333333333. GPU jobs: 27595, 27596.

Run directory: /tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_confirm512_20260905. Exact config, source hashes, per-request outputs, GPU UUIDs and telemetry are retained.
