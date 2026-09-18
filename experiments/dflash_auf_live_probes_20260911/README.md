# AUF live mechanism probes

Scope approved September 11: interp.md sections 1–5, useful interventions only. Sections 6–7 excluded. Three active target LoRAs: Math, KiCad, NanoCoder. No new target generation or adapter fitting.

Eight live interventions per domain: retain top 1/2/4 singular directions of W=BA; delete top two; response-training mean; centered correction; radial and tangent partitions of the mean relative to native fused context. Existing final rank56 AUF controls and native controls reused. Same heldout128 prompts and caps2048/8192/2048, greedy nonthinking vLLM0.28.0, L40S, existing safe frozen embedding/head sharing. Static matrices folded into BF16 fc; constant and radial/tangent hooks act before existing RMSNorm. Dynamic projection overhead included.

Section1 defines the object; it does not itself require a new run. Section2 fresh low-rank training/seed sweeps excluded: this run tests intervention of frozen checkpoints. Section4 live target-shift restoration excluded because it introduces a second target-model execution and measures a different pipeline; no cached-oracle speed claim. Existing feature-restoration diagnostics remain separate. No fitted biases/readers (sections6–7).

Validation: FP64 QR/core-SVD reconstruction, complementary decomposition, train-only calibration ID/checkpoint provenance, finite exports, radial/tangent identity including zero-vector handling. Small live gates cover static, constant, centered and dynamic modes on shortest/longest actual reference outputs; all output IDs and finish reasons compared against selected-target AR references. Full jobs require all gates plus manual audit. No new standalone AR/native/AUF control runs.

Metrics: summed request latency and output tokens/s; speed/native and speed/full-AUF with paired-prompt bootstrap intervals; average acceptance including bonus and draft-only, position survival; inherited training time, zero additional training, transformation/setup and Slurm wall clock separately. These are standalone latencies, not saturated serving throughput. Hardware/day uncertainty not captured by prompt bootstrap.
