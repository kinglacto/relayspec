# GSM8K / KiCad AUF: training-duration checkpoints on 4,096 unique examples


Reuse the same4,096 cached active-target examples/domain and4096 response cap. Counts denote cumulative example presentations, not unique prompts. No new decoding/capture. Initialize fusion-r56 afresh from native DFlash, PEFT random A/zero B, seed42. AUF training keeps8 sampled masked-block anchors/example,block16 with clean anchor excluded,alpha/r=1 and860,160 trainables; drafter body, norms, embedding/head and target frozen.

Global batch8 on2GPUs,microbatch2 and2 accumulation steps. Process exactly16,000 examples=2000 optimizer updates, cycling the cached4096 examples with the inherited epoch shuffle. Save fixed snapshots at4000/8000/12000/16000 presentations (steps500/1000/1500/2000). Evaluate only8000 and16000, after training finishes. AdamW1e-4,betas(.9,.999),eps1e-8,wd0,clip1;100-step warmup and cosine to step2000. BF16 forwards,FP32 trainable factors. Loss L=sum m*w*CE/sum m*w per microbatch; w is detached strict-prefix correctness, retaining the first failure and ignoring padding. DDP/accumulation averages microbatch losses as in the matched prior run.

Exactly128 prompts/domain/checkpoint with active target LoRA. Greedy nonthinking vLLM,L40S,math evalcap2048,KiCad8192. Reuse complete native/uniform/prior-AUF timing controls from the preceding study; do not launch additional controls. Report baseline source and paired-prompt intervals; unchanged eval dataset and target contracts. Fixed checkpoints do not use a dev set. Same-type L40S cards allowed; UUID matching is not required.

Target/data provenance: Qwen/Qwen3-4B revision1cfa9a7208912126459214e8b04321603b3df60c; z-lab/Qwen3-4B-DFlash-b16 revisionb74e3a329c4d963783143b1e970d95b002be72bd. GSM8K target adapter witcheer/qwen3-4b-gsm8k-grpo revisionf52e1ed1b3accd404d37a9621db0536dd99bdfc5; openai/gsm8k revision740312add88f781978c0658806c59bc2815b9866, publisher prompt source816390766c9251cb0e8a1699b145ec56dd83bf67. Preserve the parent selected training/test messages and IDs.

KiCad target adapter AbijahKaj/qwen3-4b-kicad-netlist revisionba1878e0777bf02c22bcef1c3e9b79095181d455 (r64,alpha32). Dataset AbijahKaj/kicad-netlist-sft-dataset revision52ce8608c3c0fd2f1b6b68e93b8784b88bc92373: publisher tool-then-direct ordering, original template with thinking off, full-text <=8192 filter, 2% split seed42. Existing direct training prompts deduplicated and shuffled seed42; evaluation direct validation prompts shuffled20260908 after removing prompt overlap. Reuse the exact selected messages; generated active-target responses are CE labels, not the publisher assistant references. Source-repository and unknown target-training overlaps are not certified by mapper prompt disjointness.

Five target hidden layers use vLLM boundaries[2,10,18,26,34], concatenated width12800; original fusion maps to2560 before frozen RMSNorm. BF16 forward computation; FP32 trainable LoRA factors; folded BF16 exports. vLLM0.28.0 on L40S, temperature0/top_p1/top_k disabled/seed0, batch-invariant target computation, frozen-drafter embedding/head sharing and canonical target verification. The exact upstream source hashes are in setup/upstream.json.



| Domain / checkpoint | tokens/s | × native | × uniform | × prior AUF | τ | draft-only | accepted/proposed | Training min / GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| math/native | 121.85 | 1.0000 | 0.8282 | 0.8007 | 4.4771 | 3.4771 | 23.18% | reused |
| math/uniform | 147.12 | 1.2074 | 1.0000 | 0.9667 | 5.4482 | 4.4482 | 29.65% | reused |
| math/auf_12288 | 152.18 | 1.2490 | 1.0344 | 1.0000 | 5.6604 | 4.6604 | 31.07% | reused |
| math/auf_8000 | 152.77 | 1.2538 | 1.0384 | 1.0038 | 5.6587 | 4.6587 | 31.06% | 1.94 / 0.065 |
| math/auf_16000 | 153.44 | 1.2593 | 1.0430 | 1.0083 | 5.6914 | 4.6914 | 31.28% | 3.83 / 0.128 |
| kicad/native | 159.37 | 1.0000 | 0.7896 | 0.7560 | 5.9526 | 4.9526 | 33.02% | reused |
| kicad/uniform | 201.83 | 1.2665 | 1.0000 | 0.9575 | 7.5045 | 6.5045 | 43.36% | reused |
| kicad/auf_12288 | 210.80 | 1.3227 | 1.0444 | 1.0000 | 7.8209 | 6.8209 | 45.47% | reused |
| kicad/auf_8000 | 210.11 | 1.3184 | 1.0410 | 0.9967 | 7.7954 | 6.7954 | 45.30% | 5.37 / 0.179 |
| kicad/auf_16000 | 213.37 | 1.3389 | 1.0572 | 1.0122 | 7.9123 | 6.9123 | 46.08% | 10.51 / 0.350 |

All512 new checkpoint-evaluation outputs match the fixed active-target token IDs and finish reasons exactly. The768 reused baseline outputs are checked again during aggregation. GPU UUIDs may differ; all measured cards are NVIDIA L40S.

Paired-prompt95% bootstrap intervals (10,000 samples) for all ratios are in results/summary.json. They cover prompt resampling, not run/seed/hardware uncertainty. Acceptance survival is in results/acceptance_survival.csv. Speed ratios divide sums of matched-prompt request times; no average of per-prompt ratios. Model load/warmup and first-use JIT are excluded from steady timing and retained in raw measurements.

The prior AUF baseline used a1536-update cosine schedule terminating after12,288 presentations. The new8k and16k checkpoints share a2000-update schedule. Thus comparison to the prior run includes a schedule change, not just extra optimizer updates. The8k checkpoint is midway through the16k schedule, not a separately converged8k fit.

All four milestones retain trainable factors, optimizer state, step/epoch/batch and deterministic anchor-seed metadata, plus folded exports. The4k/12k checkpoints are not evaluated. No new rollout generation or feature extraction. Files live under experiments/dflash_auf_scale_20260910; evaluation baselines are explicitly reused from dflash_auf_domains_20260910.

Total allocated compute, including validation and evaluation: 2.562 GPU-hours.

