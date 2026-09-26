# OmniDraft baseline: per-seed results

OmniDraft (Ramakrishnan et al., NeurIPS 2025) ported onto the frozen DFlash drafter for the three LoRA-fine-tuned Qwen3-4B targets (GSM8K, KiCad, NanoCoder). These numbers are for Tables 5, 6 and 7 in the paper.

## Recipe

- **Trained:** a LoRA on the drafter body, rank 32, α = 32, on every attention (q/k/v/o) and MLP (gate/up/down) projection in all 5 drafter layers. That is 9,175,040 parameters. Everything else stays frozen.
- **Loss:** reverse KL, KL(q_drafter ‖ p_target), at each of the 15 proposal positions in a block, with no loss on the anchor. p_target comes from teacher-forcing the target on the saved response.
- **Optimiser:** AdamW (0.9, 0.999), weight decay 0.01, constant learning rate 1e-4, no warmup, grad clip 1.0.
- **Data and schedule:** the same as the other Table 5 rows. That is 4,096 target-generated rollouts per task, ≤ 32 anchors per rollout, one pass of 512 updates at global batch 8, and seeds 42, 43 and 44.
- **Not ported:** OmniDraft's n-gram cache (not needed, since the targets share the drafter's tokenizer) and its adaptive-drafting head (DFlash proposes the whole block in one pass, so stopping early saves no drafting compute).
- **Eval:** the LoRA is merged into the drafter weights, so there is no extra inference cost.

**Caption addition:** "OmniDraft is ported to the DFlash drafter with its published recipe (drafter LoRA r = 32, reverse-KL distillation, constant LR, single pass)."

## Evaluation protocol

This is the same as the RelaySpec and SD² rows:

- 128 held-out prompts per task, 2,048-token cap, greedy decoding, BF16 Transformers with SDPA.
- One request at a time on one L40S GPU with 8 CPUs, and one timing pass per seed.
- Throughput is the mean of per-request tokens/s. ×unadapted divides it by the unadapted DFlash drafter's throughput on the same prompts, using the same per-seed reference as the other rows.

## Table 5 row (mean ± SD over three seeds; τ in parentheses)

| Method | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---|---|---|---|---|
| OmniDraft (drafter LoRA), reverse KL | 9.2M | 1.314 ± .035 (6.29) | 1.393 ± .015 (6.96) | 1.031 ± .019 (5.18) | 1.225 |

## Table 6: per seed

| Workload | Method | ×ref, seed 42 | 43 | 44 | τ, 42 | 43 | 44 |
|---|---|---|---|---|---|---|---|
| GSM8K | OmniDraft (drafter LoRA), reverse KL | 1.298 | 1.354 | 1.291 | 6.303 | 6.321 | 6.261 |
| KiCad | OmniDraft (drafter LoRA), reverse KL | 1.378 | 1.395 | 1.407 | 6.938 | 7.036 | 6.908 |
| NanoCoder | OmniDraft (drafter LoRA), reverse KL | 1.011 | 1.050 | 1.032 | 5.174 | 5.179 | 5.179 |

## Table 7: fitting cost

512 updates at global batch 8 on two GPUs, mean over seeds.

| Method | Objective | Workload | Parameters | Fit seconds (2 GPUs) |
|---|---|---|---|---|
| OmniDraft | Reverse KL | GSM8K | 9.18M | 293 |
| OmniDraft | Reverse KL | KiCad | 9.18M | 713 |
| OmniDraft | Reverse KL | NanoCoder | 9.18M | 302 |

Per seed (42 / 43 / 44): GSM8K 297 / 291 / 292 s, KiCad 717 / 711 / 712 s, NanoCoder 303 / 301 / 302 s.

## All measurements per seed

| Task | Seed | OmniDraft TPS (mean) | Pooled TPS | Unadapted TPS | ×unadapted | τ | Unadapted τ | Output tokens | Total seconds | Verification steps | Draft step ms (unadapted / OmniDraft) | Fit s, 2 GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 42 | 176.13 | 178.64 | 135.74 | 1.298 | 6.303 | 4.903 | 19,772 | 110.7 | 3,137 | 4.19 / 4.23 | 297 |
| GSM8K | 43 | 180.47 | 183.67 | 133.32 | 1.354 | 6.321 | 4.903 | 19,772 | 107.7 | 3,128 | 4.06 / 4.05 | 291 |
| GSM8K | 44 | 173.31 | 175.59 | 134.29 | 1.291 | 6.261 | 4.903 | 19,772 | 112.6 | 3,158 | 4.45 / 4.45 | 292 |
| KiCad | 42 | 211.93 | 207.31 | 153.83 | 1.378 | 6.938 | 5.169 | 257,709 | 1,243.1 | 37,147 | 4.14 / 4.09 | 717 |
| KiCad | 43 | 215.09 | 210.65 | 154.16 | 1.395 | 7.036 | 5.169 | 257,709 | 1,223.4 | 36,626 | 4.12 / 4.11 | 711 |
| KiCad | 44 | 208.44 | 204.05 | 148.15 | 1.407 | 6.908 | 5.169 | 257,709 | 1,263.0 | 37,307 | 4.13 / 4.12 | 712 |
| NanoCoder | 42 | 157.35 | 146.91 | 155.58 | 1.011 | 5.174 | 5.096 | 33,276 | 226.5 | 6,431 | 4.18 / 4.15 | 303 |
| NanoCoder | 43 | 162.75 | 151.92 | 154.99 | 1.050 | 5.179 | 5.096 | 33,276 | 219.0 | 6,425 | 4.09 / 4.08 | 301 |
| NanoCoder | 44 | 159.87 | 148.87 | 154.86 | 1.032 | 5.179 | 5.096 | 33,276 | 223.5 | 6,425 | 4.18 / 4.18 | 302 |

- **TPS:** tokens per second. The mean is over per-request throughputs (the paper's metric); the pooled value is total tokens over total time.
- **τ:** emitted tokens per verification step.
- **Draft step:** median of 200 forwards of one 16-token block over a 512-token context. The merged LoRA adds no measurable latency.
- **Fit seconds (2 GPUs):** from timing runs of the identical recipe on the same hardware as the RelaySpec and SD² fits (2 × L40S, 16 CPUs). The evaluated checkpoints were fitted on 1 GPU (4 accumulation steps, same global batch 8), which took 547 / 554 / 1,010 s on average for GSM8K / NanoCoder / KiCad.

## Note on variance

On GSM8K, OmniDraft's τ is nearly constant across seeds (6.26–6.32), but throughput ranges from 1.291 to 1.354×. With a single timing pass per seed, throughput carries roughly ±2–3% noise, so τ is the more stable comparison on that task.
