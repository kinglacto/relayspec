# Proposed 1TGT Weakness 2 (not applied to the draft)

Pending before final: (1) the regularization row/table from the running scale measurement (X6B Task A);
(2) the LR sweep (X6B Task B), which may change the single-LR comparison; (3) the closing "paper change" sentence must
describe a change actually made to the paper.

---

## Weakness 2

**Each term covers a weakness of the other: the per-stream term alone trains unstably, and the fused term alone is under-determined. Together they gave a small acceptance gain that is clearly larger than seed noise.**

We ran an ablation on Qwen3-8B ← Qwen3-4B with the canonical recipe, changing only Eq. 5. Throughput relative to the native drafter and acceptance length (τ):

| Trained on | MATH | GSM8K | Code | Chat | HM × native | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | 0.984 | **0.981** | **0.840** | **0.906** | **0.924** | **5.11** |
| Fused context only | **0.993** | 0.969 | 0.824 | 0.902 | 0.917 | 5.06 |
| Per-stream only | 0.972 | 0.975 | 0.832 | 0.889 | 0.913 | 5.06 |

**The fused term is required.** The drafter reads only the fused context, i.e. the streams after the frozen fusion layer and RMSNorm, so this is the quantity the maps must reproduce. Matching each stream alone ignores how the fusion weights the streams, and it trained unstably. A spike is an update whose loss exceeds twice the median of the previous 100 updates:

| Trained on | Loss spikes | Largest loss jump | Gradient-norm variability (in second half of training) |
|---|---:|---:|---:|
| Per-stream only | 52 | ×5.4 | 1.88 |
| Fused context only | 0 | ×1.4 | 0.24 |
| Both terms (Eq. 5) | 1 | ×2.2 | 0.71 |

**The per-stream term keeps the maps at the right size.** RMSNorm rescales the fused vector to a fixed length before the drafter sees it, so the fused term cannot tell whether that vector is too long. Without the per-stream term, nothing stopped the maps from growing: the maps and the fused vector became several times larger than the original target's, and almost all of the fused error before RMSNorm was this size mismatch. The per-stream term compares each stream with the original target's stream before any rescaling, so it penalizes any size mismatch and keeps the maps at the right size. Measured on held-out positions (medians; the least-squares maps are the closed-form solution of the per-stream term):

| Trained on | Map size ÷ least-squares map size | Fused vector size ÷ original, before RMSNorm | Share of the fused error before RMSNorm due to size mismatch |
|---|---:|---:|---:|
| Per-stream only | 0.80 | 0.98 | 6% |
| Both terms (Eq. 5), 3 seeds | 0.86 | 0.97 | 19% |
| Fused context only, 3 seeds | 3.75 | 4.92–4.94 | 98% |

[PENDING: growth of these ratios during training, from the LR-sweep checkpoints (X6B A-dyn).]

**The fused term keeps the combined training smooth.** The fused error is measured after RMSNorm, so it cannot produce very large gradients, and it made up the larger part of the Eq. 5 loss throughout training. A sudden jump in the per-stream error therefore changed the total loss much less than when the per-stream term was trained alone, and nearly all loss spikes disappeared (loss-spike table above).

**Adding the per-stream term improved acceptance length beyond seed noise.** We trained both objectives with three seeds each and measured τ on the development split (greedy decoding). Values are mean ± standard deviation over seeds; the last row gives the difference and a two-sided Welch t-test:

| Trained on | MATH | GSM8K | Code | Chat | Geo. mean |
|---|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | **7.491 ± 0.010** | **6.270 ± 0.011** | **4.991 ± 0.039** | **2.691 ± 0.013** | **5.011 ± 0.013** |
| Fused context only | 7.434 ± 0.010 | 6.260 ± 0.021 | 4.916 ± 0.036 | 2.643 ± 0.003 | 4.959 ± 0.014 |
| Difference (p) | +0.057 (0.002) | +0.010 (0.52) | +0.075 (0.07) | +0.048 (0.02) | +0.052 (0.009) |

Every Eq. 5 seed exceeded every fused-only seed in geometric-mean τ, and the gain was several times the seed-to-seed standard deviation of either objective. Fused-only training reached a marginally lower context reconstruction error, so the gain does not come from a closer fit of the drafter's input. We report it as an empirical benefit of the combined objective, not as a proven mechanism.

[PAPER CHANGE: past tense, only if done, e.g. "We added the three-seed ablation and the training-stability table to Appendix X."]
