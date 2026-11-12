# S6: does fused-only's cross-stream cancellation break on new inputs? (job 64041, 2026-11-11)

Script `s6_cancellation.py` (pre-registered rule in its docstring). Means over seeds (both, fused: 3; per-stream: 1).
hidden = sum_i ||F_i e_i||^2 / ||F y||^2; leak = ||sum_i F_i e_i||^2 / ||F y||^2 (pre-RMSNorm); CI = leak / hidden;
post = per-position relative error after RMSNorm (the drafter's input).

| Arm | Metric | held-out pos. | MATH | GSM8K | Code | Chat |
|---|---|---:|---:|---:|---:|---:|
| Both | CI | 2.10 | 2.12 | 2.14 | 2.08 | 2.05 |
| Fused only | CI | 1.38 | 1.17 | 0.84 | 1.21 | 1.05 |
| Per-stream only | CI | 2.02 | 2.04 | 2.05 | 2.02 | 1.98 |
| Both | post mean | 0.147 | 0.152 | 0.152 | 0.310 | 0.310 |
| Fused only | post mean | 0.141 | 0.147 | 0.147 | 0.306 | 0.309 |
| Per-stream only | post mean | 0.160 | 0.165 | 0.164 | 0.327 | 0.322 |
| Both | post p99 | 0.807 | 0.818 | 0.643 | 0.889 | 0.773 |
| Fused only | post p99 | 0.763 | 0.767 | 0.615 | 0.840 | 0.746 |
| Per-stream only | post p99 | 0.945 | 0.965 | 0.708 | 1.061 | 0.869 |
| Both | share of positions > 0.5 | 4.3% | 4.7% | 2.3% | 12.5% | 8.8% |
| Fused only | share of positions > 0.5 | 4.1% | 4.4% | 2.2% | 12.2% | 8.4% |
| Per-stream only | share of positions > 0.5 | 4.9% | 5.2% | 3.1% | 13.9% | 9.8% |
| Fused only | hidden / leak | 1.01 / 1.39 | 0.79 / 0.93 | 0.59 / 0.50 | 0.90 / 1.09 | 0.73 / 0.76 |
| Both | hidden / leak | 0.054 / 0.113 | 0.056 / 0.118 | 0.052 / 0.110 | 0.062 / 0.130 | 0.056 / 0.114 |

**Verdict: NOT HELD.** Fused-only's CI does not rise off-distribution, and its drafter-input error is lower than Eq. 5's
on every split, in the mean and in the tails.
