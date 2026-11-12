# Table A, sorted by HM (best to worst)

Qwen3-4B DFlash drafter reused for a Qwen3-8B target. Every row is fitted on the same first 8,192 NuminaMath trajectories.
Throughput is relative to the native Qwen3-8B drafter, with the same native timing for every row.
Sources: `rebuttal/runs/l6_crossmodel_lora_20261107/results_l6c.md` and `results_l6b.md`.

## All four workloads

| Rank | What is in front of the frozen fusion | Drafter LoRA | Trained params | MATH | GSM8K | Code | Chat | **HM × native** |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | RelaySpec maps, closed form | trained with AUF | 89.1M | **1.039** | **1.101** | **0.872** | **0.950** | **0.983** |
| 2 | RelaySpec maps, gradient descent | none | 52.4M | 0.993 | 0.979 | 0.831 | 0.867 | 0.912 |
| 3 | RelaySpec maps, closed form | none | 52.4M | 0.965 | 0.946 | 0.824 | 0.892 | 0.903 |
| 4 | RelaySpec maps trained with AUF | none | 52.4M | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 |
| 5 | Maps (Xavier init) trained jointly with AUF | trained with AUF | 89.1M | 0.919 | 0.967 | 0.466 | 0.679 | 0.696 |
| 6 | Maps (identity init) trained jointly with AUF | trained with AUF | 89.1M | 0.891 | 0.944 | 0.472 | 0.643 | 0.683 |
| 7 | Random projection, frozen | trained with AUF | 36.7M | 0.411 | 0.431 | 0.232 | 0.391 | 0.344 |

## In-domain workloads only (MATH, GSM8K)

| Rank | What is in front of the frozen fusion | Drafter LoRA | Trained params | MATH | GSM8K | **HM × native** | τ MATH | τ GSM8K |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | RelaySpec maps, closed form | trained with AUF | 89.1M | **1.039** | **1.101** | **1.069** | **8.28** | **6.93** |
| 2 | RelaySpec maps, gradient descent | none | 52.4M | 0.993 | 0.979 | 0.986 | 7.97 | 6.20 |
| 3 | RelaySpec maps, closed form | none | 52.4M | 0.965 | 0.946 | 0.955 | 7.91 | 6.19 |
| 4 | RelaySpec maps trained with AUF | none | 52.4M | 0.937 | 0.963 | 0.950 | 7.33 | 6.19 |
| 5 | Maps (Xavier init) trained jointly with AUF | trained with AUF | 89.1M | 0.919 | 0.967 | 0.942 | 7.18 | 6.11 |
| 6 | Maps (identity init) trained jointly with AUF | trained with AUF | 89.1M | 0.891 | 0.944 | 0.917 | 7.20 | 6.17 |
| 7 | Random projection, frozen | trained with AUF | 36.7M | 0.411 | 0.431 | 0.421 | 3.20 | 2.64 |

## Notes

- **Learning rates:**
  - LoRA rows 1 and 7 were selected on the dev split from {1e-4, 1e-3}: row 1 picked 1e-4, row 7 picked 1e-3.
  - Joint rows 5 and 6 were selected from the same grid; both picked 1e-3.
  - Row 4's 1e-3 was picked between 1e-4 (0.599) and 1e-3 on test results, not on dev.
  - Row 2 uses the canonical LR 1e-3.
- **Row 2** is the data-matched RelaySpec fit (8,192 trajectories). The paper's full-data fit (16,384 trajectories) reaches 0.922.
- **The two-workload HM** is the harmonic mean of the MATH and GSM8K values. Every other number is copied from the results files.
