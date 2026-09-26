# Completed late experiments: Phase 2

## T1 small-data reconstruction scaling

Five Xavier rectangular maps; normalized layer-plus-context MSE, 25% prompt-and-response positions, three epochs, LR 1e-3, global batch eight, seed 42. Reuse the original saved features and final checkpoints. Each of five fits is evaluated on four unchanged 128-prompt Transformers task cohorts with a 2,048-response-token cap. Fit time is shared across the four tasks, not four independent fits. These rows extend rather than replace the existing 4k/8k/16k coverage study.

| Task | Examples | Fit (s) | Evaluated | TPS | Gain vs native | Acceptance | Mean tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| math | 16 | 1.8 | 128/128 | 34.39 | -84.35% | 1.19 | 687.76 |
| gsm | 16 | 1.8 | 128/128 | 34.47 | -80.63% | 1.22 | 282.12 |
| code | 16 | 1.8 | 128/128 | 28.65 | -81.11% | 1.06 | 552.18 |
| chat | 16 | 1.8 | 128/128 | 29.06 | -67.53% | 1.06 | 709.50 |
| math | 128 | 10.6 | 128/128 | 113.74 | -48.25% | 3.84 | 687.76 |
| gsm | 128 | 10.6 | 128/128 | 76.39 | -57.07% | 2.68 | 282.12 |
| code | 128 | 10.6 | 128/128 | 36.82 | -75.72% | 1.44 | 552.18 |
| chat | 128 | 10.6 | 128/128 | 34.98 | -60.92% | 1.29 | 709.50 |
| math | 512 | 41.1 | 128/128 | 199.42 | -9.27% | 7.22 | 687.76 |
| gsm | 512 | 41.1 | 128/128 | 137.48 | -22.74% | 4.90 | 282.12 |
| code | 512 | 41.1 | 128/128 | 58.38 | -61.50% | 2.32 | 552.18 |
| chat | 512 | 41.1 | 128/128 | 47.72 | -46.68% | 1.69 | 709.50 |
| math | 1,024 | 79.9 | 128/128 | 213.25 | -2.97% | 7.72 | 687.76 |
| gsm | 1,024 | 79.9 | 128/128 | 160.88 | -9.59% | 5.70 | 282.12 |
| code | 1,024 | 79.9 | 128/128 | 78.04 | -48.53% | 3.10 | 552.18 |
| chat | 1,024 | 79.9 | 128/128 | 57.52 | -35.73% | 2.03 | 709.50 |
| math | 2,048 | 157.4 | 128/128 | 216.01 | -1.72% | 7.88 | 687.76 |
| gsm | 2,048 | 157.4 | 128/128 | 170.40 | -4.24% | 6.02 | 282.12 |
| code | 2,048 | 157.4 | 128/128 | 97.45 | -35.73% | 3.79 | 552.18 |
| chat | 2,048 | 157.4 | 128/128 | 67.56 | -24.51% | 2.35 | 709.50 |


Math/GSM8K improve rapidly at small sample counts; Code/Chat continue benefiting at larger counts. These measurements are not a fitted scaling law or a fixed-compute comparison.
