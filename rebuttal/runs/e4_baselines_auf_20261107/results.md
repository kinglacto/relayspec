# E4 results: Table 6 baselines retrained with AUF

Speedup over the unadapted DFlash drafter on the Table 6 held-out prompts (mean ± sd over seeds 42/43/44); HM over tasks.
E4 rows use the unadapted drafter re-measured in the same campaign; paper rows are Table 6.

| Method | Loss | Params (M) | Source | GSM8K | KiCad | NanoCoder | HM |
|---|---|---:|---|---:|---:|---:|---:|
| RelaySpec (five maps) | AUF | 32.8 | Table 6 | 1.339 ± 0.012 | 2.124 ± 0.041 | 1.092 ± 0.009 | 1.406 |
| SD$^2$ (steering + drafter fine-tuning) | forward KL | 626.6 | Table 6 | 1.293 ± 0.018 | 1.927 ± 0.029 | 1.041 ± 0.029 | 1.332 |
| SD$^2$, frozen drafter | forward KL | 44.6 | Table 6 | 1.218 ± 0.018 | 1.758 ± 0.047 | 0.991 ± 0.027 | 1.250 |
| SD$^2$, frozen drafter | AUF | 44.6 | Table 6 | 1.292 ± 0.014 | 1.481 ± 0.007 | 1.050 ± 0.006 | 1.249 |
| OmniDraft (drafter LoRA r32) | reverse KL | 9.2 | Table 6 | 1.314 ± 0.035 | 1.393 ± 0.015 | 1.031 ± 0.020 | 1.225 |
| SD$^2$ (steering + drafter fine-tuning) | AUF | 626.6 | E4 | 1.389 ± 0.007 | 1.928 ± 0.079 | 1.117 ± 0.020 | 1.406 |
| OmniDraft (drafter LoRA r32) | AUF | 9.2 | E4 | 1.376 ± 0.023 | 1.752 ± 0.077 | 1.113 ± 0.040 | 1.366 |
| RelaySpec (five maps), control | AUF | 32.8 | E4 | 1.400 ± 0.014 | 2.154 ± 0.106 | 1.093 ± 0.017 | 1.433 |

## Same-campaign comparison (primary)

- sd2ft_auf: HM 1.406 vs RelaySpec control 1.433 (ratio 1.019); per task GSM8K 1.008, KiCad 1.117, NanoCoder 0.979; RelaySpec leads on 2/3 tasks and 5/9 task-seeds
- omnidraft_auf: HM 1.366 vs RelaySpec control 1.433 (ratio 1.049); per task GSM8K 1.017, KiCad 1.230, NanoCoder 0.983; RelaySpec leads on 2/3 tasks and 7/9 task-seeds

## Drift checks

| Task | unadapted TPS E4 (p0/p1/p2) | Table 6 (s42/43/44) | RelaySpec E4 | RelaySpec Table 6 |
|---|---|---|---:|---:|
| GSM8K | 130.00 / 133.26 / 131.88 | 135.74 / 133.32 / 134.29 | 1.400 | 1.339 |
| KiCad | 156.11 / 159.77 / 144.38 | 153.83 / 154.16 / 148.15 | 2.154 | 2.124 |
| NanoCoder | 156.29 / 157.23 / 154.83 | [155.38, 155.58] / 154.99 / 154.86 | 1.093 | 1.092 |

Secondary (mean of the three unadapted passes as reference): sd2ft_auf HM 1.405, omnidraft_auf HM 1.365, relayspec_auf HM 1.433
