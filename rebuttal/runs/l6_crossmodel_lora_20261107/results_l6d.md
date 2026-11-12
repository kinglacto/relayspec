# L6d results (README Amendment A5; T1 = Qwen3-8B <- Qwen3-4B DFlash; canonical evaluator, pass 0)

| Cell | Role | math x native | math tau | gsm x native | gsm tau | code x native | code tau | chat x native | chat tau | HM x native | GM tau |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **gd_r128_lr1e-4** | **L6d: RelaySpec GD maps frozen + body LoRA r128 (new)** | 1.037 | 8.31 | 1.097 | 6.90 | 0.871 | 4.94 | 0.920 | 2.92 | 0.973 | 5.36 |
| lsq_r128_lr1e-4 | L6: least-squares maps frozen + body LoRA r128 | 1.039 | 8.28 | 1.101 | 6.93 | 0.872 | 4.98 | 0.950 | 3.01 | 0.983 | 5.42 |
| ref:e10_mse25_lr1e-3 | RelaySpec maps, Eq. 5, data-matched (8,192, LR 1e-3) = the frozen maps of the new row, no LoRA | 0.993 | 7.97 | 0.979 | 6.20 | 0.831 | 4.69 | 0.867 | 2.80 | 0.912 | 5.05 |
| lsq_only | L6: least-squares maps alone | 0.965 | 7.91 | 0.946 | 6.19 | 0.824 | 4.70 | 0.892 | 2.89 | 0.903 | 5.08 |
| ref:e10_auf_lr1e-3 | t1o: Xavier maps trained with AUF (no LoRA), LR 1e-3 | 0.937 | 7.33 | 0.963 | 6.19 | 0.485 | 2.95 | 0.681 | 2.17 | 0.710 | 4.13 |
| xavier_map_r128_lr1e-3 | L6c: Xavier maps trained jointly + body LoRA r128 | 0.919 | 7.18 | 0.967 | 6.11 | 0.466 | 2.83 | 0.679 | 2.15 | 0.696 | 4.04 |
| xavier_r128_lr1e-3 | L6: Xavier maps frozen + body LoRA r128 | 0.411 | 3.20 | 0.431 | 2.64 | 0.232 | 1.35 | 0.391 | 1.27 | 0.344 | 1.95 |

Existing rows reprinted unchanged from results_l6b.json (xavier_map_r128_lr1e-3 from results_l6c.json). x native: same denominator for every row (t1o native passes 0-2 per task, node08). Cap hits of the new row: math 8, gsm 1, code 3, chat 4.

## L6d dev selection (geometric-mean dev tau, 32-prompt dev subsets, pass 0)

- gd_r128_lr1e-3: 4.995
- gd_r128_lr1e-4: 5.271
- selected: gd_r128_lr1e-4 (rule: larger GM dev tau; within 1 % -> 1e-4)

## Per-task dev tau

| Arm | math | gsm | code | chat |
|---|---:|---:|---:|---:|
| gd_r128_lr1e-3 | 7.43 | 6.82 | 4.76 | 2.58 |
| gd_r128_lr1e-4 | 7.87 | 6.94 | 5.18 | 2.73 |

## Reading (band rule, README 3.6)

- gd_r128_lr1e-4 vs ref:e10_mse25_lr1e-3 (what the body LoRA adds on top of the same frozen RelaySpec maps): math gd_r128_lr1e-4 leads; gsm gd_r128_lr1e-4 leads; code gd_r128_lr1e-4 leads; chat gd_r128_lr1e-4 leads; HM 0.973 / 0.912
- gd_r128_lr1e-4 vs lsq_r128_lr1e-4 (frozen gradient-descent vs frozen least-squares maps behind the same LoRA): math matches; gsm matches; code matches; chat lsq_r128_lr1e-4 leads; HM 0.973 / 0.983
- gd_r128_lr1e-4 vs lsq_only (vs least-squares maps alone): math gd_r128_lr1e-4 leads; gsm gd_r128_lr1e-4 leads; code gd_r128_lr1e-4 leads; chat gd_r128_lr1e-4 leads; HM 0.973 / 0.903
- gd_r128_lr1e-4 vs xavier_map_r128_lr1e-3 (vs Xavier maps trained jointly with the LoRA (L6c)): math gd_r128_lr1e-4 leads; gsm gd_r128_lr1e-4 leads; code gd_r128_lr1e-4 leads; chat gd_r128_lr1e-4 leads; HM 0.973 / 0.696

Fit: AUF loss first 0.288, last 0.273; training 28.6 min. Frozen maps: t1o T1_mse25_n8192_e3_lr0.001 interface.pt (sha256 13ee5d14227b...), re-fold vs the receipted t1o export (c57cea12ee07...) exact on 99.9490% of entries.

## Issues

- none

Note (2026-11-12, L6d agent): three labels in this file and one in results_l6d.json were corrected in place minutes after
generation (title "Amendment A4" -> "A5"; the xavier_map_r128_lr1e-3 row and its comparison were labelled "L6d" instead of
"L6c"). No number changed; l6d_aggregate.py now prints the corrected labels.
