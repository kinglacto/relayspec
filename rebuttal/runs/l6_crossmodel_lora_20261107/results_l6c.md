# L6c results (README Amendment A4; T1 = Qwen3-8B <- Qwen3-4B DFlash; canonical evaluator, pass 0)

| Cell | Role | math x native | math tau | gsm x native | gsm tau | code x native | code tau | chat x native | chat tau | HM x native | GM tau |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **xavier_map_r128_lr1e-3** | **L6c: Xavier maps trained jointly + body LoRA r128 (new)** | 0.919 | 7.18 | 0.967 | 6.11 | 0.466 | 2.83 | 0.679 | 2.15 | 0.696 | 4.04 |
| rectid_map_r128_lr1e-3 | L6b: rect. identity maps trained jointly + body LoRA r128 | 0.891 | 7.20 | 0.944 | 6.17 | 0.472 | 2.87 | 0.643 | 2.14 | 0.683 | 4.06 |
| ref:e10_auf_lr1e-3 | t1o: Xavier maps trained with AUF (no LoRA), LR 1e-3 | 0.937 | 7.33 | 0.963 | 6.19 | 0.485 | 2.95 | 0.681 | 2.17 | 0.710 | 4.13 |
| xavier_r128_lr1e-3 | L6: Xavier maps frozen + body LoRA r128 | 0.411 | 3.20 | 0.431 | 2.64 | 0.232 | 1.35 | 0.391 | 1.27 | 0.344 | 1.95 |
| lsq_r128_lr1e-4 | L6: least-squares maps frozen + body LoRA r128 | 1.039 | 8.28 | 1.101 | 6.93 | 0.872 | 4.98 | 0.950 | 3.01 | 0.983 | 5.42 |
| lsq_only | L6: least-squares maps alone | 0.965 | 7.91 | 0.946 | 6.19 | 0.824 | 4.70 | 0.892 | 2.89 | 0.903 | 5.08 |
| ref:e10_mse25_lr1e-3 | RelaySpec maps, Eq. 5, data-matched (8,192, LR 1e-3) | 0.993 | 7.97 | 0.979 | 6.20 | 0.831 | 4.69 | 0.867 | 2.80 | 0.912 | 5.05 |

Existing rows reprinted from results_l6b.json unchanged. x native: same denominator for every row (t1o native passes 0-2 per task, node08). Cap hits of the new row: math 8, gsm 1, code 3, chat 4.

## L6c dev selection (geometric-mean dev tau, 32-prompt dev subsets, pass 0)

- xavier_map_r128_lr1e-3: 3.974
- xavier_map_r128_lr1e-4: 3.566
- selected: xavier_map_r128_lr1e-3 (rule: larger GM dev tau; within 1 % -> 1e-4)

## Per-task dev tau

| Arm | math | gsm | code | chat |
|---|---:|---:|---:|---:|
| xavier_map_r128_lr1e-3 | 6.62 | 6.37 | 2.99 | 1.98 |
| xavier_map_r128_lr1e-4 | 6.46 | 5.83 | 2.55 | 1.68 |

## Reading (band rule, README 3.6)

- xavier_map_r128_lr1e-3 vs ref:e10_auf_lr1e-3 (what the body LoRA adds on top of AUF-trained Xavier maps): math ref:e10_auf_lr1e-3 leads; gsm matches; code ref:e10_auf_lr1e-3 leads; chat matches; HM 0.696 / 0.710
- xavier_map_r128_lr1e-3 vs xavier_r128_lr1e-3 (what training the Xavier maps adds behind the same LoRA): math xavier_map_r128_lr1e-3 leads; gsm xavier_map_r128_lr1e-3 leads; code xavier_map_r128_lr1e-3 leads; chat xavier_map_r128_lr1e-3 leads; HM 0.696 / 0.344
- xavier_map_r128_lr1e-3 vs rectid_map_r128_lr1e-3 (init of the jointly trained maps: Xavier vs rectangular identity): math xavier_map_r128_lr1e-3 leads; gsm xavier_map_r128_lr1e-3 leads; code matches; chat xavier_map_r128_lr1e-3 leads; HM 0.696 / 0.683
- xavier_map_r128_lr1e-3 vs lsq_r128_lr1e-4 (vs frozen least-squares maps + LoRA): math lsq_r128_lr1e-4 leads; gsm lsq_r128_lr1e-4 leads; code lsq_r128_lr1e-4 leads; chat lsq_r128_lr1e-4 leads; HM 0.696 / 0.983
- xavier_map_r128_lr1e-3 vs lsq_only (vs least-squares maps alone): math lsq_only leads; gsm xavier_map_r128_lr1e-3 leads; code lsq_only leads; chat lsq_only leads; HM 0.696 / 0.903
- xavier_map_r128_lr1e-3 vs ref:e10_mse25_lr1e-3 (vs RelaySpec, data-matched): math ref:e10_mse25_lr1e-3 leads; gsm matches; code ref:e10_mse25_lr1e-3 leads; chat ref:e10_mse25_lr1e-3 leads; HM 0.696 / 0.912

Fit: AUF loss first 8.497, last 0.347; ||W-W0||/||W0|| = 1.812; training 34.4 min.

## Issues

- none
