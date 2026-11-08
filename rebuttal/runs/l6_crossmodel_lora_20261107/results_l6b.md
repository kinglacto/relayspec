# L6b results (README Amendment A3; T1 = Qwen3-8B <- Qwen3-4B DFlash; canonical evaluator, pass 0)

| Cell | Role | math x native | math tau | gsm x native | gsm tau | code x native | code tau | chat x native | chat tau | HM x native | GM tau |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rectid_r128_lr1e-3 | L6b rectid | 0.388 | 3.04 | 0.397 | 2.54 | 0.231 | 1.33 | 0.383 | 1.27 | 0.332 | 1.90 |
| rectid_map_r128_lr1e-3 | L6b rectid_map | 0.891 | 7.20 | 0.944 | 6.17 | 0.472 | 2.87 | 0.643 | 2.14 | 0.683 | 4.06 |
| xavier_r128_lr1e-3 | L6 xavier + LoRA (dev-selected) | 0.411 | 3.20 | 0.431 | 2.64 | 0.232 | 1.35 | 0.391 | 1.27 | 0.344 | 1.95 |
| lsq_r128_lr1e-4 | L6 lsq + LoRA (dev-selected) | 1.039 | 8.28 | 1.101 | 6.93 | 0.872 | 4.98 | 0.950 | 3.01 | 0.983 | 5.42 |
| lsq_only | L6 least-squares map alone | 0.965 | 7.91 | 0.946 | 6.19 | 0.824 | 4.70 | 0.892 | 2.89 | 0.903 | 5.08 |
| ref:e6_both | RelaySpec maps, paper canonical T1 recipe (Eq. 5, 16,384, LR 1e-3, 6,144 updates) = Tables 3/4 cell | 0.999 | 7.98 | 0.974 | 6.24 | 0.842 | 4.74 | 0.890 | 2.89 | 0.922 | 5.11 |
| ref:e10_mse25_lr1e-3 | RelaySpec maps, paper recipe on the L6 data (Eq. 5, first 8,192, LR 1e-3, 3,072 updates) | 0.993 | 7.97 | 0.979 | 6.20 | 0.831 | 4.69 | 0.867 | 2.80 | 0.912 | 5.05 |
| ref:e10_auf_lr1e-4 | trainable maps + AUF (Table 22 AUF row; same data/loop/schedule as the L6 arms), LR 1e-4 | 0.891 | 6.91 | 0.866 | 5.66 | 0.387 | 2.34 | 0.552 | 1.77 | 0.599 | 3.56 |
| ref:e10_auf_lr1e-3 | trainable maps + AUF, LR 1e-3 | 0.937 | 7.33 | 0.963 | 6.19 | 0.485 | 2.95 | 0.681 | 2.17 | 0.710 | 4.13 |

Natives per task: math: l6_and_reference_cells from t1o, l6b_arms from t1o; gsm: l6_and_reference_cells from t1o, l6b_arms from t1o; code: l6_and_reference_cells from t1o, l6b_arms from t1o; chat: l6_and_reference_cells from t1o, l6b_arms from t1o

## L6b dev selection (geometric-mean dev tau)

- rectid_map_r128_lr1e-3: 4.004
- rectid_map_r128_lr1e-4: 3.565
- rectid_r128_lr1e-3: 1.872
- rectid_r128_lr1e-4: 1.504
- selected: {'rectid': 'rectid_r128_lr1e-3', 'rectid_map': 'rectid_map_r128_lr1e-3'}

## Pre-registered reading (README A3)

- rectid_map_r128_lr1e-3 vs rectid_r128_lr1e-3 (what training the map adds (same identity init, LoRA, data, objective, schedule)): math rectid_map_r128_lr1e-3 leads; gsm rectid_map_r128_lr1e-3 leads; code rectid_map_r128_lr1e-3 leads; chat rectid_map_r128_lr1e-3 leads; HM 0.683 / 0.332
- rectid_r128_lr1e-3 vs xavier_r128_lr1e-3 (frozen projection: rectangular identity vs the seed-42 Xavier init (both + drafter LoRA)): math xavier_r128_lr1e-3 leads; gsm xavier_r128_lr1e-3 leads; code matches; chat matches; HM 0.332 / 0.344
- rectid_r128_lr1e-3 vs lsq_r128_lr1e-4 (frozen data-free identity map vs frozen least-squares map (both + drafter LoRA)): math lsq_r128_lr1e-4 leads; gsm lsq_r128_lr1e-4 leads; code lsq_r128_lr1e-4 leads; chat lsq_r128_lr1e-4 leads; HM 0.332 / 0.983
- rectid_map_r128_lr1e-3 vs lsq_r128_lr1e-4 (trained identity map + LoRA vs frozen least-squares map + LoRA): math lsq_r128_lr1e-4 leads; gsm lsq_r128_lr1e-4 leads; code lsq_r128_lr1e-4 leads; chat lsq_r128_lr1e-4 leads; HM 0.683 / 0.983
- rectid_r128_lr1e-3 vs lsq_only (identity map + LoRA vs least-squares map alone): math lsq_only leads; gsm lsq_only leads; code lsq_only leads; chat lsq_only leads; HM 0.332 / 0.903
- rectid_map_r128_lr1e-3 vs lsq_only (trained identity map + LoRA vs least-squares map alone): math lsq_only leads; gsm matches; code lsq_only leads; chat lsq_only leads; HM 0.683 / 0.903
- rectid_map_r128_lr1e-3 vs ref:e10_mse25_lr1e-3 (vs RelaySpec, data-matched (Eq. 5, same 8,192 records, 3,072 updates)): math ref:e10_mse25_lr1e-3 leads; gsm ref:e10_mse25_lr1e-3 leads; code ref:e10_mse25_lr1e-3 leads; chat ref:e10_mse25_lr1e-3 leads; HM 0.683 / 0.912
- rectid_map_r128_lr1e-3 vs ref:e6_both (vs RelaySpec, canonical Table 3/4 recipe): math ref:e6_both leads; gsm ref:e6_both leads; code ref:e6_both leads; chat ref:e6_both leads; HM 0.683 / 0.922
- rectid_map_r128_lr1e-3 vs ref:e10_auf_lr1e-4 (vs trained maps + AUF alone (Xavier init), LR 1e-4): math ref:e10_auf_lr1e-4 leads; gsm rectid_map_r128_lr1e-3 leads; code rectid_map_r128_lr1e-3 leads; chat rectid_map_r128_lr1e-3 leads; HM 0.683 / 0.599
- rectid_map_r128_lr1e-3 vs ref:e10_auf_lr1e-3 (vs trained maps + AUF alone (Xavier init), LR 1e-3): math ref:e10_auf_lr1e-3 leads; gsm matches; code ref:e10_auf_lr1e-3 leads; chat ref:e10_auf_lr1e-3 leads; HM 0.683 / 0.710
- rectid_r128_lr1e-3 vs ref:e10_mse25_lr1e-3 (vs RelaySpec, data-matched): math ref:e10_mse25_lr1e-3 leads; gsm ref:e10_mse25_lr1e-3 leads; code ref:e10_mse25_lr1e-3 leads; chat ref:e10_mse25_lr1e-3 leads; HM 0.332 / 0.912
- rectid_r128_lr1e-3 vs ref:e6_both (vs RelaySpec, canonical): math ref:e6_both leads; gsm ref:e6_both leads; code ref:e6_both leads; chat ref:e6_both leads; HM 0.332 / 0.922

## Issues

- none
