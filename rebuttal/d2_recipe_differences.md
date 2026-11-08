# D2: exact recipe differences behind Table 22 (24zd W1b / Q2)

Source: paper fit records (`rebuttal/runs/t1_objectives_20261107/reference/paper_reference.json`, built from the saved
`summary.json` of each fit), `ICLR_v2/build_evidence.py` (LoRA grid caption), `experiments/dflash_mse50_20260914/train_lora.py`.
CPU only; no new runs.

## LoRA-target block (GSM8K, KiCad, NanoCoder; identity-initialized maps)

| Row | Loss | Data | Updates | LR | Supervised positions | Init | Schedule |
|---|---|---|---|---|---|---|---|
| AUF | accept-until-fail | 4,096 target rollouts | 512 (1 epoch, batch 8) | 1e-4 | 32 sampled anchors | identity | 5% warmup + cosine, clip 1.0, seed 42 |
| Decaying CE | DFlash CE, weight exp(-(j-1)/7) | same | same | same | same 32 anchors | same | same |
| MSE50 | Eq. 5 reconstruction of the adapted target's features | same rollouts, replayed through base and adapted teachers | same | same | 50% of prompt+response positions | same | same |

AUF vs decaying CE is already loss-only. MSE50 differs in loss and supervised positions.

## Cross-transfer block (T1: Qwen3-8B ← Qwen3-4B; Xavier init, seed 42, identical in every row)

| Row | Loss | Data | Updates | LR | Supervised positions | Init | Schedule |
|---|---|---|---|---|---|---|---|
| MSE100 (`T1_mse100_n8192_e3_lr0.001`) | Eq. 5 | first 8,192 of the 16,384 T1 trajectories | 3,072 (3 epochs, batch 8) | **1e-3** | **all** prompt+response positions | Xavier (seed 42) | 5% warmup + cosine, clip 1.0 |
| MSE50 (`T1_mse50_n8192_e3_lr0.001`) | Eq. 5 | same | same | **1e-3** | **50%** of prompt+response positions | same | same |
| Decaying CE (`T1_sweep_decay7_n8192_a32_e3`) | DFlash CE | same | same | **1e-4** | **32 anchors** | same | same |
| AUF (`T1_sweep_auf_n8192_a32_e3`) | AUF | same | same | **1e-4** | **32 anchors** | same | same |

Same in every row: trajectories, example order, init, optimizer (AdamW, wd 0), batch, epochs, warmup/cosine schedule,
clipping and export. The two training loops (`t1_sweep/train.py`, `mse25/train.py`) are line-for-line identical apart
from where the batch comes from. **Differences: loss, LR (1e-3 vs 1e-4) and supervised positions (all/50% vs 32 anchors).**

The paper's canonical Tables 3/4 fit is a third recipe: Eq. 5, 16,384 trajectories, 6,144 updates, LR 1e-3, 25% of
positions (`T1_mse25_n16384_e3_lr0.001`).

## What E10b holds fixed

E10b (`runs/t1_objectives_20261107`) uses the same 8,192 trajectories, Xavier init, schedule and loop. It varies only
the loss at two common LRs (1e-4, 1e-3). The `mse32` arm supervises the same 32 anchors as AUF/CE, so
MSE32 vs AUF vs CE at one LR changes **only the loss**. MSE25 is also run at both LRs, to connect to the canonical recipe.
