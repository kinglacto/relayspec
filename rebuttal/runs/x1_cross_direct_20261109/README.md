# X1: cross-width direct projection vs RelaySpec maps (pre-registered 2026-11-09, user-approved; written before any output)

**Question (UbxB W1, cross-width part).** When the target's hidden width differs from the drafter's, does directly training
a new fusion projection perform the same as RelaySpec's maps once both are tuned?

Pair: T1, Qwen3-8B target (4,096) ← Qwen3-4B DFlash drafter (2,560).

## 1. Arms (8 fits)

Both arms share everything except the parameterization and the matching coordinates of the per-stream term.

| Family | Trained | Start | Loss |
|---|---|---|---|
| `x1_direct_lr*` | G = [G_1 … G_5], G_i ∈ ℝ^{2560×4096} (paper `Interface(kind='fusion')`) | G_i⁰ = F_i[I \| 0] = [F_i \| 0] (zero-padded extension) | Eq. 5 in G coordinates: relmse(G_i h_i, F_i h°_i) per stream + the paper's context term relmse(N(Σ G_i h_i), N(Σ F_i h°_i)) (`x1_losses.py`) |
| `x1_mapsid_lr*` | W_i ∈ ℝ^{2560×4096} (paper `kind='fivew'`) | W_i⁰ = [I \| 0] (the paper's `identity_maps`, pinned); identical starting drafter | the paper's `Reconstruction` (Eq. 5), unchanged |

- **LR grid:** {1e-4, 3e-4, 1e-3, 3e-3} for each family.
- **Everything else is the T1o E10b setting**, via T1o's fit wrapper and the paper's mse25 loop, unchanged: first 8,192 trajectories, the 25% positions, 3 epochs = 3,072 updates, AdamW (wd 0), clip 1, 5% warmup + cosine, seed 42. Base cell `T1_mse25_n8192_e3_lr0.001`, copied with id, lr, kind and initialization changed.
- **Loss correctness (CPU tests in `test_cpu.py`):**
  - at G = FW, the context term equals the paper's exactly;
  - the per-stream term is the drafter-space version: same minimizers as Eq. 5 when F_i is invertible, different weighting.

## 2. Selection (on the dev split only)

Each candidate is evaluated on T1o's dev split: rows[0::4] of each development file, 32 prompts per task, pass 0.

Per family, the LR with the largest geometric-mean pooled dev τ over the 4 tasks wins. Candidates within 1% of the best
are tied, and the tie goes to the smaller LR. This is T1o's E5 rule (`x1_select.py`, frozen in `data/x1_selection.json`).

## 3. Confirmation

Each family's selected LR is evaluated on the 4 Table 3/4 T1 confirmation cohorts (128 prompts each, pass 0), with the
canonical evaluator through T1o's wrapper.
- **×native** uses T1o's 3 native passes of the same task on the same node. GSM8K runs on node09, where T1o's GSM8K natives ran; the other tasks on node08.
- **τ** is deterministic and is the primary between-arm comparison.
- **References reported alongside:** T1o's RelaySpec maps with Xavier init on the same data setting (`e10_mse25_lr1e-4` 0.785, `e10_mse25_lr1e-3` 0.912 HM ×native).

## 4. Gates

Each gate needs the user-approved plan, then the lead sets one flag, rebuilds and uploads the bundle, and submits.
1. `x1_fit_preflight_authorized`: 2 fits at 1e-3, 3 updates each. Then `x1_audit.py --stage preflight <copy> --confirm`, which checks completion, finite losses, kind/initialization and Interface.initial == `identity_maps`, then writes 8 fit releases.
2. `x1_fit_authorized`: 8 fits. Then `x1_audit.py --stage fit <copy> --confirm`, which writes the receipts with export sha256.
3. `x1_eval_dev_authorized`: 32 dev runs on node08 (4 lanes) and node09 (2 lanes). Exports are relayed via home and their sha256 checked. Then `x1_select.py`.
4. `x1_eval_authorized`: 8 confirmation runs. Then `x1_audit.py --stage eval_check <copy> <t1o copy>`, which allows only checkpoint_sha/code to differ, then `x1_aggregate.py`.

## 5. Deviations and notes

- T1o files are not edited. X1 registers its arms into T1o's ARMS in-process and routes T1o's guard, release and contract calls to X1 (`x1_fit.py` docstring).
- The evaluator's per-key release is replaced by an X1 gate. The checkpoint must be a released X1 fit (its export sha256 is checked). Confirmation runs only for the dev-selected LR. Every X1 contract is diffed against T1o's completed contracts.
- Estimated GPU-h: fits 8 × ~16 min × 2 GPUs ≈ 4.3; dev 32 × ~4 min ≈ 2.1; confirmation ≈ 1.2. **≈ 7.6 total.**

## 6. Execution log (2026-11-09, lead)

- **Preflight.** 61689/61690 PASS: Interface.initial == `identity_maps`, 52,428,800 trainable each.
- **Fits.** 8 fits, 61695–61702: 3,072 updates each, receipts written.
- **Dev.** The exports were relayed to node09 (61742, sha256 verified). 32 dev runs (61743–61774, 6 GPUs) were all checked against T1o's contracts.
  - Selection, by geometric-mean dev τ (direct / maps): 1e-4 2.35/3.48, 3e-4 3.43/4.38, 1e-3 4.49/4.86, 3e-3 4.97/4.95.
  - Both families chose 3e-3, the top of the pre-registered grid.
- **Confirmation.** 8 runs, 61784–61791. `eval_check` PASSED (40 runs).
- **Result** (`results/x1_results.md`): direct G HM 0.921 (τ 5.07) vs maps from the same init HM 0.921 (τ 5.06). Reference: T1o Xavier maps at 1e-3, HM 0.912.
- **Operational fix.** `x1_aggregate.py` now skips T1o's T4 evaluations (pair filter). Metric code is unchanged.

## Amendment A1 (2026-11-09, user-approved; written before any 1e-2 output exists)

- **Change.** Both families' learning-rate grid gains **1e-2**: arms `x1_direct_lr1e-2` and `x1_mapsid_lr1e-2`.
- **Reason.** On the original grid both families selected 3e-3, the top value.
- **Unchanged.** Data, schedule, loss, initialization, dev split, selection rule and confirmation protocol.
- **Comparison.** The 1e-2 dev runs are compared with the existing dev runs of the other LRs. τ is deterministic, so the time and node of measurement do not matter.
- **Divergence.** A 1e-2 fit that diverges (non-finite loss, which the loop asserts against) is reported as that cell's result and excluded from selection.
- **Selection.** `x1_select.py --a1` writes `data/x1_selection_a1.json` (extended grid). `data/x1_selection.json` (original grid) is kept.
- **Confirmation.** Runs only for a family whose selection changes. Both grids' results are reported.
- **Gates.** The A1 fit releases are written by `x1_audit.py --stage release_a1`, because the preflight already covers the code path. Then `fit_a1`, the fit audit, the relay to node09, `dev_a1`, `x1_select.py --a1`, and `confirm_a1` if a selection changes.
- **Cost.** ≤ 3 GPU-h.

## A1 execution log (2026-11-09, lead)

- **Fits.** The 1e-2 fits (61855/61856) were stable, with no divergence; receipts were written.
- **Dev.** 8 dev runs (61859–61866). `eval_check` PASSED (52 runs in total).
- **Extended-grid selection** (`data/x1_selection_a1.json`):
  - direct moves to 1e-2 (dev τ 5.07 vs 4.97 at 3e-3, beyond the 1% tie band);
  - maps stay at 3e-3 (1e-2: 4.90 < 4.95), an interior optimum.
- **Confirmation** of direct at 1e-2 (61867–61870): HM 0.934 (τ 5.15), against maps at 3e-3, HM 0.921 (τ 5.06). The original-grid selections were both 0.921.
- **Reading.** Fully tuned, the directly trained projection is 1.4% ahead, at a learning rate 3.3× above the maps' optimum. The maps are much less learning-rate sensitive: worst/best dev τ 0.70 vs 0.46 over the grid, and within 2% of best from 1e-3 to 1e-2.
