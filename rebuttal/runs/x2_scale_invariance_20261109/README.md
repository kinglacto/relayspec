# X2: empirical test of Proposition 1, scale invariance (pre-registered 2026-11-09, user-requested; written before any output)

**Question (UbxB W1/Q1).** Proposition 1 makes two predictions when the frozen fusion $F$ is replaced by $sF$:
- The maps' learning rate is unaffected.
- The direct update's optimal learning rate moves to $s\,\eta^*$.

$sF$ is the same drafter function, because `fc` feeds RMSNorm (upstream `dflash.py:799`, `hidden_norm(fc(target_hidden))`).

## 1. Design

- **Drafter and data.** Qwen3-4B DFlash drafter, the three L1 LoRA targets (GSM8K, KiCad, NanoCoder) and L1's subset-43 fits.
  - Everything is the paper trainer via L1's fit path, unchanged: AUF, data, 512 updates, AdamW (wd 0), clip 1, schedule, seed 42.
- **Only change.** After the model is built, the frozen fusion buffer is rescaled: `draft.fc.base *= s`, with $s \in \{8, 1/8\}$.
  - Powers of two are exact in bf16 (`test_cpu.py`).
  - The trainable parameters keep the paper's initialization (maps identity, delta zero).
- **Arms per (target, s), 18 fits in total:**

| Arm | LR | Prediction |
|---|---|---|
| `{d}_{s}_maps` | $\eta_m$ = L1's s=1 selected maps LR (1e-4 / 3e-4 / 1e-4) | identical to L1 s=1 maps at $\eta_m$: same training-loss curve (up to the RMSNorm ε and bf16 non-determinism), same dev τ |
| `{d}_{s}_direct_same` | $\eta_d$ = L1's s=1 selected direct LR (1e-3 / 1e-3 / 3e-4) | equivalent to s=1 direct at $\eta_d/s$, so **not** the s=1 result. s=8 acts like LR $\eta_d/8$; s=1/8 acts like LR $8\eta_d$. |
| `{d}_{s}_direct_scaled` | $s\,\eta_d$ | identical to L1 s=1 direct at $\eta_d$ (exact for Adam with wd 0 while clipping is inactive; `test_cpu.py`) |

- **References.** L1's existing s=1 fits (`fits/4b_{d}_subset43_{kind}_lr{tag}`) and their dev τ (`selection.json` `dev_table`) are the s=1 references, from the same code, data, seed, dev split and evaluator.
- **Diagnostic.** The fit logs the RMS of the fusion output for the first batch, to show the RMSNorm ε is negligible at s = 1/8.

## 2. Evaluation

- Each X2 export is evaluated once (pass 0, greedy) on L1's 64-prompt dev split. This is the canonical evaluator through L1's `l1_eval.py`, unchanged, with `SPLIT='dev'`, `--workers 2 --worker 0`.
- **Metric:** the paper's `average_acceptance` (τ), per target and as the geometric mean over targets, as in the UbxB table.
- **Second measure:** the maximum relative difference between each arm's logged training-loss curve (52 logged steps) and the s=1 L1 fit it should reproduce.
- **Nothing is selected.** Every arm is reported.

## 3. Gates

Each gate: the lead sets the flag, rebuilds the bundle (`--package x2 --package l1`), uploads it with a hash check, and submits.
1. `x2_fit_preflight_authorized`: 2 bounded fits (`math_s8_maps`, `math_s8_direct_scaled`, 2 updates, the canonical preflight). Then `x2_audit.py --stage preflight <copy> --confirm`, plus a log check for `X2 scaled frozen fusion by 8.0` and the RMS line. This writes 18 releases.
2. `x2_fit_authorized`: 18 fits (node08, 2 lanes of 2 GPUs). Then `x2_audit.py --stage fit <copy> --confirm`, which writes the receipts (export sha256).
3. `x2_eval_dev_authorized`: 18 dev evaluations (node08, 4 lanes). Then `x2_audit.py --stage results <copy> <l1 copy>`.

**Node.** Everything runs on node08, where the L1 features (698 GB), adapters and s=1 fits live.

**Cost.** Fits 18 × ~3.6–8.6 min × 2 GPUs ≈ 3.2 GPU-h; dev 18 × ~2.3–13 min ≈ 1.8 GPU-h; preflight ≈ 0.2. **≈ 5.2 GPU-h total.**

## 4. Execution log (2026-11-09, lead)

- **Preflight.** 61874 and 61875 PASS. The fusion was scaled exactly (max|F| 4.9688 → 39.75). The fusion-output RMS median was about 505 at s=8, so RMSNorm's ε = 1e-6 is negligible. 18 releases were written.
- **Fits.** 61878–61895, all 18 completed with 512 updates. Each export (1.1 GB) was hashed in place on node08 (`export_sha256.txt` in the audit copy), and receipts were written. `x2_audit.py` now reads that file when an export is not in the copy.
- **Dev.** 61906–61923, all 18 completed. Every contract was diffed against L1's dev contract for the same target: only `checkpoint_sha` and code hashes differ. `l1_eval.py` differs because of L1 Amendment A3's `--campaign` option, which these runs don't use.
- **Results** (`results/x2_results.md`, geometric mean dev τ over the 3 targets, against L1 s=1):

| | s = 1 (L1) | s = 8 | s = 1/8 |
|---|---:|---:|---:|
| Maps, same LR | 7.19 | 7.16 | 7.14 |
| Direct, same LR | 7.11 | 6.20 | 6.84 |
| Direct, LR × s | 7.11 | 7.09 | 7.22 |

- **Training loss (mean over logged steps)** agrees with s=1 for maps and for direct at LR × s (median per-step differences of 1–7%, the same size as the gap between the s=8 and s=1/8 map runs). Direct at the same LR has a clearly higher loss in all 6 cells. Step-1 loss is identical in every arm.
- **Direct at the same LR** equals s=1 direct at LR η/s, as predicted. At s=8 (acts as η/8): math 5.84 vs L1 5.82 at 1e-4; kicad 7.03, between L1's 6.84 (1e-4) and 8.25 (3e-4); nanocoder 5.80 vs L1 5.75–5.80 (3e-5–1e-4). At s=1/8 (acts as 8η), it degrades on math (5.37) and nanocoder (5.64). It does not degrade on kicad (10.59), consistent with KiCad's direct optimum lying above 1e-3 (L1 A3: 10.69 at 3e-3).
- **Cost.** 3.724 GPU-h, including the FP64 `matrix_rank` job.
