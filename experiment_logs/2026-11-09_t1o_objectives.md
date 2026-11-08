# 2026-11-08/09: T1o, objectives on cross-model transfer (E10 loss-only, E6 Eq. 5 ablation, E5 hybrid)

Package: `rebuttal/runs/t1_objectives_20261107/` (README: pre-registration + amendments). Reviewer items: 24zd Q2 (E10),
1TGT W2 (E6), 1TGT W1 (E5). All stages are gated and released, and `verify_contracts --stage eval` reports CONTRACTS
IDENTICAL. GSM8K evaluations ran on node09 as one block (amendment). E7 and L10 were dropped by the user.

**E10, loss only.** Qwen3-8B ← Qwen3-4B; 8,192 trajectories; Xavier init; 3,072 updates. HM ×native:

| Loss | 1e-4 | 1e-3 |
|---|---:|---:|
| MSE25 (Eq. 5) | 0.785 | 0.912 |
| MSE32 (same 32 positions as AUF/CE) | see results | 0.866 |
| Decaying CE | 0.615 | 0.725 |
| AUF | 0.599 | 0.710 |

**E6, Eq. 5 ablation, canonical recipe.** HM ×native, τ in parentheses.

| Pair | Both terms | Fused only | Per-stream only |
|---|---:|---:|---:|
| T1 | 0.924 (5.11) | 0.917 (5.06) | 0.913 (5.06) |
| T4 (on E3 mixed data) | ≈0.79 (3.65) | **0.814 (3.75)** | 0.756 (3.47) |

Fused-only gives the smoothest optimization: 0.4% of updates clipped, vs 28% with both terms. But its per-stream error is
19.3, vs 0.08 with both.

**E5, hybrid at LR 1e-3.** λ = 0.1 was dev-selected.
- Reconstruction + 0.1·AUF: HM 0.920 (MATH 1.015, GSM8K 1.041, code 0.811, chat 0.854).
- Reconstruction only: 0.912. AUF only: 0.710. λ = 1: 0.767.

**Reproduction.** `e6_both` reproduces the paper's canonical T1 fit: first and last loss bit-identical.
The τ-based comparisons are deterministic; ×native uses same-campaign native passes.
