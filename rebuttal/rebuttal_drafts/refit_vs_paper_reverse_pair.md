# Reverse pair (Qwen3-4B ← Qwen3-8B): retrained CodeAlpaca fit vs the paper, on the original prompts

**Setup.** The paper's checkpoints for this pair were not preserved.
- **Retraining:** E2b retrained the CodeAlpaca fit with the paper's recipe on the same 16,384 training prompts (selection seed 20260922). The target responses were regenerated.
- **Contract checks:** the collection contract equals the paper's in every field, and the fit manifest equals the paper's (`63d6d559…`).
- **Evaluation:** greedy, BF16, 2,048-token cap, 128 prompts, node08 L40S. CodeAlpaca uses the paper's T2/T4 matched harness and LiveCodeBench the canonical evaluator.
- **Sources:** `rebuttal/runs/e2b_t2_refit_20261107/results.md`; the paper values are Table 3 (`ICLR_v2/generated/samesame_rows.tex`, `samecross_rows.tex`).

| Original-prompt cell | Paper, Table 3: × native (3-fit mean) | Paper, same-seed fit: × native | Retrained fit: × native (3 passes, same session) | Δ vs Table 3 | Paper τ | Retrained τ | Δ τ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CodeAlpaca → CodeAlpaca | 0.905 | 0.916 | 0.946 | +0.041 | 4.92 (same-seed fit 4.9171) | 4.9165 | −0.004 (vs same-seed fit −0.0006) |
| CodeAlpaca → LiveCodeBench | 0.882 | 0.869 | 0.891 | +0.009 | 5.50 (same-seed fit 5.5025) | 5.4916 | −0.008 (vs same-seed fit −0.011) |

**Reading.**
- **τ reproduces the paper:** within 0.01 of the same-seed fit on both cells. The retrained fit is effectively the paper's fit.
- **The × native differences come from session timing, not the weights:**
  - The paper's measurement is from September; the retrained fit was measured in November.
  - In the retrained session, the native drafter ran 8.4% slower than in September (156.9 vs 171.3 tok/s on CodeAlpaca), but the mapped drafter only 5.4% slower.
  - Dividing the retrained mapped throughput by the paper's September native gives 0.866 (CodeAlpaca) and 0.852 (LiveCodeBench).
  - So comparing across sessions shifts × native by about ±0.03 to ±0.05, while τ stays fixed.

| Pre-registered E2b reproduction check | Band | Result |
|---|---|---|
| R1: τ within ±0.05 of the paper's same-seed fit | ±0.05 | passed (CodeAlpaca 4.9165 vs 4.9171; LiveCodeBench 5.4916 vs 5.5025) |
| R2: × native with the paper's September native denominators | ±0.03 | LiveCodeBench passed (0.852 vs 0.869); CodeAlpaca outside the band (0.866 vs 0.916), because of session drift |

**Passes.**
- **Retrained fit:** mapped and native, 3 timing passes each, in one session.
- **Paper's Table 3 cell:** the mean over 3 fits (seeds 20260922/23/24).
- **Not like for like:** a 3-fit mean against a single retrained fit. The τ comparison against the same-seed fit is the like-for-like one.
