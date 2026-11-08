# E2b results — reverse same-family transfer (Qwen3-4B ← Qwen3-8B), refit with the frozen recipe (completed 2026-11-07)

Answers UbxB Q2 ("at least one additional transfer direction, with the fitting recipe fixed in advance") and 24zd Q3
("fresh-prompt evaluation for the reverse same-family transfer"). Pre-registration and gates: README.md.

**Refit.** The paper's T2 CodeAlpaca matched-domain fit (selection seed 20260922, 16,384 examples) re-run through the paper's
unchanged pipeline. G1: collection contract `61575f88…` identical to the paper's in every field. G2: fit manifest identical to
the paper's (`63d6d559…`); fit contract reproduces the canonical formula. Rollouts regenerated with vLLM (1,439,269 selected
positions vs the paper's 1,447,062; first logged loss 5.328 vs 5.288). G3: 8 bounded evaluation preflights passed; contracts
identical to the paper's except prompt file, checkpoint and timing pass. GPU use: collection 1.57 + fit/eval 3.09 GPU-h.

**Evaluation** (node08 L40S, same session, mapped and native 3 timing passes each; CodeAlpaca on the original T2/T4 matched
harness, LiveCodeBench on the canonical evaluator; greedy BF16, 2,048 cap, 128 prompts):

| Cohort | Refit x native | tau mapped / native | Paper (3-fit mean / seed-20260922 fit) |
|---|---|---|---|
| **Fresh CodeAlpaca** (E2a cohort) | **0.929** | 4.736 / 5.155 | — |
| **Fresh LiveCodeBench** (E2a cohort) | **0.912** | 5.593 / 6.442 | — |
| Original CodeAlpaca | 0.946 | 4.916 / 5.410 | 0.905 / 0.916 |
| Original LiveCodeBench | 0.891 | 5.492 / 6.262 | 0.882 / 0.869 |

All 128/128 greedy outputs of the mapped drafter equal the native drafter's in every cell (informational).

**Reproduction check (pre-registered bands R1/R2).** R1 (tau within ±0.05 of the paper's seed-20260922 fit): passed for both
cells (CodeAlpaca 4.9165 vs 4.9171; LiveCodeBench 5.4916 vs 5.5025). R2 (x native computed with the paper's own September
native denominators within ±0.03): LiveCodeBench passed (0.852 vs 0.869); CodeAlpaca failed (0.866 vs 0.916). The failure is
absolute-throughput drift between sessions: today's same-node native is 8.4% slower than the paper's September native
(156.9 vs 171.3 tok/s on CodeAlpaca) and the mapped drafter 5.4% slower, so the cross-session ratio drops while the
same-session ratio (the paper's metric) is 0.946. **Verdict (as pre-registered): "tau reproduced, throughput outside band".**

**Reading.** On prompts never used anywhere in the project, the reverse transfer reaches 0.93 (CodeAlpaca) and 0.91
(LiveCodeBench) of native throughput, in line with the same refit on the original prompts (0.95, 0.89) and with the paper's
T2 cells (0.905, 0.882).
