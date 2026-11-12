Thank you for the thorough review and for recognising RelaySpec's practical adaptation interface and the breadth of its empirical study. Our main finding, summarized in the general response, is that a linear transformation of features is enough to reuse a frozen drafter across model sizes, families and fine-tunes.

## **Weakness 1 and Question 1**

- We thank the reviewer for suggesting a separately tuned comparison at a matched budget, which strengthens our main finding **that a linear transformation of the features is enough to reuse a frozen drafter:** the maps and a direct update of the fusion are two equivalent parameterizations, so either can carry it.

- **Why the two forms are the same:** each fusion block reads its stream through one matrix, $F_iW_i$ for the maps or $F_i + D_i$ for the direct update, both of the same size and with the same number of trained parameters. When $F_i$ is invertible, every direct update has a matching map and every map has a matching direct update:

$$F_i + D_i = F_iW_i \qquad\iff\qquad W_i = I + F_i^{-1}D_i \qquad\iff\qquad D_i = F_i(W_i - I)$$

- **Every fusion block of the DFlash and EAGLE-3 drafters was empirically measured to have full rank, i.e. they were invertible; so the equivalence holds for all of them.** They differ only in parameterization and we have added the direct update to the paper as an equivalent parameterization of RelaySpec (Sections 3.1, 4.8 and Appendix J).

**Table A (new).** Rank and conditioning of the fusion blocks $F_i$ of our DFlash and EAGLE-3 drafters (computed in double precision; Table 35 in Appendix J):

| Drafter | Fusion blocks | Size of each block | Rank of each block | Condition number $\kappa(F_i)$ |
|---|---:|---:|---:|---:|
| Qwen3-4B DFlash | 5 | 2,560 × 2,560 | 2,560 (full) | $3.6{\times}10^{4}$ to $1.2{\times}10^{6}$ |
| Qwen3-8B DFlash | 5 | 4,096 × 4,096 | 4,096 (full) | $2.2{\times}10^{5}$ to $1.6{\times}10^{6}$ |
| Llama3.1-8B DFlash | 5 | 4,096 × 4,096 | 4,096 (full) | $1.8{\times}10^{4}$ to $8.7{\times}10^{5}$ |
| Qwen3-4B EAGLE-3 | 3 | 2,560 × 2,560 | 2,560 (full) | $3.2{\times}10^{4}$ to $1.3{\times}10^{5}$ |

- **When both have their learning rates tuned on a held-out set, with a log-space learning rate sweep, they match (HM 1.440 vs 1.443) (Table B):** As you suggested, the gap was an optimization effect of the shared learning rate, not a difference between the two forms. We have replaced the single learning rate comparison in the paper with this tuned comparison (Section 4.8, Table 8).

**Table B (new).** Speedup over the unadapted drafter, each form with its own learning rate (mean of two fits).

| Parameterization | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|
| Maps $F_iW_i$ | 1.386 | 2.191 | 1.105 | 1.440 |
| Direct update $F_i + D_i$ | 1.326 | 2.341 | 1.113 | 1.443 |

- **This equivalence does not lessen our contribution:** our claim is that a linear transformation of the features is enough, and the maps and the direct update are mathematically equivalent ways to apply one. Neither form has a significant advantage over the other, as the tuned comparison shows.
- **Sensitivity to the learning rate (Table C):** each form has its own best learning rate, $10^{-4}$ for the maps and $10^{-3}$ for the direct update, and at its own best the two reach the same acceptance length (7.06 vs 7.09). We have added this sweep to Appendix J (Table 36).

**Table C (new).** Learning rate sweep on the Qwen3-4B DFlash drafter: acceptance length (mean over three targets) at each learning rate.

| Method | $3\times10^{-5}$ | $10^{-4}$ | $3\times10^{-4}$ | $10^{-3}$ | $3\times10^{-3}$ |
|---|---:|---:|---:|---:|---:|
| Maps | 6.64 | **7.06** | 6.99 | 6.44 | 6.14 |
| Direct update | 5.78 | 6.14 | 6.62 | **7.09** | 7.04 |

---

## **Weakness 2**

- We are grateful to the reviewer for pointing this out, which led to an independent evaluation showing that **RelaySpec's transfer gains hold on untouched prompts in all three directions, with the recipe fixed in advance:** on five new cohorts of 128 prompts (MATH, GSM8K, LiveCodeBench, CodeAlpaca and Chat), never used for any design choice, the paper's checkpoints match within 0.02 or exceed their original-prompt throughput in every cell but one (Table D). All evaluations use greedy decoding, and every paper value is from the temperature 0 rows of Tables 3.

**Table D (new).** Throughput relative to the native drafter on the fresh cohorts and on the original prompts.

| Pair | Fit → evaluation set | Fresh prompts | Original prompts (paper, Tables 3) | Fresh − original |
|---|---:|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | CodeAlpaca → CodeAlpaca | 0.947 | 0.936 | +0.011 |
| | CodeAlpaca → LiveCodeBench | 0.956 | 0.964 | −0.008 |
| | Chat → Chat | 1.006 | 0.993 | +0.013 |
| Llama3.1-8B ← Qwen3-4B | NuminaMath → MATH | 0.964 | 0.946 | +0.018 |
| | NuminaMath → GSM8K | 0.700 | 0.710 | −0.010 |
| | CodeAlpaca → LiveCodeBench | 0.941 | 0.950 | −0.009 |
| | CodeAlpaca → CodeAlpaca | 0.793 | 0.761 | +0.032 |
| | Chat → Chat | 0.606 | 0.665 | −0.059 |

- **The one exception, Llama chat, comes from the prompt source:** the chat fits' own source (UltraFeedback's ShareGPT subset) has no unused prompts left, so the fresh chat cohort comes from UltraFeedback's UltraChat subset. The native Llama3.1-8B drafter was trained on UltraChat and keeps its acceptance length there, while the mapped drafter's drops.

- **The reverse direction also holds (Table E):** the paper's checkpoints for Qwen3-4B ← Qwen3-8B were not retained, so we refitted it with the exact paper recipe. Acceptance length does not depend on timing, so it confirms that the retrained fit matches the paper's fit (4.92 vs 4.92, 5.49 vs 5.50). All fresh results except Llama chat match the original prompts within 0.02 or exceed them.

**Table E (new).** Qwen3-4B ← Qwen3-8B, refitted with the paper's recipe: throughput relative to the native drafter, and acceptance length ($\tau$) on the original prompts.

| Fit → evaluation set | Fresh prompts | Original prompts (retrained fit) | $\tau$, original (paper) | $\tau$, original (retrained fit) | Fresh − original |
|---|---:|---:|---:|---:|---:|
| CodeAlpaca → CodeAlpaca | 0.929 | 0.946 | 4.92 | 4.92 | −0.017 |
| CodeAlpaca → LiveCodeBench | 0.912 | 0.891 | 5.50 | 5.49 | +0.021 |

- **One fit on mixed math, code and chat data removes most of the dependence on the fitting domain:** a mixed fit has the same size and number of updates as a per-workload fit, with a third of the data from each domain. All mixed fits use the mixed fitting data of Appendix B.1 (as for Table 5). Evaluated on the original Tables 3/4 prompts (Tables F and G), it comes close to the in-domain fit on every workload without knowing the workload in advance even though each domain gets only a third of the in-domain fit's data (a control that matches compute and training time). On all 480 Spec-Bench prompts, one mixed fit per pair stays close to the native drafter (Table H).

**Table F (new).** Qwen3-4B ← Qwen3-8B, original prompts of Tables 3/4: throughput relative to the native drafter, in-domain fits against one mixed fit. Bold: better of the two.

| Workload | In-domain fit (paper Table 3) | Mixed fit | Mixed − in-domain |
|---|---:|---:|---:|
| MATH | **0.965** (NuminaMath) | 0.929 | −0.036 |
| GSM8K | **0.960** (NuminaMath) | 0.940 | −0.020 |
| LiveCodeBench | **0.882** (CodeAlpaca) | 0.868 | −0.014 |
| CodeAlpaca | 0.905 (CodeAlpaca) | **0.911** | +0.006 |
| Chat | 0.903 (UltraFeedback) | **0.913** | +0.010 |
| Mean | 0.923 | 0.912 | −0.011 |

**Table G (new).** Llama3.1-8B ← Qwen3-4B, original prompts of Tables 3/4: throughput relative to the native drafter, in-domain fits against one mixed fit. Bold: better of the two.

| Workload | In-domain fit (paper Table 3) | Mixed fit | Mixed − in-domain |
|---|---:|---:|---:|
| MATH | **0.946** (NuminaMath) | 0.919 | −0.027 |
| GSM8K | **0.710** (NuminaMath) | 0.709 | −0.001 |
| LiveCodeBench | 0.950 (CodeAlpaca) | **0.960** | +0.010 |
| CodeAlpaca | 0.761 (CodeAlpaca) | **0.767** | +0.006 |
| Chat | **0.665** (UltraFeedback) | 0.652 | −0.013 |
| Mean | 0.806 | 0.801 | −0.005 |

**Table H (new).** One mixed fit per pair on all 480 Spec-Bench prompts (Table 5 protocol): throughput relative to the native drafter.

| Pair | Mixed fit |
|---|---:|
| Qwen3-8B ← Qwen3-4B | 0.994 |
| Qwen3-4B ← Qwen3-8B | 0.946 |
| Llama3.1-8B ← Qwen3-4B | 0.705 |

We have added these fresh-prompt results to Appendix A.2 (Table 9) and the mixed fits to Appendix C.3 (Tables 15 and 16).

---

## **Question 2**

- **Yes, the gains hold on untouched cohorts for code and for the reverse and cross-family directions, with the recipe fixed in advance (Weakness 2, Tables D and E):** since these prompts were never seen by any design choice, the results do not depend on the prompts used during development.

- **Only one pair's recipe used the Tables 3 and 4 prompts (Table I):** every other pair reused that recipe with no new selection and all results but one (Llama chat, explained in Weakness 2) hold on the fresh cohorts.

**Table I.** Which design choices previously used the Tables 3 and 4 prompts.

| Cross-model transfer | On which prompts | Tables 3–4 prompts previously used? | Holds on a fresh cohort? (new) |
|---|---:|---:|---:|
| Map architecture | 128 held-out NuminaMath problems from an initial math-transfer experiment | No | Yes |
| Qwen3-8B ← Qwen3-4B: 4,096, 8,192 or 16,384 training examples, 25%, 50% or 100% position coverage, loss function, identity vs Xavier initialization | Tables 3–4 prompts | Yes | Yes |
| Every other pair uses the above recipe | None | No | Yes |

We have added this list to Appendix A.2.

We hope these answers address your concerns. We are happy to clarify anything further.
