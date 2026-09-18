> **Consolidated results:** [phase2_results.md](../phase2_results.md) contains all completed Phase 2 runs through the 14 September user-requested stop. This earlier table is retained as historical evidence; its AR ratios are descriptive timings, not a full output-equivalence certificate.

# Phase 2 results

Only completed128-prompt results are included. Missing baselines are not zeros. Fit time excludes capture and evaluation. Acceptance is emitted tokens per verification; raw accepted-proposal counts are not supplied by the current upstream stats API.

| Pair/task | Cell | Gain vs native (%) | × AR | Mean TPS | Emitted/verify | Parameters | Fit min | Fit GPU h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T1/chat | ar  | — | 1.000 | 35.088 | 1.000 | — | — | 0.000 |
| T1/code | ar  | — | 1.000 | 37.497 | 1.000 | — | — | 0.000 |
| T1/gsm | ar  | -78.778 | 1.000 | 37.762 | 1.000 | — | — | 0.000 |
| T1/math | ar  | -82.785 | 1.000 | 37.837 | 1.000 | — | — | 0.000 |
| T1/code | T1_fivew_auf_n4096_a32  | — | 0.981 | 36.775 | 1.404 | 52428800 | 4.756 | 0.159 |
| T1/gsm | T1_fivew_auf_n4096_a32  | -58.222 | 1.969 | 74.341 | 2.627 | 52428800 | 4.756 | 0.159 |
| T1/math | T1_fivew_auf_n4096_a32  | -56.626 | 2.519 | 95.330 | 3.453 | 52428800 | 4.756 | 0.159 |
| T1/gsm | T1_fivew_decay7_n4096_a32  | -55.980 | 2.074 | 78.329 | 2.746 | 52428800 | 4.560 | 0.152 |
| T1/math | T1_fivew_decay7_n4096_a32  | -50.976 | 2.848 | 107.749 | 3.760 | 52428800 | 4.560 | 0.152 |
| T1/gsm | native  | 0.000 | 4.712 | 177.941 | 6.479 | — | — | 0.000 |
| T1/math | native  | 0.000 | 5.809 | 219.787 | 8.211 | — | — | 0.000 |
| T3/chat | ar  | — | 1.000 | 64.725 | 1.000 | — | — | 0.000 |
| T3/code | ar  | — | 1.000 | 63.088 | 1.000 | — | — | 0.000 |
| T3/gsm | ar  | — | 1.000 | 64.451 | 1.000 | — | — | 0.000 |
| T3/math | ar  | — | 1.000 | 61.896 | 1.000 | — | — | 0.000 |
| T3/code | T3_ba28_auf_n4096_a32  | — | 0.762 | 48.066 | 1.112 | 1003520 | 4.457 | 0.149 |
| T3/math | T3_ba28_auf_n4096_a32  | — | 0.955 | 59.109 | 1.334 | 1003520 | 4.457 | 0.149 |
| T3/chat | T3_fivew_auf_n4096_a32  | — | 0.835 | 54.055 | 1.258 | 62914560 | 5.140 | 0.171 |
| T3/code | T3_fivew_auf_n4096_a32  | — | 0.939 | 59.270 | 1.466 | 62914560 | 5.140 | 0.171 |
| T3/gsm | T3_fivew_auf_n4096_a32  | — | 1.496 | 96.396 | 2.396 | 62914560 | 5.140 | 0.171 |
| T3/math | T3_fivew_auf_n4096_a32  | — | 1.942 | 120.214 | 2.905 | 62914560 | 5.140 | 0.171 |
| T3/chat | T3_fivew_decay7_n4096_a32  | — | 0.836 | 54.122 | 1.265 | 62914560 | 4.946 | 0.165 |
| T3/code | T3_fivew_decay7_n4096_a32  | — | 1.008 | 63.571 | 1.473 | 62914560 | 4.946 | 0.165 |
| T3/gsm | T3_fivew_decay7_n4096_a32  | — | 1.518 | 97.850 | 2.382 | 62914560 | 4.946 | 0.165 |
| T3/math | T3_fivew_decay7_n4096_a32  | — | 1.868 | 115.640 | 2.899 | 62914560 | 4.946 | 0.165 |
| T3/code | T3_fusion_auf_n4096_a32  | — | 0.758 | 47.845 | 1.096 | 62914560 | 4.646 | 0.155 |
| T3/math | T3_fusion_auf_n4096_a32  | — | 0.927 | 57.369 | 1.318 | 62914560 | 4.646 | 0.155 |
| T3/code | T3_fusion_decay7_n4096_a32  | — | 0.738 | 46.579 | 1.082 | 62914560 | 4.593 | 0.153 |
| T3/math | T3_fusion_decay7_n4096_a32  | — | 0.890 | 55.116 | 1.232 | 62914560 | 4.593 | 0.153 |
| T3/gsm | initial  | — | 0.641 | 41.344 | 1.009 | — | — | 0.000 |
| T3/math | initial  | — | 0.684 | 42.319 | 1.008 | — | — | 0.000 |

## Training and execution

Rectangular five-W, direct fusion, BA replacement and joint interfaces retain a frozen source draft body. Body128 is native-body-only adaptation with frozen fusion. All fit recipes and per-request confidence intervals are saved in the linked JSON table. MSE is normalized per-layer plus post-RMSNorm context reconstruction; AUF and gamma7 decay use the pinned objectives described in phase2.md. Models/features are pinned by each pair contract. Single-request evaluations use Transformers BF16 SDPA, greedy/non-thinking and the actual target verifier,128 prompts per task at cap2048.

### T1

Source `Qwen/Qwen3-4B` → target `Qwen/Qwen3-8B`; source revision `1cfa9a7208912126459214e8b04321603b3df60c`, target revision `b968826d9c46dd6066d109eabc6255188de91218`. Target layers `[1, 9, 17, 25, 33]`; contract SHA256 `d24623bd34f9815f5a0d262ffbe8ab02e7f993fdb1899f5f5be173af847b6775`.

### T3

Source `unsloth/Llama-3.1-8B-Instruct` → target `unsloth/Llama-3.2-3B-Instruct`; source revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5`, target revision `006f5dcd1393c3add266de40994ba96225e9689d`. Target layers `[1, 7, 13, 19, 25]`; contract SHA256 `33d71b1b9708c590ab8f3f49552efb11f1981a25bbe617edb1b76d600658b344`.

Full formulae and implementation: [Phase 2](../phase2.md), [code](../experiments/dflash_phase2_20260913/README.md), [metrics](../experiments/dflash_phase2_20260913/results/table.json). Preparation time is recorded separately in cache summaries and must be included in total adaptation cost; fit time alone is not end-to-end cost.
