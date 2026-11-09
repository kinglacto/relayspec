| pair | fit -> cohort | x native (Modal: mapped ckpts x 3 passes / native 3 passes) | per-checkpoint x native (Modal, 3-pass mean) | x native per pass (same container) | tau mapped / native (Modal) | tau mapped / native (Turing E2a) | outputs identical to Turing (mapped / native) | E2a Turing single-pass x native (per ckpt) | runs |
|---|---|---|---|---|---|---|---|---|---|
| T1 Qwen3-8B <- Qwen3-4B | CodeAlpaca -> CodeAlpaca (matched t1) | pending | | | | 4.93 / 5.27 | | 0.963 | 2/12 |
| T1 Qwen3-8B <- Qwen3-4B | CodeAlpaca -> LiveCodeBench (canonical) | pending | | | | 5.30 / 5.63 | | 0.957 | 0/12 |
| T4 Llama3.1-8B <- Qwen3-4B | NuminaMath -> MATH (canonical) | pending | | | | 4.94 / 5.12 | | 0.971 | 0/9 |
| T4 Llama3.1-8B <- Qwen3-4B | NuminaMath -> GSM8K (canonical) | **0.726** PARTIAL | subset43: 0.726 |  | 2.916 / 4.165 | 2.921 / 4.165 | 100.0% / 100.0% | 0.708 (0.709, 0.707) | 2/9 |
| T4 Llama3.1-8B <- Qwen3-4B | CodeAlpaca -> LiveCodeBench (canonical) | pending | | | | 4.20 / 4.21 | | 0.951 | 0/12 |
| T4 Llama3.1-8B <- Qwen3-4B | CodeAlpaca -> CodeAlpaca (matched t2t4 / seedext) | pending | | | | 3.88 / 4.89 | | 0.800 | 0/12 |

| run | block | mean TPS | tau Modal | tau Turing | diff | identical outputs | wall s |
|---|---|---|---|---|---|---|---|
| T1_codealpaca_mapped_20260923_p1 | T1_codealpaca_p1 | 156.10 | 4.9262 | 4.9262 | +0.0000 | 128/128 | 314.4 |
| T1_codealpaca_mapped_20260924_p2 | T1_codealpaca_p2 | 159.08 | 4.9203 | 4.9203 | +0.0000 | 128/128 | 302.8 |
| T4_codealpaca_mapped_20260923_p1 | T4_codealpaca_p1 | INCOMPLETE rc=1 | | | | | 28.9 |
| T4_codealpaca_mapped_20260924_p2 | T4_codealpaca_p2 | INCOMPLETE rc=1 | | | | | 16.6 |
| T4_gsm_mapped_subset43_p0 | T4_gsm_p0 | 91.66 | 2.9164 | 2.9164 | +0.0000 | 128/128 | 309.7 |
| T4_gsm_native_p2 | T4_gsm_p2 | 126.34 | 4.1650 | 4.1650 | +0.0000 | 128/128 | 229.9 |
