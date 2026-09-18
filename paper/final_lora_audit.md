# Final LoRA paper coverage audit

The compiled `main.pdf` includes the completed, in-scope results from 41 experiment reports. Main text remains nine pages; the historical evidence is in the appendix. Cross-transfer results belong to the separate manuscript.

| Evidence | Included |
|---|---:|
| Matched architecture/objective cells | 42 |
| Transformers supervision-budget cells | 96 |
| Output-matched vLLM size/anchor cells | 24 |
| Corrected MSE50/MSE100 controls | 6 |
| Optimized serving measurements | 52 |
| 8B standalone entries | 10 |
| Five-map live mechanism rows | 76 |
| Historical report tables | 71 |
| Historical table rows, including reused controls | 493 |
| Principal fixed-prefix AUF conditions within those rows | 57 |
| Additional finite-difference conditions in survival table | 12 |

The restored appendix includes rank and seed comparisons, post-training compression, base/adapted-target controls, subtitles and workload transfer, steering/bias/constant/reader interventions, NanoCoder continuation/dense/objective negative results, historical pooled/expert serving and body/joint AUF/decay comparisons. Four further tables cover AUF geometry, finite differences, cross-domain mean cosines and prefix survival. Training contracts and inherited fitting costs remain explicit.

The original 25% stratified paired-feature MSE pilot is labeled separately from the later 50%/100% controls. No 32-position MSE result is reinstated. Historical rank-56 probes are distinct from the newer five-map probes. No speedup is inferred from CE, spectral energy or offline prefix length.

Verification: all historical source table cells preserved; existing sweep checks pass; no unresolved references/citations or overfull boxes; official review style unchanged; PDF visually sampled. `data/history/scope_audit.md` accounts for every experiment log, including prior scope exclusions, stopped work and studies lacking complete results. This is a coverage audit, not an independent rerun of experiments. Known optimized-serving output discrepancies remain disclosed in the manuscript.
