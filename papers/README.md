# Papers and complete evidence reports

| Phase | PDF | Results and experimental contracts | Mechanistic analysis and probe measurements |
| --- | --- | --- | --- |
| Phase 1 — LoRA | [phase1.pdf](phase1.pdf) | [phase1_results.md](../phase1_results.md) | [phase1_probe.md](../phase1_probe.md) |
| Phase 2 — cross-model transfer | [phase2.pdf](phase2.pdf) | [phase2_results.md](../phase2_results.md) | [phase2_probe.md](../phase2_probe.md) |

The reports preserve completed measurements, negative findings, recipe differences, missing metrics and limits. Pending jobs are not completed results. Historical controls are not independent repetitions, and offline geometry/CE is not live speedup. Explicitly excluded studies stay excluded from Phase 1.

Phase 1 is compiled internally from `paper/main.tex`; its public PDF is `phase1.pdf`. Builds keep that public artifact current. The [Markdown coverage manifest](markdown_coverage.json) records source hashes and numerical coverage checks.

## Completed additions, 19 September 2026

Both PDFs include the completed small-data extension (20 fits, 35 evaluation cohorts). Phase 1 additionally includes three EAGLE AUF fits/evaluations, the 2,048/8,192 cap comparisons, full-cohort KiCad BF16/FP32 comparisons and publisher ERC scoring. Detailed additions are [Phase 1](../phase1_recent_results.md) and [Phase 2](../phase2_recent_results.md); input hashes are in [recent_results_sources.json](recent_results_sources.json). Earlier MLP, serving, AR and mechanism sections remain included. Deliberately stopped/partial probes remain in `incomplete.md`, outside completed benchmark tables.
