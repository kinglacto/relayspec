# Phase 2 final result-coverage audit

- All 52 optimized serving cells contain 128 distinct requests, cap 2,048, complete and timing-valid status, zero observed JIT, L40S hardware, and the 32,768-token scheduler budget. Each transfer has one consistent saved fingerprint.
- Aggregate throughput, acceptance, latency summaries and memory accounting are derived from saved rows/counters. Native/mapped input IDs match; output equality counts are disclosed, not assumed.
- The paper and root results Markdown use the same `data/optimized_serving.json` numerical source. Native-relative ratios exist for T1/T2/T4; T3 rates are explicitly tokens/s.
- Table 1 includes complete saved T1/T3 standalone AR values. Partial T2 AR observations have their own appendix inventory; T4 AR and T3 native baselines are unavailable, not fabricated.
- All 32 scaling workload observations, architecture performance and fit-cost tables, final and earlier complete warm refinements, 15 numerical probe tables, earlier complete fit/evaluation inventories, and shared collection costs are included.
- Complete older serving profiles and six LoRA coverage controls are retained separately in the appendix with their different settings. Approved independent Appendix J remains separate. Excluded short-context collaborator campaigns, user-rejected sparse MSE and incomplete cohorts are not promoted into final performance tables.
- `result_coverage.json` records the disposition of every original source-table block. `build_checks.json` records compilation, source-hash, numerical and table-presence checks.

The checks establish reporting coverage and calculation consistency, not a guarantee of scientific acceptance. One-seed uncertainty, repeated cohort inspection and provenance limitations remain explicitly disclosed.
