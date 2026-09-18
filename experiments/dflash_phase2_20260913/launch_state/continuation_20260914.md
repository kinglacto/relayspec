# Pruned-sweep continuation audit — 14 September 2026

The active objective is to finish the pruned sweep, choose a common training recipe, and proceed through the remaining phases. Recipe selection is not complete.

## Verified live state

At approximately 01:37 IST, Slurm allocations **33960 (node08)** and **33961 (node09)** were RUNNING, with four GPUs each and an end time of 08:32 IST. The T1 sweep coordinator was live as login-node PID **2221434**. Slurm showed one two-GPU training step and six one-GPU evaluation steps. Do not launch a second coordinator or restart these stages based on older log cancellation messages.

The authoritative current manifest is `t1_sweep/manifest.json`: nine five-W fits, AUF/MSE/decay7 × 4096/8192/16384 examples, 32 anchors, three epochs, four 128-prompt tasks. All three loss readiness files exist remotely. Five fits and 12 of 36 task evaluations were complete in this snapshot. AUF8192 was at step 2770/3072. Decay fits were waiting for capacity, not failed.

The local collector retrieved 190 scientific files. `report_all.py` and `t1_sweep/report.py` regenerated the completed-results tables. Incomplete evaluation rows were excluded.

## Collection issue to resolve after the live evaluation finishes

`T1_priority_mse_n16384_e3_lr1e3_chat_part0.json` has an interrupted node08 snapshot with 26 rows and an active node09 snapshot with 117 rows at collection time. Their fingerprints match, but their rows are not an append-only continuation. The collector correctly preserved both rather than silently replacing them. Both snapshots were incomplete.

After checking the corresponding queue completion receipt and final node09 artifact (128 unique expected IDs, matching fingerprint), preserve the old partial artifact separately and promote the completed authoritative result locally. Do not merge timings from the two independent partial runs or count this cell as complete yet.

## Next actions

Update at approximately 01:41 IST: AUF8192 completed, so six of nine fits and 14 of 36 workload evaluations are done. Slurm confirmed eight live evaluation steps after that completion. The three decay fits remain unlaunched, waiting for the coordinator's available two-GPU slots.

The interrupted 16k-MSE chat result was resolved: node09 completed all 128 unique requests with the matching fingerprint and a queue completion receipt. The original 26-row snapshot is preserved in `results/interrupted_snapshots/`; its timings were not merged into the complete run. The local report includes that completed cell. The sweep report now includes pooled emitted/verification values explicitly and reads completed fit times without requiring a finished evaluation.

Downstream cache summaries currently declare T1 complete at **16384 examples** on node08, T2 complete at **4096** on node08, and T3 complete at **4096** on node09. Thus selecting an 8192/16384-example common recipe would require resolving additional unique T2/T3 data; do not silently repeat the existing 4096 and label it a larger unique-example cohort. The T4 manifest has a different schema and was not assessed by this simple summary check.

1. Continue monitoring the existing coordinator and Slurm steps; let the nine-cell sweep finish.
2. Collect final outputs and reconcile the interrupted-chat conflict above using actual completion evidence.
3. Select the common example/anchor/three-epoch recipe from all four workloads and fitting cost, retaining separate MSE/AUF/decay comparisons. These workloads inform selection and are not untouched confirmation.
4. Reconcile the remaining-phase manifest with that selection before resuming the broader coordinator. The older `launch_state/scope.json` still contains one-epoch recipes and superseded scaling cells, including 12288 examples. Blindly restarting it would execute the wrong scope.
5. Keep component-specific upstream/readiness gates, current backend policy, budget, and eight-GPU aggregate allocation limit. Do not infer all-phase completion from the sweep completing.
