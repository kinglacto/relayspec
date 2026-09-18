# NanoCoder diagnosis and continued-training scaling

Complete. Best predeclared fit: 18,016 CodeAlpaca examples, 16,384 response cap, three additional epochs from the initial fusion-r56 checkpoint. 1.0431× native DFlash speed, mean acceptance length 5.2693 versus 5.0415. All 640 speculative requests match the actual NanoCoder target AR outputs exactly.

- Diagnosis: `experiment_logs/2026-09-09_dflash_nanocoder_diagnosis.md`.
- Scaling: `experiment_logs/2026-09-09_dflash_nanocoder_scaling.md`.
- `setup/`: pinned inputs, immutable submitted recipes, execution logs and source hashes.
- `validation/`: bounded upstream-contract checks, manual audits and complete cache checks.
- `rollouts/expanded/`: local backup of 18,016 target-generated responses.
- `modules/{control,long,scale}/fusion_r56/`: final trained factors and fit summaries.
- `measurements/`: five complete 128-request timing/token/acceptance records.
- `results/`: verified summary, pairwise intervals, raw probes, diagnostic analyses, resource audit and plots.
- Dense features and merged exports remain in the matching project directory on node06.

`collect.py`, `analyze_probe.py`, `audit_resources.py`, `report.py` and `plot_results.py` reproduce the final derived results. `pipeline.py` records the staged collection, fitting and evaluation sequence and reuses recorded completed jobs. No mixture deployment: best result remains below the 1.10× gate. Original study/checkpoint remain preserved.
