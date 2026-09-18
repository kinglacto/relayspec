# NanoCoder dense supervision

Complete. Dense fusion-r56 coverage on the same 18,016 cached NanoCoder rollouts (16,384 cap), independently continuing the same original checkpoint as the sampled 18K comparator for three epochs/6,756 updates. Every response token after the first clean anchor is supervised exactly once per epoch: 5,242,556 labels; 15,727,668 total. Adjacent 15-label blocks, 64-block chunks; unchanged upstream DFlash masks/labels/CE.

Dense: 1.0424× native, 1.0011× sampled (paired 95% interval 0.9952–1.0074×); mean acceptance length 5.2810 versus 5.2693 sampled. All 384 speculative outputs match actual-target AR exactly. No convincing speed improvement; no mixture deployment. All jobs complete.

Report: `experiment_logs/2026-09-09_dflash_nanocoder_dense.md`.

- `setup/`: design, submitted recipes, execution logs and source hashes.
- `validation/`: exact coverage, direct CE, FP32 gradient agreement, long-context chunk sizing and bounded training records.
- `modules/dense/fusion_r56/`: final factor checkpoint and training summary, backed up locally.
- `measurements/`: complete native/sampled/dense per-request tokens, timings and acceptance counters.
- `results/`: verified summary,384-request exact comparison, per-rollout coverage CSV, acceptance survival CSV, raw/derived fixed-prefix probes and resource audit.
- Existing rollouts/features are reused from `dflash_nanocoder_scale_20260909`; dense features and the new merged export persist on node06.

`run.py` is the idempotent staged launcher. `collect.py`, `analyze_probe.py --checkpoint dense`, `compare_probes.py`, `coverage_manifest.py`, `audit_resources.py` and `report.py` reproduce the final derived artifacts. Source links are in `experiments/dflash_lora/src/nanocoder_dense`.
