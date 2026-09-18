# NanoCoder fusion-only experiment

Complete. See ../../experiment_logs/2026-09-09_dflash_nanocoder.md.

One fusion-r56 CE fit,4096 training prompts,128 evaluation prompts. Standalone1.0194× native speed;256/256 speculative requests match actual adapted-target AR. The strict1.10× threshold was not met, so no mixture benchmark or other experiment is authorized by this run. Await user direction. Do not re-run pipeline.py over completed artifacts.

Dense features and merged export persist at node06:/tmp/yashas.kotre/spec_decode/experiments/dflash_nanocoder_20260909; raw rollouts, measurements and final low-rank factors are also backed up locally.
