# DFlash Qwen3-4B GSM8K baseline configuration

- Run ID: `dflash_qwen3_4b_gsm8k_baseline_20260905`
- Parent: `dflash_qwen3_4b_transformers_preflight_20260905`
- Canonical loop: `dflash==0.1.0`, `benchmark transformers`.
- Dataset: canonical `openai/gsm8k`, `main`, test split, loaded by the upstream
  package and selected with its seeded (`42`) ordering.
- Target/draft: local `Qwen/Qwen3-4B` and
  `z-lab/Qwen3-4B-DFlash-b16`.
- GPU allocation: one L40S. The upstream Transformers loop is single-device
  (`cuda:0`); a second GPU would be unused.
- Parameters: default draft block size 16, greedy decoding (`temperature=0`),
  reasoning disabled, 128 prompts, 256 maximum new tokens.

This is a bounded throughput/acceptance baseline, not an exact paper result:
the upstream package default is 2,048 maximum new tokens and an unbounded
sample count. The smaller cap and fixed 128-prompt subset make this initial
replication auditable within the approved GPU budget.
