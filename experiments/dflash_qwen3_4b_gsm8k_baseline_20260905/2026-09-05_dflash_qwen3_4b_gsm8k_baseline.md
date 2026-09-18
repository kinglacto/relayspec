# DFlash Qwen3-4B GSM8K baseline

Date: 2026-09-05

## Method

This run used the canonical `dflash==0.1.0` Transformers benchmark loop with
the local `Qwen/Qwen3-4B` target and `z-lab/Qwen3-4B-DFlash-b16` draft. The
upstream loop runs both baseline (`block_size=1`) and DFlash (`block_size=16`)
for each prompt, then reports throughput and verified-token acceptance metrics.

The canonical GSM8K `main` test split was cached in node12 scratch. Upstream
seeded selection (`42`) selected 128 prompts. Decoding was greedy with thinking
disabled and capped at 256 new tokens. This is a bounded throughput/acceptance
baseline, not an exact paper configuration: the upstream package defaults to
2,048 new tokens and an unbounded sample count.

## Results

| Metric | Result |
| --- | ---: |
| Prompts | 128 |
| Baseline throughput | 37.92 tok/s |
| DFlash throughput | 166.84 tok/s |
| Decoding speedup | 4.40× |
| Mean acceptance length | 6.09 / 16 |

Acceptance-length distribution for 0–16 accepted tokens:
`[0.0%, 13.6%, 15.3%, 12.8%, 9.0%, 8.5%, 7.1%, 5.1%, 4.6%, 3.7%, 3.0%, 2.8%, 2.2%, 2.2%, 1.7%, 1.4%, 6.9%]`.

## Validation scope

The preceding two-prompt run validated the same benchmark metric/acceptance
paths (2.24× speedup, mean acceptance 2.92). The upstream benchmark reports
aggregate performance metrics only; it does not retain generated completions
or run a GSM8K answer verifier. Therefore this baseline establishes decoding
throughput and DFlash acceptance behavior, not task accuracy.

## Provenance

- Slurm job: `27420` (`COMPLETED`; 1,005 seconds; 1 L40S GPU).
- Immutable scratch configuration:
  `/tmp/yashas.kotre/spec_decode/experiments/dflash_qwen3_4b_gsm8k_baseline_20260905/{run.sh,config.md}`
- Script SHA-256:
  `a9e7aebc1bcf4588555eec1d0f3613420893ade03ac7694402b8fb2a8d4fadaf`.
- Configuration SHA-256:
  `7a5a2c31e3253be4b96b06230f5b64b48b403afebfe399ce7c0573e74c147cd1`.
- GPU accounting: 17 charged GPU-minutes (0.283333 GPU-hours).
- Disposition: scratch-only; no model, dataset, code, or run artifact was
  preserved to home.
