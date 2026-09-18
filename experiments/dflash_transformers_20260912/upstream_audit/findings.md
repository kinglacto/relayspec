# Upstream audit

Pinned GitHub HEAD examined: 07ebd93db9f472af339b644bb70221ad8428328a. Current benchmark.py, model.py, cli.py match the downloaded DFlash0.1.0 wheel byte-for-byte. Current local-runtime pins: Torch2.13.0 and Transformers5.15.0; shared environment was Transformers5.16.1. These are current repository pins, not evidence of the original paper's exact package versions.

BF16 target/draft, unforced SDPA, seed0, greedy temperature0/top-p1/top-k0, block16; CLI defaults2048new tokens. Driver warms AR/block16 with64tokens and runs both per prompt. It summarizes decode TPOT and acceptance without asserting token equality. Paper §5.1: Qwen3 nonthinking Transformers, H200, temperatures0/1; no128/128bitwise agreement measurement found.

Reproduction invokes upstream driver directly, changing only offline model loading for active merged target LoRA and mapping our fixed GSM8K messages into its dataset/template interfaces, plus raw-output capture. No bare base target. Two diagnostic prompts per version. No full release based on these small checks.

## Completed replication diagnostic

Upstream driver on sharedTransformers5.16.1:1/2exactmatches. Upstream driver on pinnedTransformers5.15.0 with compatibletokenizers0.22.2:1/2exactmatches. Same active GSM8K targetLoRA and two existing diagnostic prompts, BF16/unforcedSDPA/temperature0/block16; full2048responsecap. Sourcebenchmark/model/cli match wheelbyte-for-byte. Version matching did not fix the observed discrepancy. Jobs32677/32679 completed; earlier32676failed dependency compatibility before generation. Preserve rawoutputs in validation/upstream_driver_*.json. No full128new run launched.

Upstream issue57 discusses greedy divergence in an external MLX implementation; issue159 reports analogous DFlash2/MLX divergence. These are other backends/models, not proof of a Transformers fix or author acknowledgement of our exact case. No token-equality assertion found in current Transformers benchmark, nor bitwiseagreement-rate table in dflash.pdf.

## Unadapted target control

Job32684: unmodified upstream model loader and benchmark driver, local Qwen3-4B base target (no PEFT merge/no target LoRA), native DFlash, BF16/defaultSDPA, Transformers5.15.0/tokenizers0.22.2, same two GSM8K diagnostic prompts.1/2exact matches. Mismatching response: AR321tokens/native422tokens, first difference atzero-based68. Matching response56tokens. Upstream printed decode throughput40.07AR/128.76DFlash tokens/sec; small diagnostic only, not128-prompt performance result. This demonstrates target LoRA is not necessary for the mismatch; it does not by itself identify every root cause. Rawresults: validation/upstream_base_515.json.
