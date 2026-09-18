# EAGLE-3 target-LoRA baseline

Published EAGLE-3 checkpoints are evaluated without new fitting; target is always Qwen3 plus its selected target LoRA. Use the pinned upstream EAGLE revision `cb7e084…` under `dflash_ready_20260913/upstream/EAGLE` with the documented Qwen3 head-dimension compatibility patch in `compat/EAGLE`. A separate environment uses Transformers4.53.3,PEFT0.15.2 and the shared Torch build. Patch/config provenance and complete commands are in ready setup/validation records.

Standalone greedy/nonthinking generation:BF16, one L40S,128 prompts/domain,tree60/depth7/top-k10. Persistent KV buffers are warmed before measurement. AR uses the same EAGLE model wrapper/runtime without speculative proposals; this companion avoids crediting runtime differences as speculative acceleration. The DFlash standalone backend has a different upstream Transformers environment and should not be described as an identical-runtime algorithm-only comparison. Caps are2,048 for math/code and8,192 for4B KiCad.

Primary TPS is the mean of generated tokens divided by per-request elapsed seconds; acceptance is total committed new tokens divided by verification steps, as returned by upstream. Model loading/warmup is excluded. Token-agreement/length-validity checks were waived; no bitwise-equivalence claim is inferred. No EAGLE-specific fine-tuning:additional trainable parameters and training time are zero.

| Target | Domain | AR TPS | EAGLE TPS | EAGLE × companion AR | Acceptance | Additional fit min | Additional trained params |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4b | math | 31.49 | 71.19 | 2.260 | 3.347 | 0 | 0 |
| qwen4b | kicad | 30.37 | 73.82 | 2.431 | 3.794 | 0 | 0 |
| qwen4b | nanocoder | 31.80 | 81.77 | 2.572 | 3.852 | 0 | 0 |
| qwen8b | math | 31.19 | 76.25 | 2.445 | 3.728 | 0 | 0 |
| qwen8b | codealpaca | 30.32 | 76.21 | 2.514 | 4.051 | 0 | 0 |

The live multi-LoRA vLLM baseline uses3 speculative tokens, not the Transformers tree60; DFlash uses15 speculative tokens. It shares one target backbone and one draft backbone and uses the same frozen route assignments and workload as the other serving methods. Client counts1/4/8/16/32 and12-client learned routing are recorded in `mixture.md`, including mean and aggregate TPS,latency,TTFT/TPOT,acceptance and memory. This is a disclosed configuration difference, not a proposal-budget-matched comparison. A100 and Spark evaluations are deferred.
