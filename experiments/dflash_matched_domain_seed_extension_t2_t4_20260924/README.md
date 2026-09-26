# T2/T4 matched-domain seed extension

This package extends the released same-domain T2/T4 experiment from fitting
subset `20260922` to the already released `20260923` and `20260924` subsets.
It preserves the canonical five-map MSE recipe and fixed 128-prompt heldout
sets.

Only rows outside the original subset are regenerated.  The released subset
union contains 1,622 new CodeAlpaca rows and 2,896 new Chat rows.  Every new
target/pair therefore gets its own vLLM rollout and paired Transformers feature
capture; original-subset features are reused only for the identical target,
source and saved trajectory.

Full fits are eight cells: T2/T4 x CodeAlpaca/Chat x subset seeds
20260923/20260924.  Each uses 16,384 examples, deterministic 25% prompt and
response coverage, three epochs, 6,144 updates, two GPUs, AdamW at peak LR
1e-3, and independent Xavier initialization with optimizer seed 42.

The release sequence is preflight generation/capture, machine and manual
audit, full union collection, manifest integrity audit, bounded fit, bounded
fit audit/manual release, then full fitting.  Evaluation is intentionally not
part of this launch.
