# Computer-science target: requested standalone and MoE study

The preceding `dflash_moe_deployment_20260909` study is complete: all 2,560
measured speculative requests matched their active target's autoregressive
tokens and finish reasons; final checkpoints and results are backed up.

Requested target: `Irfanuruchi/Qwen3-4B-Computer-Science-AWQ`, pinned revision
`613137616b91b93523bfea3ce03e962952e78f69`. Despite the name, its actual loader
format is compressed-tensors packed asymmetric INT4, group size 128, with
BF16 activations and an unquantized output head. This is a complete model,
not a PEFT adapter. The author publishes a merged BF16 parent at
`Irfanuruchi/Qwen3-4B-Computer-Science`, revision
`8810e7da19a3b06fb9afe726e0ce634643bd3db7`; neither repository includes the
original LoRA weights. The author reports LoRA SFT on 60,989 examples from
smoltalk/smol-magpie-ultra and DeepCoder-Preview-Dataset/primeintellect, with
512 evaluation examples. Exact split indices and training recipe are not
published in the inspected model cards. These are publisher claims, not
independently reproduced target quality results.

Standalone comparison must use this actual quantized target for AR, native
DFlash, and fitted fusion adaptation. It must first establish loader support,
feature-boundary compatibility, nonthinking prompt behavior, and exact token
and stop-reason agreement. Quantization is an additional experimental factor;
results cannot be attributed solely to domain adaptation.

Replacing Rust in the shared BF16 base-plus-LoRAs engine is not a drop-in
operation. A question is pending about using separate target engines versus
deferring the shared-base replacement until an original compatible adapter is
available. Do not silently substitute the BF16 parent, approximate the target
with an extracted low-rank delta, or report separate-engine traffic as shared
base deployment.

Downloads occur locally first. `download.py` uses the pinned revision and
checks the publisher's SHA256SUMS. Setup and validation evidence belong here,
not in `experiment_logs`. No new benchmark results exist yet.

Implementation decision: preserve the exact requested INT4 target using two resident target engines for the MoE extension. This is a stated assumption within the requested experiment, not a user confirmation. See `../dflash_cs_moe_20260909/README.md`.
