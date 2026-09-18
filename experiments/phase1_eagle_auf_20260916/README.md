# Phase1 EAGLE3 AUF correction

This is the AUF rerun of the three active-LoRA EAGLE mapper experiments. Earlier MSE measurements remain separately labeled; they are not AUF results.

Train three independent identity-initialized 2560-by-2560 linear maps before the frozen original EAGLE3 fusion. Freeze all target/drafter parameters except these maps; fold the maps into fusion for inference. Reuse the 4,096 saved domain trajectories and dense adapted-target features, with the original 4,096-response-token generation cap. Fit one epoch (512 optimizer updates), global batch eight on two GPUs, AdamW LR 1e-4, zero weight decay, 5% warmup/cosine, clipping 1, seed 42.

The custom EAGLE AUF objective follows eight autoregressive draft predictions per sampled anchor (32 response anchors per example). Sum hard-token CE through the first wrong greedy prediction, inclusive. Later positions have no loss. Surviving paths use teacher tokens identical to their detached greedy predictions. An out-of-reduced-vocabulary target terminates the path without a trainable CE term; counts are recorded. Normalize by supported positions within each example, then average examples. This is an EAGLE-specific recurrent adaptation of AUF, not the upstream DFlash masked-block training implementation. No positional decay or MSE is used.

The existing EAGLE compatibility checkout under dflash_ready_20260913 is reused unchanged. evaluate.py wraps the prior Phase1 evaluator, changing checkpoint/output paths; its preflight-only posterior audit is excluded from full timings. Dense feature provenance is retained in each paired record's source/source_row and positions. Machine-readable validation receipts contain source hashes and checks.

Evaluation: original 128 prompts/domain, active LoRA targets, Transformers BF16 greedy, thinking disabled, two untimed warmups, synchronized request timing. Math/NanoCoder cap 2,048; KiCad cap 8,192. EAGLE tree budget 60, depth 7, top-k 10, original raw-tail/count convention. Reuse matched saved native and AR controls. Report TPS, acceptance length, relative speed and fit time when complete. No new controls are benchmarked.
