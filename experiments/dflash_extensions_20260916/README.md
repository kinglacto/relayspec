# T1 MLP and EAGLE transfer pilots

Both are custom extensions, not official upstream features. No checkpoint is initialized from the winning trained mapper: these are from-scratch recipe comparisons.

## Fixed recipe

16,384 saved T1 Qwen3-8B trajectories, original 4,096 response-token cap; deterministic 25% sampling separately over prompt and response, nested within the original 50% sample. Three epochs, global batch 8 (two ranks, two examples/rank, two accumulation steps), FP32 trainable parameters and loss, TF32 disabled, AdamW LR 0.001, zero weight decay, 5% warmup then cosine, clip 1, seed 42. Last checkpoint only. Loss: per-token normalized squared reconstruction error averaged across feature layers plus normalized squared error after frozen fusion and frozen context RMSNorm; then average tokens within each example and average examples. Frozen targets, embeddings, heads and draft body.

MLP: five maps W_i h_i + B_i SiLU(A_i h_i), bottleneck 256, Xavier W/A and zero B. Same original W initialization. Frozen DFlash fusion/norm retained. Deployment folds F_i W_i and F_i B_i, retaining nonlinear low-width branches. This is a residual MLP, not a replacement of the pretrained fusion.

EAGLE: three independent linear maps, for HF hidden-state tuple indices [2,18,33] (inputs of those decoder blocks), as selected by the pinned EAGLE Qwen3 implementation. They map 4,096 to 2,560; retain EAGLE's fc and midlayer.hidden_norm. Use a new paired cache because the existing DFlash taps are different. Capture existing trajectories only, no decoding. At deployment fold into fc; preserve the source draft's embedding, reduced-vocabulary head and token mapping. Target verification is Qwen3-8B. Tree settings [60,7,10]. This three-map construction is an architecture-specific extension, not literally five maps.

## Upstream and provenance

DFlash imports the existing pinned `dflash_transformers_20260912/upstream` implementation through Phase2 runtime. EAGLE imports the existing compatibility checkout based on upstream revision cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b; compatibility changes remain recorded in the existing setup manifests. Source EAGLE checkpoint AngelSlim/Qwen3-4B_eagle3 revision fd331e59626c8e95c392381a16ee59d518727fbb. T1 model/tokenizer/dataset contracts are reused verbatim. No target, verifier, tree algorithm or prompt-format changes.

## Evaluation and release

Transformers, saved 128 prompts per Math/GSM/Code/Chat, greedy, 2,048 response cap, two excluded warmups, CUDA-synchronized per-request timing. Report arithmetic mean request TPS, pooled TPS, total seconds and pooled acceptance, with saved native/AR controls. EAGLE raw tails and native acceptance counter semantics retained separately from DFlash's emitted-length list. No baseline reruns.

Before scale: numeric tests, small real-data training, small inference across short/long saved confirmation prompts, manual inspection of outputs and comparison to available saved controls. Machine-readable receipts are required before full fit/capture/evaluation. Jobs are limited by the remaining approved GPU-hour budget; the user approved a total cap of 620 GPU-hours. Full jobs are now submitted; see `state.json` for IDs and dependencies.
