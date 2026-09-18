**Current reporting metric:** arithmetic mean of per-rollout generated tokens/s, giving each prompt equal weight. Speedup percentages compare those means. Aggregate throughput is secondary only.

# Transformers re-evaluation

Scope: AR and native DFlash plus the six existing trained architectures in each of GSM8K, KiCad and NanoCoder. No new training. Deployment and mechanistic probes remain paused.

Generation is the unmodified `dflash_generate` from pinned PyPI DFlash 0.1.0; wheel URL/SHA256 are in `upstream/provenance.json`. AR uses its upstream block-size-one path; speculative decoding uses block size16. The wrapper controls datasets, checkpoint loading, timing and metric collection. It is not a reproduction of the paper's dataset/hardware.

Shared environment: Transformers5.16.1 (package's prior recipe used5.15.0), PyTorch2.13.0+cu129, PEFT, L40S on node09. Target is Qwen3-4B with the domain's target LoRA merged using PEFT; every method uses the identical target object. DFlash's SDPA attention is retained. Greedy temperature0, top-p1, top-k0, thinking disabled; 128 existing held-out prompts per domain, response caps2048 for GSM8K/NanoCoder and8192 for KiCad. Training prompts alone supply two short warmups. No vLLM code or numerical-invariance patches are loaded.

All six architectures retain the original 4096-example/32-anchor/one-epoch AUF training: five full W, full residual fusion matrix, drafter body LoRA rank128, and five BA matrices of rank28/56/128. `pack_assets.py` copies the exact changed BF16 tensor bytes from previously validated final exports, without recomputing matrix products. `assets/manifest.json` records source, hash and original training metadata. Frozen tensors come from native DFlash; changed tensors overlay them. Same model class and generation code serve every architecture.

Every measured call has synchronized end-to-end CUDA wall time, output token IDs, finish reason, canonical TTFT/decode-time statistics and per-verification acceptance lengths. Speedups must use matching Transformers controls. Acceptance lengths include the canonical bonus token; report their definition explicitly. Original fitting time and trainable parameters are inherited from each checkpoint's training summary.

Current user release (2026-09-12): evaluation only, existing checkpoints, eight GPUs acrossnode08/node09. Do not calculate cross-method token agreement or validate output lengths. This is a timing/throughput/acceptance rerun; no bitwise-equivalence claim. Basic execution/timing and asset integrity checks remain. BF16 defaultSDPA is the fastest previously tested Transformers profile. No new precision or sampling changes.
