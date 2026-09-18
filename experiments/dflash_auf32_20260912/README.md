# GSM8K 32-anchor timing pilot

Fresh five full-W AUF mapper; anchors per example change from 512 to 32, and training is reduced to one epoch. Reuses the same 4,096 unique cached training examples, 4,096 response-token cap, seed 42, one epoch: 512 optimizer updates (4,096 example presentations), global batch 8, AdamW learning rate 1e-4 and schedule. Two L40S GPUs. 32,768,000 trainable parameters. No target inference during fitting.

AUF uses token cross-entropy through the first greedy mismatch inclusive, with detached prefix-support weights. Existing pinned SpecForge integration and preprocessing are inherited from the 512-anchor family; AUF is our modified objective, not the upstream DFlash objective.

Evaluation: identical 128 GSM8K prompts, active target math LoRA, greedy non-thinking vLLM, 2,048 output-token cap, exact reference-token checks. Reuse native timings; retain fit time, GPU-hours, speedup and acceptance length. Separate bounded gate must pass before full fitting. Existing 512 checkpoints remain separate.
