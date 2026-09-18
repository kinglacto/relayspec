# Body-r128 AUF baseline

Only change from completed body-r16 AUF: rank128/alpha256 in q/k/v/o/gate/up/down projections of all five drafter blocks. 36,700,160 trainable FP32 parameters, dropout0, no biases. Fusion, embeddings/head, norms, target and target LoRA frozen. Fold LoRA into BF16 draft weights at export.

Same pinned SpecForge implementation and AUF objective, active target LoRA data,4096 unique examples/domain,4096 response cap,8 sampled anchors,2GPU DDP microbatch2/accumulation2/globalbatch8,2000 updates/16000 presentations,seed42,AdamW1e-4 betas(.9,.999) epsilon1e-8 weightdecay0 clip1,5%warmup/cosine. Final checkpoint, snapshots every500 steps. No new rollouts. Features and exact train/eval/reference inputs reused from completed body/joint AUF runs.

Standalone vLLM safe weight-sharing runtime, L40S, greedy nonthinking,128 prompts/domain, caps2048 math/NanoCoder and8192 KiCad,15 draft proposals. Two disjoint64prompt single-GPU shards. Exact target output/finish checks for every request. Existing matching native, fusion-r56 and body-r16 controls reused. Compare new full-W AUF separately. Report training time excluding setup/export, trainable parameters, speedups, acceptance including bonus, survival, per-request timings and exactness.

Before scale:2step fits for all domains, frozen/export tensor checks, short/long live reference checks, manual audit. Full jobs held until audit. Each full fit additionally passes export and live reference gates before128prompt evaluation. Machine records under validation/. No probe or CE changes.
