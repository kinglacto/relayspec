# Body LoRA: DFlash decay CE versus AUF

# Body-LoRA DFlash decay CE versus AUF

Loss-only comparison: exact native initialization seed42; body rank16/alpha32 on q/k/v/o/gate/up/down in five blocks;4,587,520 parameters. Frozen fusion/norms/embedding/head. Same4096 cached target-LoRA trajectories/domain,4096 response cap,8 sampled anchors,2000 optimizer steps/16000 presentations,global batch8 on2L40S,AdamW1e-4,weight decay0,clip1,100-step warmup/cosine. Only replace detached first-failure AUF with pinned upstream SpecForge loss_decay_gamma=7. No AUF truncation; all eligible masked positions receive exponentially decaying CE weights. Upstream normalization is preserved and audited. Fixed final checkpoint, no dev selection. Same128heldout prompts/domain,greedy/nonthinking,target LoRA active,vLLM,2048/8192/2048 caps,15 proposals. Reuse completed AUF/native timings and label inherited comparisons. No new training rollouts or feature extraction. Validation gates block scale. Eight simultaneous assistant GPUs authorized.

For eligible label mask m and block position k (first predicted position k=1), w_k=exp(-(k-1)/7). Each microbatch uses sum(m*w*CE)/sum(m*w); four microbatch/rank means are averaged per optimizer step. No first-failure masking. This is the unchanged upstream DFlash implementation, with normalization preserved. AUF uses detached strict-prefix correctness support in place of w. Cache byte transfer is lossless; pinned upstream Python source hashes match across nodes. Final snapshots every500updates are retained, with only the final2000update checkpoint evaluated. Startup/warmup and feature-cache transfer are excluded from fit time, separately recorded when available.


| Target | Decay/native | Decay/AUF body | Decay/AUF mapper | Acceptance length | Fit minutes (2 GPUs) |
|---|---:|---:|---:|---:|---:|
| math | 1.2628x | 0.9623x | 1.0103x | 5.7161 | 5.18 |
| kicad | 1.7973x | 1.0341x | 1.3447x | 10.7627 | 13.47 |
| nanocoder | 1.0583x | 0.9759x | 1.0048x | 5.3200 | 5.49 |

All384 decay outputs match selected-target references exactly. Control timings and their fitting costs are inherited, not fresh paired timings; body architecture, seed and initialization match AUF; only loss is changed. No mixed-serving or router inference in this experiment. Full per-request counters, fitted parameters, hashes, exact export audits and retained checkpoints are preserved.
