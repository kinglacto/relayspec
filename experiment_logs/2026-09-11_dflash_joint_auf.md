# Joint fusion mapper and drafter-body AUF

Protocol: joint fusion-r56/alpha56 and body-r16/alpha32,5,447,680 parameters; exact existing4096 unique/domain,4096 response cap,8anchors,AUF,2000updates/16000presentations,seed42,AdamW1e-4,global batch8 on2L40S. Fixed final checkpoint. Frozen target LoRA, embedding, output head and norms. Reuse controls from completed body-AUF study.

| Target | Joint/native | Joint/body | Joint/mapper | Acceptance length | Fit minutes (2 GPUs) |
|---|---:|---:|---:|---:|---:|
| math | 1.3081x | 0.9968x | 1.0466x | 5.9439 | 5.37 |
| kicad | 1.7661x | 1.0162x | 1.3213x | 10.5273 | 16.67 |
| nanocoder | 1.0919x | 1.0069x | 1.0368x | 5.5085 | 5.53 |

All384 joint outputs match selected-target references exactly. Control timings and their fitting costs are inherited, not fresh paired timings; architecture/seed-specific random initialization differs because the joint model has an additional trainable fusion adapter. No mixed-serving or router inference in this experiment. Full per-request counters, fitted parameters, hashes, exact export audits and retained checkpoints are preserved.
