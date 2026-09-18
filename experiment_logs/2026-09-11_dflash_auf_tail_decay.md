# AUF prefix with a DFlash exponential tail

**Status: queued, no results yet.** Three independent fusion-r56 fits: GSM8K, KiCad and NanoCoder. Existing jobs are untouched; this chain waits for them and then permits at most four simultaneous GPUs. Each domain's job includes training and evaluation.

## Objective

Let f be the first valid proposal whose greedy draft prediction differs from the saved target token. Valid positions through f receive weight1; positions j>f receive exp(-(j-f)/7), regardless of later correctness. Thus the first position after failure has weight0.8668779, the next0.7514773. If there is no failure, every valid weight is1. Clean anchors and padding supply no loss and cannot define the first failure. Weights are detached.

$$
w_j=\begin{cases}1,&j\le f,\\ \exp(-(j-f)/7),&j>f,\end{cases}
\qquad
L=\frac{\sum_{b,j}m_{bj}w_{bj}[-\log p_{bj}(y_{bj})]}{\sum_{b,j}m_{bj}w_{bj}}.
$$

This is a **custom hybrid**: it reuses the DFlash paper's exponential shape and gamma7, but shifts the decay origin to the first failure. It is neither unchanged DFlash positional decay nor hard AUF. Four microbatch/rank normalized losses are averaged per optimizer step, matching the sampled AUF baseline.

## Matched comparison

Use the existing4096 unique cached adapted-target trajectories per domain, capped at4096 response tokens. Dense five-layer cached features support eight sampled response anchors/example,16-position blocks (clean anchor plus15 proposals), pinned SpecForge revision953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef. No new rollout generation or feature extraction. Only the original fusion's rank56/alpha56 residual update learns; body, RMSNorm, embeddings and head remain frozen. Native initialization,seed42,AdamW1e-4,zero weight decay,gradient clip1,100-step warmup/cosine,globalbatch8 on2L40S,2000updates/16000presentations,final checkpoint. Initialization/data/step budget match the latest sampled AUF controls, rather than the earlier1536-step domain study.

Fresh native, hard-AUF and hybrid evaluation uses the same128heldout prompts/domain. Target LoRA stays active. vLLM batch-invariant greedy nonthinking inference,15proposals,output caps2048/8192/2048. Two disjoint64-prompt workers use one GPU each and rotate variant order. Every measured output and finish reason must match the saved active-target AR reference. Timings include each request's prefill and decoding, exclude model loading/warmup, and do not represent saturated serving. No fresh AR run is needed for the native/AUF-relative comparison.

| Domain | Training + evaluation Slurm job | Status |
|---|---:|---|
| GSM8K | 31427 | Dependency-held |
| KiCad | 31428 | Dependency-held |
| NanoCoder | 31429 | Dependency-held |

Job31425 performs the bounded distributed/export/exact-output gate. Full jobs depend on success; any disagreement blocks downstream work. Job31430 aggregates complete results. Mathematical cases and actual objective-path scalar/gradient/chunk checks passed locally; GPU validation remains pending. Detailed checks remain in the family's validation directory, not separate experiment reports.

| Required final metric | Status |
|---|---|
| Speedup versus native and hard AUF, paired95% intervals | Pending |
| Timed seconds and tokens/s | Pending |
| Latency reduction versus native | Pending |
| Average acceptance including bonus and draft-only length | Pending |
| Full per-position acceptance survival and exact counters | Pending |
| Training wall time and GPU-hours | Pending |
| Exact target token/finish agreement on all1152measurements | Pending |

Code and recipes: [study directory](../experiments/dflash_auf_tail_decay_20260911/README.md). `setup/handoff.json` records job IDs, `objectives.py` defines the only objective change, `validate_loss.py` contains manually reviewed scalar cases and gradient/chunk checks, and `collect.py` writes `results/summary.json`, `results/report.md` and `results/COMPLETE.json` when all measurements finish. Parent cache provenance and exact references are inherited from the completed sampled-AUF/body comparison family; new artifacts do not overwrite existing fits or outputs.
