# Matched decaying-CE architecture comparison

18 additional configurations: GSM8K, KiCad and NanoCoder × five full W matrices, full fusion residual, body LoRA rank128, and five BA matrices at ranks28/56/128. These are fresh training runs; the ongoing AUF Transformers checkpoint evaluations continue separately.

Use precisely the original AUF cohort and cached target-LoRA features: 4,096 examples per domain, 4,096 response-token cap, 32 sampled anchors per example (bounded by valid positions), one epoch, global batch8, two GPUs, per-GPU batch2, gradient accumulation2, 512 optimizer updates, seed42. AdamW, learning rate1e-4, zero weight decay, gradient clipping1, 5% linear warmup followed by cosine decay. Frozen embeddings/head and the same native draft initialization. Full-W matrices start at identity; full fusion residual starts at zero; five-BA uses the original cached PCA bases; body LoRA uses rank128, alpha256, zero dropout, all attention/MLP projections and frozen fusion. No parameter matching changes.

Only the loss changes. Use the **unchanged positional CE implementation** in SpecForge revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, `specforge/algorithms/common/dflash_family_model.py`, with `loss_type=dflash`, `loss_decay_gamma=7`. This implements the DFlash paper's decaying objective; this experiment is not a full reproduction of its training recipe (anchors/data/epochs/LR remain matched to our AUF experiment).

For block position j (zero-based, including the known anchor slot), mask m and token CE c:

\[
 w_{bj}=m_{bj}\exp[-\max(j-1,0)/7],\qquad
 L=\frac{\sum_{b,j}w_{bj}[-\log q_\theta(y_{bj})]}{\sum_{b,j}w_{bj}}.
\]

The known anchor slot is masked. Labels after a greedy prediction failure still receive decaying CE; there is no AUF prefix-support mask. The upstream wrapper performs chunk aggregation and normalization. `check_loss.py` checks its additive terms against the formula on full, padded and fully masked blocks, including masked gradients. Separate two-update execution checks cover all six architectures on each domain before full fits are released. These checks do not compare generated outputs or test output-length validity.

Nodes08/09 have eight L40S GPUs total. Cached features are copied once: GSM8K/NanoCoder to node08, KiCad to node09. `stage_assets.py` releases only readiness-held preflight jobs; full fits remain held for audit. Evaluation shards depend only on their own fit. The earlier AUF jobs are neither cancelled nor retrained.

`train_job.sh` trains and exports; `pack_checkpoint.py` preserves exported BF16 bytes for changed tensors. Each checkpoint receives four one-GPU Transformers evaluation shards, covering the same128 held-out prompts. Pinned DFlash0.1.0, Transformers5.16.1, Torch2.13.0+cu129, PEFT0.20.0, BF16/defaultSDPA, active target LoRA merged, greedy/nonthinking, caps2048/8192/2048. Existing fresh Transformers AR/native baselines are reused. No additional AR/native evaluations.

Primary metric: arithmetic mean of generated tokens/s per rollout; speedup percentage is100×(meanTPS_method/meanTPS_baseline−1). Record mean acceptance length, parameters, original/new fit seconds, GPU-hours and raw per-prompt timing. Output agreement and output-length validity checks are disabled as requested.

Entry points: `sync.py`, `launch_jobs.py`, `stage_assets.py`, `preflight_job.sh`, `train_job.sh`. Job IDs and dependencies: `setup/jobs.json`. No new rollout generation or feature extraction.
