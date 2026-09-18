# Fusion updates versus five factorized replacement maps

Every target call uses the selected math or KiCad LoRA on the same pinned Qwen3-4B. The drafter alone changes. Each reported speculative configuration agrees with its adapted-target AR token IDs and finish reasons on all 128 prompts. Token agreement is inference correctness, not a task-quality score.

## Models, data and shared controls

Target Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`; DFlash z-lab/Qwen3-4B-DFlash-b16 revision `b74e3a329c4d963783143b1e970d95b002be72bd`. Math adapter witcheer/qwen3-4b-gsm8k-grpo revision `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`; KiCad adapter AbijahKaj/qwen3-4b-kicad-netlist revision `ba1878e0777bf02c22bcef1c3e9b79095181d455`. Existing dense BF16 caches contain five selected target layers [1,9,17,25,33], each 2,560 wide, captured with the corresponding target LoRA active.

Reuse 4,096 training examples per domain, target-generated greedy responses capped at 4,096 tokens. Exact math data/prompt/split contract is in the token-objective report; its held-out 128-prompt contract is in the workload-transfer report. Exact KiCad revision, original messages, publisher-split reconstruction and source-overlap limitation are in the KiCad-mapping report. Setup references and probe indices retain the complete current evaluation identity. No additional rollout generation is performed. The math cache was transferred from node12 to node06 and every shard checked against its original SHA. KiCad cache integrity checks are inherited from its completed collection.

AR/original-drafter controls come from completed node06 runs with the same target, prompt order, greedy settings and caps. Additional existing fusion/body rows are explicitly shared references. They are not charged again as new training or evaluation. These repeatedly used prompts support controlled ablations, not fresh confirmatory generalization claims.

## Architecture and initialization

For concatenated $h=[h_1;\ldots;h_5]$, partition frozen fusion $F_0=[F_{01},\ldots,F_{05}]$. All variants retain the frozen draft transformer, original embedding/head and RMSNorm, except the declared drafter-wide LoRA control.

Fusion update:

$$
c=N((F_0+(\alpha/r)BA)h),\quad B\in\mathbb R^{2560\times r},\ A\in\mathbb R^{r\times12800}.
$$

Five replacement maps:

$$
W_i=(\alpha/r)B_iA_i,\quad c=N\left(\sum_{i=1}^5F_{0i}W_i h_i\right),\quad B_i\in\mathbb R^{2560\times r},\ A_i\in\mathbb R^{r\times2560}.
$$

Alpha equals rank in both cases. Replacement maps have no identity bypass or residual update. Their effective linear fusion rank is at most 5r; a low-rank fusion update retains the original projection. Trainable counts are 15,360r versus 25,600r. Thus five-map rank30 and fusion rank50 exactly match at 768,000 parameters; same-rank comparisons have different budgets.

Replacement initialization uses an uncentered second moment of three deterministic response positions per training example (first, midpoint, last; 12,288 positions). Compute each layer's leading PCA basis Q from training inputs only and set $B=Q,A=Q^\top$. This is a rank-r projector, not identity. The full-map control directly trains five identity-initialized square matrices (32,768,000 parameters). Input-energy fractions and the complete basis provenance are saved separately. Fusion LoRA uses random A/zero B initialization. The drafter-wide control learns rank3 LoRA in q/k/v/o/gate/up/down of all five draft blocks (860,160 parameters).

## Objective and fitting

Use unchanged SpecForge OnlineDFlashModel revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, block16, mask token151669, eight response anchors sampled without replacement per example/forward. The block input at anchor a is [$x_a$,MASK×15]; predict saved target tokens $x_{a+k}$, k=1..15. Attention sees target context strictly before a and its own bidirectional noise block; blocks cannot access each other's future context. Padding, clean anchors and invalid labels are excluded.

$$
L_{micro}=-\frac{\sum_{i,a,k}m_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},\quad L_{step}=\frac14\sum_{g=1}^2\sum_{b=1}^2L_{micro,g,b}.
$$

This is hard-token CE, no MSE/KL, positional decay or reward loss. Dense feature persistence does not mean every token is supervised: anchors are sampled. Two GPUs, microbatch2/GPU, accumulation2, effective batch8; three epochs/1,536 updates, final checkpoint, no dev selection. Fused AdamW LR1e-4, betas(.9,.999), eps1e-8, weight decay0, clip1, 5%warmup/cosine; FP32 parameters with BF16 autocast. Seed42 primary; fixed shard/example order and deterministic anchor seeds. Resumable parameter/optimizer/stream checkpoints are saved every100 updates.

Each replacement is folded into its frozen fusion block for evaluation. Exported BF16 projections use the original native DFlash layout; no extra mapping kernel runs during decoding. The comparison is limited to math for whole replacement maps. KiCad retains its completed drafter-wide control and previously completed residual-fusion references. No claim about whole-map performance on KiCad is made.

## Evaluation

vLLM0.28.0+cu129 on node06 L40S, BF16, greedy temperature0/top-p1/top-k−1/seed0, thinking disabled, 15 draft proposals, batch-invariant execution, synchronous scheduling, FLASH_ATTN, compilation0/FULL_DECODE_ONLY graphs, prefix cache off. Math cap2,048/context5,120; KiCad cap8,192/context16,384. Four one-GPU shards per full configuration; one request at a time per GPU. Eight selected probes cover short/long outputs and a capped KiCad output before full evaluation. Model/data/parameterization changes are declared adaptations, not an official DFlash benchmark reproduction.

Times sum measured prefill+generation latency and exclude setup, warmup, cold-JIT repeats and counter queries. Speedups use matching inherited AR/native sums. Tau=1+$A/V$ includes the verifier bonus, acceptance rate=$A/P$, and per-position survival=$C_k/V$. These survival rates condition on the verification positions visited by each policy; they are not paired per-prefix token-accuracy comparisons. Paired bootstrap intervals use10,000 prompt resamples, seed20260908; hardware-trial variation is not estimated.

## Results

### math

| Configuration | Tok/s | Tau | Acceptance rate | vs original | 95% CI | vs AR | Fit seconds |
|---|---:|---:|---:|---:|---|---:|---:|
| native (shared) | 122.07 | 4.4771 | 0.2318 | 1.0000× | [1.0000,1.0000] | 3.9111× | inherited |
| fusion_r56 (shared) | 147.42 | 5.4650 | 0.2977 | 1.2077× | [1.1814,1.2355] | 4.7233× | inherited |
| fusion_svd2 (shared) | 147.52 | 5.4601 | 0.2973 | 1.2085× | [1.1826,1.2359] | 4.7266× | inherited |
| draft_r3 (shared) | 148.99 | 5.4827 | 0.2988 | 1.2206× | [1.1949,1.2490] | 4.7737× | inherited |
| maps_r2 | 39.18 | 1.3793 | 0.0253 | 0.3210× | [0.3088,0.3343] | 1.2553× | 184.3 |
| maps_r30 | 74.61 | 2.6765 | 0.1118 | 0.6112× | [0.5801,0.6446] | 2.3905× | 176.2 |
| fusion_r50 | 147.90 | 5.4603 | 0.2974 | 1.2116× | [1.1850,1.2401] | 4.7386× | 172.9 |
| maps_r56 | 93.90 | 3.3791 | 0.1586 | 0.7692× | [0.7316,0.8099] | 3.0084× | 172.8 |
| maps_r112 | 116.30 | 4.2294 | 0.2153 | 0.9527× | [0.9105,0.9980] | 3.7262× | 174.1 |
| maps_full | 154.77 | 5.7281 | 0.3152 | 1.2679× | [1.2317,1.3072] | 4.9588× | 190.0 |

### kicad

| Configuration | Tok/s | Tau | Acceptance rate | vs original | 95% CI | vs AR | Fit seconds |
|---|---:|---:|---:|---:|---|---:|---:|
| native (shared) | 159.57 | 5.9526 | 0.3302 | 1.0000× | [1.0000,1.0000] | 5.5663× | inherited |
| fusion_r56 (shared) | 202.01 | 7.5048 | 0.4337 | 1.2660× | [1.2545,1.2769] | 7.0470× | inherited |
| fusion_svd2 (shared) | 197.00 | 7.3211 | 0.4214 | 1.2346× | [1.2251,1.2436] | 6.8720× | inherited |
| draft_r3 | 225.57 | 8.4115 | 0.4941 | 1.4136× | [1.4003,1.4265] | 7.8687× | 612.8 |

At the matched 768,000-parameter budget, residual fusion is 1.982× faster than five rank30 replacement maps. Increasing replacement rank improves acceptance, but rank112 still trails the original drafter. Full-rank maps reach 1.2679× original speed: about 4.6% above fusion-r50, at 42.7× the trainable parameter count. These results reject the tested compact replacement parameterization, not full-map adaptation. KiCad drafter-wide LoRA outperforms its residual-fusion reference; compact interface adaptation is not universally the strongest equal-budget method. Further replacement sweeps are pruned; coding-LoRA testing precedes any MoE deployment.

## Training trajectories

| Fit | Parameters | Updates | Seconds | Epoch mean CE |
|---|---:|---:|---:|---|
| kicad_s42/draft_r3 | 860,160 | 1536 | 612.8 | 1.095217 → 0.706113 → 0.650230 |
| math_s42/fusion_r50 | 768,000 | 1536 | 172.9 | 2.054942 → 1.785131 → 1.758492 |
| math_s42/maps_full | 32,768,000 | 1536 | 190.0 | 1.893610 → 1.641244 → 1.455419 |
| math_s42/maps_r112 | 2,867,200 | 1536 | 174.1 | 2.600475 → 2.131617 → 1.987675 |
| math_s42/maps_r2 | 51,200 | 1536 | 184.3 | 5.098604 → 4.701770 → 4.631856 |
| math_s42/maps_r30 | 768,000 | 1536 | 176.2 | 3.757738 → 3.026264 → 2.845455 |
| math_s42/maps_r56 | 1,433,600 | 1536 | 172.8 | 3.174238 → 2.525214 → 2.365354 |

Recorded family allocation at report generation: 5.7583 GPU-hours; conservative charge 6.4833. This is incremental experiment cost; inherited rollout/cache/control costs remain in their parent reports. MoE/shared-serving experiments have not been launched.

Full token counts, seconds, acceptance/proposal/iteration counts, all15 survival positions, cap counts, memory observations, confidence intervals and exactness are in `results/primary_metrics.json`; complete raw outputs are in `measurements/`. Learned factors/checkpoints and training summaries are in `modules/`, exports in `exports/`, pinned inputs/bases/immutable job recipes in `setup/`, and validation JSON outside experiment_logs. Source entry points are model.py/train.py/compress.py/evaluate.py/study_r2.py. Remote family is `/tmp/yashas.kotre/spec_decode/experiments/dflash_interface_complete_20260908` on node06.
