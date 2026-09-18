# Matched training-target and direct-rank controls

Training the math drafter update from the base target works about as well as training from its LoRA target. Direct rank 2 improves acceptance, but falls short of training rank 56 and compressing to rank 2 under this recipe. Eight fitted-model/target combinations match their target-specific AR token IDs and finish reasons on 128/128 prompts each (1,024 comparisons).

## Models, data and target matching

Use frozen BF16 `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`), optionally with fixed rank 32/alpha 32 `witcheer/qwen3-4b-gsm8k-grpo` (`f52e1ed1b3accd404d37a9621db0536dd99bdfc5`), and original `z-lab/Qwen3-4B-DFlash-b16` (`b74e3a329c4d963783143b1e970d95b002be72bd`). Training uses SpecForge `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`; GSM8K revision `740312add88f781978c0658806c59bc2815b9866`.

The same4,096 unique GSM8K train questions are selected with Python Random(42), using stripped-question SHA256 IDs. Render `Solve the math problem. Show brief reasoning, then end with '#### <answer>'.\n\nProblem: {q}\nSolution:` with the base Qwen chat template and thinking disabled. Generate each teacher's own greedy continuations, capped at4,096 new tokens. Base responses total 558,647 tokens (one capped output); LoRA-target responses total 544,585 (two capped). There is no answer-correctness filtering or human-solution token supervision.

Replay each teacher's own complete prompt/response sequence through that teacher and persist every five-layer BF16 context vector. Layers are zero-based[1,9,17,25,33], width2,560 each, total 12,800. Shape, finiteness, selected IDs and source hashes are verified. Questions match across teachers; both generated labels and hidden representations can differ. This design does not isolate their separate causal contributions.

The128 evaluation questions are the rank study's held-out GSM8K test subset, Python Random(20260907), excluding all training and original screening question hashes. The same evaluation subset is shared across the compared fits; there is no dev selection. BF16 deployment differs from the target adapter author's Unsloth4-bit setup; this is not an author-quality replication.

## Parameterization and exact training objective

For concatenated target feature h and frozen fusion $F_0\in\mathbb R^{2560\times12800}$, fusion adaptation uses

$$
c=\operatorname{RMSNorm}_{\gamma_0}( (F_0+BA)h),\quad
B\in\mathbb R^{2560\times r},\ A\in\mathbb R^{r\times12800}.
$$

The frozen normalization has epsilon1e-6. Alpha=r, so LoRA scaling is1; A is random, B zero, dropout0, no trainable bias. Fusion-r2 trains30,720 parameters; fusion-r56 trains860,160. Body-r3 instead trains independent BA updates in q/k/v/o/gate/up/down of all five draft blocks, also860,160 parameters, with fusion frozen. All other draft weights, original embedding/tied head and target weights remain frozen.

Fits: base-generated/base-feature fusion-r2, fusion-r56 and body-r3; adapted-generated/adapted-feature fusion-r2. The rank 56/body-r3 adapted-teacher fits are shared comparison checkpoints, not independently refitted controls.

For response mask $m_{i,t}$, sample up to eight anchors without replacement from positions where $m_{i,a}=m_{i,a+1}=1$. A block contains the clean $x_{i,a}$ followed by15 mask tokens(ID151669); position k predicts $x_{i,a+k}$. It sees only target context $t<a$ and its own bidirectional noise block, never another block or future context. Prompt, padding, clean-anchor and out-of-range labels are excluded. For a local microbatch,

$$
\mathcal L_B=-\frac{\sum_{i,a}\sum_{k=1}^{15}w_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},[x_{i,a},\mathrm{MASK}^{15}])}
{\sum_{i,a,k}w_{iak}},\qquad
w_{iak}=\mathbf1[a+k<n_i]m_{i,a+k}.
$$

Use upstream `loss_type='dflash'`, `loss_decay_gamma=None`, two-block vocabulary-loss chunks, and SDPA. No feature MSE, soft-target KL, reward, label smoothing or direct acceptance objective is added. Dense caching does not imply dense supervision: anchors are resampled each forward pass. Two GPUs, two examples per microbatch and two accumulation steps average four locally normalized losses per optimizer update, not a single global-token normalization.

All four fits use seed 42, three epochs,1,536 updates, effective batch 8, fused AdamW(0.9,0.999; epsilon1e-8), peak LR 1e-4,5%warmup/cosine, weight decay 0, gradient clip 1, BF16 autocast/FP32 trainables, deterministic shard/row shuffle and length bucketing. Use the final checkpoint. Merge BA into original BF16 weights for native inference; there is no extra LoRA kernel in timed decoding.

## Evaluation and complete results

vLLM0.28.0+cu129/PyTorch2.13.0+cu129/Transformers5.16.1/PEFT0.20.0 on node12 L40S. Temperature0, top-p1, top-k−1, seed 0, thinking disabled,2,048-new-token cap,15 proposals/block. FLASH_ATTN, synchronous scheduling, batch invariance, compilation mode0, FULL_DECODE_ONLY graphs; context5,120, max sequences 16, token-batch budget8,192, memory fraction 0.8, prefix cache off. One request at a time per GPU, with setup/warmup/counter reads excluded and prefill+decode included. Original-draft/AR and adapted-trained rank 56/body controls use the same saved protocol from the rank study; timing ratios do not constitute independent hardware repetitions.

Tau=1+accepted draft tokens/verification iterations, pooled across requests. Draft-only mean excludes1; terminal clipping can make returned tokens/iteration differ. Tok/s=output tokens/summed request seconds; speedup=reference summed time/variant summed time. Fit seconds below measure the training loop, excluding setup/export.

| Cohort / target | Draft | Tokens | Seconds | Tok/s | Tau | vs native | vs AR |
|---|---|---:|---:|---:|---:|---:|---:|
| heldout/base | AR | 19,918 | 536.241 | 37.14 | — | 0.2628× | 1.0000× |
| heldout/base | Original | 19,918 | 140.938 | 141.32 | 4.6225 | 1.0000× | 3.8048× |
| heldout/base | adapted_fusion_r56 | 19,918 | 118.176 | 168.55 | 5.5537 | 1.1926× | 4.5376× |
| heldout/base | adapted_body_r3 | 19,918 | 117.218 | 169.92 | 5.5985 | 1.2024× | 4.5747× |
| heldout/base | base_fusion_r56 | 19,918 | 117.771 | 169.13 | 5.5715 | 1.1967× | 4.5533× |
| heldout/base | base_draft_r3 | 19,918 | 116.891 | 170.40 | 5.5854 | 1.2057× | 4.5875× |
| heldout/base | base_fusion_r2 | 19,918 | 125.142 | 159.16 | 5.2421 | 1.1262× | 4.2851× |
| heldout/base | adapted_fusion_r2 | 19,918 | 124.693 | 159.74 | 5.2421 | 1.1303× | 4.3005× |
| heldout/adapted | AR | 19,070 | 605.364 | 31.50 | — | 0.2569× | 1.0000× |
| heldout/adapted | Original | 19,070 | 155.512 | 122.63 | 4.4771 | 1.0000× | 3.8927× |
| heldout/adapted | adapted_fusion_r56 | 19,070 | 129.393 | 147.38 | 5.4650 | 1.2019× | 4.6785× |
| heldout/adapted | adapted_body_r3 | 19,070 | 129.247 | 147.55 | 5.4827 | 1.2032× | 4.6838× |
| heldout/adapted | base_fusion_r56 | 19,070 | 129.271 | 147.52 | 5.4569 | 1.2030× | 4.6829× |
| heldout/adapted | base_draft_r3 | 19,070 | 128.400 | 148.52 | 5.4724 | 1.2112× | 4.7147× |
| heldout/adapted | base_fusion_r2 | 19,070 | 136.833 | 139.37 | 5.1567 | 1.1365× | 4.4241× |
| heldout/adapted | adapted_fusion_r2 | 19,070 | 136.842 | 139.36 | 5.1453 | 1.1364× | 4.4238× |

Every row matches128/128 matching AR outputs. AR has no speculative acceptance statistic. Counts, draft-only means, acceptance rates, finish counts, allocation memory and setup times are in the machine-readable table. TTFT/TPOT were not recorded for these LoRA studies.

| Fit | Parameters | Steps | GPUs | Fit s | Fit GPU-h | Epoch-average loss |
|---|---:|---:|---:|---:|---:|---|
| adapted/fusion_r2 | 30,720 | 1536 | 2 | 173.820 | 0.0966 | 2.454466 → 1.948402 → 1.916502 |
| base/draft_r3 | 860,160 | 1536 | 2 | 225.810 | 0.1254 | 2.117895 → 1.755461 → 1.725585 |
| base/fusion_r2 | 30,720 | 1536 | 2 | 177.681 | 0.0987 | 2.425743 → 1.943397 → 1.922145 |
| base/fusion_r56 | 860,160 | 1536 | 2 | 178.787 | 0.0993 | 2.033630 → 1.781838 → 1.764915 |

## Interpretation and cost

The base-trained fusion-r56 is1.00094× as fast as adapted-trained fusion-r56 on the LoRA target; the paired prompt95% interval is[0.9951,1.0072]. On the base target the ratio is1.00344×,[0.9965,1.0101]. Differences are small, not a formal equivalence result or independent hardware-repeat estimate. Bootstrap uses 10,000 paired prompt resamples, seed 20260907.

The compressed rank 56→rank 2 reference achieves tau 5.460 and1.200× native speed on the adapted target, versus 5.145 and1.136× for direct rank 2. Both store30,720 factors, but compression inherits the860,160-parameter source fit. Direct rank 2 takes 173.8–177.7 seconds, versus 179.8 seconds for adapted rank 56; the frozen-backbone forward/backward dominates this recipe. This distinguishes low-rank expressibility from optimization, not an intrinsic impossibility for direct rank 2.

The stronger supported interpretation is workload adaptation rather than necessary LoRA-specific repair. Different optimizer budgets, target adapters and dynamic serving memory/switching are outside this comparison. The four new fits total approximately 756 seconds of two-GPU training loops; the recorded family costs1.762 actual GPU-hours including validation. Shared generation/capture/checkpoint/control costs are separate. Detailed allocation accounting remains in the backing `results/accounting.json`.

## Reproduction and complete metrics

The [canonical collection](../experiments/dflash_lora/README.md) groups the selected sources in `src/controls/`, shared inference in `src/runtime/`, source/prompt/data pins in `provenance/`, and backing artifacts in `artifacts/controls/`. [Metric CSV](../experiments/dflash_lora/results/metrics.csv), [training CSV](../experiments/dflash_lora/results/training.csv) and their JSON equivalents include accepted/proposed counts, verification steps, draft-only means, acceptance rates, finish counts, available allocation/setup metrics, training losses/costs and paired-prompt intervals. Shared controls retain explicit source identities and are not independent timing repetitions.
