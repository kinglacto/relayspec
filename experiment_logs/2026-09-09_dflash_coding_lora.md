# Coding-LoRA target: Rust interface adaptation

Compare a frozen original DFlash drafter with a learned fusion update and its rank2 compression. **Every teacher generation, feature capture, AR baseline and speculative verifier uses Qwen3-4B with the same RustMentor target LoRA active.** No unadapted-target control is part of this experiment. The target adapter is frozen; only the drafter's fusion adapter is trained.

## Models and data

- Target: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`.
- Drafter: `z-lab/Qwen3-4B-DFlash-b16`, revision `b74e3a329c4d963783143b1e970d95b002be72bd`.
- Target LoRA: [sylvester-francis/rust-mentor-4b](https://huggingface.co/sylvester-francis/rust-mentor-4b), revision `2e85d6d01827be0bdf44e86956807c9c8818b2b6`: ordinary rank16, alpha16 LoRA, 33,030,144 parameters in 504 tensors; no DoRA or modified embedding/head. The published adapter was trained against a quantized original-Qwen3-4B derivative; this experiment applies its weights to BF16 Qwen3-4B. This is a declared numerical difference.
- Source: [Fortytwo-Network/Strandset-Rust-v1](https://huggingface.co/datasets/Fortytwo-Network/Strandset-Rust-v1), revision `0a8d223302712a2b34a6ad4ce1fd679031894b3d`, publisher train/test splits of 191,008/225 rows.
- Author preprocessing: [slm-rust-model](https://github.com/sylvester-francis/slm-rust-model), revision `91977cdc5ca5a3ccf32158141cded89bd5c2c8e3`. Reuse its system prompt and unchanged chat formatter through the explicit schema bridge below. No independent quantitative target-adapter capability gain is claimed.

The publisher's `input_data`/`output_data` schema is not directly accepted by the author's current formatter. Our declared bridge parses structured input as JSON or safe Python literals, prepends a category-specific task instruction, and passes `instruction`/`output` to that formatter. Original structured fields and reference strings are preserved. Its assistant reference is removed from the inference prompt; teacher continuations, not publisher answers, supply mapper labels. This is not a replication of the author's target-LoRA training or an official benchmark contract.

Use 4,096 unique publisher-training prompts and 128 publisher-test prompts, seed20260908. Exclude all 225 test-input hashes from training, deduplicate training prompts, and reject overlength prompts without truncation (3,072-token prompt cap; upstream formatter also limits conversation character length). Training selection is randomized, with the first32 covering all15 categories and prompt-length extremes. Evaluation uses balanced round-robin category selection, with its first18 covering all categories and prompt extremes. Categories include generation/completion, explanation, bug detection, comments/docstrings, naming, refactoring/review, optimization, testing, API usage and search. Exact messages, source indices and selection counts are preserved in `setup/train.json`, `eval.json` and `data_contract.json`. Semantic overlap is not ruled out.

The author's system prompt presents RustMentor as a Rust tutor for an experienced Go/Python/TypeScript developer, emphasizing ownership, borrowing, code review, concise examples and guided explanations. Exact text and task instructions are in the data contract. Apply the original target tokenizer's chat template with `add_generation_prompt=True`, `enable_thinking=False`. Responses are greedy, capped at4,096 for training and2,048 for evaluation. No code-execution score, pass@1 or new correctness labels are computed: some teacher explanations are debatable or incorrect, and publisher references are not an exact-match verifier. The claim tested is lossless inference acceleration on this declared coding workload.

## Features, architecture and loss

Generate adapted-target continuations in batches of32. Persist token IDs, prompt boundaries, response text, termination and generation seconds. Run the same adapted target over each complete saved sequence to capture dense BF16 features at layers[1,9,17,25,33], using the existing pinned DFlash feature convention. Each vector is2,560 wide. Persist all prompt/response positions with rollout and shard hashes; no resampling of feature storage is used. Extraction is a separate target forward pass, not generation-time capture.

Let h be the concatenation of the five selected vectors, and $F_0$ the frozen drafter fusion matrix. The learned context is

$$
c=N((F_0+\tfrac{\alpha}{r}BA)h),\qquad
F_0\in\mathbb R^{2560\times12800},\quad
B\in\mathbb R^{2560\times r},\quad A\in\mathbb R^{r\times12800}.
$$

Train r=56, alpha=r, 860,160 parameters; initialize A randomly and B to zero. N is the frozen native RMSNorm. All draft blocks, embeddings, output head and target remain frozen. Target LoRA does not modify embedding/head, so the original tied embedding/head remains valid.

Use unchanged SpecForge `OnlineDFlashModel`, revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. For each example/forward, select up to8 response anchors without replacement. At anchor a, feed `[x_a, MASK×15]` with mask token151669 and block size16; predict $x_{a+k}$, k=1…15. Context access is strictly before a; each noise block is bidirectional internally, isolated from other blocks. Exclude padding, clean anchors and invalid labels:

$$
L_{\mathrm{micro}}=-\frac{\sum_{i,a,k}m_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},
\qquad L_{\mathrm{step}}=\tfrac14\sum_{g=1}^{2}\sum_{b=1}^{2}L_{\mathrm{micro},g,b}.
$$

This is hard-token CE with no MSE, KL or positional loss decay. Dense feature storage does not mean every position supplies a loss: anchors are sampled. Three epochs,1,536 updates, final checkpoint, no dev selection. Two GPUs, microbatch2/GPU, accumulation2, effective batch8. Fused AdamW, LR1e-4, betas(.9,.999), eps1e-8, weight decay0, clipping1, 5% warmup then cosine decay. FP32 trainables and BF16 autocast, seed42, deterministic epoch shard shuffling, local length grouping and per-rank anchor seeds. Optimizer/stream snapshots every100 steps support resumption.

Compress the raw FP32 update $\Delta=BA$ after training: if $\Delta=U\Sigma V^\top$, set $B_2=U_2\Sigma_2$ and $A_2=V_2^\top$ (equivalent factor scaling is allowed). This retains the top two singular directions of the **learned update**, not of $F_0$, and has30,720 factor parameters. No additional training. Evaluate both updates merged into $F_0$ and cast to BF16 in the original DFlash checkpoint format; no extra mapping kernel runs during decoding.

## Measurement contract

vLLM0.28.0+cu129, NVIDIA L40S on node06; BF16, temperature0, top-p1, top-k−1, seed0, thinking disabled. Fifteen draft proposals, maximum context8,192, FLASH_ATTN, batch-invariant execution, synchronous scheduling, compilation mode0 and FULL_DECODE_ONLY graphs, prefix caching disabled. Four independent single-GPU evaluation shards, one request at a time per GPU; maximum four assistant GPUs across all jobs. This measures request-latency acceleration rather than saturated multi-request throughput.

Fresh AR controls use the same target LoRA, prompts and2,048-token cap. Require exact token IDs and finish reasons for each speculative output. Timed intervals include prefill and generation, exclude model setup, warmup, counter queries and separately recorded cold-JIT repeats. For total measured request time T, tokens n, accepted draft tokens A, proposals P and verification iterations V:

$$
\mathrm{tok/s}=n/T,\quad S_{AR}=T_{AR}/T,\quad S_{native}=T_{native}/T,
\quad \tau=1+A/V,\quad \tau_{draft}=A/V,\quad \mathrm{acceptance}=A/P.
$$

Tau includes the verifier bonus and is computed from counters, not a mean of per-prompt ratios. Position survival is $C_k/V$ for k=1…15 and sums to $A/V$. It conditions on positions actually visited by each policy, not paired-prefix prediction accuracy. Speed confidence intervals use10,000 paired prompt bootstrap samples, seed20260908; these do not estimate hardware-trial variation. GPU allocation cost includes collection, extraction, training, checks and evaluation, independently of request timing. Source/recipe hashes and operational validation records live outside experiment_logs.

## Results

| Drafter | Tok/s | vs original | 95% paired CI | vs AR | Acceptance length $\tau$ | Accepted / proposed | Fit seconds | Exact / 128 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| native | 71.17 | 1.0000× | [1.0000, 1.0000] | 2.2161× | 2.5150 | 0.1010 | — | 128 |
| fusion_r56 | 72.70 | 1.0214× | [1.0165, 1.0262] | 2.2636× | 2.5669 | 0.1045 | 229.5 | 128 |
| fusion_svd2 | 72.77 | 1.0225× | [1.0176, 1.0273] | 2.2661× | 2.5682 | 0.1045 | 229.5 (inherited) | 128 |

Adapted-target AR: 32.12 tokens/s, 63,912 output tokens in 1990.10 summed request-seconds. All three speculative pipelines reproduce all 128 AR token sequences and finish reasons. Training: 1536 updates on 2 GPUs, 229.49 seconds (0.1275 GPU-hours); epoch mean CE 4.483794 → 4.410902 → 4.408277. Rank2 retains 99.99009% of the raw update squared Frobenius norm.

Total recorded family allocation: 3.8742 actual GPU-hours (4.1500 conservative charge), including collection, checks, training and evaluation. Setup/warmup and cold-JIT timings are recorded separately; total cost includes them.

The observed gain is modest: about 2.1–2.3% over the original drafter. Rank2 preserves the rank56 result despite retaining only 30,720 factor parameters. This supports compressibility of this learned update, but not a large coding-domain acceleration or a universal domain-adaptation benefit. Prompt-bootstrap intervals exclude 1× in this trial; independent hardware/timing repeats would be needed to establish robustness of such a small latency difference.

Independent Slurm interval audit: maximum 4 simultaneous assistant GPUs; all jobs terminal. First-to-last GPU-job span 83.05 minutes, including bounded checks and orchestration gaps, excluding local download/preparation and final reporting.

Category-level descriptive metrics are also saved in the summary. Each category has only a few prompts, so these are diagnostics rather than independent evidence of category-specific gains.

[Acceptance and paired-latency figure](../experiments/dflash_coding_lora_20260908/results/acceptance_latency.pdf).

All counts, summed timing, cap counts, memory observations, acceptance with and without verifier bonus, confidence intervals and training trajectories are in `experiments/dflash_coding_lora_20260908/results/summary.json`; per-position counts are in `results/acceptance_survival.csv`. Raw IDs/text/references are in `measurements/`; rollouts and dense features remain persisted on node06. Learned factors and summaries are backed up locally. MoE remains on hold; this study evaluates one coding target adapter.
