# DFlash interface adaptation across math and subtitle workloads

All 20 speculative configurations match AR on 128/128 prompts (2,560 exact token-ID and finish-reason comparisons). Math adaptation improves decoding; subtitle adaptation yields no practically substantial gain under this recipe.

## Experimental design

The target is the original BF16 Qwen3-4B, optionally with a frozen target LoRA. The original 537,427,200-parameter DFlash drafter is the starting point for every adaptation. No target weights are trained here. The math adapters are reused from the preceding rank study; two new subtitle adapters are fitted, then one is compressed.

| Evaluation workload | Target | Draft variants |
|---|---|---|
| GSM8K | Math target LoRA | Original; math/subtitle fusion-r56, drafter-wide-r3, compressed fusion-r2 |
| English–Spanish batches | Subtitle target LoRA | Same seven variants |
| GSM8K | Base target without LoRA | Original; math fusion-r56; subtitle fusion-r56 |
| English–Spanish batches | Base target without LoRA | Same three variants |

This gives 20 speculative pipelines, each evaluated on 128 prompts, plus four matching AR controls on node06. The base-target rows hold target weights fixed while changing workload and draft adapter. The own-LoRA rows reflect deployment with the respective target adapter. Cross-workload comparisons do not establish equal sample efficiency: math used 4,096 training examples, subtitles use 1,536, and sequence lengths differ.

## Data and model provenance

The subtitle target adapter is `Hookem22/qwen3-4b-subtitle-es-v4adv-lora`, revision `3b0b976a76472013b9bc99bbae52d11e1c221776`: ordinary rank-16, alpha-16 attention/MLP LoRA. Its published training set is `Hookem22/subtitle-es-v4adv`, revision `56c15228d70ccc8c5d4def53a0c9fcee8aeb30c4`. Python `Random(42)` selects 1,536 of its 1,577 scenes. We retain the system/user messages and generate new target completions; author assistant responses are not training labels. Each training scene contains related subtitle lines.

The prompt is unchanged:

> Translate these subtitles from English to Spanish. Output exactly one Spanish line per source line, and keep every line to 42 characters or fewer.

Evaluation uses `Helsinki-NLP/opus-100`, revision `805090dc28bf78897da9641cdf08b61287580df9`, English–Spanish test split. With Python `Random(20260908)`, select unique, nonempty English single lines of at most 80 characters, excluding all English lines in the author's training set. Group the first 1,024 qualifying lines into 128 batches of eight. These are unrelated sentence batches, **not coherent subtitle scenes**, and do not replicate the author's unavailable 36-scene evaluation. Spanish reference translations are not constrained to 42 characters. We report only explicitly defined formatting diagnostics, not translation fidelity or the author's quality score.

The target adapter was trained on an Unsloth 4-bit derivative; this experiment deploys it on original BF16 Qwen3-4B. This is a declared deviation. The base tokenizer/chat template is used with thinking disabled.

Shared pins are Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c`, DFlash drafter `b74e3a329c4d963783143b1e970d95b002be72bd`, and SpecForge `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`. The frozen math target adapter is `witcheer/qwen3-4b-gsm8k-grpo`, revision `f52e1ed1b3accd404d37a9621db0536dd99bdfc5`. Math evaluation uses the rank study's fixed held-out128 prompt IDs. Full resolved contracts and hashes reside in the experiment's `setup/` and `validation/` directories.

## Training and compression

Generate subtitle target rollouts greedily with a 4,096-new-token cap, stopping normally at EOS. Persist token IDs and text. Replay these exact sequences through the same fixed target plus subtitle LoRA and save **all** selected hidden vectors in BF16. Dense persistence and sampled training anchors are separate: caching every position allows anchors to vary without another target forward pass.

Concatenate five width-2,560 target features from zero-based layers 1, 9, 17, 25, and 33:

$$
h_t=[h_t^{(1)};h_t^{(9)};h_t^{(17)};h_t^{(25)};h_t^{(33)}]\in\mathbb R^{12800},\qquad
c_t=\operatorname{RMSNorm}((F_0+BA)h_t).
$$

For fusion-r56, $F_0\in\mathbb R^{2560\times12800}$ and the draft body, normalization, embedding, and output head stay frozen. Only $B\in\mathbb R^{2560\times56}$, $A\in\mathbb R^{56\times12800}$ train: **860,160 parameters**. LoRA alpha equals rank, so its scaling is one; dropout and bias adaptation are disabled. PEFT initializes B to zero and A randomly. For drafter-wide-r3, rank-3 updates instead train q/k/v/o and gate/up/down projections in all five draft blocks, also exactly **860,160 parameters**; fusion stays frozen. Both variants use original frozen base embedding/head weights, never target LoRA wrapper objects.

Use the pinned upstream `OnlineDFlashModel` DFlash token-CE objective. Each forward samples eight eligible response anchors uniformly without replacement. At anchor a, the draft input is $[x_a,\mathrm{MASK},\ldots,\mathrm{MASK}]$, with 15 mask tokens (ID 151669), and predicts the following 15 response tokens. Target context is strictly before the anchor; each block's noise positions attend bidirectionally within that block, not across blocks. Padding, out-of-range positions, and non-response labels are excluded. For valid supervised pairs $\mathcal V$ in a local microbatch:

$$
\mathcal L_{\mathrm{micro}}(\theta)
=-\frac{1}{|\mathcal V|}\sum_{(a,k)\in\mathcal V}
\log p_\theta(x_{a+k}\mid h_{<a},[x_a,\mathrm{MASK}^{15}]),\quad k=1,\ldots,15.
$$

There is no feature MSE, KL, reward term, or positional loss decay. `loss_decay_gamma=None`, `objective_chunk_blocks=2`. With two GPUs, microbatch two per GPU, and two accumulation steps, each optimizer update averages four locally token-normalized microbatch losses. This is not one global token-normalized loss when valid-token counts differ.

Three epochs over 1,536 examples give **576 optimizer updates**, effective example batch eight. Both fits use seed 42, fused AdamW, peak LR $10^{-4}$, betas (0.9, 0.999), epsilon $10^{-8}$, weight decay zero, gradient clipping one, 5% warmup followed by cosine decay, FP32 trainable parameters and BF16 forward computation. Shards and examples are shuffled reproducibly, with length bucketing within shards. Use the final checkpoint; no dev-set selection. Two two-GPU fits may execute simultaneously, with four assistant GPUs maximum overall.

Compression takes the raw FP32 learned update $\Delta F=BA$, computes its leading two left singular directions $U_2$ through the eigendecomposition of $\Delta F\Delta F^\top$, and exports

$$
\Delta F_2=U_2(U_2^\top\Delta F),\qquad
F_{\mathrm{export}}=\operatorname{BF16}(F_0+\Delta F_2).
$$

TF32 is disabled for this computation. The compact factors contain **30,720 parameters**, but require the rank-56 fit first; they are not a directly trained rank-2 model. All benchmark exports are merged BF16 weights. Thus these timings do not measure dynamic adapter switching or shared-base serving memory savings.

## Evaluation and interpretation rules

Use vLLM0.28.0+cu129, PyTorch2.13.0+cu129, Transformers5.16.1 and PEFT0.20.0 on NVIDIA L40S. Temperature0, top-p1, top-k−1, seed0, thinking disabled, maximum2,048 new tokens and15 speculative proposals per iteration. FLASH_ATTN, compilation mode0, FULL_DECODE_ONLY CUDA graphs, context capacity5,120, max sequences16, batched-token budget8,192, memory fraction0.8, prefix caching off. The validated runtime keeps target LoRA state isolated from the frozen drafter embedding/head, enables batch-invariant execution, and uses synchronous scheduling. Timings measure one request at a time per GPU, including prefill and decode but excluding model startup, warmup and counter collection. Four pipelines may run on separate GPUs. All AR/native and adapted-draft timing measurements use node06 NVIDIA L40S. Training uses node07 L40S; the target and draft checkpoints are identical across variants.

For summed measured prompt times, report $S_{\mathrm{original}}=T_{\mathrm{original\ draft}}/T_{\mathrm{adapted\ draft}}$ and $S_{\mathrm{AR}}=T_{\mathrm{AR}}/T_{\mathrm{adapted\ draft}}$. Every speculative output must match its corresponding AR token IDs **and finish reason**, first on eight prompts and then all 128, before its speedup is accepted.

If N is the number of verification iterations and $C_k$ counts iterations accepting at least k draft tokens, report:

$$
P(L\ge k)=C_k/N,\qquad
\mathbb E[L]=\sum_{k=1}^{15}C_k/N,\qquad
\tau=1+\mathbb E[L].
$$

Here L counts accepted draft tokens; the usual acceptance length tau includes one verifier bonus token. End-of-sequence clipping can make emitted tokens per iteration differ. Native vLLM counters are sampled outside timed generation. Check monotonicity of C, $C_1\le N$, and that their sum equals the scalar accepted-token count. The plotted survival curves pool verification steps; they are not an unweighted mean over prompts.

Paired prompt bootstraps use 10,000 resamples, seed 20260908, and the ratio of summed latencies. Their intervals describe prompt variation conditional on this timing trial, not repeated-run hardware noise. Formatting success requires exactly the source number of nonempty output lines and at most 42 Unicode characters per line. A format pass does not establish a correct translation.

## Complete results and training records

Collection produced 1,536 subtitle examples and 319,221 response tokens (207.8/example), with zero cap terminations. All cached features are finite and agree with source IDs/hashes. Math and subtitle fitting datasets contain4,096 and1,536 examples respectively; comparisons do not establish equal data efficiency. The final table uses24 configurations including four AR references. `math_*` and `subtitle_*` label the draft update's training workload.

| Cohort / target | Draft | Tokens | Seconds | Tok/s | Tau | vs native | vs AR |
|---|---|---:|---:|---:|---:|---:|---:|
| math/math | AR | 19,070 | 610.995 | 31.21 | — | 0.2557× | 1.0000× |
| math/math | original | 19,070 | 156.222 | 122.07 | 4.4771 | 1.0000× | 3.9111× |
| math/math | math_fusion | 19,070 | 129.357 | 147.42 | 5.4650 | 1.2077× | 4.7233× |
| math/math | math_body | 19,070 | 127.991 | 148.99 | 5.4827 | 1.2206× | 4.7737× |
| math/math | math_rank2 | 19,070 | 129.267 | 147.52 | 5.4601 | 1.2085× | 4.7266× |
| math/math | subtitle_fusion | 19,070 | 151.635 | 125.76 | 4.6076 | 1.0302× | 4.0294× |
| math/math | subtitle_body | 19,070 | 154.769 | 123.22 | 4.5002 | 1.0094× | 3.9478× |
| math/math | subtitle_rank2 | 19,070 | 151.074 | 126.23 | 4.6043 | 1.0341× | 4.0443× |
| subtitle/subtitle | AR | 12,310 | 397.316 | 30.98 | — | 0.5443× | 1.0000× |
| subtitle/subtitle | original | 12,310 | 216.273 | 56.92 | 2.0573 | 1.0000× | 1.8371× |
| subtitle/subtitle | math_fusion | 12,310 | 218.622 | 56.31 | 2.0281 | 0.9893× | 1.8174× |
| subtitle/subtitle | math_body | 12,310 | 216.268 | 56.92 | 2.0541 | 1.0000× | 1.8371× |
| subtitle/subtitle | math_rank2 | 12,310 | 217.931 | 56.49 | 2.0291 | 0.9924× | 1.8231× |
| subtitle/subtitle | subtitle_fusion | 12,310 | 214.472 | 57.40 | 2.0652 | 1.0084× | 1.8525× |
| subtitle/subtitle | subtitle_body | 12,310 | 215.045 | 57.24 | 2.0511 | 1.0057× | 1.8476× |
| subtitle/subtitle | subtitle_rank2 | 12,310 | 214.892 | 57.28 | 2.0616 | 1.0064× | 1.8489× |
| math/base | AR | 19,918 | 542.645 | 36.71 | — | 0.2593× | 1.0000× |
| math/base | original | 19,918 | 140.708 | 141.56 | 4.6225 | 1.0000× | 3.8565× |
| math/base | math_fusion | 19,918 | 118.148 | 168.59 | 5.5537 | 1.1909× | 4.5929× |
| math/base | subtitle_fusion | 19,918 | 137.255 | 145.12 | 4.7367 | 1.0252× | 3.9536× |
| subtitle/base | AR | 11,517 | 314.039 | 36.67 | — | 0.6237× | 1.0000× |
| subtitle/base | original | 11,517 | 195.870 | 58.80 | 1.9063 | 1.0000× | 1.6033× |
| subtitle/base | math_fusion | 11,517 | 194.613 | 59.18 | 1.9199 | 1.0065× | 1.6137× |
| subtitle/base | subtitle_fusion | 11,517 | 195.991 | 58.76 | 1.9123 | 0.9994× | 1.6023× |

Every row matches128/128 matching AR outputs. AR has no speculative acceptance statistic. Counts, draft-only means, acceptance rates, finish counts, allocation memory and setup times are in the machine-readable table. TTFT/TPOT were not recorded for these LoRA studies.

| Fit | Parameters | Steps | GPUs | Fit s | Fit GPU-h | Epoch-average loss |
|---|---:|---:|---:|---:|---:|---|
| full/draft_r3 | 860,160 | 576 | 2 | 85.266 | 0.0474 | 5.188511 → 4.920046 → 4.854699 |
| full/fusion_r56 | 860,160 | 576 | 2 | 69.681 | 0.0387 | 5.097506 → 4.939624 → 4.899751 |

## Interpretation

Math fusion-r56 gives1.2077× native speed, compressed rank2 gives1.2085×, and body-r3 gives1.2206×. Subtitle fusion gives1.0084× (paired prompt95% interval[1.0002,1.0163]), compressed rank2 gives1.0064×, and body-r3 gives1.0057×. This sub-1% subtitle effect is not a material deployment improvement or an independent hardware-repeat result. Shared-base-target subtitle fusion gives0.9994× and tau1.9123 versus1.9063.

Cross-workload transfer is asymmetric: subtitle fusion gives1.0302× on math with its LoRA target and1.0252× on base-target math; math fusion gives0.9893× on subtitle-LoRA decoding and1.0065× on base-target subtitles. This does not support a universal domain-independent gain. Different training sample counts and coherent-scene versus unrelated-batch distribution shift remain confounds.

The subtitle fusion update retains99.9846% squared norm after rank2 compression despite negligible decoding improvement. Spectral concentration alone is therefore not evidence of a useful adaptation. Its30,720 stored factors inherit the860,160-parameter source fit; no direct rank2 subtitle fit is included.

## Acceptance positions and task diagnostic

| Workload/target | Draft | P(L≥1) | P(L≥2) | P(L≥4) | P(L≥8) |
|---|---|---:|---:|---:|---:|
| Math/math LoRA | Original |0.7633|0.5934|0.3418|0.1533|
| Math/math LoRA | Math fusion |0.8309|0.6788|0.4619|0.2246|
| Math/math LoRA | Math rank2 |0.8302|0.6779|0.4632|0.2247|
| Subtitles/subtitle LoRA | Original |0.4614|0.2108|0.0492|0.0249|
| Subtitles/subtitle LoRA | Subtitle fusion |0.4667|0.2100|0.0503|0.0246|
| Subtitles/subtitle LoRA | Subtitle rank2 |0.4659|0.2088|0.0504|0.0247|

Math gains extend across the draft block; subtitle curves nearly overlap. Complete15-position counts, survival probabilities and accepted-length histograms0–15 are retained in the workload `results/analysis.json` and `acceptance_positions.csv`.

![Acceptance survival curves](../experiments/dflash_workload_transfer_20260908/results/acceptance_positions.png)

The base target satisfies the declared line-count/42-character formatting contract on6/128 requests(4.69%); subtitle LoRA passes56/128(43.75%), a39.06-percentage-point increase. Outputs are identical across draft variants for each target. Manual inspection confirms representative formatting counts but also finds omissions and awkward translations. This is **not translation accuracy or the author's score**. The target changes formatting substantially while its tested small draft adaptations provide almost no latency gain.

## Cost

The two subtitle training loops take69.681 and85.266seconds on two GPUs each,0.0861 GPU-hours combined, excluding setup/export, generation and capture. Total experimental family cost is4.5267 actual GPU-hours,4.9833 after per-job minute rounding; these broader costs include reference measurements, validation and orchestration. The final four-GPU evaluation allocation lasts41m05s and uses2.7389 GPU-hours, including model startup and allocation time after shorter workers finish. Summed prompt times are not job elapsed time or four-GPU saturated throughput.

All original rollouts, dense feature shards, trained factors and merged exports are retained on node07; final evaluation records and copied exports are on node06. Both use `/tmp/yashas.kotre/spec_decode`; local source and compact records are in the repository. Node-local scratch is temporary storage.

## Reproduction and complete metrics

The [canonical collection](../experiments/dflash_lora/README.md) groups the selected sources in `src/workload/`, shared inference in `src/runtime/`, source/prompt/data pins in `provenance/`, and backing artifacts in `artifacts/workload/`. [Metric CSV](../experiments/dflash_lora/results/metrics.csv), [training CSV](../experiments/dflash_lora/results/training.csv) and their JSON equivalents include accepted/proposed counts, verification steps, draft-only means, acceptance rates, finish counts, available allocation/setup metrics, training losses/costs and paired-prompt intervals. Shared controls retain explicit source identities and are not independent timing repetitions.
