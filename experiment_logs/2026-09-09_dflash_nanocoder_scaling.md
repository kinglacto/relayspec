# NanoCoder: continued fusion training with more examples and longer rollouts

Test whether NanoCoder's modest initial gain improves through additional fusion-only training. Every target call uses the same BF16 Qwen3-4B plus NanoCoder LoRA. Preserve the original completed experiment and its checkpoint; run three predeclared continuations with identical final-checkpoint selection. No target fine-tuning, draft-body adaptation, MoE training or mixture deployment is included.

## Fixed contract and data

Use the exact models, adapter, system prompt, tokenizer and nonthinking contract from [the initial study](2026-09-09_dflash_nanocoder.md). Target adapter revision `f078bfc2722bdb7bf644906cc7d81662ab3de9d2`; base revision `1cfa9a7208912126459214e8b04321603b3df60c`; native DFlash revision `b74e3a329c4d963783143b1e970d95b002be72bd`. BF16 base differs from the publisher's quantized training base, consistently across all conditions.

CodeAlpaca source revision `798c567f69c8f4b12fc191015e59ee34e9afe00d` contains 18,019 source-train prompts. Select 18,016 for full 32-example shards, using the same deterministic ordering as the initial experiment; the original 4,096 are its exact prefix. The 128 source-test prompts are unchanged and disjoint by prompt hash. Publisher prompt strings remain verbatim; exact messages/IDs reside in setup. Target-training overlap with this source is unknown; this is not an independently held-out coding-accuracy benchmark.

All generation is greedy temperature 0/top_p1/top_k−1/seed0. Long conditions raise the response cap from 4,096 to 16,384, with 20,480 maximum context and EOS enabled. Reuse original natural-stop outputs and compatible dense feature shards; regenerate previously capped prompts and require exact agreement with every original output prefix. Generate new prompts with disjoint one-GPU vLLM workers, continuous batching up to 16 sequences. Three large partitions and three subdivisions of the fourth fill available GPU slots under the four-GPU cap; later jobs persist finished RequestOutput values through a custom observer of the unchanged upstream engine loop, checked against canonical return values and saved reference prefixes. Capture dense BF16 features after target layers [1,9,17,25,33] on actual adapted-target tokens and persist them with source hashes. Hard links reuse unchanged shards; summed feature bytes are logical size, not incremental physical disk use.

A bounded extended example repeats an HTML paragraph to 16K. It is retained as actual target behavior, not as useful complex code. Longer caps need not create longer natural answers or richer supervision. No quality-based filtering of target outputs is introduced. All 4,096 overlapping cached prefix feature sequences were compared and are bitwise identical between the original and extended collections; the added future continuation does not alter those features.

## Three continued fits

All fits start independently from the same initial final fusion factors (SHA256 `796caf147d18fe6478c84db04ab60252692120be3cac46ceba699878aff3526b`). Reset AdamW and its schedule for each continuation. The control distinguishes more optimization from more data:

| Fit | Training prompts | Response cap | Additional epochs | Additional updates |
|---|---:|---:|---:|---:|
| Control |4,096 original|4,096|3|1,536|
| Longer rollouts |4,096 original|16,384|3|1,536|
| Expanded data |18,016 nested|16,384|3|6,756|

Use $c=N_0[(F_0+BA)h]$, $F_0\in\mathbb R^{2560\times12800}$, $B\in\mathbb R^{2560\times56}$, $A\in\mathbb R^{56\times12800}$, alpha/r=1; 860,160 trainable parameters. Only the existing fusion factors are updated. Target, draft body, embeddings/head and normalization remain frozen. Export folds BA into BF16 F0 without an extra standalone layer.

Unchanged SpecForge DFlash source `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef` supplies masks and loss. Each example samples up to 8 response anchors, clean anchor + 15 mask tokens (ID 151669), strictly prior target context and isolated bidirectional draft blocks. Predict same-position target-generated labels; exclude anchor/padding/out-of-range slots:

$$L_{micro}=-\frac{\sum_{i,a}\sum_{k=1}^{15}m_{iak}\log q_{A,B}(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k}m_{iak}},\qquad L_{step}=\tfrac14\sum_{g=1}^2\sum_{b=1}^2L_{micro,g,b}.$$

No hidden MSE, teacher-logit KL or position decay. Dense feature storage is distinct from the 8 sampled training anchors: a longer response increases their available range, not their count. Only 21/4,096 (0.51%) original examples change when the cap rises; the other 99.49% already stopped naturally. The cap intervention therefore adds many stored tokens but changes only a small fraction of examples sampled by this recipe. Two-GPU DDP, microbatch 2/GPU, accumulation 2/global batch 8, seed 42; FP32 factors/BF16 forward; AdamW LR 1e−4, betas(.9,.999), eps 1e−8, weight decay 0, clip 1, 5% warmup/cosine; same shard and length-bucket ordering. Three additional epochs, final checkpoint only, no dev selection. This is continuation from trained factors with a reset optimizer, not fresh fitting or uninterrupted optimizer-state resumption. Bounded long-context CE, causal feature checks and actual continued updates precede scaling.

## Evaluation

Fresh vLLM 0.28.0/L40S standalone measurements use native DFlash, the initial fitted checkpoint, and all three continued checkpoints. Exactly the same 128 NanoCoder prompts, response cap 2,048, nonthinking greedy settings and 15 proposals are used. Reuse saved actual-target AR token references and AR timing; AR-relative speeds therefore inherit the earlier timing trial. All new speculative outputs must match reference token IDs and finish reasons exactly. No training overlaps timed evaluation. Per-request timing includes prefill+decode, excludes setup/warmup/cold compilation; one active request per GPU. These are latency measurements, not concurrent-client serving throughput.

For $T_v=\sum_i t_{vi}$, speedups are $T_{native}/T_v$ and $T_{initial}/T_v$. Throughput is generated tokens/$T_v$. Mean acceptance length $\tau=1+A/V$ includes the verifier token; draft-only length=A/V; acceptance fraction=A/P. Confidence intervals are 10,000 paired-prompt bootstrap resamples, seed 20260909; they do not measure repeated hardware or training-seed variability.

| Condition | Tok/s | vs native | vs initial fit | vs AR (inherited timing) | Mean τ | Acceptance fraction | Incremental fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
|Native|139.59|1.0000×|0.9847×|4.4815×|5.0415|26.94%|—|
|Initial fit|141.76|1.0156×|1.0000×|4.5514×|5.1320|27.55%|—|
|More optimization|143.60|1.0288×|1.0130×|4.6106×|5.1863|27.91%|199.8|
|Longer rollouts|142.88|1.0236×|1.0079×|4.5872×|5.1684|27.79%|220.8|
|Expanded data|145.61|1.0431×|1.0271×|4.6749×|5.2693|28.46%|935.6|

All **640 new speculative requests** match AR exactly. The expanded collection contains **5,260,572 response tokens**, 72 capped responses and **161.62GB** logical dense feature shards.

Median/p99 response lengths are **195/853 tokens**. Capped cases contribute **22.42%** of all response tokens. Of 21 originally capped continuations, 18 remain capped at 16K; three stop at 4,538/5,056/6,816 tokens. The original 4,096-example subset gains 225,306 response tokens.

A descriptive string audit finds 20 outputs with at least 20 consecutive identical nonempty lines (19 capped). Manual examples also show repeated alternating code fragments and very long numeric literals, which that simple statistic does not capture. The three newly natural-stopping extensions contain lengthy advice/explanations. These observations do not constitute a coding-quality score or an exclusion rule; every output is retained.

- control: vs-native 95% interval [1.0186,1.0405]×; epoch mean microbatch CE 1.9657 → 1.9601 → 1.9642; 0.1110 fitting GPU-hours.
- long: vs-native 95% interval [1.0131,1.0355]×; epoch mean microbatch CE 1.9690 → 1.9622 → 1.9661; 0.1227 fitting GPU-hours.
- scale: vs-native 95% interval [1.0312,1.0567]×; epoch mean microbatch CE 1.9633 → 1.9288 → 1.9228; 0.5198 fitting GPU-hours.

## Fixed-prefix comparison

Repeat the original diagnostic at exactly the same saved features, anchors and labels; no new target outputs or checkpoint selection. Full method and initial results: [NanoCoder diagnosis](2026-09-09_dflash_nanocoder_diagnosis.md).

| Checkpoint | CE | Top1 | All15 agreement | Fixed-prefix draft length | Correction mean energy |
|---|---:|---:|---:|---:|---:|
|original|1.9465|53.10%|10.29%|4.9844|90.97%|
|control|1.9252|53.74%|10.41%|5.0811|87.71%|
|long|1.9242|53.77%|10.53%|5.0723|87.35%|
|scale|1.8739|55.30%|11.93%|5.3965|74.40%|

## Interpretation

The expanded-data fit is the strongest predeclared row: 1.0431× native and 1.0271× the initial fit. It remains below the strict 1.10× deployment gate, so no mixture benchmark is launched. Extra optimization alone improves the initial checkpoint; extra rollout length does not improve on that control.

- long vs control: 0.9949×, paired-prompt 95% interval [0.9925, 0.9974]×.
- scale vs control: 1.0139×, paired-prompt 95% interval [1.0068, 1.0213]×.
- scale vs long: 1.0191×, paired-prompt 95% interval [1.0120, 1.0264]×.

These intervals describe prompt resampling within one timing trial. In particular, the roughly 0.5% long-versus-control difference is too small to call a robust hardware-independent regression without repeated timings. The expanded-data improvement also includes a larger optimizer-update budget.

The expanded fit improves fixed-prefix CE from 1.9465 to 1.8739 and top-1 agreement from 53.10% to 55.30% relative to the initial fit. Against native, it converts 1,194 wrong predictions to correct and 537 correct predictions to wrong; the initial fit gives 916 and 554. It extends beyond the native first failure on 275/827 native-failed anchors versus 180/827 initially, while producing an earlier failure on 101/1,024 anchors versus 102 initially. Thus the gain is not merely lower confidence loss on unchanged predictions. Nevertheless, still-wrong positions contribute 82.9% of the expanded fit’s net CE reduction relative to native (99.0% initially). First-failure errors remain the main acceptance bottleneck. These diagnostic anchors are uniformly distributed across saved responses; their accepted lengths are not estimates of the live verifier’s visitation distribution.

The correction becomes less dominated by a single direction: top singular-direction energy of BA falls from 99.64% initially to 83.99%, and top-two energy from 99.99% to 94.38%. On actual response features, mean-correction energy falls from 90.97% to 74.40%, while correction/native-fusion energy rises from 1.28% to 1.52%. This is consistent with a more input-dependent adjustment after scaling, but is descriptive geometry, not a causal intervention or evidence of new coding capability in the target. All target outputs are unchanged.

![NanoCoder scaling comparison](../experiments/dflash_nanocoder_scale_20260909/results/scaling_summary.png)


Total incremental allocation, including the associated diagnosis and bounded checks: **5.6536 GPU-hours**, peak 3 GPUs, allocation span 158.78 minutes. Raw records are in `results/resource_audit.json`; inherited initial-run costs are not charged again.

This is one fixed recipe and seed on an already examined 128-prompt set. Report every predeclared final checkpoint; a best observed row is exploratory, not independent confirmation or an upper bound on achievable coding adaptation. A higher cap changes only capped continuations and can add repetition. Expanded data also increases optimizer updates; the original-data control measures extra optimization at the small-data budget, not a fully compute-matched 18K comparison.

Artifacts: `experiments/dflash_nanocoder_scale_20260909`. `prepare_data.py`, `prepare_remote.py`, `generate.py`, `capture.py`, `import_gate.py`, `train.py`, `model.py`, `runtime.py`, `evaluate_variants.py` and `pipeline.py` specify the experiment. `setup/source_manifest.json` pins local source hashes; setup recipes and manifests pin inputs. Raw rollouts are backed up locally; dense features remain persisted remotely. Checkpoints and raw measurements are backed up locally. `collect.py` enforces exact output agreement and preserves acceptance counters/survival, bootstrap intervals and setup timings in `results/summary.json`. Probe records retain labels, predictions, margins, losses and first-failure transitions. No mixture benchmark is part of this study.
