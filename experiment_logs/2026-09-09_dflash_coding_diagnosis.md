# Why Rust and CS benefit less from fusion adaptation

Rust and CS are different regimes. Rust remains hard for this drafter: the fitted fusion update reduces token CE but changes very few wrong argmax predictions into correct ones. CS already has long native acceptance blocks; its substantial CE improvement produces a smaller change in uninterrupted correct proposals. Neither result implies that the mapper does nothing, or that all coding workloads behave alike.

## Fixed models and inherited training

All comparisons use the **same adapted target within each domain**, native Qwen3-4B DFlash, and that domain's final fusion-r56 checkpoint. Math uses witcheer/qwen3-4b-gsm8k-grpo, KiCad AbijahKaj/qwen3-4b-kicad-netlist, Rust sylvester-francis/rust-mentor-4b. CS uses Irfanuruchi/Qwen3-4B-Computer-Science-AWQ: a complete compressed-tensors INT4 W4A16 checkpoint, not a loadable target LoRA. No base-target deployment baseline is substituted.

For five target layers [1,9,17,25,33], concatenate $h\in\mathbb R^{12800}$. The frozen native fusion $F_0\in\mathbb R^{2560\times12800}$ is adapted as

$$
 c=N_0[(F_0+\gamma BA)h],\quad A\in\mathbb R^{56\times12800},\quad B\in\mathbb R^{2560\times56}.
$$

The inherited fits use $\alpha/r=1$, 860,160 trainable parameters, random A/zero B, and frozen target, draft body, normalization, embedding/head. Each fit uses 4,096 actual adapted-target greedy training continuations capped at4,096 response tokens, dense five-layer BF16 features, three epochs/1,536 optimizer updates, final checkpoint, seed42. Two GPUs, microbatch2/GPU, accumulation2/globalbatch8; FP32 trainables/BF16 forward; AdamW LR1e−4, betas(.9,.999), eps1e−8, weightdecay0, clip1, 5%warmup/cosine. Eight randomly sampled response anchors/example; block16 consists of a clean anchor plus15 masks151669. Blocks see strictly prior target context and bidirectional attention within their own block.

$$
 L_{\rm micro}=-\frac{\sum_{i,a,k=1}^{15}m_{iak}\log q_\theta(x_{i,a+k}\mid h_{i,<a},x_{i,a},\mathrm{MASK}^{15})_k}{\sum_{i,a,k=1}^{15}m_{iak}},\qquad
 L_{\rm step}=\tfrac14\sum_{g=1}^{2}\sum_{b=1}^{2}L_{\rm micro,g,b}.
$$

No hidden-state MSE, teacher-logit KL, or position decay. Inherited fit times on2GPUs: math179.8s, KiCad636.9s, Rust229.5s, CS290.5s. **This diagnostic performs no new training or target generation.**

## Diagnostic design

Reuse all128 saved exact-AR-matching live requests/domain. Speed is summed native request seconds divided by summed mapped seconds; $\tau$=1+accepted draft tokens/verification steps includes the verifier bonus. These are one-request-at-a-time measurements, not concurrent-server throughput. Timing includes prefill and decoding, excludes setup/warmup; native and mapped use identical nonthinking greedy target outputs. Rust/CS/math response cap2048; KiCad8192, inherited from the respective completed studies. Cross-domain speeds are not a controlled workload comparison.

For new fixed-prefix measurements, sort each128-row held-out set by response length and choose32 uniformly spaced ranks, including both extremes. Retain each prompt and at most the first4096 actual response tokens. Capture dense adapted-target features through vLLM's canonical Qwen forward, then score up to8 evenly spaced response anchors per example using unchanged SpecForge DFlash blocks. The clean anchor is not scored; pad/out-of-range positions are excluded. Compare $\gamma\in\{0,.5,1,2\}$ at **identical anchors and labels**, measuring valid-token-weighted CE, top1 agreement, target-logit margin, and uninterrupted prefix agreement. This is an offline prediction diagnostic, not a new live acceptance or speed benchmark.

A separate16-row training diagnostic selects the first row from uniformly spaced cached training shards, disjoint from held-out IDs; it compares $\gamma=0,1$. It is a small descriptive training sample, not a matched train/test generalization estimator. No checkpoint selection or fitting uses either diagnostic.

Source contracts, token IDs, selection, checkpoint hashes: `experiments/dflash_coding_diagnosis_20260909/setup/contract.json` and `setup/*_eval.json`. Canonical draft source is unchanged SpecForge revision953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef. Base Qwen revision1cfa9a7208912126459214e8b04321603b3df60c; draft revisionb74e3a329c4d963783143b1e970d95b002be72bd. Target/data revisions remain those pinned in the linked parent studies. Native manual CE was checked against upstream loss on bounded shortest/longest examples and training examples. Features, source IDs and hashes persist on node06. CS fixed-length future-token interventions and repeats are exact; changing sequence length gives up to0.00618 relative-L2 feature variation in the bounded INT4 check. Treat small CS geometric differences cautiously; this does not alter the saved exact-output deployment comparisons.

## Results

| Domain | Live speed vs native | Native $\tau$ → mapped $\tau$ | Held-out CE native → mapped | Top1 agreement native → mapped | Fixed-prefix all15 agreement native → mapped |
|---|---:|---:|---:|---:|---:|
| Math |1.2007×|4.4771 → 5.4650|3.0737 → 1.8731|47.16% → 53.76%|6.98% → 9.77%|
| KiCad |1.2653×|5.9526 → 7.5048|2.1279 → 1.3418|61.47% → 71.85%|13.39% → 43.30%|
| Rust |1.0193×|2.5150 → 2.5669|4.8790 → 4.4345|24.35% → 24.94%|1.79% → 1.34%|
| CS |1.0424×|8.9293 → 9.2884|2.4411 → 1.6725|57.32% → 60.97%|16.41% → 18.46%|

The live speed figures reuse the shared-domain MoE controls for the first three rows and standalone CS controls; modest timing differences from other reports reflect different valid timing trials. All live output IDs and finish reasons match within each pair. Offline all15 agreement only counts anchors with15 valid future tokens. It differs from live survival because it samples different prefixes and, for long KiCad responses, only the first4096 tokens.

| Domain | Held-out CE $\gamma=0 / .5 / 1 / 2$ | Training diagnostic CE $\gamma=0\to1$ | Wrong→correct / correct→wrong tokens |
|---|---|---|---:|
| Math |3.0737 / 2.0863 / 1.8731 / 2.1910|3.5272 → 2.0137|368 /146|
| KiCad |2.1279 / 1.4733 / 1.3418 / 1.8381|1.6701 → 1.1223|431 /79|
| Rust |4.8790 / 4.5278 / 4.4345 / 4.7002|5.3384 → 4.7368|131 /111|
| CS |2.4411 / 1.9059 / 1.6725 / 2.1352|3.0306 → 2.0272|223 /105|

Rust has2,435 valid positions wrong in both conditions, against only20 net corrected positions. Its entire net CE improvement is accounted for by probability changes on still-wrong predictions, partly offset by changes elsewhere. Thus **lower CE is not enough to improve greedy acceptance**. The weakness appears on training prefixes too, so this small sample does not support a simple held-out-only failure explanation. Doubling the update worsens CE and top1: insufficient update magnitude is not supported by this intervention.

CS is not the same failure. Its native live $\tau$ is already8.93; mapped $\tau$ gains0.36. At fixed anchors, CE falls31.5% but top1 rises3.65 percentage points, with118 net corrected tokens. Much of its CE improvement also occurs without changing argmax. The native live first-proposal rejection rate is12.35%, versus43.54% for Rust. CS is already an effective speculative pipeline; 4.24% is an incremental gain, not total speedup over AR. Long/capped outputs also matter: the saved natural-stop subset improves1.0643× versus1.0299× on capped outputs. These are descriptive subsets, not causal quality labels.

For KiCad, fixed-prefix first-token agreement rises94.92%→95.31%, although live first-position survival falls72.77%→69.19%. The longer mapped blocks visit different subsequent prefixes. Comparing unpaired live visit distributions would therefore give a misleading first-token interpretation; the large same-prefix all15 gain is the clearer mechanism here.

## What this supports

The observed bottleneck is weak conversion of CE improvement into contiguous greedy matches, especially for Rust. It is not evidence that fusion adaptation cannot work on coding. Existing [Rust capacity experiments](2026-09-09_dflash_coding_architectures.md) already tested fusion-r224, full fusion, five full maps and draft-body LoRA: best exploratory gain was1.0662×, and matched-budget body adaptation exceeded fusion LoRA. Increasing fusion rank alone is therefore not a compelling next step. A position/first-rejection-aware objective or body adaptation is more directly motivated, but neither is proved superior by this diagnostic.

CS's full-checkpoint fine-tuning and INT4 quantization are confounded. These results do not identify which causes its feature shift, establish target coding accuracy, or prove the drafter has reached a capacity limit. Fixed-anchor labels include errors in the actual target's own outputs; agreement is not task correctness. Small offline samples and reused architecture exploration do not supply independent statistical confirmation.

Artifacts: `results/saved_analysis.json`, `saved_metrics.csv`, `saved_survival.csv`, `saved_per_prompt.csv`, `probe_*.json`, `fixed_prefix_summary.json`, `token_transitions.json`. `capture.py`, `probe_model.py`, `probe.py`, `analyze_saved.py`, `summarize.py` specify the full diagnostic; raw anchor labels/predictions/margins are retained. The separate fusion-interpretability study tests the direction of the correction rather than assuming it restores base features.

![Fixed-prefix agreement](../experiments/dflash_coding_diagnosis_20260909/results/fixed_prefix_survival.png)

Incremental allocation: **0.1833 actual GPU-hours**, peak4GPUs; allocation span15.97 minutes including validation and orchestration. Complete allocation accounting is retained in `results/resource_audit.json`; inherited fitting/benchmark costs are not charged again.

Target/data revisions: `experiments/dflash_coding_diagnosis_20260909/setup/provenance.json`. Hardware/runtime: node06 NVIDIA L40S, installed vLLM0.28.0+cu129, BF16 draft; capture runtime and probe source hashes are pinned in each family’s `setup/source_manifest.json`.
