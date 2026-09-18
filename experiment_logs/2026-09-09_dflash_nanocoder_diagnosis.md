# NanoCoder: where fusion adaptation helps and fails

The completed fusion-r56 model improves prediction probabilities more than uninterrupted exact drafting. On all128 held-out prompts, fixed-prefix CE falls2.2607→1.9465, while top1 agreement rises50.39%→53.10%. Approximately99.0% of the **net summed CE reduction** occurs on positions wrong in both conditions. This is an accounting decomposition, not a claim that99% of predictions are wrong.

## Fixed experiment and method

Target is BF16 Qwen3-4B plus `usernamebetter/nanocoder-v1`, revision `f078bfc2722bdb7bf644906cc7d81662ab3de9d2`. Native DFlash and the completed fusion-r56 checkpoint are exactly those in [the standalone study](2026-09-09_dflash_nanocoder.md). That report pins base/draft/data revisions and the full training recipe. The fusion checkpoint SHA256 is `796caf147d18fe6478c84db04ab60252692120be3cac46ceba699878aff3526b`. No new fit or target continuation is used in this diagnostic.

Reuse all128 saved CodeAlpaca evaluation continuations (28,332 generated tokens; every request stopped naturally). Capture dense BF16 adapted-target features after layers[1,9,17,25,33] on exactly these saved tokens using canonical vLLM Qwen forward. This is always the NanoCoder-adapted target. Use unchanged SpecForge DFlash blocks, revision `953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef`, with a custom diagnostic selection of up to8 evenly spaced response anchors from first response token to penultimate token. There are1,024 anchors and13,370 valid prediction positions. The clean anchor is excluded; padding/out-of-bounds labels are excluded; blocks see strictly prior target features and their own bidirectional masked block.

For each identical anchor, compare native fusion and the exported-style BF16 merged fusion:

$$
F'=F_0+BA,\quad F_0\in\mathbb R^{2560\times12800},\quad B\in\mathbb R^{2560\times56},\quad A\in\mathbb R^{56\times12800},\quad\alpha/r=1.
$$

The inherited training optimized only A/B using actual target hard-token CE through the frozen draft body. It used4,096 target-generated continuations, cap4,096,3epochs/1,536updates,8 random anchors/example, globalbatch8, AdamW1e−4, seed42 and the final checkpoint. This diagnostic changes neither model nor loss. Manual per-token CE agrees with the upstream masked objective on bounded shortest/longest cases. Store labels, predictions, valid masks, margins and CE for each anchor under both conditions.

With actual target label y, record $-\log q(y)$, whether $\arg\max q=y$, and prefix survival $s_k=\prod_{j=1}^k\mathbf1[\arg\max q_j=y_j]$. Fixed-prefix accepted draft length is $\sum_{k=1}^{15}s_k$ over available labels, without a verifier bonus. All15 agreement is computed only where15 labels are available. These anchors differ from live verifier visits, so the offline lengths are not replacements for live acceptance metrics.

## Results

| Metric | Native | Fusion-r56 |
|---|---:|---:|
| Valid-token-weighted CE |2.2607|1.9465|
| Top1 agreement |50.39%|53.10%|
| All15 exact agreement |8.89%|10.29%|
| Mean fixed-prefix accepted draft tokens |4.7256|4.9844|
| Live acceptance length including verifier token (inherited) |5.0415|5.1320|
| Live speedup vs native (inherited) |1.0000×|1.0194×|

| Prediction transition | Token positions | Summed CE reduction (native minus adapted) |
|---|---:|---:|
| Wrong → wrong |5,717|+4,159.66|
| Wrong → correct |916|+1,062.35|
| Correct → wrong |554|−586.39|
| Correct → correct |6,183|−435.63|

The net correction count is362. Of827 anchors where native drafting fails before exhausting available labels,180 extend beyond that first failure after adaptation. Across all1,024 anchors,102 instead fail earlier after adaptation. An isolated corrected token later in a block does not improve acceptance if an earlier mismatch remains.

| Proposal position | Native → adapted top1 | Native → adapted prefix survival |
|---|---:|---:|
|1|82.91% →85.94%|82.91% →85.94%|
|5|59.53% →61.88%|43.83% →46.75%|
|10|40.27% →42.76%|22.85% →23.64%|
|15|23.98% →27.60%|8.89% →10.29%|

Each position uses anchors with that position available. All15 positions are retained in `results/analysis_original.json`. The update improves early agreement too; this does not support claiming it *only* learns late tokens. The modest benefit is the balance of corrections and regressions across contiguous predictions.

Illustrative first-failure cases are selected deterministically as the first three examples of each transition in evaluation order, not as a prevalence estimate. Both drafters predict ` CSS` where the target writes ` simple` in an introductory sentence; another correction changes `'s` to the target's ` is` and extends the prefix. One regression changes a single space to three spaces. These show that exact drafting failures can involve prose and formatting as well as code structure; they do not by themselves establish a deficit in coding semantics. Token IDs and continuation snippets are retained in `results/first_failure_examples.json`.

## Geometry and interpretation

For response features h, calculate $c=BAh$ before normalization, with FP32 matrix arithmetic. Across all28,332 response positions:

$$
\text{mean-energy fraction}=\frac{N\|\bar c\|^2}{\sum_t\|c_t\|^2}=90.97\%,\qquad
\frac{\sum_t\|c_t\|^2}{\sum_t\|F_0h_t\|^2}=1.275\%.
$$

Thin QR of B and A-transpose followed by a56×56 SVD measures the effective BA update, invariant to factor reparameterization. Its top1/top2 singular directions contain99.640%/99.992% of squared weight energy. Thus the fitted rank56 parameterization learned an almost rank-one matrix with a large mean response correction. These are descriptive geometric measurements, not a NanoCoder constant-vector intervention or a causal proof that rank-one structure limits speed. No base-target counterfactual or semantic direction labels are used.

The evidence supports probability steering that only modestly improves contiguous exact predictions. It does not establish target coding quality, a universal coding-domain limitation, or that more data cannot help. The ongoing separately reported scale-up tests further optimization, longer natural continuations and more training examples. Evaluation remains fixed; these analyses do not select a checkpoint.

Source/artifacts: `experiments/dflash_nanocoder_scale_20260909/{probe_model,probe,analyze_probe,capture}.py`, `setup/probe_rows.json`, `results/probe_original.json`, `results/analysis_original.json`. Dense evaluation features persist under `features/probe_all` on node06. Probe timing and checkpoint hash are recorded in the raw result; allocation accounting is shared with the scaling family and is not double-counted.
