# Positioning the DFlash steering studies

Checked 2026-09-10 while the matched benchmarks were running. These notes set claim boundaries; they do not assert results from unfinished jobs.

Bias-only and representation adaptation are established. BitFit tunes existing bias terms in pretrained masked language models. RED uses learned scaling and bias on representations. ReFT learns interventions on a frozen model, including low-rank subspace interventions. A successful constant-vector drafter intervention therefore cannot support a claim that bias tuning or activation steering is new. Sources: [BitFit, ACL 2022](https://aclanthology.org/2022.acl-short.1/), [RED](https://arxiv.org/abs/2402.15179), [ReFT, v3](https://arxiv.org/html/2404.03592v3).

Our experiment specifically adds a vector at the DFlash target-feature fusion interface, before the original RMSNorm, and measures speculative acceptance and actual active-target-LoRA serving throughput. It does not train the deployed target or claim improved target task accuracy. Our implementation is a custom adaptation at this interface, not a reproduction of those methods' complete recipes.

The causal questions are narrower and testable: does the fitted fusion mostly provide a constant output direction; does its learned input row space read an approximately constant scalar more reliably than a random row space; how much of the loss benefit survives removing the mean or the reader; and does a direct vector retain the measured speed gain? An additive input vector can produce an input-dependent normalized shift, as shown by the explicitly tested RMSNorm Jacobian. This algebra alone does not identify semantic concepts or establish restoration of base-model features.

The random-reader control uses the same training rows, output mean, dimensionality and regularization rule as the fitted-reader control. Only its input subspace changes. One random seed is a diagnostic control, not evidence of robustness over random subspaces. All reported efficacy must come from held-out-prefix interventions or the separate live benchmark.

Acceptance-aware weighting also has direct prior art: [DFlash](https://arxiv.org/html/2602.06036v1) and [Spec-AUF](https://arxiv.org/html/2607.01893v1). The NanoCoder study tests their objective choices under frozen fusion adaptation and matched dense coverage. It cannot claim invention of either loss. A useful result would characterize when the objective, the interface bottleneck and the traffic composition each limit practical gains.
