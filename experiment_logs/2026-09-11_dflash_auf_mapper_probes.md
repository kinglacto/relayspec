# Final AUF fusion mapper mechanism probes

This separate study investigates the final individual fusion-r56 AUF mappers and the one pooled fusion-r56 AUF mapper. It does not train new mappers or measure live throughput. The body-LoRA comparison is a separate experiment.

For concatenated adapted-target hidden vector h and frozen native fusion F0, the correction is c(h)=BAh and the draft receives RMSNorm(F0h+c(h)). All draft blocks, norms, embeddings and head are frozen. Both A and B belong to existing fitted AUF checkpoints; the pooled checkpoint is identical across all three target domains. Provenance hashes are retained in the raw probe results.

Use32 fixed heldout prefixes/domain and up to8 evenly spaced response anchors/prefix, with15 continuation slots and truncated-tail masks. Math and KiCad reuse the existing32 diagnostic prefixes. NanoCoder selects32 length-stratified prefixes from its128 previously captured prefixes. Every feature vector comes from the actual domain-adapted target on that exact prefix; no base-target substitution and no new decoding. Canonical pinned SpecForge draft blocks produce the predictions. This is an explicitly custom diagnostic readout, not an official benchmark implementation.

The calibration set is the first training example in each of128 immutable cache shards, using response positions only. Define the token-weighted training mean mu=mean_train c(h). The heldout data never fit the mean. Compare c(h), mu, c(h)-mu, the rank2 truncated SVD correction, the complement after removing those two directions, -c(h), and three random signed coordinate permutations of c(h). Random controls preserve each token's correction norm exactly. The top directions are singular directions of the full learned BA product, computed using reduced QR and a small FP64 SVD, not independent singular directions of B or A. Exact reconstruction and zero-correction checks precede the full probes.

Each intervention adds its FP32 correction to the native BF16 fusion output immediately before RMSNorm and casts back to BF16. This hook isolates correction content; it does not exactly emulate the rounding of a merged live weight. Identical anchors, labels and clean prefixes are retained across all interventions. Record token CE, top1 predictions, target-vs-largest-other-logit margins, fixed-native-competitor margins and prefix survival. For K consecutive correct draft slots, E[K]=sum_j P(K>=j) on this finite fixed-prefix sample. This standard identity defines the diagnostic statistic; it is not claimed as a novel theorem or as a live speedup estimate.

A first-failure repair counts only when the old first failed slot becomes correct and all earlier slots remain correct. A regression counts any newly incorrect slot in the native accepted prefix. Separately record finite differences from correction scales+0.01 and-0.01 against the same native competitor. Those are BF16-quantized finite differences, not exact Jacobians; predicting one competitor margin does not guarantee full argmax or prefix correctness. Prefix bootstrap intervals resample whole prompts to retain correlated anchors.

| Domain | Checkpoint | Intervention | Mean CE | Fixed-prefix draft length | First-failure repair fraction | Prefix regression fraction | New training min |
|---|---|---|---:|---:|---:|---:|---:|
| math | native | none | 3.0737 | 4.6875 | 0.0000 | 0.0000 | 0 |
| math | individual | full | 2.1050 | 5.4297 | 0.3206 | 0.0938 | 0 |
| math | individual | mean | 2.2545 | 5.3203 | 0.3254 | 0.0781 | 0 |
| math | individual | centered | 2.8278 | 4.9219 | 0.1005 | 0.0469 | 0 |
| math | individual | svd2 | 2.1086 | 5.4648 | 0.3301 | 0.0898 | 0 |
| math | individual | without_svd2 | 3.0611 | 4.6836 | 0.0096 | 0.0078 | 0 |
| math | individual | negative | 4.9029 | 2.5117 | 0.0766 | 0.5469 | 0 |
| math | individual | random_10 | 3.1415 | 4.5820 | 0.1531 | 0.1445 | 0 |
| math | individual | random_11 | 3.1729 | 4.3789 | 0.1340 | 0.1719 | 0 |
| math | individual | random_12 | 3.3019 | 4.4922 | 0.1100 | 0.1445 | 0 |
| math | pooled | full | 2.1220 | 5.5156 | 0.3206 | 0.0898 | 0 |
| math | pooled | mean | 2.2907 | 5.2500 | 0.3014 | 0.0898 | 0 |
| math | pooled | centered | 2.8257 | 5.0352 | 0.1340 | 0.0664 | 0 |
| math | pooled | svd2 | 2.4344 | 5.2383 | 0.2727 | 0.0508 | 0 |
| math | pooled | without_svd2 | 2.5335 | 5.1172 | 0.2632 | 0.0820 | 0 |
| math | pooled | negative | 4.8673 | 2.5625 | 0.0526 | 0.5312 | 0 |
| math | pooled | random_10 | 3.1609 | 4.5391 | 0.1675 | 0.1875 | 0 |
| math | pooled | random_11 | 3.1680 | 4.2891 | 0.1388 | 0.1797 | 0 |
| math | pooled | random_12 | 3.3186 | 4.4648 | 0.1292 | 0.1641 | 0 |
| kicad | native | none | 2.1279 | 6.3633 | 0.0000 | 0.0000 | 0 |
| kicad | individual | full | 1.6347 | 8.4688 | 0.5306 | 0.0195 | 0 |
| kicad | individual | mean | 1.7552 | 8.0156 | 0.4745 | 0.0430 | 0 |
| kicad | individual | centered | 1.6873 | 7.7422 | 0.3980 | 0.0234 | 0 |
| kicad | individual | svd2 | 1.7035 | 8.1875 | 0.5102 | 0.0312 | 0 |
| kicad | individual | without_svd2 | 1.8947 | 7.0430 | 0.2449 | 0.0352 | 0 |
| kicad | individual | negative | 6.1063 | 1.0664 | 0.0051 | 0.8203 | 0 |
| kicad | individual | random_10 | 2.9539 | 4.6328 | 0.0765 | 0.4180 | 0 |
| kicad | individual | random_11 | 2.7715 | 4.5117 | 0.0459 | 0.4023 | 0 |
| kicad | individual | random_12 | 2.7874 | 4.7930 | 0.1020 | 0.4258 | 0 |
| kicad | pooled | full | 1.6746 | 8.4141 | 0.5306 | 0.0195 | 0 |
| kicad | pooled | mean | 1.7743 | 7.9727 | 0.4745 | 0.0430 | 0 |
| kicad | pooled | centered | 1.7543 | 7.6797 | 0.3673 | 0.0234 | 0 |
| kicad | pooled | svd2 | 1.7457 | 8.0508 | 0.4694 | 0.0312 | 0 |
| kicad | pooled | without_svd2 | 1.8533 | 7.2344 | 0.2602 | 0.0273 | 0 |
| kicad | pooled | negative | 5.7360 | 1.2969 | 0.0000 | 0.7930 | 0 |
| kicad | pooled | random_10 | 2.7080 | 5.1680 | 0.0918 | 0.3320 | 0 |
| kicad | pooled | random_11 | 2.6625 | 4.6836 | 0.0561 | 0.4102 | 0 |
| kicad | pooled | random_12 | 2.6760 | 4.9336 | 0.1224 | 0.3984 | 0 |
| nanocoder | native | none | 2.3808 | 4.4297 | 0.0000 | 0.0000 | 0 |
| nanocoder | individual | full | 2.2544 | 5.1836 | 0.3119 | 0.0742 | 0 |
| nanocoder | individual | mean | 2.3029 | 4.8711 | 0.2294 | 0.0703 | 0 |
| nanocoder | individual | centered | 2.3054 | 4.9453 | 0.2064 | 0.0391 | 0 |
| nanocoder | individual | svd2 | 2.2595 | 5.1992 | 0.3073 | 0.0664 | 0 |
| nanocoder | individual | without_svd2 | 2.3725 | 4.5000 | 0.0367 | 0.0039 | 0 |
| nanocoder | individual | negative | 2.8634 | 3.7344 | 0.0642 | 0.3086 | 0 |
| nanocoder | individual | random_10 | 2.4292 | 4.4023 | 0.1284 | 0.1133 | 0 |
| nanocoder | individual | random_11 | 2.4378 | 4.4219 | 0.0917 | 0.1172 | 0 |
| nanocoder | individual | random_12 | 2.4002 | 4.3906 | 0.0872 | 0.1250 | 0 |
| nanocoder | pooled | full | 2.2846 | 5.2383 | 0.2936 | 0.0625 | 0 |
| nanocoder | pooled | mean | 2.3235 | 4.8320 | 0.1972 | 0.0703 | 0 |
| nanocoder | pooled | centered | 2.3102 | 4.7227 | 0.1651 | 0.0469 | 0 |
| nanocoder | pooled | svd2 | 2.2915 | 4.7109 | 0.1606 | 0.0352 | 0 |
| nanocoder | pooled | without_svd2 | 2.3806 | 4.9336 | 0.2248 | 0.0742 | 0 |
| nanocoder | pooled | negative | 2.7937 | 3.7344 | 0.0550 | 0.2969 | 0 |
| nanocoder | pooled | random_10 | 2.4250 | 4.2812 | 0.0963 | 0.1250 | 0 |
| nanocoder | pooled | random_11 | 2.4666 | 4.4375 | 0.1193 | 0.1055 | 0 |
| nanocoder | pooled | random_12 | 2.3977 | 4.3789 | 0.0872 | 0.1250 | 0 |

No fitting occurs in this probe study. Existing checkpoint training costs are reported in the corresponding training and body-baseline reports. All interventions, per-position survival, correction energy fractions, weight spectra, pooled cross-domain mean cosines and finite-difference diagnostics are in `results/probe_summary.json` and `results/probe_metrics.csv`; per-token records remain in `results/probe_{domain}.json`. These fixed-prefix results require separate live validation before assigning speedup implications. The theoretical interpretation is deferred until the body baseline and probe results have both been reviewed.
