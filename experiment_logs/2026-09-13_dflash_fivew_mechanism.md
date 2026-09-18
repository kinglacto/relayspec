# Five-W AUF: mechanistic interventions

Partial experiment; completed live interventions are shown below. Remaining KiCad probes were cancelled by the user; completed outputs are retained. GSM8K/NanoCoder rank, subspace and timing-repeat results are reported as available. No conclusion is based on an incomplete intervention.

## Model and training

The active target is Qwen3-4B with the corresponding GSM8K, KiCad or NanoCoder target adapter. The frozen native DFlash drafter receives five target-layer vectors, in the pinned checkpoint's order. Each vector has width2560. For frozen fusion blocks $F_i$ and trained full matrices $W_i$,

$$z_0=\sum_{i=1}^5F_i h_i,\quad z=\sum_{i=1}^5F_iW_i h_i,\quad u=N(z).$$

Only the five identity-initialized $W_i\in\mathbb R^{2560\times2560}$ were fitted:32,768,000 trainable parameters. All other drafter parameters were frozen. Inference folds each $F_iW_i$ into the existing fusion matrix.

The fixed checkpoints use4096 cached training examples/domain, one epoch,32 requested sampled anchors/example, block size16, response cap4096, global batch8 (two examples/GPU, two GPUs, accumulation2),512 optimizer updates, seed42, AdamW learning rate$10^{-4}$, zero weight decay,5% warmup followed by cosine decay, and gradient norm clipping at1. Each domain's target generated its cached training sequences. Requested anchors are blocks, not dense supervision of every token.

For block$a$, valid-position mask$m_{aj}$, target-generated label$y_{aj}$, and draft distribution$q_{aj}$, the implemented accept-until-fail objective is

$$c_{aj}=\mathbf1[\arg\max_vq_{aj}(v)=y_{aj}\ \lor\ m_{aj}=0],\qquad s_{aj}=\operatorname{stopgrad}\!\left(\prod_{k<j}c_{ak}\right),$$
$$L_{\rm AUF}=\frac{\sum_{a,j}m_{aj}s_{aj}[-\log q_{aj}(y_{aj})]}{\sum_{a,j}m_{aj}s_{aj}}.$$

The first wrong token remains supervised; later positions in that block are excluded. The mask is recomputed from the current model and receives no gradient. Reduction is within each microbatch across its objective chunks, followed by the implemented gradient-accumulation/DDP average; it is not a global dataset-level ratio. This is our modification to pinned SpecForge's DFlash block objective, not an upstream-released AUF objective.

## Interventions and measurement

Write $D_i=W_i-I$ and $\delta=z-z_0$. Whole-map truncation uses $[W_i]_r$; identity-preserving truncation uses $I+[D_i]_r$. Both use FP32 SVD followed by BF16 folded exports. Whole-map truncation removes most of the identity path, so its failure cannot establish that the learned correction requires high rank.

The exact algebraic reparameterization exports $F_i+F_i(W_i-I)$ without fitting new parameters. Algebraic equivalence does not imply bitwise equality after FP32 evaluation/BF16 rounding. Do not attribute observed differences between these exports to learned capacity or optimization.

RMSNorm uses the actual gain vector and epsilon, $N(z)=g\odot z/\sqrt{\|z\|^2/d+\epsilon}$. Radial and perpendicular interventions use $\delta_\parallel=(\delta^Tz_0)/(\|z_0\|^2+\epsilon_p)z_0$ and $\delta_\perp=\delta-\delta_\parallel$. Dynamic hooks also execute native/full controls to expose hook overhead. Static strength, layer-removal and bank-swap interventions remain folded into dense fusion.

Each completed row uses128 held-out prompts, Transformers, one request/GPU, L40S, BF16 SDPA, greedy decoding with thinking disabled, and response caps2048/8192/2048. The active target adapter stays fixed when the mapper bank changes. Timing synchronizes GPU work and excludes model loading/warmup. Primary gain is the ratio of arithmetic mean per-rollout TPS to the corresponding fresh native-control mean, minus one. Acceptance includes the bonus token per verification step. Output-agreement and output-length validity checks were waived; timings do not establish bitwise losslessness.

Retention is $R=(T_0-T_r)/(T_0-T_*)$, where each $T$ sums per-request seconds. Intervals use2000 paired-prompt bootstrap draws with seed42; they do not measure run-to-run GPU noise. Repeated timing controls are included below; a single run crossing98% does not establish stable retention. These dense-folded timing tests do not demonstrate a faster low-rank kernel. Calibration uses training examples only; repeated inspection of the evaluation cohort makes the mechanism findings exploratory.

## Completed live results

| Domain | Intervention | Mean TPS | Gain vs native | Acceptance | Retained reduction | Original fit min | Original params |
|---|---|---:|---:|---:|---:|---:|---:|
| kicad | full | 312.47 | +85.47% | 11.256 | 1.000 | 5.32 | 32,768,000 |
| kicad | native | 168.48 | +0.00% | 5.991 | 0.000 | 0.00 | 0 |
| kicad | reparameterized | 318.11 | +88.81% | 11.251 | 1.021 | 5.32 | 32,768,000 |
| kicad | whole_rank rank=1 | 32.36 | -80.79% | 1.142 | -9.512 | 5.32 | 32,768,000 |
| math | full | 179.83 | +39.51% | 5.988 | 1.000 | 2.66 | 32,768,000 |
| math | leave_out layer=3 | 176.18 | +36.68% | 5.908 | 0.949 | 2.66 | 32,768,000 |
| math | leave_out layer=4 | 171.68 | +33.18% | 5.833 | 0.864 | 2.66 | 32,768,000 |
| math | full hook=native | 131.47 | +1.99% | 4.472 | 0.082 | 2.66 | 32,768,000 |
| math | full hook=full | 180.17 | +39.77% | 5.988 | 1.006 | 2.66 | 32,768,000 |
| math | full hook=radial | 124.61 | -3.33% | 4.466 | -0.136 | 2.66 | 32,768,000 |
| math | full hook=perpendicular | 177.64 | +37.81% | 5.924 | 0.949 | 2.66 | 32,768,000 |
| math | strength alpha=0.5 | 177.02 | +37.33% | 5.757 | 0.989 | 2.66 | 32,768,000 |
| math | strength alpha=1.5 | 175.61 | +36.24% | 5.802 | 0.898 | 2.66 | 32,768,000 |
| math | strength alpha=2.0 | 165.93 | +28.72% | 5.400 | 0.728 | 2.66 | 32,768,000 |
| math | full source_bank=kicad | 127.63 | -0.99% | 4.430 | -0.025 | 5.32 | 32,768,000 |
| math | native | 128.90 | +0.00% | 4.472 | 0.000 | 0.00 | 0 |
| math | full source_bank=nanocoder | 129.72 | +0.63% | 4.565 | 0.042 | 2.76 | 32,768,000 |
| math | reparameterized | 181.94 | +41.14% | 5.995 | 1.032 | 2.66 | 32,768,000 |
| math | whole_rank rank=1 | 34.16 | -73.50% | 1.145 | -11.425 | 2.66 | 32,768,000 |
| math | whole_rank rank=2 | 34.50 | -73.24% | 1.165 | -11.250 | 2.66 | 32,768,000 |
| math | delta_rank rank=1 | 143.26 | +11.14% | 4.913 | 0.369 | 2.66 | 32,768,000 |
| math | delta_rank rank=2 | 148.99 | +15.58% | 5.072 | 0.496 | 2.66 | 32,768,000 |
| math | leave_out layer=0 | 174.69 | +35.52% | 5.982 | 0.886 | 2.66 | 32,768,000 |
| math | leave_out layer=1 | 178.72 | +38.65% | 5.979 | 0.979 | 2.66 | 32,768,000 |
| math | leave_out layer=2 | 184.68 | +43.27% | 6.006 | 1.096 | 2.66 | 32,768,000 |
| math | delta_rank rank=128 | 179.10 | +38.94% | 5.928 | 0.992 | 2.66 | 32,768,000 |
| math | delta_rank rank=256 | 172.59 | +33.89% | 5.964 | 0.870 | 2.66 | 32,768,000 |
| math | delta_rank rank=64 | 172.81 | +34.06% | 5.931 | 0.876 | 2.66 | 32,768,000 |
| math | fusion_complement rank=404 | 148.42 | +15.14% | 5.273 | 0.461 | 2.66 | 32,768,000 |
| math | fusion_top rank=404 | 174.08 | +35.05% | 5.846 | 0.905 | 2.66 | 32,768,000 |
| math | output_scale alpha=2 | 181.07 | +40.47% | 5.988 | 1.021 | 2.66 | 32,768,000 |
| math | shift_complement rank=413 | 163.41 | +26.77% | 5.713 | 0.736 | 2.66 | 32,768,000 |
| math | shift_top rank=413 | 156.94 | +21.75% | 5.417 | 0.622 | 2.66 | 32,768,000 |
| math | full (repeat 0) | 176.03 | +40.92% | 5.988 | 1.000 | 2.66 | 32,768,000 |
| math | native (repeat 0) | 124.91 | +0.00% | 4.472 | 0.000 | 0.00 | 0 |
| math | delta_rank rank=128 (repeat 0) | 172.81 | +38.35% | 5.928 | 0.951 | 2.66 | 32,768,000 |
| math | delta_rank rank=256 (repeat 0) | 180.10 | +44.18% | 5.964 | 1.067 | 2.66 | 32,768,000 |
| math | full (repeat 1) | 184.00 | +44.50% | 5.988 | 1.000 | 2.66 | 32,768,000 |
| math | native (repeat 1) | 127.34 | +0.00% | 4.472 | 0.000 | 0.00 | 0 |
| math | delta_rank rank=128 (repeat 1) | 183.07 | +43.76% | 5.928 | 0.996 | 2.66 | 32,768,000 |
| math | delta_rank rank=256 (repeat 1) | 176.10 | +38.29% | 5.964 | 0.886 | 2.66 | 32,768,000 |
| nanocoder | full | 171.73 | +13.89% | 5.552 | 1.000 | 2.76 | 32,768,000 |
| nanocoder | leave_out layer=3 | 170.51 | +13.08% | 5.539 | 0.928 | 2.76 | 32,768,000 |
| nanocoder | leave_out layer=4 | 168.31 | +11.62% | 5.447 | 0.849 | 2.76 | 32,768,000 |
| nanocoder | full hook=native | 150.58 | -0.13% | 5.111 | 0.006 | 2.76 | 32,768,000 |
| nanocoder | full hook=full | 161.63 | +7.19% | 5.552 | 0.458 | 2.76 | 32,768,000 |
| nanocoder | full hook=radial | 150.78 | -0.01% | 5.114 | 0.013 | 2.76 | 32,768,000 |
| nanocoder | full hook=perpendicular | 170.39 | +13.00% | 5.527 | 0.895 | 2.76 | 32,768,000 |
| nanocoder | strength alpha=0.5 | 169.23 | +12.23% | 5.532 | 0.908 | 2.76 | 32,768,000 |
| nanocoder | strength alpha=1.5 | 163.65 | +8.53% | 5.321 | 0.540 | 2.76 | 32,768,000 |
| nanocoder | strength alpha=2.0 | 152.46 | +1.11% | 5.032 | -0.044 | 2.76 | 32,768,000 |
| nanocoder | full source_bank=math | 148.97 | -1.20% | 5.016 | -0.020 | 2.66 | 32,768,000 |
| nanocoder | native | 150.79 | +0.00% | 5.111 | 0.000 | 0.00 | 0 |
| nanocoder | full source_bank=kicad | 148.12 | -1.77% | 4.990 | -0.111 | 5.32 | 32,768,000 |
| nanocoder | reparameterized | 165.03 | +9.44% | 5.539 | 0.657 | 2.76 | 32,768,000 |
| nanocoder | whole_rank rank=1 | 31.06 | -79.40% | 1.057 | -34.844 | 2.76 | 32,768,000 |
| nanocoder | whole_rank rank=2 | 33.06 | -78.08% | 1.076 | -32.481 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=1 | 157.11 | +4.19% | 5.239 | 0.388 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=2 | 151.77 | +0.65% | 5.259 | 0.021 | 2.76 | 32,768,000 |
| nanocoder | leave_out layer=0 | 167.18 | +10.87% | 5.577 | 0.749 | 2.76 | 32,768,000 |
| nanocoder | leave_out layer=1 | 170.44 | +13.03% | 5.569 | 0.906 | 2.76 | 32,768,000 |
| nanocoder | leave_out layer=2 | 170.78 | +13.26% | 5.587 | 0.929 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=128 | 163.60 | +8.50% | 5.492 | 0.601 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=256 | 168.04 | +11.44% | 5.521 | 0.831 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=512 | 167.20 | +10.89% | 5.528 | 0.762 | 2.76 | 32,768,000 |
| nanocoder | fusion_complement rank=404 | 159.58 | +5.83% | 5.337 | 0.447 | 2.76 | 32,768,000 |
| nanocoder | fusion_top rank=404 | 157.99 | +4.78% | 5.484 | 0.284 | 2.76 | 32,768,000 |
| nanocoder | output_scale alpha=2 | 166.34 | +10.32% | 5.552 | 0.724 | 2.76 | 32,768,000 |
| nanocoder | shift_complement rank=244 | 162.92 | +8.05% | 5.479 | 0.612 | 2.76 | 32,768,000 |
| nanocoder | shift_top rank=244 | 152.37 | +1.05% | 5.299 | 0.077 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=1024 | 168.84 | +11.97% | 5.546 | 0.845 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=2048 | 166.49 | +10.41% | 5.553 | 0.723 | 2.76 | 32,768,000 |
| nanocoder | full (repeat 0) | 171.03 | +12.20% | 5.552 | 1.000 | 2.76 | 32,768,000 |
| nanocoder | native (repeat 0) | 152.44 | +0.00% | 5.111 | 0.000 | 0.00 | 0 |
| nanocoder | delta_rank rank=256 (repeat 0) | 163.49 | +7.25% | 5.521 | 0.578 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=512 (repeat 0) | 166.52 | +9.24% | 5.528 | 0.724 | 2.76 | 32,768,000 |
| nanocoder | full (repeat 1) | 172.93 | +10.12% | 5.552 | 1.000 | 2.76 | 32,768,000 |
| nanocoder | native (repeat 1) | 157.04 | +0.00% | 5.111 | 0.000 | 0.00 | 0 |
| nanocoder | delta_rank rank=256 (repeat 1) | 171.45 | +9.18% | 5.521 | 0.893 | 2.76 | 32,768,000 |
| nanocoder | delta_rank rank=512 (repeat 1) | 166.80 | +6.22% | 5.528 | 0.521 | 2.76 | 32,768,000 |

Original fit time is inherited checkpoint cost, not probe execution time; native controls require no fit. Raw JSON supplies request times, confidence intervals and preparation provenance.

## Current evidence

Whole-W rank1/2 truncation sharply reduces acceptance in the completed GSM8K/NanoCoder tests. Preserving the identity path performs better, but rank1/2 do not preserve98% of full-mapper latency reduction. Higher-rank and subspace interventions show substantial timing variability: GSM8K delta-rank128 retained about95.1% and99.6% in the two matched repeat rounds, so a robust98% threshold is not established by its initial point estimate. Reparameterized export differences, especially on NanoCoder, require numerical/timing interpretation; they are not evidence for a new architecture benefit.

## Reproduction artifacts

Drivers and exports: `experiments/dflash_ready_20260913/` and `experiments/dflash_fivew_probes_20260912/probes.py`. Training: `experiments/dflash_auf32_20260912/{model,train,objectives}.py`. Tasks and audited releases: ready-family `setup/probe_tasks.json`, `setup/launch_plan.json`, and `validation/`. Raw outputs: `measurements/`; merged metrics and intervals: `results/probes.json`. Run `report_probes.py`, then `scripts/report_fivew_mechanism.py` to refresh this report.

## Paired-feature geometry and optimization

Geometry uses64 distinct cached training examples per domain and16 evenly spaced response positions each (1,024 tokens). The same target-generated token IDs are teacher-forced through base and adapted targets; there is no new decoding. Layer IDs are1/9/17/25/33. These base forwards are offline diagnostics, never a deployed target. With $t=\sum_iF_i(h_i^{LoRA}-h_i^{base})$, compare its tokenwise cosine with $\delta$ against a shuffled-token control. The RMSNorm linearization is

$$J_N(z_0)=\operatorname{diag}(g)\left(I/s-z_0z_0^T/(d s^3)\right),\quad s=\sqrt{\|z_0\|^2/d+\epsilon}.$$

| Domain | Radial energy fraction | Jacobian relative error | cos(correction, shift) | Shuffled cosine | Geometry prep seconds | Original fit min |
|---|---:|---:|---:|---:|---:|---:|
| math | 0.2522 | 0.1755 | -0.0429 | -0.0413 | 29.19 | 2.66 |
| nanocoder | 0.3482 | 0.1488 | 0.1248 | 0.1052 | 30.11 | 2.76 |

The shuffled cosines are close to the aligned cosines: these measurements do not support a strong token-specific reversal/recovery explanation. Radial energy is nonzero, and the finite-correction Jacobian approximation has noticeable error; neither an energy fraction nor a cosine predicts speedup by itself. Live radial/perpendicular, fixed fusion/shift-subspace and strength interventions in the table supply the causal tests. Exact tokenwise shift projection with a second live base model was not run: the fixed training-derived shift projector tests alignment at ordinary deployment cost, as permitted by the probe plan.

For $G_i=F_iW_i$ and $H_i=\partial L/\partial G_i$, plain SGD induces

$$\Delta G_i=-\eta F_iF_i^T H_i.$$

This algebraic identity is distinct from an explanation for AdamW training outcomes. We capture one actual AUF objective gradient at the fitted checkpoint, on the first canonical microbatch with32 anchors and seed42000. At identical effective weights, compare one zero-moment AdamW update in W coordinates against one directly in G coordinates (learning rate$10^{-4}$, epsilon$10^{-8}$, clipping1, weight decay0). Both coordinate systems apply their own clipping. No optimizer history or further training trajectory is simulated.

| Domain | Max SGD identity relative error | Effective Adam update cosine range (5 layers) | W/direct update norm ratio range | Analysis seconds | Original fit min |
|---|---:|---|---|---:|---:|
| math | 4.85e-07 | 0.238–0.515 | 5.85–79.11 | 14.68 | 2.66 |
| nanocoder | 5.26e-07 | 0.269–0.495 | 5.72–93.55 | 14.95 | 2.76 |

The coordinate systems produce different effective update directions and magnitudes. That supports parameterization-dependent optimization, but does not prove why one trained checkpoint wins. Geometry/gradient diagnostics have no standalone speed multiplier. A matched training trajectory and inherited Adam-state transformation remain a separate optional study, not a result here. Full per-layer spectra, principal-angle overlaps/random controls, conditioning and gradient energies are retained in `results/*_geometry.json`, `results/*_rank_calibration.json`, and `results/*_gradient_analysis.json`. The KiCad gradient extension was cancelled by the user.
