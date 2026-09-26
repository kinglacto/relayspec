# Expansion results

Updated: **2026-09-24**.

**E2 is complete.** All 40 E2 fits and every required LoRA, placement and
cross-transfer timing group are complete. The post-E2 matched-domain program
is also complete: six T1 fits plus four T2/T4 fits, 30 mapped timing passes and
six newly required control passes. E3 is complete: all six deterministic solves, dependent objective diagnostics,
exact-checkpoint gates and 18 mapped timing jobs finished successfully on 24
September. E4--E5 have bounded validation evidence but no full scientific run.

## Coverage

- Full fits completed in scheduler: **40/40**. Scientific export/evaluation validation is tracked separately.
- All five LoRA headline cases have complete original/subset43/subset44 comparisons at temperatures 0 and 1.
- The three 4B placement studies have completed new-subset results. Their tables below are two new subsets, not three-seed averages.
- All 96 E2 cross-transfer checkpoint/reference groups and all 24 final
  three-checkpoint comparisons are complete.
- T1 same-domain CodeAlpaca/Chat robustness is complete for three fitting
  subsets per domain. T2/T4 same-domain CodeAlpaca/Chat controls are complete
  for one fixed fitting cohort per pair/domain.

## Launched-stage inventory

| Stage | Scientific scope | Fits | Reported timing passes | Status |
|---|---|---:|---:|---|
| E0/E1 validation and original temperature-1 extension | Freeze contracts; validate same-tokenizer sampling and the T4 bridge; evaluate original selected checkpoints at temperature 1 | 0 | Included in E2 totals | Complete |
| E2 LoRA headline | Five target/adapter cases, two new training-subset checkpoints, temperatures 0 and 1 | 10, of which 6 are the placement study's `maps_full` fits | Included in the 315 new E2 passes | Complete |
| E2 4B placement study | Math, KiCad and NanoCoder; five placements/objectives on each of two new subsets | 30, including 6 headline `maps_full` fits | Included in the 315 new E2 passes | Complete |
| E2 cross transfer | T1, T2 and T4; two new training-subset checkpoints over Math/GSM8K/Code/Chat, temperatures 0 and 1 | 6 | Included in the 315 new E2 passes | Complete |
| KiCad 2,048-token AR control | One matched greedy AR cohort | 0 | 1 | Complete |
| Post-E2 T1 matched-domain robustness | Three CodeAlpaca fits and three Chat fits | 6 | 18 mapped; compatible controls reused | Complete |
| Post-E2 T2/T4 matched-domain robustness | Three CodeAlpaca and three Chat fitting subsets for each pair | 12 | 36 mapped + 6 shared controls | Complete |
| E3 same-domain closed-form feature regression | T1/T2/T4 × CodeAlpaca/Chat | 6 deterministic solves | 6 diagnostics + 18 mapped timing passes | Complete |
| E4 tokenizer-bridge attribution | Instrumentation and bounded attribution checks only | 0 | Validation only | Full stage not launched |
| E5 8k/16k vLLM output-budget study | Bounded serving checks only | 0 | Validation only | Full 128-prompt cohorts not launched |

The 315-pass E2 count is the canonical execution inventory and already
contains E1's original-checkpoint sampled measurements and the KiCad AR
addition. The post-E2 rows are additional and must not be folded into E2's
40-fit or 315-pass counts.

## E3 result: closed form versus iterative fitting

All six same-domain cohorts completed three timing passes. Each comparison
uses the same 128 prompts and output tokens, Transformers BF16 SDPA, greedy
decoding and a 2,048-token cap. The iterative reference uses the exact same
fitting cohort: T1 uses checkpoint seed `20260922`; T2/T4 use their canonical
matched-domain fits.

| Pair | Domain | Closed-form request TPS | Iterative request TPS | Request TPS retained | Closed-form pooled TPS | Iterative pooled TPS | Pooled TPS retained | Closed-form acceptance | Iterative acceptance | Acceptance retained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | Chat | 88.647 ± 0.563 | 89.530 | 99.01% | 86.806 ± 0.450 | 87.447 | 99.27% | 3.2166 | 3.2353 | 99.42% |
| T1 | CodeAlpaca | 150.190 ± 2.979 | 150.802 | 99.59% | 133.363 ± 2.079 | 134.296 | 99.31% | 4.8562 | 4.9050 | 99.01% |
| T2 | Chat | 93.269 ± 1.276 | 94.590 | 98.60% | 91.974 ± 1.270 | 93.347 | 98.53% | 3.1504 | 3.1905 | 98.75% |
| T2 | CodeAlpaca | 152.052 ± 1.341 | 156.811 | 96.97% | 139.277 ± 1.144 | 143.772 | 96.87% | 4.8269 | 4.9171 | 98.16% |
| T4 | Chat | 74.971 ± 0.108 | 77.092 | 97.25% | 75.343 ± 0.115 | 77.279 | 97.49% | 2.6508 | 2.7223 | 97.37% |
| T4 | CodeAlpaca | 112.153 ± 0.217 | 114.071 | 98.32% | 105.034 ± 0.206 | 106.764 | 98.38% | 3.5985 | 3.6729 | 97.97% |

The closed-form baseline retains **96.97--99.59%** of iterative request
throughput and **97.37--99.42%** of iterative average acceptance. It is
consistently slightly worse; no cohort beats the iterative mapper. The gap is
small despite closed-form fitting optimizing only the linear feature term and
omitting the nonlinear frozen-fusion/RMSNorm context term. Machine-readable
per-pass metrics and hashes are in
`experiments/dflash_matched_domain_closed_form_20260924/results/partial_summary.json`.

## Recipes and evaluation contract

The original checkpoint is reused. Seeds 43 and 44 select different training-question subsets; optimization seed 42 stays fixed. Training-subset overlap is allowed and recorded in the selected-ID manifests. Evaluation uses the same 128 heldout prompts across checkpoints and timing passes. The binding audit excludes evaluation question IDs and exact tokenized evaluation prefixes from training.

| Setting | LoRA headline | Cross-transfer headline |
|---|---|---|
| Architecture | Five bias-free square maps before frozen DFlash fusion | Five bias-free rectangular maps before frozen DFlash fusion |
| Initialization | Identity | Independent Xavier-uniform |
| Trainable modules | Maps only | Maps only |
| Training examples | 4,096 per target/domain | 16,384 per transfer |
| Loss | AUF: CE through and including the first wrong proposal | Normalized per-stream feature MSE + normalized fused-context MSE |
| Coverage | Up to 32 response anchors, up to 15 supervised proposals/block | 25% eligible prompt and response positions, sampled separately and fixed across epochs |
| Epochs / updates | 1 / 512 | 3 / 6,144 |
| Peak LR | 0.0001 | 0.001 |
| Global batch / training GPUs | 8 / 2 | 8 / 2 |
| Training response cap | 4,096, natural EOS | 4,096, natural EOS |
| Checkpoint selection | Final; no test-based selection | Final; no test-based selection |
| Deployment | Fold maps into frozen fusion blocks | Fold maps into frozen fusion blocks |

Both recipes use AdamW, weight decay 0, betas (0.9, 0.999), epsilon $10^{-8}$, gradient clipping 1, 5% linear warmup and cosine decay. LoRA training uses microbatch 2, accumulation 2 on two GPUs. Model/source revisions and exact manifests are retained in each fit summary and evaluation contract.

The 4B placement study holds the 4,096-example AUF recipe fixed and changes
only the trainable parameterization. Every variant uses 512 updates, peak LR
$10^{-4}$, the same target-specific cohort and the final checkpoint.

| Variant | Exact trainable component | Initialization | Trainable parameters |
|---|---|---|---:|
| `maps_full` | Five independent full $2560\times2560$ maps before the five frozen fusion blocks | Five identities | 32,768,000 |
| `fusion_delta` | Every entry of the existing $2560\times12800$ fusion matrix via an additive full delta | Zero delta | 32,768,000 |
| `body_r128` | Rank-128 LoRA on all 35 draft-body Q/K/V/O/gate/up/down projections; fusion remains frozen | Standard PEFT random A, zero B | 36,700,160 |
| `joint_auf` | One full $12800\times12800$ map on the concatenated five-stream input before frozen fusion | Identity | 163,840,000 |
| `maps_r128` | Five rank-128 factorizations $B_iA_i$ before the frozen fusion blocks | Per-stream PCA projector | 3,276,800 |

`maps_full` is the LoRA headline architecture and is evaluated at both
temperatures with three timing passes for each new checkpoint. The four other
placement variants are greedy-only one-pass ablations. Their fit counts overlap
the LoRA headline inventory as stated above.

The five-map context is $\widehat c=N_0(\sum_{i=1}^{5}F_iW_i h_i)$. The target, original fusion blocks $F_i$, RMSNorm $N_0$, draft body, embedding and head stay frozen for the headline recipe. Folding produces $[F_1W_1\;\cdots\;F_5W_5]$ with **horizontal** concatenation.

For cross-transfer, $D(u,v)=\|u-v\|_2^2/(\|v\|_2^2+10^{-6})$. Average $\frac15\sum_i D(W_i h_i^{\mathrm{target}},h_i^{\mathrm{source}})+D(\widehat c,c)$ over selected tokens within each example, then over examples. For AUF, let $k$ be the first wrong draft position: apply hard-token CE to valid positions $j\leq k$, including $k$; if all proposals are correct, supervise all valid positions. Use the original block mask and token alignment. The detailed unchanged recipe and dataset contracts are in [expanion_plan.md](expanion_plan.md).

Dataset scopes: GSM8K, KiCad and NanoCoder for the three 4B LoRAs; GSM8K and CodeAlpaca for the two 8B LoRAs. The 8B math target adapter was trained on OpenMathSFT; “GSM8K” names its evaluation workload. Cross-transfer fitting uses NuminaMath-derived trajectories, with MATH/GSM8K/Code/Chat evaluation. Exact source revisions, eligible pools and selected IDs: [dataset lock](experiments/paper_expansion_20260919/dataset_lock.json), [pool inventory](experiments/paper_expansion_20260919/source_pool_inventory.json), and [selected prompts](experiments/paper_expansion_20260919/prompt_data/).

| Fitting scope | Pinned fitting-question source | Eligible unique pool | Examples per fit | Heldout exclusion |
|---|---|---:|---:|---|
| 4B GSM8K LoRA | GSM8K train | 7,473 | 4,096 | Complete GSM8K test |
| 8B math LoRA mapper | GSM8K train; target LoRA itself was trained on OpenMathSFT | 7,473 | 4,096 | Complete GSM8K test |
| 4B KiCad LoRA | Audited historical direct-netlist KiCad training pool | 15,366 | 4,096 | Saved 305-question direct validation pool |
| 4B NanoCoder and 8B CodeAlpaca LoRA mappers | CodeAlpaca training pool | 18,016 | 4,096 | Released CodeAlpaca test split |
| T1/T2/T4 cross transfer | Historical NuminaMath-derived mixture with original source quotas | 153,019 | 16,384 | Historical dev/evaluation groups, configured workload cohorts and GSM8K test |

Seeds 43 and 44 select new fitting-question subsets from these fixed pools;
optimizer, anchor/position and initialization seeds remain 42. Subsets may
overlap but are not identical. The exact overlap and newly introduced question
counts are retained in the pool inventory. The original checkpoint remains a
historical reference and is not relabeled as a third draw from the explicit
43/44 selection algorithm.

Evaluation: pinned Transformers DFlash, BF16, SDPA, L40S, one GPU per serial request stream, **2,048 maximum output tokens**, natural EOS, temperatures **0 and 1 only**, top-p 1/top-k 0, Qwen thinking disabled. Sampling seed is fixed and reset per prompt for new sampled measurements. Offline training-rollout generation uses vLLM. T4 sampled inference uses the separately audited deterministic retokenized-proposal bridge; this is a documented deviation from same-tokenizer stochastic drafting, not an official upstream implementation.

## Metric definitions and repetitions

- **Request TPS:** mean over prompts of output tokens divided by synchronized generation seconds. This is the headline metric.
- **Pooled TPS:** total output tokens divided by summed generation time; it is a different metric.
- **Speedup:** checkpoint request TPS divided by the matching shared native mean. Gain (%) = 100 × (speedup − 1). This is not a latency-reduction percentage.
- **Average acceptance:** pooled recorded emitted tokens per verification step, including the correction/bonus contribution and excluding the initial prefill token; never inferred from TPS.
- Original checkpoint: one measured pass. New headline checkpoint: three passes. Other placement variants: one pass. Timing repeats are not training seeds.
- Greedy native: one compatible historical pass plus two new passes. Sampled native: three fresh passes. One native average is shared across checkpoints, not rerun for each seed.
- Average passes within each checkpoint, then weight the three checkpoints equally. Across-checkpoint SD includes residual timing noise; it does not isolate initialization or sampling variance.
- Loading and warmup are excluded. Synchronized generation includes prefill, drafting, verification and live tokenizer bridging. Fit time excludes collection, extraction, evaluation and queue time.
- No sampled-vs-greedy AR comparison. Partial 128-prompt passes are excluded from result tables.

## Complete three-checkpoint LoRA comparisons

| Target / workload | Temp | Native TPS | RelaySpec TPS | × native | Gain % | Across-checkpoint SD (×) | Avg acceptance |
|---|---|---|---|---|---|---|---|
| 4B + GSM8K LoRA | 0 | 127.485 | 180.384 | 1.4149 | 41.49 | 0.0390 | 5.985 |
| 4B + NanoCoder LoRA | 0 | 153.341 | 167.907 | 1.0950 | 9.50 | 0.0325 | 5.526 |
| 8B + math LoRA | 0 | 128.876 | 175.356 | 1.3607 | 36.07 | 0.0132 | 6.341 |
| 8B + CodeAlpaca LoRA | 0 | 154.387 | 161.857 | 1.0484 | 4.84 | 0.0079 | 5.635 |
| 4B + KiCad LoRA | 0 | 145.049 | 302.925 | 2.0884 | 108.84 | 0.0262 | 10.071 |
| 4B / math | 1 | 119.825 | 155.906 | 1.3011 | 30.11 | 0.0599 | 5.189 |
| 4B / kicad | 1 | 111.340 | 191.046 | 1.7159 | 71.59 | 0.0483 | 6.515 |
| 4B / nanocoder | 1 | 107.344 | 113.760 | 1.0598 | 5.98 | 0.0478 | 3.595 |
| 8B / math | 1 | 104.179 | 132.275 | 1.2697 | 26.97 | 0.0423 | 4.620 |
| 8B / codealpaca | 1 | 123.251 | 127.709 | 1.0362 | 3.62 | 0.0270 | 4.366 |

Sources: [greedy three-checkpoint data](experiments/paper_expansion_20260919/results/completed_three_checkpoint_means.json), [sampled three-checkpoint data](experiments/paper_expansion_20260919/results/sampled_three_checkpoint_means.json).

### Individual checkpoint comparisons

| Target / workload | Temp | Checkpoint | Timing passes | TPS | × native | Avg acceptance |
|---|---|---|---|---|---|---|
| 4B + GSM8K LoRA | 0 | original | 1 | 174.902 | 1.3719 | 5.992 |
| 4B + GSM8K LoRA | 0 | subset43 | 3 | 181.651 | 1.4249 | 6.006 |
| 4B + GSM8K LoRA | 0 | subset44 | 3 | 184.598 | 1.4480 | 5.957 |
| 4B + NanoCoder LoRA | 0 | original | 1 | 162.320 | 1.0586 | 5.549 |
| 4B + NanoCoder LoRA | 0 | subset43 | 3 | 169.527 | 1.1056 | 5.522 |
| 4B + NanoCoder LoRA | 0 | subset44 | 3 | 171.873 | 1.1209 | 5.505 |
| 8B + math LoRA | 0 | original | 1 | 173.876 | 1.3492 | 6.350 |
| 8B + math LoRA | 0 | subset43 | 3 | 174.974 | 1.3577 | 6.297 |
| 8B + math LoRA | 0 | subset44 | 3 | 177.218 | 1.3751 | 6.374 |
| 8B + CodeAlpaca LoRA | 0 | original | 1 | 162.129 | 1.0501 | 5.631 |
| 8B + CodeAlpaca LoRA | 0 | subset43 | 3 | 160.530 | 1.0398 | 5.634 |
| 8B + CodeAlpaca LoRA | 0 | subset44 | 3 | 162.911 | 1.0552 | 5.639 |
| 4B + KiCad LoRA | 0 | original | 1 | 306.889 | 2.1158 | 10.058 |
| 4B + KiCad LoRA | 0 | subset43 | 3 | 299.328 | 2.0636 | 10.071 |
| 4B + KiCad LoRA | 0 | subset44 | 3 | 302.560 | 2.0859 | 10.084 |
| 4B / math | 1 | original | 1 | 147.660 | 1.2323 | 5.110 |
| 4B / math | 1 | subset43 | 3 | 160.701 | 1.3411 | 5.249 |
| 4B / math | 1 | subset44 | 3 | 159.358 | 1.3299 | 5.207 |
| 4B / kicad | 1 | original | 1 | 184.894 | 1.6606 | 6.478 |
| 4B / kicad | 1 | subset43 | 3 | 194.853 | 1.7501 | 6.562 |
| 4B / kicad | 1 | subset44 | 3 | 193.390 | 1.7369 | 6.505 |
| 4B / nanocoder | 1 | original | 1 | 107.869 | 1.0049 | 3.622 |
| 4B / nanocoder | 1 | subset43 | 3 | 116.127 | 1.0818 | 3.574 |
| 4B / nanocoder | 1 | subset44 | 3 | 117.284 | 1.0926 | 3.588 |
| 8B / math | 1 | original | 1 | 127.191 | 1.2209 | 4.306 |
| 8B / math | 1 | subset43 | 3 | 134.854 | 1.2944 | 4.844 |
| 8B / math | 1 | subset44 | 3 | 134.780 | 1.2937 | 4.710 |
| 8B / codealpaca | 1 | original | 1 | 125.099 | 1.0150 | 4.241 |
| 8B / codealpaca | 1 | subset43 | 3 | 131.458 | 1.0666 | 4.566 |
| 8B / codealpaca | 1 | subset44 | 3 | 126.569 | 1.0269 | 4.291 |

## Completed 4B placement studies

Full maps = five independent full matrices. Maps-r128 = five rank-128 factorizations, initialized from the preserved historical per-stream PCA bases. Fusion-delta = train the full fusion update. Body-r128 = LoRA on the draft body. Joint-AUF = one full identity-initialized matrix acting on the concatenation of all five streams before the frozen fusion; it allows cross-stream mixing. The exact per-variant parameter counts and recipes are in the JSON tables. These are AUF fits with the same selected subset per domain/seed. Rows within each domain are sorted by speedup.

### math

| Checkpoint | TPS | × native | Gain % | Avg acceptance | Fit min | Fit GPU-h | Trainable parameters | Timing passes |
|---|---|---|---|---|---|---|---|---|
| 4b_math_subset43_body_r128 | 185.571 | 1.4556 | 45.56 | 5.939 | 3.07 | 0.1024 | 36700160 | 1 |
| 4b_math_subset44_maps_full | 184.598 | 1.4480 | 44.80 | 5.957 | 2.98 | 0.0993 | 32768000 | 3 |
| 4b_math_subset43_maps_full | 181.651 | 1.4249 | 42.49 | 6.006 | 3.01 | 0.1002 | 32768000 | 3 |
| 4b_math_subset44_body_r128 | 179.056 | 1.4045 | 40.45 | 5.929 | 3.07 | 0.1024 | 36700160 | 1 |
| 4b_math_subset44_fusion_delta | 177.345 | 1.3911 | 39.11 | 5.797 | 3.02 | 0.1006 | 32768000 | 1 |
| 4b_math_subset43_fusion_delta | 172.998 | 1.3570 | 35.70 | 5.832 | 3.02 | 0.1007 | 32768000 | 1 |
| 4b_math_subset44_joint_auf | 162.973 | 1.2784 | 27.84 | 5.157 | 4.29 | 0.1431 | 163840000 | 1 |
| 4b_math_subset43_joint_auf | 158.530 | 1.2435 | 24.35 | 5.112 | 4.29 | 0.1430 | 163840000 | 1 |
| 4b_math_subset43_maps_r128 | 141.161 | 1.1073 | 10.73 | 4.352 | 2.76 | 0.0918 | 3276800 | 1 |
| 4b_math_subset44_maps_r128 | 140.051 | 1.0986 | 9.86 | 4.345 | 2.76 | 0.0920 | 3276800 | 1 |

Source: [complete math placement metrics](experiments/paper_expansion_20260919/results/math_architecture_greedy.json).

### kicad

| Checkpoint | TPS | × native | Gain % | Avg acceptance | Fit min | Fit GPU-h | Trainable parameters | Timing passes |
|---|---|---|---|---|---|---|---|---|
| 4b_kicad_subset44_maps_full | 302.560 | 2.0859 | 108.59 | 10.084 | 8.10 | 0.2700 | 32768000 | 3 |
| 4b_kicad_subset43_maps_full | 299.328 | 2.0636 | 106.36 | 10.071 | 7.97 | 0.2655 | 32768000 | 3 |
| 4b_kicad_subset43_joint_auf | 296.131 | 2.0416 | 104.16 | 10.164 | 9.28 | 0.3092 | 163840000 | 1 |
| 4b_kicad_subset44_joint_auf | 284.187 | 1.9593 | 95.93 | 9.961 | 9.32 | 0.3108 | 163840000 | 1 |
| 4b_kicad_subset43_body_r128 | 273.785 | 1.8875 | 88.75 | 8.948 | 7.83 | 0.2610 | 36700160 | 1 |
| 4b_kicad_subset44_body_r128 | 272.329 | 1.8775 | 87.75 | 8.950 | 7.93 | 0.2642 | 36700160 | 1 |
| 4b_kicad_subset43_maps_r128 | 220.682 | 1.5214 | 52.14 | 7.729 | 7.47 | 0.2490 | 3276800 | 1 |
| 4b_kicad_subset44_maps_r128 | 216.136 | 1.4901 | 49.01 | 7.777 | 7.58 | 0.2527 | 3276800 | 1 |
| 4b_kicad_subset43_fusion_delta | 198.841 | 1.3709 | 37.09 | 6.741 | 7.95 | 0.2651 | 32768000 | 1 |
| 4b_kicad_subset44_fusion_delta | 197.578 | 1.3621 | 36.21 | 6.760 | 8.10 | 0.2701 | 32768000 | 1 |

Source: [complete kicad placement metrics](experiments/paper_expansion_20260919/results/kicad_architecture_greedy.json).

### nanocoder

| Checkpoint | TPS | × native | Gain % | Avg acceptance | Fit min | Fit GPU-h | Trainable parameters | Timing passes |
|---|---|---|---|---|---|---|---|---|
| 4b_nanocoder_subset44_body_r128 | 176.426 | 1.1505 | 15.05 | 5.584 | 3.03 | 0.1011 | 36700160 | 1 |
| 4b_nanocoder_subset44_maps_full | 171.873 | 1.1209 | 12.09 | 5.505 | 3.02 | 0.1006 | 32768000 | 3 |
| 4b_nanocoder_subset43_body_r128 | 169.809 | 1.1074 | 10.74 | 5.580 | 3.02 | 0.1007 | 36700160 | 1 |
| 4b_nanocoder_subset43_maps_full | 169.527 | 1.1056 | 10.56 | 5.522 | 3.01 | 0.1003 | 32768000 | 3 |
| 4b_nanocoder_subset43_fusion_delta | 167.933 | 1.0952 | 9.52 | 5.536 | 3.02 | 0.1008 | 32768000 | 1 |
| 4b_nanocoder_subset44_fusion_delta | 167.042 | 1.0894 | 8.94 | 5.509 | 3.03 | 0.1010 | 32768000 | 1 |
| 4b_nanocoder_subset43_joint_auf | 145.036 | 0.9458 | -5.42 | 4.514 | 4.26 | 0.1420 | 163840000 | 1 |
| 4b_nanocoder_subset44_joint_auf | 144.477 | 0.9422 | -5.78 | 4.545 | 4.28 | 0.1427 | 163840000 | 1 |
| 4b_nanocoder_subset44_maps_r128 | 113.980 | 0.7433 | -25.67 | 3.373 | 2.76 | 0.0919 | 3276800 | 1 |
| 4b_nanocoder_subset43_maps_r128 | 113.722 | 0.7416 | -25.84 | 3.368 | 2.73 | 0.0910 | 3276800 | 1 |

Source: [complete nanocoder placement metrics](experiments/paper_expansion_20260919/results/nanocoder_architecture_greedy.json).

## Completed fit measurements

Only complete non-preflight fit summaries are included. “Last loss” is the final logged training minibatch, not a heldout loss; values from different objectives are not directly comparable.

| Fit | Updates | Fit min | Fit GPU-h | Last minibatch loss |
|---|---|---|---|---|
| 4b_kicad_subset43_body_r128 | 512 | 7.83 | 0.2610 | 0.084661 |
| 4b_kicad_subset43_fusion_delta | 512 | 7.95 | 0.2651 | 0.123212 |
| 4b_kicad_subset43_joint_auf | 512 | 9.28 | 0.3092 | 0.082459 |
| 4b_kicad_subset43_maps_full | 512 | 7.97 | 0.2655 | 0.075359 |
| 4b_kicad_subset43_maps_r128 | 512 | 7.47 | 0.2490 | 0.129233 |
| 4b_kicad_subset44_body_r128 | 512 | 7.93 | 0.2642 | 0.114938 |
| 4b_kicad_subset44_fusion_delta | 512 | 8.10 | 0.2701 | 0.142322 |
| 4b_kicad_subset44_joint_auf | 512 | 9.32 | 0.3108 | 0.106881 |
| 4b_kicad_subset44_maps_full | 512 | 8.10 | 0.2700 | 0.095753 |
| 4b_kicad_subset44_maps_r128 | 512 | 7.58 | 0.2527 | 0.138213 |
| 4b_math_subset43_body_r128 | 512 | 3.07 | 0.1024 | 0.350581 |
| 4b_math_subset43_fusion_delta | 512 | 3.02 | 0.1007 | 0.353518 |
| 4b_math_subset43_joint_auf | 512 | 4.29 | 0.1430 | 0.539479 |
| 4b_math_subset43_maps_full | 512 | 3.01 | 0.1002 | 0.352524 |
| 4b_math_subset43_maps_r128 | 512 | 2.76 | 0.0918 | 0.611848 |
| 4b_math_subset44_body_r128 | 512 | 3.07 | 0.1024 | 0.343110 |
| 4b_math_subset44_fusion_delta | 512 | 3.02 | 0.1006 | 0.359735 |
| 4b_math_subset44_joint_auf | 512 | 4.29 | 0.1431 | 0.451234 |
| 4b_math_subset44_maps_full | 512 | 2.98 | 0.0993 | 0.333507 |
| 4b_math_subset44_maps_r128 | 512 | 2.76 | 0.0920 | 0.524838 |
| 4b_nanocoder_subset43_body_r128 | 512 | 3.02 | 0.1007 | 0.715214 |
| 4b_nanocoder_subset43_fusion_delta | 512 | 3.02 | 0.1008 | 0.704434 |
| 4b_nanocoder_subset43_joint_auf | 512 | 4.26 | 0.1420 | 1.120255 |
| 4b_nanocoder_subset43_maps_full | 512 | 3.01 | 0.1003 | 0.697284 |
| 4b_nanocoder_subset43_maps_r128 | 512 | 2.73 | 0.0910 | 1.817997 |
| 4b_nanocoder_subset44_body_r128 | 512 | 3.03 | 0.1011 | 0.487435 |
| 4b_nanocoder_subset44_fusion_delta | 512 | 3.03 | 0.1010 | 0.470729 |
| 4b_nanocoder_subset44_joint_auf | 512 | 4.28 | 0.1427 | 0.739555 |
| 4b_nanocoder_subset44_maps_full | 512 | 3.02 | 0.1006 | 0.478706 |
| 4b_nanocoder_subset44_maps_r128 | 512 | 2.76 | 0.0919 | 1.186067 |
| 8b_codealpaca_subset43_maps_full | 512 | 4.35 | 0.1450 | 0.666771 |
| 8b_codealpaca_subset44_maps_full | 512 | 4.34 | 0.1446 | 0.519517 |
| 8b_math_subset43_maps_full | 512 | 4.42 | 0.1473 | 0.388931 |
| 8b_math_subset44_maps_full | 512 | 4.38 | 0.1460 | 0.374464 |
| T1_subset43_fivew | 6144 | 16.58 | 0.5528 | 0.240162 |
| T1_subset44_fivew | 6144 | 16.17 | 0.5390 | 0.229587 |
| T2_subset43_fivew | 6144 | 18.80 | 0.6267 | 0.267041 |
| T2_subset44_fivew | 6144 | 18.67 | 0.6222 | 0.257822 |
| T4_subset43_fivew | 6144 | 18.88 | 0.6295 | 0.444660 |
| T4_subset44_fivew | 6144 | 18.71 | 0.6238 | 0.428262 |

## Completed cross-transfer timing groups

**Timing qualification for T2/T4 greedy reuse:** historical timings include construction/copy of the pre-tokenized prompt CUDA tensor; E2 timings exclude it. The shared native mean combines one historical and two E2 passes. Durations are unadjusted, so these comparisons do not have identical timing boundaries. Sampled evaluations use the E2 boundary throughout.

A checkpoint row appears only when all its required timing passes are complete: one for the original checkpoint, three for a new checkpoint or shared native. TPS and acceptance below average the complete passes. These are individual checkpoints, not three-checkpoint averages. Missing matched native references are not replaced by another workload or temperature.

| Transfer / workload | Temp | Checkpoint | Timing passes | TPS | Timing SD TPS | Avg acceptance |
|---|---|---|---|---|---|---|
| T1/math | 0 | native | 3 | 219.387 | 0.528 | 8.211 |
| T1/math | 0 | original | 1 | 220.260 | — | 7.984 |
| T1/math | 0 | subset43 | 3 | 219.655 | 0.316 | 7.990 |
| T1/math | 0 | subset44 | 3 | 217.365 | 0.749 | 7.995 |
| T1/math | 1 | native | 3 | 168.847 | 2.496 | 5.895 |
| T1/math | 1 | original | 1 | 168.325 | — | 5.918 |
| T1/math | 1 | subset43 | 3 | 174.905 | 0.661 | 5.950 |
| T1/math | 1 | subset44 | 3 | 175.045 | 0.257 | 5.925 |
| T1/gsm | 0 | native | 3 | 177.880 | 0.491 | 6.479 |
| T1/gsm | 0 | original | 1 | 176.871 | — | 6.242 |
| T1/gsm | 0 | subset43 | 3 | 175.061 | 0.566 | 6.238 |
| T1/gsm | 0 | subset44 | 3 | 173.865 | 0.894 | 6.210 |
| T1/gsm | 1 | native | 3 | 147.901 | 2.238 | 5.343 |
| T1/gsm | 1 | original | 1 | 150.635 | — | 5.474 |
| T1/gsm | 1 | subset43 | 3 | 154.063 | 1.508 | 5.386 |
| T1/gsm | 1 | subset44 | 3 | 153.277 | 1.319 | 5.413 |
| T1/code | 0 | native | 3 | 151.386 | 0.213 | 5.644 |
| T1/code | 0 | original | 1 | 127.608 | — | 4.739 |
| T1/code | 0 | subset43 | 3 | 126.618 | 0.861 | 4.756 |
| T1/code | 0 | subset44 | 3 | 126.620 | 0.899 | 4.772 |
| T1/code | 1 | native | 3 | 118.137 | 1.248 | 4.162 |
| T1/code | 1 | original | 1 | 102.106 | — | 3.686 |
| T1/code | 1 | subset43 | 3 | 104.724 | 0.583 | 3.676 |
| T1/code | 1 | subset44 | 3 | 104.475 | 0.383 | 3.608 |
| T1/chat | 0 | native | 3 | 89.680 | 0.153 | 3.324 |
| T1/chat | 0 | original | 1 | 80.933 | — | 2.887 |
| T1/chat | 0 | subset43 | 3 | 79.424 | 3.271 | 2.885 |
| T1/chat | 0 | subset44 | 3 | 81.078 | 0.563 | 2.898 |
| T1/chat | 1 | native | 3 | 71.296 | 0.988 | 2.645 |
| T1/chat | 1 | original | 1 | 63.370 | — | 2.401 |
| T1/chat | 1 | subset43 | 3 | 67.922 | 0.343 | 2.398 |
| T1/chat | 1 | subset44 | 3 | 67.975 | 0.385 | 2.419 |
| T2/math | 0 | native | 3 | 234.016 | 9.063 | 8.091 |
| T2/math | 0 | original | 1 | 216.366 | — | 7.660 |
| T2/math | 0 | subset43 | 3 | 229.388 | 5.543 | 7.651 |
| T2/math | 0 | subset44 | 3 | 231.685 | 5.057 | 7.660 |
| T2/math | 1 | native | 3 | 189.294 | 2.868 | 6.097 |
| T2/math | 1 | original | 1 | 164.203 | — | 5.553 |
| T2/math | 1 | subset43 | 3 | 180.451 | 3.642 | 5.749 |
| T2/math | 1 | subset44 | 3 | 178.911 | 2.359 | 5.568 |
| T2/gsm | 0 | native | 3 | 183.460 | 5.528 | 6.341 |
| T2/gsm | 0 | original | 1 | 169.533 | — | 5.987 |
| T2/gsm | 0 | subset43 | 3 | 180.189 | 2.368 | 5.984 |
| T2/gsm | 0 | subset44 | 3 | 178.532 | 5.364 | 5.970 |
| T2/gsm | 1 | native | 3 | 164.926 | 1.874 | 5.464 |
| T2/gsm | 1 | original | 1 | 143.961 | — | 4.830 |
| T2/gsm | 1 | subset43 | 3 | 145.024 | 1.218 | 4.777 |
| T2/gsm | 1 | subset44 | 3 | 147.409 | 3.343 | 4.858 |
| T2/code | 0 | native | 3 | 179.225 | 6.758 | 6.262 |
| T2/code | 0 | original | 1 | 130.833 | — | 4.889 |
| T2/code | 0 | subset43 | 3 | 136.930 | 3.259 | 4.878 |
| T2/code | 0 | subset44 | 3 | 139.497 | 3.601 | 4.928 |
| T2/code | 1 | native | 3 | 146.238 | 4.264 | 4.410 |
| T2/code | 1 | original | 1 | 96.264 | — | 3.252 |
| T2/code | 1 | subset43 | 3 | 103.008 | 1.045 | 3.214 |
| T2/code | 1 | subset44 | 3 | 98.666 | 4.706 | 3.252 |
| T2/chat | 0 | native | 3 | 101.136 | 5.025 | 3.361 |
| T2/chat | 0 | original | 1 | 81.155 | — | 2.829 |
| T2/chat | 0 | subset43 | 3 | 86.441 | 0.166 | 2.826 |
| T2/chat | 0 | subset44 | 3 | 86.936 | 0.378 | 2.833 |
| T2/chat | 1 | native | 3 | 77.555 | 3.173 | 2.770 |
| T2/chat | 1 | original | 1 | 65.808 | — | 2.260 |
| T2/chat | 1 | subset43 | 3 | 68.970 | 1.153 | 2.281 |
| T2/chat | 1 | subset44 | 3 | 68.617 | 0.607 | 2.274 |
| T4/math | 0 | native | 3 | 129.143 | 0.810 | 5.121 |
| T4/math | 0 | original | 1 | 121.936 | — | 4.634 |
| T4/math | 0 | subset43 | 3 | 122.350 | 0.341 | 4.628 |
| T4/math | 0 | subset44 | 3 | 122.040 | 0.284 | 4.638 |
| T4/math | 1 | native | 3 | 81.049 | 0.356 | 2.226 |
| T4/math | 1 | original | 1 | 73.978 | — | 1.720 |
| T4/math | 1 | subset43 | 3 | 74.975 | 0.246 | 1.720 |
| T4/math | 1 | subset44 | 3 | 75.297 | 0.593 | 1.727 |
| T4/gsm | 0 | native | 3 | 127.119 | 0.198 | 4.424 |
| T4/gsm | 0 | original | 1 | 90.843 | — | 3.226 |
| T4/gsm | 0 | subset43 | 3 | 89.967 | 0.423 | 3.213 |
| T4/gsm | 0 | subset44 | 3 | 90.017 | 0.481 | 3.216 |
| T4/gsm | 1 | native | 3 | 98.919 | 0.067 | 2.851 |
| T4/gsm | 1 | original | 1 | 75.925 | — | 2.050 |
| T4/gsm | 1 | subset43 | 3 | 77.135 | 0.459 | 2.119 |
| T4/gsm | 1 | subset44 | 3 | 74.756 | 0.110 | 1.901 |
| T4/code | 0 | native | 3 | 122.368 | 0.116 | 4.523 |
| T4/code | 0 | original | 1 | 80.595 | — | 3.054 |
| T4/code | 0 | subset43 | 3 | 79.340 | 0.099 | 3.040 |
| T4/code | 0 | subset44 | 3 | 79.751 | 0.168 | 3.058 |
| T4/code | 1 | native | 3 | 93.532 | 0.059 | 3.032 |
| T4/code | 1 | original | 1 | 63.936 | — | 2.244 |
| T4/code | 1 | subset43 | 3 | 63.478 | 0.151 | 2.171 |
| T4/code | 1 | subset44 | 3 | 64.653 | 0.206 | 2.149 |
| T4/chat | 0 | native | 3 | 114.300 | 0.109 | 3.954 |
| T4/chat | 0 | original | 1 | 60.516 | — | 2.064 |
| T4/chat | 0 | subset43 | 3 | 59.783 | 0.399 | 2.061 |
| T4/chat | 0 | subset44 | 3 | 60.391 | 0.260 | 2.067 |
| T4/chat | 1 | native | 3 | 84.446 | 0.253 | 2.579 |
| T4/chat | 1 | original | 1 | 50.250 | — | 1.636 |
| T4/chat | 1 | subset43 | 3 | 50.078 | 0.125 | 1.540 |
| T4/chat | 1 | subset44 | 3 | 50.760 | 0.545 | 1.576 |

### Three-checkpoint cross-transfer comparisons

| Transfer / workload | Temp | Native TPS | RelaySpec TPS | × native | Gain % | Across-checkpoint SD (×) | Avg acceptance |
|---|---|---|---|---|---|---|---|
| T1/math | 0 | 219.387 | 219.093 | 0.9987 | -0.13 | 0.0070 | 7.990 |
| T1/math | 1 | 168.847 | 172.758 | 1.0232 | 2.32 | 0.0227 | 5.931 |
| T1/gsm | 0 | 177.880 | 175.265 | 0.9853 | -1.47 | 0.0085 | 6.230 |
| T1/gsm | 1 | 147.901 | 152.658 | 1.0322 | 3.22 | 0.0121 | 5.424 |
| T1/code | 0 | 151.386 | 126.949 | 0.8386 | -16.14 | 0.0038 | 4.756 |
| T1/code | 1 | 118.137 | 103.769 | 0.8784 | -12.16 | 0.0122 | 3.657 |
| T1/chat | 0 | 89.680 | 80.479 | 0.8974 | -10.26 | 0.0102 | 2.890 |
| T1/chat | 1 | 71.296 | 66.422 | 0.9316 | -6.84 | 0.0371 | 2.406 |
| T2/math | 0 | 234.016 | 225.813 | 0.9649 | -3.51 | 0.0353 | 7.657 |
| T2/math | 1 | 189.294 | 174.522 | 0.9220 | -7.80 | 0.0474 | 5.624 |
| T2/gsm | 0 | 183.460 | 176.085 | 0.9598 | -4.02 | 0.0313 | 5.981 |
| T2/gsm | 1 | 164.926 | 145.465 | 0.8820 | -11.80 | 0.0107 | 4.821 |
| T2/code | 0 | 179.225 | 135.753 | 0.7574 | -24.26 | 0.0248 | 4.898 |
| T2/code | 1 | 146.238 | 99.312 | 0.6791 | -32.09 | 0.0234 | 3.240 |
| T2/chat | 0 | 101.136 | 84.844 | 0.8389 | -16.11 | 0.0317 | 2.829 |
| T2/chat | 1 | 77.555 | 67.798 | 0.8742 | -12.58 | 0.0223 | 2.272 |
| T4/math | 0 | 129.143 | 122.109 | 0.9455 | -5.45 | 0.0017 | 4.634 |
| T4/math | 1 | 81.049 | 74.750 | 0.9223 | -7.77 | 0.0085 | 1.723 |
| T4/gsm | 0 | 127.119 | 90.275 | 0.7102 | -28.98 | 0.0039 | 3.218 |
| T4/gsm | 1 | 98.919 | 75.939 | 0.7677 | -23.23 | 0.0120 | 2.023 |
| T4/code | 0 | 122.368 | 79.895 | 0.6529 | -34.71 | 0.0052 | 3.050 |
| T4/code | 1 | 93.532 | 64.022 | 0.6845 | -31.55 | 0.0063 | 2.188 |
| T4/chat | 0 | 114.300 | 60.230 | 0.5269 | -47.31 | 0.0034 | 2.064 |
| T4/chat | 1 | 84.446 | 50.363 | 0.5964 | -40.36 | 0.0042 | 1.584 |

Complete three-checkpoint comparisons: **24/24**. [Exact completed and missing timing slots](experiments/paper_expansion_20260919/results/cross_checkpoint_progress.json). Historical greedy imports require an independent provenance audit; their absence here does not authorize rerunning them.


## KiCad matched greedy AR reference

128 prompts, BF16, 2,048 cap. AR is one timing pass. The mapped row averages the three trained checkpoints; native averages three timing passes.

| Method | Request TPS | × AR | × native |
|---|---|---|---|
| AR | 39.308 | 1.0000 | — |
| Native DFlash | 145.049 | 3.6900 | 1.0000 |
| RelaySpec, three-checkpoint mean | 302.925 | 7.7064 | 2.0884 |

Source: [all AR/reference metrics](experiments/paper_expansion_20260919/results/kicad_ar2048_reference.json). Other historical AR comparisons remain in the phase reports; no unmatched AR denominator is introduced here.

## Every completed new timing pass

Each row below contains all 128 prompts and is a **single timing pass**, not necessarily a finished three-pass group. This includes cross-transfer results immediately upon completion. Original greedy reuse is represented in the aggregate tables above and their historical source manifests. Full contracts, hashes, GPU/runtime versions and prompt-level outputs remain in the linked raw files. Cap hits and EOS counts sum to 128.

**315 completed new timing passes currently retrieved.** [Download full numeric table](experiments/paper_expansion_20260919/results/completed_pass_metrics.csv).

| Scope | Checkpoint / method | T | Pass | TPS | Pooled TPS | Avg accept | Mean latency s | Total time s | Output tokens | Steps | Cap hits / EOS | Raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | original | 1.0 | 0 | 73.978 | 44.704 | 1.720 | 14.524 | 1859.07 | 83107 | 48233 | 20 / 108 | [JSON](experiments/paper_expansion_20260919/evaluations/abea95c571397f47328ed9229ee0482908af20e3eca51955e457f2f97b7b0fe9/part0.json) |
|  | original | 1.0 | 0 | 75.925 | 56.789 | 2.050 | 3.960 | 506.82 | 28782 | 13977 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/8bb9927757a29d80128b41d7d99e8a525966d9be412785a431e3ee949aba4014/part0.json) |
|  | original | 1.0 | 0 | 63.936 | 60.072 | 2.244 | 7.916 | 1013.30 | 60871 | 27070 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/1fb7b2c8c2148b5160f0074af9ed3c2d5778fd1ad3e53e8bba5b1329d51d1707/part0.json) |
|  | original | 1.0 | 0 | 50.250 | 44.436 | 1.636 | 13.488 | 1726.43 | 76716 | 46828 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/29c4e9c0a272ad54b7b1a929ab420b18a6ecc4d530e4ce03de055572a276cca4/part0.json) |
| 4b/kicad | 4b_kicad_subset43_body_r128 | 0.0 | 0 | 273.785 | 268.045 | 8.948 | 7.316 | 936.41 | 250999 | 28035 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/531562c1843e65a0d8bbdb5a0c9d21cc8caeb31aa4bee2a51c7e973d9cdfd8d6/part0.json) |
| 4b/kicad | 4b_kicad_subset43_fusion_delta | 0.0 | 0 | 198.841 | 195.583 | 6.741 | 10.026 | 1283.34 | 250999 | 37215 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/591da9fa9d767fbac41868575bde5a061f3cdab79d40a7862be96fa11f836975/part0.json) |
| 4b/kicad | 4b_kicad_subset43_joint_auf | 0.0 | 0 | 296.131 | 286.937 | 10.164 | 6.834 | 874.75 | 250999 | 24683 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/7f52bde164d9fdbf4d70791d916e79f97a5a82e2a9aae30634613ad1a87ac2ef/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_full | 0.0 | 0 | 309.097 | 302.318 | 10.071 | 6.486 | 830.25 | 250999 | 24910 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/908bca0862e2174ef5bf0ae5cedf06914d3ca3075f8c17b91da05f0bd8a1a0ee/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_full | 0.0 | 1 | 299.624 | 293.073 | 10.071 | 6.691 | 856.44 | 250999 | 24910 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/8fe01c2ccd820fee797c0bc025fc6baf3d63dccd451369cf4a625f2dfeb77333/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_full | 0.0 | 2 | 289.262 | 282.992 | 10.071 | 6.929 | 886.95 | 250999 | 24910 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/6480afabdf4441bd67dedc68d5ca29c4c0963fd2127d82db2c141ba0e99feead/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_r128 | 0.0 | 0 | 220.682 | 215.594 | 7.729 | 9.095 | 1164.22 | 250999 | 32457 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/2a88ad72a18209a746ffe8a404fbe6e441d1b34d2872ee461b0dd54a6ebbf8f2/part0.json) |
| 4b/kicad | 4b_kicad_subset44_body_r128 | 0.0 | 0 | 272.329 | 266.700 | 8.950 | 7.353 | 941.13 | 250999 | 28031 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/ef52b13cdcc4fb0498b99f69c3b7fbb1924965bdf8ba81f926bfb399d72610aa/part0.json) |
| 4b/kicad | 4b_kicad_subset44_fusion_delta | 0.0 | 0 | 197.578 | 194.279 | 6.760 | 10.093 | 1291.95 | 250999 | 37109 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/8e8eb91a0e51aee7300acaeb7f25224bbb27b34fc4e493908f7bd6012c3c657b/part0.json) |
| 4b/kicad | 4b_kicad_subset44_joint_auf | 0.0 | 0 | 284.187 | 275.748 | 9.961 | 7.111 | 910.25 | 250999 | 25185 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/9a4c594d6a395e13f653faffd642de16a43d8d0fcc7b86719a639bb8a8429e18/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_full | 0.0 | 0 | 298.277 | 291.714 | 10.084 | 6.722 | 860.43 | 250999 | 24877 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/964c2ac1ca8bc7475f85f4200e491e6b71dcb2a7b5078c2ae14ed225441616dd/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_full | 0.0 | 1 | 299.532 | 292.844 | 10.084 | 6.696 | 857.11 | 250999 | 24877 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/bd6f60e387d72b09501a106be5b6f5f1d168e269f0b6833b6fda20d07bd9dcb5/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_full | 0.0 | 2 | 309.871 | 303.048 | 10.084 | 6.471 | 828.25 | 250999 | 24877 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/8abf0581c6fdb86c7ffeabca670f0092f8c4b7c7ae74909372cc667026538e86/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_r128 | 0.0 | 0 | 216.136 | 211.091 | 7.777 | 9.289 | 1189.06 | 250999 | 32259 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/81e271d10dc113f077a97cfbe907f4ed775ce979d64e1720f0c7fdcf4225e089/part0.json) |
| 4b/kicad | AR | 0.0 | 0 | 39.308 | 39.309 | 1.000 | 49.932 | 6391.26 | 251232 | 251104 | 112 / 16 | [JSON](experiments/paper_expansion_20260919/evaluations/6d096854dee5ccc97d5e3d00906fe497a574e4ce54cb63a82ead48d6364127bd/part0.json) |
| 4b/kicad | native | 0.0 | 1 | 145.090 | 142.843 | 4.816 | 13.728 | 1757.17 | 250999 | 52090 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/e086d45ff789523b6b6d66f62a8b9be499bf195cee38db5e2c89145237d0905c/part0.json) |
| 4b/kicad | native | 0.0 | 2 | 147.409 | 145.106 | 4.816 | 13.514 | 1729.76 | 250999 | 52090 | 111 / 17 | [JSON](experiments/paper_expansion_20260919/evaluations/81720989c66b17643834fc95b2f79254e4ad41ac29386fea6f159e3793dc2cb4/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_full | 1.0 | 0 | 194.087 | 190.105 | 6.562 | 10.249 | 1311.90 | 249399 | 37987 | 108 / 20 | [JSON](experiments/paper_expansion_20260919/evaluations/d4af89bdc21d5a8fe3df2707d9c718ff76732373d46d09b7f3181b6ea7c51e3d/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_full | 1.0 | 1 | 197.774 | 193.667 | 6.562 | 10.061 | 1287.77 | 249399 | 37987 | 108 / 20 | [JSON](experiments/paper_expansion_20260919/evaluations/eb21afa4600abca9e9ef37d8685b2be8111a3416f143e57bb9e2e4064fa466c6/part0.json) |
| 4b/kicad | 4b_kicad_subset43_maps_full | 1.0 | 2 | 192.697 | 188.595 | 6.562 | 10.331 | 1322.41 | 249399 | 37987 | 108 / 20 | [JSON](experiments/paper_expansion_20260919/evaluations/b36a58d826c209b9dd9db5f6e2ec08669222641649a118f4eabac6c458082117/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_full | 1.0 | 0 | 194.985 | 190.278 | 6.505 | 10.263 | 1313.64 | 249957 | 38408 | 109 / 19 | [JSON](experiments/paper_expansion_20260919/evaluations/7ab203fd5ce6902bb9bab5af017231970cd81e8ad9c67012e01c366476865b63/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_full | 1.0 | 1 | 193.575 | 188.932 | 6.505 | 10.336 | 1323.00 | 249957 | 38408 | 109 / 19 | [JSON](experiments/paper_expansion_20260919/evaluations/39f9c4f1fc1c357895cb906de485aa3ce2004968494a0c33ff3086729dfc7c27/part0.json) |
| 4b/kicad | 4b_kicad_subset44_maps_full | 1.0 | 2 | 191.610 | 187.046 | 6.505 | 10.440 | 1336.34 | 249957 | 38408 | 109 / 19 | [JSON](experiments/paper_expansion_20260919/evaluations/dd138e888ad2a28d92a6f50917374ab7a361ea820172e9190702e13c731e1674/part0.json) |
| 4b/kicad | native | 1.0 | 1 | 111.415 | 109.900 | 3.911 | 17.724 | 2268.63 | 249322 | 63723 | 107 / 21 | [JSON](experiments/paper_expansion_20260919/evaluations/a4cf5ae79b239ee5dee53efcb08825521b27e5d7a9c7a4f1567e6b920b9b743d/part0.json) |
| 4b/kicad | native | 1.0 | 2 | 111.660 | 110.096 | 3.911 | 17.692 | 2264.59 | 249322 | 63723 | 107 / 21 | [JSON](experiments/paper_expansion_20260919/evaluations/0297bb26f4fc41975003e36e78e2c2203d31cae97a0917050f0d6e4889f445a7/part0.json) |
| 4b/kicad/kicad | native | 1.0 | 0 | 110.945 | 109.348 | 3.911 | 17.813 | 2280.07 | 249322 | 63723 | 107 / 21 | [JSON](experiments/paper_expansion_20260919/evaluations/1ce2bfacfc6c30b82fa8c5fc2e7483959cf07fa1a0d222ad7c097288869688b2/part0.json) |
| 4b/kicad/kicad | original | 1.0 | 0 | 184.894 | 178.904 | 6.478 | 10.958 | 1402.65 | 250939 | 38720 | 108 / 20 | [JSON](experiments/paper_expansion_20260919/evaluations/06614fff3439dd840c69a78cb2c2134f75abc80c6180ca4bc799d913cab993ec/part0.json) |
| 4b/math | 4b_math_subset43_body_r128 | 0.0 | 0 | 185.571 | 175.051 | 5.939 | 0.873 | 111.70 | 19553 | 3271 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5633da0bec16009be7faa45630bf9dfc4e3951015af3ba18f6cddb150ce23a07/part0.json) |
| 4b/math | 4b_math_subset43_fusion_delta | 0.0 | 0 | 172.998 | 164.498 | 5.832 | 0.929 | 118.86 | 19553 | 3331 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/0927ea457dd6cff9e229720933ed565b55eaab765e81d6c281c7535e21c3c766/part0.json) |
| 4b/math | 4b_math_subset43_joint_auf | 0.0 | 0 | 158.530 | 146.054 | 5.112 | 1.046 | 133.87 | 19553 | 3800 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/46e2db5b8b5d3853f7434c36b1c67406132ae12566b30b154d4150277af693be/part0.json) |
| 4b/math | 4b_math_subset43_maps_r128 | 0.0 | 0 | 141.161 | 128.302 | 4.352 | 1.191 | 152.40 | 19553 | 4463 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/a49c1e664f8c3ad66871a0a0017e47ef2ab4a8abbada7225831fe401a09d4678/part0.json) |
| 4b/math | 4b_math_subset44_body_r128 | 0.0 | 0 | 179.056 | 169.070 | 5.929 | 0.904 | 115.65 | 19553 | 3276 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5b5145752ae77d254b1ada2635a36cfe58d5a0a043c92cbe15acd97e6c31d534/part0.json) |
| 4b/math | 4b_math_subset44_fusion_delta | 0.0 | 0 | 177.345 | 168.357 | 5.797 | 0.907 | 116.14 | 19553 | 3351 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/4e0276698b3570b0a1e96a6158c76c5638092d19fd51b944c7399144673b9839/part0.json) |
| 4b/math | 4b_math_subset44_joint_auf | 0.0 | 0 | 162.973 | 151.043 | 5.157 | 1.011 | 129.45 | 19553 | 3767 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/3f8b117759d650ad2644c5138bdd7d131c54c87eb6d0c04a421a44b161f046e7/part0.json) |
| 4b/math | 4b_math_subset44_maps_r128 | 0.0 | 0 | 140.051 | 127.199 | 4.345 | 1.201 | 153.72 | 19553 | 4471 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/210647649fa236aabbf4d5190f60b8579e10ccc5d2604661d241ebeb3bc13782/part0.json) |
| 4b/math | 4b_math_subset43_maps_full | 1.0 | 0 | 161.069 | 151.915 | 5.249 | 0.968 | 123.86 | 18816 | 3560 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/1c9850c836e4d4b55e335413fe651550c976147a562ebc34822c4e9feedc7978/part0.json) |
| 4b/math | 4b_math_subset43_maps_full | 1.0 | 1 | 160.089 | 150.851 | 5.249 | 0.974 | 124.73 | 18816 | 3560 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/8bf5e7ffff2d3af76d8cf9caac796785fadfcfc2ff90d82c78af02ecac665c87/part0.json) |
| 4b/math | 4b_math_subset43_maps_full | 1.0 | 2 | 160.946 | 151.593 | 5.249 | 0.970 | 124.12 | 18816 | 3560 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5f308720ddac729ca3261cdb2f6f4a42d548041f02a3459989d08993c1c389c2/part0.json) |
| 4b/math | 4b_math_subset44_maps_full | 1.0 | 0 | 161.587 | 151.868 | 5.207 | 0.968 | 123.94 | 18822 | 3590 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/4d9d4bef036e149e181be052a4accf07fb0468e31a113bc17ec3afd98ff2e05b/part0.json) |
| 4b/math | 4b_math_subset44_maps_full | 1.0 | 1 | 159.855 | 150.189 | 5.207 | 0.979 | 125.32 | 18822 | 3590 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5f417b32485ab7507ee5306d8b84bbc2a7d4fa96ec8274c3bf598322576734fc/part0.json) |
| 4b/math | 4b_math_subset44_maps_full | 1.0 | 2 | 156.631 | 147.204 | 5.207 | 0.999 | 127.86 | 18822 | 3590 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/bf250c9596bee9050425824d4e49afb9f7e5b43c2956cfd8844ab7bf3974da5b/part0.json) |
| 4b/math | native | 1.0 | 1 | 121.649 | 120.280 | 4.116 | 1.216 | 155.65 | 18722 | 4517 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/b24c1be60342dd12fb032b528ac44d74ed051b94a054583f8557712dd2ac8f0f/part0.json) |
| 4b/math | native | 1.0 | 2 | 122.315 | 120.946 | 4.116 | 1.209 | 154.80 | 18722 | 4517 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/9ed9f022c4195410051a1d3c821fe2d3e17e0494816c9c178922565f732ba8e0/part0.json) |
| 4b/math/math | native | 1.0 | 0 | 115.510 | 114.217 | 4.116 | 1.281 | 163.92 | 18722 | 4517 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/65d3f1dc2866346f35621d29426f158bee703339618403445c32e550e29b54fd/part0.json) |
| 4b/math/math | original | 1.0 | 0 | 147.660 | 137.342 | 5.110 | 1.092 | 139.75 | 19193 | 3731 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/61695ff5e36c37b4cef6088c12860e7b4a88a812d31e3e69d735b0cd1c4fe2cf/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_body_r128 | 0.0 | 0 | 169.809 | 160.851 | 5.580 | 1.353 | 173.23 | 27864 | 4971 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/8376290bcbd1ad483bab9c5acf482868e2167a7c77acd72fd3e198c0be2ea7d0/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_fusion_delta | 0.0 | 0 | 167.933 | 159.295 | 5.536 | 1.367 | 174.92 | 27864 | 5010 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/616b0882bfe69ae87ca5f1bed763f0f91f0549fb73e848414de84eb493cf7080/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_joint_auf | 0.0 | 0 | 145.036 | 133.027 | 4.514 | 1.636 | 209.46 | 27864 | 6145 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/cf8d252da897dfae4d38c7309dc66170b53f8a2a9f6c1d6e6df9ab9188302705/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_full | 0.0 | 0 | 172.123 | 162.126 | 5.522 | 1.343 | 171.87 | 27864 | 5023 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/221cc0de2323a4ed7fbd35f961e507a5ee1106b219a76eb9ed9e5be0d938675d/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_full | 0.0 | 1 | 172.112 | 162.150 | 5.522 | 1.343 | 171.84 | 27864 | 5023 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/fa532500aadd30c1da13cd2bfe0f083ec12919477570de8544308dfea77416fb/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_full | 0.0 | 2 | 164.347 | 154.895 | 5.522 | 1.405 | 179.89 | 27864 | 5023 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/14054d784150d578eaa4db8b90f3f78ae1e9b781b1433c4e0ef26503a1cad205/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_r128 | 0.0 | 0 | 113.722 | 101.358 | 3.368 | 2.148 | 274.91 | 27864 | 8235 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/0975ae96ba49fcfd9cf64835f27bddd86b4fd9de253badccbbd5781107f9cbaf/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_body_r128 | 0.0 | 0 | 176.426 | 166.436 | 5.584 | 1.308 | 167.42 | 27864 | 4967 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/1ab77d7325b716f4e1b3453f92a4bbded5eaac09ee83c2a9d4adefd2bed0a06f/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_fusion_delta | 0.0 | 0 | 167.042 | 158.371 | 5.509 | 1.375 | 175.94 | 27864 | 5035 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/c1c7dfef3e15f74f70bef1a20dd00a4e881ee0a77c820d378c9215e4699866a7/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_joint_auf | 0.0 | 0 | 144.477 | 132.093 | 4.545 | 1.648 | 210.94 | 27864 | 6102 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/685bc9a7bc8bb43d63f82c87878d30d33350ee2ae64970229bbb93d093022b57/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_full | 0.0 | 0 | 174.893 | 165.724 | 5.505 | 1.314 | 168.14 | 27864 | 5038 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/3054ee5ec7fd065b7d0caf7063e387c424fb491c3eb182d80968b4072605093b/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_full | 0.0 | 1 | 169.455 | 160.599 | 5.505 | 1.355 | 173.50 | 27864 | 5038 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/1cd64b5634847982250ddab18ab5932ff59446fab92a25c03da38392e7b0304a/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_full | 0.0 | 2 | 171.271 | 162.339 | 5.505 | 1.341 | 171.64 | 27864 | 5038 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/1d3ff8efaf417abb6d51c220db14e9e4adcd73ec2b2f422844392d78317dc1a4/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_r128 | 0.0 | 0 | 113.980 | 101.128 | 3.373 | 2.153 | 275.53 | 27864 | 8223 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/fa0306617ae63b1e1404ef99ee49350b155c21464bfb85b9572e540feb0b2bef/part0.json) |
| 4b/nanocoder | native | 0.0 | 1 | 155.638 | 150.007 | 5.111 | 1.451 | 185.75 | 27864 | 5427 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/b14727d6790d50ebd98af52efca1a21a2a152e3e3f4c54e8da92f41297a22f4e/part0.json) |
| 4b/nanocoder | native | 0.0 | 2 | 154.180 | 148.754 | 5.111 | 1.463 | 187.32 | 27864 | 5427 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/d6bf5d7c49122488fc0050e4b9fb95264ad96bd66753cfdb2c2e1e8c7e260be5/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_full | 1.0 | 0 | 117.369 | 106.293 | 3.574 | 2.342 | 299.79 | 31866 | 8880 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/db71195f8387a498cc6927b6e3ea9583da9cb334529a3476a10f73e54faf6afc/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_full | 1.0 | 1 | 115.626 | 104.662 | 3.574 | 2.379 | 304.47 | 31866 | 8880 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/48d58968ea569174add2343231a235ba6403252e0efea5f78857a07248000b03/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset43_maps_full | 1.0 | 2 | 115.385 | 104.569 | 3.574 | 2.381 | 304.74 | 31866 | 8880 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/eb0f507b6e76dccc3b155eee825288da6a09b6c00804c6aac92032d2e5b7da4a/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_full | 1.0 | 0 | 117.149 | 103.980 | 3.588 | 2.225 | 284.74 | 29607 | 8215 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/92ff2db4ca10347b5a6f9e0e37423a3354b8a8a6dd9dff0920831bc906c0c9b7/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_full | 1.0 | 1 | 118.152 | 105.089 | 3.588 | 2.201 | 281.73 | 29607 | 8215 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/faf463bf9caefaa8876d2a1161de67ec27b8d77659dfb0d1e373372a726f9218/part0.json) |
| 4b/nanocoder | 4b_nanocoder_subset44_maps_full | 1.0 | 2 | 116.550 | 103.525 | 3.588 | 2.234 | 285.99 | 29607 | 8215 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5e8bd1921d1d08da3b26b404e8739e449e5605af34da6fb61f6bbfa4d0c946d5/part0.json) |
| 4b/nanocoder | native | 1.0 | 1 | 110.730 | 101.951 | 3.477 | 2.228 | 285.20 | 29076 | 8326 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/eb13369f07ad7895143ba34ef6cc000e0fba6dba9673a533d2851906384eefc5/part0.json) |
| 4b/nanocoder | native | 1.0 | 2 | 112.121 | 103.204 | 3.477 | 2.201 | 281.73 | 29076 | 8326 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/65dc234e4c2f381d174046ec4d69ae979e95ffddba78c624dfc28bba253bc8e4/part0.json) |
| 4b/nanocoder/nanocoder | native | 1.0 | 0 | 99.183 | 91.170 | 3.477 | 2.492 | 318.92 | 29076 | 8326 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/f056cc6483515eb9700791469ec4bbf4ae1616aed487712f61736327864ee59b/part0.json) |
| 4b/nanocoder/nanocoder | original | 1.0 | 0 | 107.869 | 96.780 | 3.622 | 2.449 | 313.46 | 30337 | 8341 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/53f7a22514861a0ab4e0351bf7ce209c2d927791f90b7cf1e583be0f1a6cfbc9/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset43_maps_full | 0.0 | 0 | 160.346 | 150.286 | 5.634 | 1.115 | 142.67 | 21442 | 3783 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/c1f2f0f3a0bdf521571880983ead69ce9528283ab5f38cfcca0eca4f981647c0/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset43_maps_full | 0.0 | 1 | 160.592 | 150.579 | 5.634 | 1.112 | 142.40 | 21442 | 3783 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/514fd9781e638d7f5a3526468b543e6ba01392084a81f01701aebbf30b24ba9c/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset43_maps_full | 0.0 | 2 | 160.650 | 150.586 | 5.634 | 1.112 | 142.39 | 21442 | 3783 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/f0d00791fac33c3184424a736e513b19ddfa0b54e64352522124861c3b5efe5d/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset44_maps_full | 0.0 | 0 | 162.572 | 150.236 | 5.639 | 1.115 | 142.72 | 21442 | 3780 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/4b6846bb0aa49b7e34ebecd4f76cd6f9ab0d645d6346e6844265f50358c533f8/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset44_maps_full | 0.0 | 1 | 163.001 | 150.618 | 5.639 | 1.112 | 142.36 | 21442 | 3780 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/3baa1e5d5939320a15b70d0acb88f50e0f9558663937b02de4c0c785e5a829ba/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset44_maps_full | 0.0 | 2 | 163.160 | 150.802 | 5.639 | 1.111 | 142.19 | 21442 | 3780 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/1d0f8eb84ab2b30128d914b7c3ff204340b15f293d86e0fd618852e5bffe4a6c/part0.json) |
| 8b/codealpaca | native | 0.0 | 1 | 155.335 | 150.036 | 5.618 | 1.117 | 142.91 | 21442 | 3794 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/46a9dcd5620474fbebd62e83df57f11e0e5e0173d32b9657ee158a4e7d33a5e8/part0.json) |
| 8b/codealpaca | native | 0.0 | 2 | 155.129 | 149.879 | 5.618 | 1.118 | 143.06 | 21442 | 3794 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/de13f52d5b151e7ebd582e144809933e4ade48bfb382c921da960940ca831d7f/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset43_maps_full | 1.0 | 0 | 131.465 | 121.807 | 4.566 | 1.345 | 172.19 | 20974 | 4565 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/2b893dbc2eae972c5b5995b75d545feb96f15bf2c48270b136b88acce4a71765/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset43_maps_full | 1.0 | 1 | 131.603 | 121.962 | 4.566 | 1.344 | 171.97 | 20974 | 4565 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/7e6db5ffb328a1ab8b60e17308e6c76c2f0f7f1e8434add8ee37c514415efa50/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset43_maps_full | 1.0 | 2 | 131.307 | 121.708 | 4.566 | 1.346 | 172.33 | 20974 | 4565 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/62453d7b896c7720731cf84857aef2f423385eee4fd69516448c8a7c6b64e557/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset44_maps_full | 1.0 | 0 | 126.446 | 114.373 | 4.291 | 1.450 | 185.59 | 21227 | 4917 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/1dfd4e9009946d9c67fb23acfeee6718119ebdd798378c83571fb7e23d4dabf8/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset44_maps_full | 1.0 | 1 | 126.497 | 114.608 | 4.291 | 1.447 | 185.21 | 21227 | 4917 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/9a6a80eeadc801a7f72ccfe54fd5557483735d03153622f0be8a7eb480a79103/part0.json) |
| 8b/codealpaca | 8b_codealpaca_subset44_maps_full | 1.0 | 2 | 126.762 | 114.559 | 4.291 | 1.448 | 185.29 | 21227 | 4917 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/e21851784c899a9f299aeaa5086c1674b8e967284d20de513e49ecb9e629d96a/part0.json) |
| 8b/codealpaca | native | 1.0 | 1 | 124.647 | 117.119 | 4.377 | 1.372 | 175.62 | 20568 | 4670 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/a7d4b797920dc1f7e84769a50637612a2430593e449ee78b93a824b296ce0fd2/part0.json) |
| 8b/codealpaca | native | 1.0 | 2 | 124.287 | 116.819 | 4.377 | 1.376 | 176.07 | 20568 | 4670 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/129d8703a04cf57af7fd64ac3812dd4fedb1b977d29f066ee3f4b2eb0d6a8830/part0.json) |
| 8b/codealpaca/codealpaca | native | 1.0 | 0 | 120.819 | 114.005 | 4.377 | 1.409 | 180.41 | 20568 | 4670 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/e882f847a7469ef1266cdb58f9deb7413f123be736348193662c00328ecbd8cd/part0.json) |
| 8b/codealpaca/codealpaca | original | 1.0 | 0 | 125.099 | 110.486 | 4.241 | 1.493 | 191.10 | 21114 | 4948 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/35983306e3d927831435fb7e0a78af7e0d20bb93525ecd89af249687d5f85c62/part0.json) |
| 8b/math | 8b_math_subset43_maps_full | 1.0 | 0 | 134.724 | 128.515 | 4.844 | 1.308 | 167.37 | 21509 | 4414 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/ce05f871d35f4c6d0c6a8820b0b382209d7bf8dea60904c035f049a867aa961f/part0.json) |
| 8b/math | 8b_math_subset43_maps_full | 1.0 | 1 | 134.956 | 128.717 | 4.844 | 1.305 | 167.10 | 21509 | 4414 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/a7c820727d076ed01e432caae99eb24366bf359264ae09da05bfb55d8805a448/part0.json) |
| 8b/math | 8b_math_subset43_maps_full | 1.0 | 2 | 134.880 | 128.669 | 4.844 | 1.306 | 167.16 | 21509 | 4414 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/a7ac9697831d7be228633891e994127ac82c3aa21f84e90de9ab219baf2f90c7/part0.json) |
| 8b/math | 8b_math_subset44_maps_full | 1.0 | 0 | 134.724 | 125.524 | 4.710 | 1.278 | 163.56 | 20531 | 4332 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/93df67fcdea4b164d05e64146ded1209423f150159fa98f43139563cee7107ed/part0.json) |
| 8b/math | 8b_math_subset44_maps_full | 1.0 | 1 | 134.987 | 125.753 | 4.710 | 1.276 | 163.27 | 20531 | 4332 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/189aaed019d9060b95a374a2131d86b4818f0cd46ea0c3a65bdacfe74b45aca2/part0.json) |
| 8b/math | 8b_math_subset44_maps_full | 1.0 | 2 | 134.629 | 125.383 | 4.710 | 1.279 | 163.75 | 20531 | 4332 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/22a9ff2673fb16f904c48198c967b7ac65e26e3618abbdbcef2b8ad52b307213/part0.json) |
| 8b/math | native | 1.0 | 1 | 105.136 | 97.810 | 3.666 | 1.840 | 235.50 | 23034 | 6249 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5218fad9751e3068765416a42c7e34e7fc8eb8fd9623d0d1dac29ca33ca53708/part0.json) |
| 8b/math | native | 1.0 | 2 | 105.194 | 97.828 | 3.666 | 1.839 | 235.45 | 23034 | 6249 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/46b903fa4e23d902954cdf95cea2d3393c212b41d338790426861932596b199c/part0.json) |
| 8b/math/math | native | 1.0 | 0 | 102.208 | 95.379 | 3.666 | 1.887 | 241.50 | 23034 | 6249 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/ea150855dd5e33b3dbe1523c92cd5aa2c3aa11360333e96e406fe27ca5b1f6f7/part0.json) |
| 8b/math/math | original | 1.0 | 0 | 127.191 | 109.872 | 4.306 | 1.542 | 197.44 | 21693 | 5008 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/996cf6442826b50857c50a0fe2df538d21da7105aa7c8c47e3e17b5963441cf6/part0.json) |
| T1/chat | T1_subset43_fivew | 0.0 | 0 | 75.648 | 73.665 | 2.885 | 9.631 | 1232.82 | 90816 | 31432 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/28fddf1d11b5ed162b91467c8486a28dff43c157868b6ae307977fb6d3c49ed3/part0.json) |
| T1/chat | T1_subset43_fivew | 0.0 | 1 | 81.253 | 78.600 | 2.885 | 9.027 | 1155.42 | 90816 | 31432 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/40d3d6a0c0ad6ac51b8264b718ffe7cc7316acd5320e50ecdafb29dfa86cf76d/part0.json) |
| T1/chat | T1_subset43_fivew | 0.0 | 2 | 81.373 | 78.644 | 2.885 | 9.022 | 1154.77 | 90816 | 31432 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/bdec135a942d19e6d22d5f20fffd360a90c1632bd6be1f10fe0a3f2243983abd/part0.json) |
| T1/chat | T1_subset44_fivew | 0.0 | 0 | 80.597 | 78.229 | 2.898 | 9.070 | 1160.90 | 90816 | 31290 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/8f9bf9d201fa08c12a27db7b1fad4f11bc18e4e6c7fb342c3cedfcbb94074414/part0.json) |
| T1/chat | T1_subset44_fivew | 0.0 | 1 | 80.939 | 78.562 | 2.898 | 9.031 | 1155.98 | 90816 | 31290 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/4cb122a8cfcde78fd3bb3eb55cfb13312e372957c000f0021a4893af8a509c8b/part0.json) |
| T1/chat | T1_subset44_fivew | 0.0 | 2 | 81.698 | 79.132 | 2.898 | 8.966 | 1147.65 | 90816 | 31290 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/5d7cf67b3ffdac3c0a22418c9c3da5792c9b4dbc960662922ca0acb345f8eb55/part0.json) |
| T1/chat | native | 0.0 | 1 | 89.759 | 87.862 | 3.324 | 8.075 | 1033.62 | 90816 | 27286 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/118cdfc4a1fa7a12913eb348ba210df890d54b4928c02c26118371a5be662ca1/part0.json) |
| T1/chat | native | 0.0 | 2 | 89.776 | 87.905 | 3.324 | 8.071 | 1033.11 | 90816 | 27286 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/aa2398e4a405472db71f60011cfcd628f88ffdd0ce9cf1e279f926c1b1596680/part0.json) |
| T1/chat | T1_subset43_fivew | 1.0 | 0 | 67.543 | 64.249 | 2.398 | 10.728 | 1373.22 | 88228 | 36746 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/cf5941da4183c0efbd9968bc41d348cdc110f572e306e5d1ad83434154d07401/part0.json) |
| T1/chat | T1_subset43_fivew | 1.0 | 1 | 68.014 | 64.697 | 2.398 | 10.654 | 1363.72 | 88228 | 36746 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/1b980b3708354884942aff66ddd9e311f1d9c404145896e5d92f91cb1f89105a/part0.json) |
| T1/chat | T1_subset43_fivew | 1.0 | 2 | 68.210 | 64.784 | 2.398 | 10.640 | 1361.88 | 88228 | 36746 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/fccc7783f891ab44d9dc8eee40f178bcbaf65c8b5b05d81fff2d4306416efacd/part0.json) |
| T1/chat | T1_subset44_fivew | 1.0 | 0 | 67.785 | 64.667 | 2.419 | 11.036 | 1412.63 | 91350 | 37714 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/2a1d52a3452110b188fe60f2232c53a0496f3fc3b3eb992ea833cd2519c423fe/part0.json) |
| T1/chat | T1_subset44_fivew | 1.0 | 1 | 68.419 | 65.202 | 2.419 | 10.946 | 1401.03 | 91350 | 37714 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/55704a4215d46fcc960b0ade42c26589ebacc1953315d680319a7ce405d79a4b/part0.json) |
| T1/chat | T1_subset44_fivew | 1.0 | 2 | 67.722 | 64.712 | 2.419 | 11.028 | 1411.63 | 91350 | 37714 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/fb00e9886b2a1b6b805e440b1ed68903c8e06bfc8b7584360e42715a380f56dd/part0.json) |
| T1/chat | native | 1.0 | 0 | 70.155 | 67.748 | 2.645 | 10.275 | 1315.16 | 89099 | 33635 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/b4bde2f9cd807ec79bf3d7fba1ec47eb58ef23b0fe7af640479d27184027a9c3/part0.json) |
| T1/chat | native | 1.0 | 1 | 71.866 | 69.042 | 2.645 | 10.082 | 1290.51 | 89099 | 33635 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/f176ec168411f0368d071d916ab7e8b11d9a29a1d93d03360a93f5d3b17bb417/part0.json) |
| T1/chat | native | 1.0 | 2 | 71.867 | 69.080 | 2.645 | 10.076 | 1289.79 | 89099 | 33635 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/1aac0e2d1587ec5849e58e3714a1b2bb9ec249dcba14d9b687d1f6cf24ca6d97/part0.json) |
| T1/chat | original | 1.0 | 0 | 63.370 | 61.503 | 2.401 | 11.284 | 1444.39 | 88835 | 36947 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/d230aa5078112d2ed8d97b4b093ba448c49a2c041ce733f02f68a4b743443cd6/part0.json) |
| T1/code | T1_subset43_fivew | 0.0 | 0 | 127.439 | 125.128 | 4.756 | 4.413 | 564.85 | 70679 | 14835 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/0f332d0ae86b14424dcf83bb15a03a14e179cf430f90ade3ad0eed0b4d7889bb/part0.json) |
| T1/code | T1_subset43_fivew | 0.0 | 1 | 126.692 | 124.501 | 4.756 | 4.435 | 567.70 | 70679 | 14835 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/30721fc96ac958e3e062d4630eca61f9d8662caf864f7d1aebfb213d32f21a12/part0.json) |
| T1/code | T1_subset43_fivew | 0.0 | 2 | 125.723 | 123.972 | 4.756 | 4.454 | 570.12 | 70679 | 14835 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/a426e606cbeac8b81f7837e5adf6b006a9a56aee80fb10892cd5ccd1a82ed6aa/part0.json) |
| T1/code | T1_subset44_fivew | 0.0 | 0 | 127.411 | 125.370 | 4.772 | 4.404 | 563.76 | 70679 | 14785 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/a1f0b01ec2651871621867ae380483e79b943f3520a7d9d94793c8a4d248492b/part0.json) |
| T1/code | T1_subset44_fivew | 0.0 | 1 | 125.642 | 124.033 | 4.772 | 4.452 | 569.84 | 70679 | 14785 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/747d1619a46d53b3c5df0e8b526d19acc0acf9baff6a515fb92000f4724f7f60/part0.json) |
| T1/code | T1_subset44_fivew | 0.0 | 2 | 126.808 | 124.921 | 4.772 | 4.420 | 565.79 | 70679 | 14785 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/802ea79b4780135a2fdabddc09402559c79278c0e41b7a4e30e20bd56af1d09a/part0.json) |
| T1/code | native | 0.0 | 1 | 151.217 | 144.163 | 5.644 | 3.830 | 490.27 | 70679 | 12500 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/a38193a99290a349637fba23140495720eafe9bcfdd91a1aa4f002da2f0327b4/part0.json) |
| T1/code | native | 0.0 | 2 | 151.316 | 144.172 | 5.644 | 3.830 | 490.24 | 70679 | 12500 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/d781aae6c822078992441dd364f9ff01a4ef2ad96e448fa0bad324b50d76c642/part0.json) |
| T1/code | T1_subset43_fivew | 1.0 | 0 | 105.198 | 95.908 | 3.676 | 6.202 | 793.87 | 76139 | 20677 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/70c8a2e5102c4ee132b2cfcd6eb0b660e3f549706e8fc3386d042d3740913f3e/part0.json) |
| T1/code | T1_subset43_fivew | 1.0 | 1 | 104.901 | 95.631 | 3.676 | 6.220 | 796.18 | 76139 | 20677 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/ca80d3028dd70edc5a17a6ff80dee59945db768a9472874fcb94db9634034e8f/part0.json) |
| T1/code | T1_subset43_fivew | 1.0 | 2 | 104.074 | 95.050 | 3.676 | 6.258 | 801.04 | 76139 | 20677 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/e0d46ea69ccde2e9f8cd2b0fae5e41809244b94ef4b93d29b0e0e3d51ce51672/part0.json) |
| T1/code | T1_subset44_fivew | 1.0 | 0 | 104.810 | 94.522 | 3.608 | 5.701 | 729.66 | 68969 | 19081 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/47a9d201e0b07a6f0e11bc9170d5b74488cc0718d5f47036bfe0d1c928c124cf/part0.json) |
| T1/code | T1_subset44_fivew | 1.0 | 1 | 104.558 | 94.273 | 3.608 | 5.716 | 731.58 | 68969 | 19081 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/5e9600e07b7535b5de93d31147aef1c75a6f78b9c1a920f464a65c719c59ee6c/part0.json) |
| T1/code | T1_subset44_fivew | 1.0 | 2 | 104.058 | 93.849 | 3.608 | 5.741 | 734.89 | 68969 | 19081 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/5ec5bb2c476dbfbac5029905b342e32c8f85fce14c951f6f20ced8967e5370d9/part0.json) |
| T1/code | native | 1.0 | 0 | 116.697 | 103.463 | 4.162 | 5.610 | 718.12 | 74299 | 17819 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/f5b41949891c42a9bc27a7a7da2fe6a96a2c22b56388353ea7aea0dd68edf5c9/part0.json) |
| T1/code | native | 1.0 | 1 | 118.816 | 105.107 | 4.162 | 5.523 | 706.89 | 74299 | 17819 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/0eaf733fda6b47fe93a976e0fd7dadaa0728000d2575bce84c9067831d6482fa/part0.json) |
| T1/code | native | 1.0 | 2 | 118.900 | 105.208 | 4.162 | 5.517 | 706.21 | 74299 | 17819 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/b89d641248c6006131e94b3d4f270b9885d717ef44679bdc55c96988cfe83e11/part0.json) |
| T1/code | original | 1.0 | 0 | 102.106 | 94.088 | 3.686 | 6.151 | 787.36 | 74081 | 20062 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/33d746e15298cbd8579601baafea5a4c9d2d2a6604ba27c7d4fc000c151927ba/part0.json) |
| T1/gsm | T1_subset43_fivew | 0.0 | 0 | 175.181 | 172.317 | 6.238 | 1.637 | 209.56 | 36111 | 5768 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/bbb7be486575e208be4379630c76894ba0b2f08270f4f5c55f9d95c4800b317f/part0.json) |
| T1/gsm | T1_subset43_fivew | 0.0 | 1 | 175.557 | 172.589 | 6.238 | 1.635 | 209.23 | 36111 | 5768 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/4be1085c92375111bcabe423af0a7bb6dc4e2bee0899b24392c157115772bcd2/part0.json) |
| T1/gsm | T1_subset43_fivew | 0.0 | 2 | 174.444 | 171.674 | 6.238 | 1.643 | 210.35 | 36111 | 5768 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/b0d0f1eab2fa538033c87e02c454a679547a52794f1472f2c33e52b89f7a49b1/part0.json) |
| T1/gsm | T1_subset44_fivew | 0.0 | 0 | 174.236 | 171.190 | 6.210 | 1.648 | 210.94 | 36111 | 5794 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/b478f7640dbf41792ce9c10e70da1e62e9067ed4ac4488dc93679a09e9ac3ced/part0.json) |
| T1/gsm | T1_subset44_fivew | 0.0 | 1 | 174.513 | 171.494 | 6.210 | 1.645 | 210.57 | 36111 | 5794 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/12e310250f15a3537c74c7fed70ef78859bb326e61cc3591f7afd61b6e095ca7/part0.json) |
| T1/gsm | T1_subset44_fivew | 0.0 | 2 | 172.845 | 169.915 | 6.210 | 1.660 | 212.52 | 36111 | 5794 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/1dfa3679d5cbe9f3907269ed280db99ae28fe0dcd6335b4c078e6512b928ff6b/part0.json) |
| T1/gsm | native | 0.0 | 1 | 177.362 | 173.225 | 6.479 | 1.629 | 208.46 | 36111 | 5554 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/8c5a888353dab11bb0e71d6d2df7ee490b9f58876ef8b89006212d7875f935ba/part0.json) |
| T1/gsm | native | 0.0 | 2 | 178.337 | 174.264 | 6.479 | 1.619 | 207.22 | 36111 | 5554 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/fedaecd1ade0f248f7368622244df03e666933fb84457927f1e50aec8e439f81/part0.json) |
| T1/gsm | T1_subset43_fivew | 1.0 | 0 | 154.437 | 148.086 | 5.386 | 1.838 | 235.28 | 34841 | 6445 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/da5bc8988b30ffecdea6632c9ed3da8e8852da77c438fe8b4dfd2b7c80a37aa3/part0.json) |
| T1/gsm | T1_subset43_fivew | 1.0 | 1 | 155.348 | 148.900 | 5.386 | 1.828 | 233.99 | 34841 | 6445 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/89166eaadf7b153528fa499eabc489e2c85f92260f12aff7127dad19870ea823/part0.json) |
| T1/gsm | T1_subset43_fivew | 1.0 | 2 | 152.403 | 146.297 | 5.386 | 1.861 | 238.15 | 34841 | 6445 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/72fff5e215ce6365e89c0378ab020c13086501248566dfd6e481565034d86130/part0.json) |
| T1/gsm | T1_subset44_fivew | 1.0 | 0 | 152.741 | 147.422 | 5.413 | 1.823 | 233.28 | 34391 | 6330 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/69bb5fcdf32cda70bfdb5987f1aff4f7673fe8eed622e20c3965dba8797912b9/part0.json) |
| T1/gsm | T1_subset44_fivew | 1.0 | 1 | 154.779 | 149.322 | 5.413 | 1.799 | 230.31 | 34391 | 6330 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/3f202b538d03e9d3d96e26e35aeaee4acb239ca2ffdd8434116077255c5aece2/part0.json) |
| T1/gsm | T1_subset44_fivew | 1.0 | 2 | 152.310 | 147.170 | 5.413 | 1.826 | 233.68 | 34391 | 6330 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/669f09bbb32dcc84516c27eb2185035566ec8018b78d329262cd28b16c7632a0/part0.json) |
| T1/gsm | native | 1.0 | 0 | 145.348 | 139.107 | 5.343 | 2.054 | 262.97 | 36581 | 6823 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/0cdad686be6e4b309e90be33f0c083148fe9153c1c4b36c4bfab9100b31df983/part0.json) |
| T1/gsm | native | 1.0 | 1 | 148.835 | 142.179 | 5.343 | 2.010 | 257.29 | 36581 | 6823 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/fd9a20f095ecd2780a96d8c894555f26b36024a62325ae2f6a67005b0c1086bb/part0.json) |
| T1/gsm | native | 1.0 | 2 | 149.522 | 142.858 | 5.343 | 2.001 | 256.07 | 36581 | 6823 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/ee1c1bc7f74f816e508a68530dcb1d20c2815ea0760b708c09b441233d75a777/part0.json) |
| T1/gsm | original | 1.0 | 0 | 150.635 | 145.195 | 5.474 | 1.876 | 240.14 | 34867 | 6346 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/8c53b6ebc41eaa45a3dc0da76fb1fec0edd60e304fd386d1227ad02943416f6e/part0.json) |
| T1/math | T1_subset43_fivew | 0.0 | 0 | 219.296 | 216.698 | 7.990 | 3.174 | 406.25 | 88033 | 11002 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/93117b5b8b3af5758fb27eab3354fa315b0250ee36bd1f817ff3e80d37aad76c/part0.json) |
| T1/math | T1_subset43_fivew | 0.0 | 1 | 219.775 | 217.105 | 7.990 | 3.168 | 405.49 | 88033 | 11002 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/771862bab6dc00753ac1b55247a61fb06c3bd2abd28c30ced64f648f582f14b0/part0.json) |
| T1/math | T1_subset43_fivew | 0.0 | 2 | 219.893 | 217.220 | 7.990 | 3.166 | 405.27 | 88033 | 11002 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/bce8bcf778d0f0046e89844c3571a46802016c957e60b6c896786acc19e70ab2/part0.json) |
| T1/math | T1_subset44_fivew | 0.0 | 0 | 217.526 | 215.152 | 7.995 | 3.197 | 409.17 | 88033 | 10995 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/e405c3e1b7507858dfa21e9ae47c478bb1e5138b492494fd1cd4a67adc23e821/part0.json) |
| T1/math | T1_subset44_fivew | 0.0 | 1 | 216.549 | 214.428 | 7.995 | 3.207 | 410.55 | 88033 | 10995 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/dd9f294b7634981e07f9f8774af84fec2eca07f9240e57c77813306deef30d03/part0.json) |
| T1/math | T1_subset44_fivew | 0.0 | 2 | 218.021 | 215.457 | 7.995 | 3.192 | 408.59 | 88033 | 10995 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/f65402a50fb483df1f0a3b505c7153816c65cda2e61722e90e666196d765327d/part0.json) |
| T1/math | native | 0.0 | 1 | 218.788 | 215.151 | 8.211 | 3.197 | 409.17 | 88033 | 10706 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/98c5ec1e0e795469726cc643dc74c8a680fde337477758e949a174b5773269cf/part0.json) |
| T1/math | native | 0.0 | 2 | 219.585 | 215.856 | 8.211 | 3.186 | 407.83 | 88033 | 10706 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/65a5f2c37c18fc3923def68857c837bd533ec0d94ef4a8656f762cc8f61f6cf5/part0.json) |
| T1/math | T1_subset43_fivew | 1.0 | 0 | 174.165 | 158.744 | 5.950 | 4.613 | 590.47 | 93733 | 15732 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/bcc44a156f165f71bf2ec53a45b38330cda69eb5a55c9663639849c13b547765/part0.json) |
| T1/math | T1_subset43_fivew | 1.0 | 1 | 175.436 | 159.419 | 5.950 | 4.593 | 587.97 | 93733 | 15732 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/61ac850dce17841fda412b8dd6018481be2308c74c42129eca46343a313b14cd/part0.json) |
| T1/math | T1_subset43_fivew | 1.0 | 2 | 175.114 | 159.163 | 5.950 | 4.601 | 588.91 | 93733 | 15732 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/07e0978292f98f462e0bcdb044aff4e5533524eb16285fc2fdec24bcbdb7d4c0/part0.json) |
| T1/math | T1_subset44_fivew | 1.0 | 0 | 175.209 | 158.805 | 5.925 | 4.467 | 571.84 | 90811 | 15304 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/36c583374a25017c84d5d6c970660f66f6c3d5e31ff192761d3d3e37d95ec286/part0.json) |
| T1/math | T1_subset44_fivew | 1.0 | 1 | 174.749 | 158.398 | 5.925 | 4.479 | 573.31 | 90811 | 15304 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/ee14d5f988d97fae1a38eae1b766566858f4e19b7a7992d31ecbfafd0db68cd6/part0.json) |
| T1/math | T1_subset44_fivew | 1.0 | 2 | 175.176 | 158.825 | 5.925 | 4.467 | 571.77 | 90811 | 15304 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/d95f26cfacd47e9bcf7168a1aeddd97515a54c44f592240b70912e41fafb3860/part0.json) |
| T1/math | native | 1.0 | 0 | 165.975 | 150.085 | 5.895 | 4.797 | 614.06 | 92161 | 15612 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/02a449e146edd368ec0686febae6766ff1c6f10d653fcd1a8f4078f5b622e3f6/part0.json) |
| T1/math | native | 1.0 | 1 | 170.490 | 153.384 | 5.895 | 4.694 | 600.85 | 92161 | 15612 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/55f0487b85c15308e8175f7e97deefda2c7cd4f6cf1f9948272a2732efc7cc26/part0.json) |
| T1/math | native | 1.0 | 2 | 170.077 | 153.044 | 5.895 | 4.705 | 602.19 | 92161 | 15612 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/e2d8dd5cad8f4810bafbec61b7552ff09c26f6cd5741ce8540a7f7012aa74ddb/part0.json) |
| T1/math | original | 1.0 | 0 | 168.325 | 153.621 | 5.918 | 4.758 | 609.03 | 93560 | 15787 | 11 / 117 | [JSON](experiments/paper_expansion_20260919/evaluations/1167e9a6bc174c6d1475adcd60dcda0fe3ce4d8c0ccc67b8ba601c848bff05b1/part0.json) |
| T2/chat | T2_subset43_fivew | 0.0 | 0 | 86.269 | 84.811 | 2.826 | 8.385 | 1073.22 | 91021 | 32163 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/abbbb234d5135c03383a549ff3d951e66369cfb5fa09628cc9af58027ab53f9c/part0.json) |
| T2/chat | T2_subset43_fivew | 0.0 | 1 | 86.453 | 84.924 | 2.826 | 8.373 | 1071.80 | 91021 | 32163 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/fa8db3cde9038ed3c5974a0c09e030f320de1240abfde77d71908b331df62084/part0.json) |
| T2/chat | T2_subset43_fivew | 0.0 | 2 | 86.601 | 85.059 | 2.826 | 8.360 | 1070.09 | 91021 | 32163 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/0e45ba6cf29cf5e060f5ed5c8246d32e04c99410ada1981c1c9b06bb6375ea0a/part0.json) |
| T2/chat | T2_subset44_fivew | 0.0 | 0 | 87.336 | 85.783 | 2.833 | 8.290 | 1061.06 | 91021 | 32088 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/b980d15242cb7eb2f402cb1565aaf0573a5f4f6c2a7de92cc9d475294fc8d135/part0.json) |
| T2/chat | T2_subset44_fivew | 0.0 | 1 | 86.585 | 85.032 | 2.833 | 8.363 | 1070.44 | 91021 | 32088 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/e3c24ebf1469d579f585ec4d4b36d59f33c092b47b2a7f3e1224432e91016014/part0.json) |
| T2/chat | T2_subset44_fivew | 0.0 | 2 | 86.886 | 85.401 | 2.833 | 8.327 | 1065.81 | 91021 | 32088 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/dfed99ba9c85234c411a70c0f89c52ac4418f64cbd29ed313a89ae680512f7d5/part0.json) |
| T2/chat | native | 0.0 | 1 | 104.268 | 102.358 | 3.361 | 6.947 | 889.24 | 91021 | 27045 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/d10f929c5e4314ee7c4cabf899d411e087bba115c91b64214cc0101882ea0cb1/part0.json) |
| T2/chat | native | 0.0 | 2 | 103.799 | 101.957 | 3.361 | 6.975 | 892.74 | 91021 | 27045 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/a85c95bc5a1bdf2bd4f62dce22cf1b335a897b0ee93d27dda4d567045b46a89a/part0.json) |
| T2/chat | T2_subset43_fivew | 1.0 | 0 | 67.788 | 66.148 | 2.281 | 10.334 | 1322.71 | 87494 | 38294 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/8cd593edc393e3c7b60f4a1e287fdc68c7241890a09c5256bb96112817aabdf8/part0.json) |
| T2/chat | T2_subset43_fivew | 1.0 | 1 | 69.029 | 67.417 | 2.281 | 10.139 | 1297.80 | 87494 | 38294 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/9e8da0a77405068461d0b8a4ac1989fce995496b7d606a82df77c2126bedb5db/part0.json) |
| T2/chat | T2_subset43_fivew | 1.0 | 2 | 70.091 | 68.458 | 2.281 | 9.985 | 1278.06 | 87494 | 38294 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/522368d25e05f1a9173f9c268bcf4a6757920db054880f2ecd87c89ac0f89427/part0.json) |
| T2/chat | T2_subset44_fivew | 1.0 | 0 | 67.959 | 66.432 | 2.274 | 10.270 | 1314.52 | 87326 | 38353 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/a50f6502f1a50a144bd680fed2403125d82ab97c825a443487b40019a8ccd57e/part0.json) |
| T2/chat | T2_subset44_fivew | 1.0 | 1 | 69.156 | 67.587 | 2.274 | 10.094 | 1292.06 | 87326 | 38353 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/bf5dedb369ad51026c58d6b57cb74e568ea64b493b33096f9a68c10bb9b13b5b/part0.json) |
| T2/chat | T2_subset44_fivew | 1.0 | 2 | 68.737 | 67.190 | 2.274 | 10.154 | 1299.68 | 87326 | 38353 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/e041f0b01fafcbd97ceb749142bdf3bcf31bf63827dff5f4d4af9345159f72d9/part0.json) |
| T2/chat | native | 1.0 | 0 | 79.268 | 77.358 | 2.770 | 9.065 | 1160.27 | 89756 | 32354 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/5d2005dedbbed329e866f2d5384804ba02d9e34cc125630c65bd4ea745eeb5e9/part0.json) |
| T2/chat | native | 1.0 | 1 | 73.893 | 72.025 | 2.770 | 9.736 | 1246.18 | 89756 | 32354 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/27431e98e531ee576ce9fb56902e056095f85935663ee68e67ab2cf606fc40db/part0.json) |
| T2/chat | native | 1.0 | 2 | 79.503 | 77.512 | 2.770 | 9.047 | 1157.96 | 89756 | 32354 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/fec9cbce1e5a283173eb294964362b37055f748c7903330485b7e397c6573932/part0.json) |
| T2/chat | original | 1.0 | 0 | 65.808 | 63.849 | 2.260 | 10.658 | 1364.29 | 87108 | 38490 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/c7051a682b0e7ba0feb54b9ac7a88e69d30628460b27889d4a888ce36debb940/part0.json) |
| T2/code | T2_subset43_fivew | 0.0 | 0 | 133.455 | 139.316 | 4.878 | 3.887 | 497.59 | 69322 | 14185 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/2aae1ac137ab9bd21f73e07801daef800220670b888ec62cd44f4a0000702b34/part0.json) |
| T2/code | T2_subset43_fivew | 0.0 | 1 | 137.414 | 143.639 | 4.878 | 3.770 | 482.61 | 69322 | 14185 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/e12aeb5568eda41953118b8859a1942eb0d6406b51b5510cafb9be5e3bfc28cb/part0.json) |
| T2/code | T2_subset43_fivew | 0.0 | 2 | 139.919 | 146.400 | 4.878 | 3.699 | 473.51 | 69322 | 14185 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/ae4e3431dfd4e3e717f7335240d0340357b95ffcae30f17dfd2ff4a9195a60e1/part0.json) |
| T2/code | T2_subset44_fivew | 0.0 | 0 | 137.275 | 143.202 | 4.928 | 3.782 | 484.09 | 69322 | 14041 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/e2df5a7a97a4aa39d69dafa9b0a95188db0e569fe95a4798a1e6f4a1a36deed9/part0.json) |
| T2/code | T2_subset44_fivew | 0.0 | 1 | 143.652 | 149.841 | 4.928 | 3.614 | 462.64 | 69322 | 14041 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/84bceadb09ef603e8971340a29086d01d5abbbe77790da541ca89f5dcb735002/part0.json) |
| T2/code | T2_subset44_fivew | 0.0 | 2 | 137.565 | 143.592 | 4.928 | 3.772 | 482.77 | 69322 | 14041 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/a8a5fbe7fdd6bd88a68d4e9bf669109c698758d063bda1aa824cee5045f1bde1/part0.json) |
| T2/code | native | 0.0 | 1 | 181.286 | 184.292 | 6.262 | 2.939 | 376.15 | 69322 | 11050 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/0ea0dcfe5eeef9af1886adde246a72498b91496bba8d6842f32234a4950aebf3/part0.json) |
| T2/code | native | 0.0 | 2 | 184.711 | 187.274 | 6.262 | 2.892 | 370.16 | 69322 | 11050 | 13 / 115 | [JSON](experiments/paper_expansion_20260919/evaluations/4a63b21b2a61bc428672b4c073980527c97ac59633f1fc70ab5fb6d30f1aa89b/part0.json) |
| T2/code | T2_subset43_fivew | 1.0 | 0 | 102.915 | 93.457 | 3.214 | 5.487 | 702.29 | 65634 | 20382 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/771bd6d8567fcdfa86178faa36c7d1109127df0015dd66495d06eb512983dd6a/part0.json) |
| T2/code | T2_subset43_fivew | 1.0 | 1 | 102.012 | 92.483 | 3.214 | 5.544 | 709.69 | 65634 | 20382 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/d1542a12528f37ba11a656280103c45f27df27376c55789b7522f9862d0408ae/part0.json) |
| T2/code | T2_subset43_fivew | 1.0 | 2 | 104.096 | 94.259 | 3.214 | 5.440 | 696.31 | 65634 | 20382 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/be5720a0d64aae49150dec5d57bb28a977c3b730ac013ebf02c43e2116c0a10d/part0.json) |
| T2/code | T2_subset44_fivew | 1.0 | 0 | 96.687 | 88.344 | 3.252 | 5.495 | 703.39 | 62140 | 19066 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/942cd9d815d7604366e7ea6fca7814d18e6c5d0369555d54de97a89dcab302db/part0.json) |
| T2/code | T2_subset44_fivew | 1.0 | 1 | 95.272 | 87.371 | 3.252 | 5.556 | 711.22 | 62140 | 19066 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/84df54686fe0367ed0dcab4e12a3298a89a5050446473fb4a1334860fa59b5bb/part0.json) |
| T2/code | T2_subset44_fivew | 1.0 | 2 | 104.038 | 95.225 | 3.252 | 5.098 | 652.56 | 62140 | 19066 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/9ef0166f8208a1414608ff7eb05860c6805e9168cc860d755f9290ea9b17d88f/part0.json) |
| T2/code | native | 1.0 | 0 | 147.377 | 128.183 | 4.410 | 3.841 | 491.62 | 63017 | 14259 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/774af65ff3236c96ad7990517761416759cc78f94f7b85678fab1f648a19d01b/part0.json) |
| T2/code | native | 1.0 | 1 | 149.817 | 129.934 | 4.410 | 3.789 | 484.99 | 63017 | 14259 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/96374407dba093c2262f1c9bcfccb2404e460378bff7871cc5dc748e1f85a131/part0.json) |
| T2/code | native | 1.0 | 2 | 141.521 | 122.819 | 4.410 | 4.009 | 513.09 | 63017 | 14259 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/bef5d8834ffb5a2198ff059f9b22d14b0ce9f863456ad08be15a3e15c64e718f/part0.json) |
| T2/code | original | 1.0 | 0 | 96.264 | 87.553 | 3.252 | 5.541 | 709.29 | 62101 | 19054 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/7f48c32d885880ccdf9eef7322ce32558f02a4933e793315790302078f81343e/part0.json) |
| T2/gsm | T2_subset43_fivew | 0.0 | 0 | 180.264 | 175.895 | 5.984 | 1.573 | 201.32 | 35412 | 5896 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/9c90137dccde9016fec697a790123ffa37edfaaaa2b773a15eb5518016d126cb/part0.json) |
| T2/gsm | T2_subset43_fivew | 0.0 | 1 | 182.518 | 178.260 | 5.984 | 1.552 | 198.65 | 35412 | 5896 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/aa2360faf4e27311f17125c99c1c1c05f29fb122737959ed887a8b89ae1b0fa9/part0.json) |
| T2/gsm | T2_subset43_fivew | 0.0 | 2 | 177.784 | 173.542 | 5.984 | 1.594 | 204.05 | 35412 | 5896 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/611e9b8337bab551aa76ccda35858f2ff12c524c03cecb76b01e477e3ea557ef/part0.json) |
| T2/gsm | T2_subset44_fivew | 0.0 | 0 | 179.239 | 174.592 | 5.970 | 1.585 | 202.83 | 35412 | 5910 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/5c3e92876526b5b818dc76033b121deeab44ca0a9a9776308f84362c7c66d653/part0.json) |
| T2/gsm | T2_subset44_fivew | 0.0 | 1 | 183.507 | 178.860 | 5.970 | 1.547 | 197.99 | 35412 | 5910 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/738029efe99583d7831346aa31b6f1fcafa2428ef285a176b620542797a8de13/part0.json) |
| T2/gsm | T2_subset44_fivew | 0.0 | 2 | 172.849 | 168.362 | 5.970 | 1.643 | 210.33 | 35412 | 5910 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/e0798f42e67793969a4ac1860b5a51793923fe23db9d8b708583161d0bc5b55f/part0.json) |
| T2/gsm | native | 0.0 | 1 | 185.034 | 181.338 | 6.341 | 1.526 | 195.28 | 35412 | 5564 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/9f28adee13066821dd9e1e4087e4161717c817e984fef71e6c1c897ff06de0a4/part0.json) |
| T2/gsm | native | 0.0 | 2 | 188.031 | 184.077 | 6.341 | 1.503 | 192.38 | 35412 | 5564 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/03d15214f8fb86e3b8d2b72c41ae495d5d00083eede84072e152953b6097ea5e/part0.json) |
| T2/gsm | T2_subset43_fivew | 1.0 | 0 | 143.711 | 136.846 | 4.777 | 1.986 | 254.27 | 34796 | 7258 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/cc30fbdcf4fae7c3fe86bc7b2fffeece2149b6349f784842f2aa0e8aa75c0c08/part0.json) |
| T2/gsm | T2_subset43_fivew | 1.0 | 1 | 145.244 | 138.454 | 4.777 | 1.963 | 251.32 | 34796 | 7258 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/1939e8158367bd07b9a31c7d1b53525d82b6ceffbd376c2c5447911bf4de1216/part0.json) |
| T2/gsm | T2_subset43_fivew | 1.0 | 2 | 146.117 | 139.048 | 4.777 | 1.955 | 250.24 | 34796 | 7258 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/2a95954f035af174be49ea89c98ac1e085838c2cf98c4f18a03a10861c648330/part0.json) |
| T2/gsm | T2_subset44_fivew | 1.0 | 0 | 149.159 | 142.673 | 4.858 | 1.930 | 247.10 | 35255 | 7231 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/94672a70945f7304620bf7860b296a5a62d093f1f5070d319d4047d903681d36/part0.json) |
| T2/gsm | T2_subset44_fivew | 1.0 | 1 | 149.513 | 142.942 | 4.858 | 1.927 | 246.64 | 35255 | 7231 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/a763478a22b024f2f64a7736089de710e3eca84979555fbf7609ff88085ba346/part0.json) |
| T2/gsm | T2_subset44_fivew | 1.0 | 2 | 143.554 | 137.446 | 4.858 | 2.004 | 256.50 | 35255 | 7231 | 1 / 127 | [JSON](experiments/paper_expansion_20260919/evaluations/10dc62415b12d7b83854811dec74c5ee3505804fbbc3f542e7c17b1a5411bdd0/part0.json) |
| T2/gsm | native | 1.0 | 0 | 166.845 | 160.533 | 5.464 | 1.633 | 208.97 | 33547 | 6116 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/80b86b6930649397f92fa7fa0ef5f2d9df53688e1371c95b31109557a0417c24/part0.json) |
| T2/gsm | native | 1.0 | 1 | 163.100 | 157.050 | 5.464 | 1.669 | 213.61 | 33547 | 6116 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/853c9376c8b4d893dc27797572fa319b791d8e2b3f9dee63fe1aede9d65842cf/part0.json) |
| T2/gsm | native | 1.0 | 2 | 164.832 | 158.670 | 5.464 | 1.652 | 211.43 | 33547 | 6116 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/33e36f268e29d8317663d83a095e70a7d01e7a4d164d1818211017dbf8ddad6c/part0.json) |
| T2/gsm | original | 1.0 | 0 | 143.961 | 137.959 | 4.830 | 1.956 | 250.31 | 34532 | 7123 | 0 / 128 | [JSON](experiments/paper_expansion_20260919/evaluations/79509f578401e4c13cf8df30582209fb55c85cecc46e2cc54a22410f2bb5c24f/part0.json) |
| T2/math | T2_subset43_fivew | 0.0 | 0 | 234.362 | 230.256 | 7.651 | 3.065 | 392.29 | 90328 | 11789 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/9e8e99814c1d41626fbec48aa99c6688a259dabc5df57c2fbde6c8dfc01f0b00/part0.json) |
| T2/math | T2_subset43_fivew | 0.0 | 1 | 230.389 | 226.394 | 7.651 | 3.117 | 398.99 | 90328 | 11789 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/b5d889635664079f4dd62a25bd6276bf5e6b92cc9a8fb66c999d449f3158c4d3/part0.json) |
| T2/math | T2_subset43_fivew | 0.0 | 2 | 223.412 | 219.576 | 7.651 | 3.214 | 411.37 | 90328 | 11789 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/032215c02beabbb5fd8a35a4b6355be5f14cdcfda1cd2a08e303e6cd5fa0dc87/part0.json) |
| T2/math | T2_subset44_fivew | 0.0 | 0 | 235.469 | 232.284 | 7.660 | 3.038 | 388.87 | 90328 | 11776 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/764ae2119e3c504be70a98c1ae8e5f953ec33a25a86194ace8f2c5ae2c8b235a/part0.json) |
| T2/math | T2_subset44_fivew | 0.0 | 1 | 233.645 | 230.247 | 7.660 | 3.065 | 392.31 | 90328 | 11776 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/0ce92a59e4b5fa0f6fd0452873095795cac2478091f4aad383b549e59c70f17a/part0.json) |
| T2/math | T2_subset44_fivew | 0.0 | 2 | 225.942 | 222.393 | 7.660 | 3.173 | 406.16 | 90328 | 11776 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/1c0cf7ddb732a036fd2179a896856eea5f1859ff1cd0229917c3b32e3f3e0351/part0.json) |
| T2/math | native | 0.0 | 1 | 234.960 | 232.990 | 8.091 | 3.029 | 387.69 | 90328 | 11148 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/23a41abe8e5d538a6a9790e3457da12cf22d5cfbdf570851873de4914ecc2b4b/part0.json) |
| T2/math | native | 0.0 | 2 | 242.569 | 240.611 | 8.091 | 2.933 | 375.41 | 90328 | 11148 | 10 / 118 | [JSON](experiments/paper_expansion_20260919/evaluations/27675feeb9f0c660157918bfeb24a8fa70b8b11f33a45814f76a5468dfcba1e0/part0.json) |
| T2/math | T2_subset43_fivew | 1.0 | 0 | 181.865 | 170.926 | 5.749 | 4.178 | 534.80 | 91412 | 15877 | 6 / 122 | [JSON](experiments/paper_expansion_20260919/evaluations/e2daecf0d045e762aa963bfd8791cb9dfadabef73588b00d3a70cafda4f227cd/part0.json) |
| T2/math | T2_subset43_fivew | 1.0 | 1 | 176.313 | 165.949 | 5.749 | 4.303 | 550.85 | 91412 | 15877 | 6 / 122 | [JSON](experiments/paper_expansion_20260919/evaluations/56361e9d2d038e8895c244affdab1c2b01bff943a9b83c2ca9637a3ba420b29e/part0.json) |
| T2/math | T2_subset43_fivew | 1.0 | 2 | 183.173 | 171.875 | 5.749 | 4.155 | 531.85 | 91412 | 15877 | 6 / 122 | [JSON](experiments/paper_expansion_20260919/evaluations/fd250eba1db4b0fdd9a538877413d7cd92cea472856e105fb35fe56bd0da129b/part0.json) |
| T2/math | T2_subset44_fivew | 1.0 | 0 | 176.410 | 161.414 | 5.568 | 4.559 | 583.56 | 94195 | 16893 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/5967a9d17c823b35c53928be1c50a1dcd49cc8e63266d3f246a7ab9e5bbf3344/part0.json) |
| T2/math | T2_subset44_fivew | 1.0 | 1 | 179.229 | 163.845 | 5.568 | 4.491 | 574.90 | 94195 | 16893 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/0f8cd41a4ad77416ecdc295b77ee938895ae0490558f9ee043591e6d3057a64c/part0.json) |
| T2/math | T2_subset44_fivew | 1.0 | 2 | 181.095 | 165.782 | 5.568 | 4.439 | 568.18 | 94195 | 16893 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/4d140f53aa820a1813c0ab91415e3ae05ec0aef9cb07ce5b6d5407131692aa99/part0.json) |
| T2/math | native | 1.0 | 0 | 186.162 | 171.498 | 6.097 | 4.236 | 542.15 | 92978 | 15228 | 7 / 121 | [JSON](experiments/paper_expansion_20260919/evaluations/9a93e788796010f53c3abe9a5016a7043df35e3d68bf26908912f51be7564158/part0.json) |
| T2/math | native | 1.0 | 1 | 191.790 | 176.541 | 6.097 | 4.115 | 526.67 | 92978 | 15228 | 7 / 121 | [JSON](experiments/paper_expansion_20260919/evaluations/7711fe73dee77662eb77fc4612a1171de9352d1cfde1f586244f25774adf56dc/part0.json) |
| T2/math | native | 1.0 | 2 | 189.932 | 175.033 | 6.097 | 4.150 | 531.20 | 92978 | 15228 | 7 / 121 | [JSON](experiments/paper_expansion_20260919/evaluations/2d3612b65a52bece7a1f7999d4898db27e5b10fbec8e1862fa63ab30cd7a8b53/part0.json) |
| T2/math | original | 1.0 | 0 | 164.203 | 150.314 | 5.553 | 4.924 | 630.28 | 94739 | 17038 | 11 / 117 | [JSON](experiments/paper_expansion_20260919/evaluations/066cbd8f60b484d838ca7e0e641573916f8c7d8321bb09cea36c647659099de6/part0.json) |
| T4/chat | T4_subset43_fivew | 0.0 | 0 | 60.008 | 58.324 | 2.061 | 8.692 | 1112.60 | 64891 | 31418 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/85772579cd7c5cd7ee5d9af38ef369499adf6c0223705aed58b06d4fe32c8308/part0.json) |
| T4/chat | T4_subset43_fivew | 0.0 | 1 | 59.323 | 57.634 | 2.061 | 8.796 | 1125.91 | 64891 | 31418 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/4841551a52c4e506a13d0be7f2870d8789532b895bc95af8c1779e13c5aaecbb/part0.json) |
| T4/chat | T4_subset43_fivew | 0.0 | 2 | 60.019 | 58.264 | 2.061 | 8.701 | 1113.74 | 64891 | 31418 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/dafbe61c2a4e5a08ea2633707356bf08788293c6b39837ea4c25e61e07f7927e/part0.json) |
| T4/chat | T4_subset44_fivew | 0.0 | 0 | 60.093 | 58.576 | 2.067 | 8.655 | 1107.81 | 64891 | 31338 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/c870045ee7237ae9f906341aad90e32918031db4a0e8659ac56a85aea4377a2d/part0.json) |
| T4/chat | T4_subset44_fivew | 0.0 | 1 | 60.504 | 58.979 | 2.067 | 8.596 | 1100.23 | 64891 | 31338 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/2ca1fda74e0a4742e7655cea59f50b33fb65510d99ff086f7206e2136662c138/part0.json) |
| T4/chat | T4_subset44_fivew | 0.0 | 2 | 60.576 | 59.059 | 2.067 | 8.584 | 1098.75 | 64891 | 31338 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/7848c48d63186601b10df98a341af525eb108964ea27c7a7455b1a845e6b12cb/part0.json) |
| T4/chat | native | 0.0 | 1 | 114.200 | 116.541 | 3.954 | 4.350 | 556.81 | 64891 | 16380 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/e298838f4b842ee7bafb36cd1f1181f7936522ee2df28e06901f4b2cf17fbef9/part0.json) |
| T4/chat | native | 0.0 | 2 | 114.283 | 116.638 | 3.954 | 4.346 | 556.35 | 64891 | 16380 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/d94d3789de8051f1349c75d1b02c56d54b4aa93c0b17fb8ad4d33d9872f83c23/part0.json) |
| T4/chat | T4_subset43_fivew | 1.0 | 0 | 50.122 | 41.935 | 1.540 | 14.649 | 1875.07 | 78631 | 50972 | 9 / 119 | [JSON](experiments/paper_expansion_20260919/evaluations/14e03363215615a4baa0aa954fff5f39069b371118acd2491ae7f0fd3443ba5d/part0.json) |
| T4/chat | T4_subset43_fivew | 1.0 | 1 | 50.175 | 41.994 | 1.540 | 14.628 | 1872.42 | 78631 | 50972 | 9 / 119 | [JSON](experiments/paper_expansion_20260919/evaluations/e08f9fb9420e8e1814f3e3b5038c23240d2de41e36bf844bfedbaea8be705471/part0.json) |
| T4/chat | T4_subset43_fivew | 1.0 | 2 | 49.937 | 41.795 | 1.540 | 14.698 | 1881.34 | 78631 | 50972 | 9 / 119 | [JSON](experiments/paper_expansion_20260919/evaluations/e348fc626fdc3e34c1976e2076b823e928c0b6b1e32c86ffb9cb7178594fcc5c/part0.json) |
| T4/chat | T4_subset44_fivew | 1.0 | 0 | 51.381 | 43.207 | 1.576 | 13.423 | 1718.19 | 74238 | 47025 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/f6469c88c6a19877d74ae00516611bc83bc26db1c5fab498b79faefc640ee515/part0.json) |
| T4/chat | T4_subset44_fivew | 1.0 | 1 | 50.536 | 42.416 | 1.576 | 13.674 | 1750.25 | 74238 | 47025 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/2faff83cec1d4fb41afe38fc2686626447d718c87c981f1de94b06e273f1d539/part0.json) |
| T4/chat | T4_subset44_fivew | 1.0 | 2 | 50.363 | 42.300 | 1.576 | 13.711 | 1755.03 | 74238 | 47025 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/a0fbff33860873118b63af607c76fa32c2d3002c784fab0c1aec8707cb86367a/part0.json) |
| T4/chat | native | 1.0 | 0 | 84.483 | 73.958 | 2.579 | 7.634 | 977.11 | 72265 | 27975 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/0a0572245c135e3034194254f6e67657ab19d364be8ccdf3091a75ce60148d63/part0.json) |
| T4/chat | native | 1.0 | 1 | 84.678 | 74.118 | 2.579 | 7.617 | 975.00 | 72265 | 27975 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/94386c39b5aede61d0335cc37b3fc445597a90a076f2e6c6760afb56786a09c8/part0.json) |
| T4/chat | native | 1.0 | 2 | 84.176 | 73.717 | 2.579 | 7.659 | 980.31 | 72265 | 27975 | 8 / 120 | [JSON](experiments/paper_expansion_20260919/evaluations/c0b7183e3ad95627ad7270bffc2191acfb6da406ba9b9e9b44fa5754e43d5cf0/part0.json) |
| T4/code | T4_subset43_fivew | 0.0 | 0 | 79.353 | 82.563 | 3.040 | 4.839 | 619.44 | 51143 | 16784 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/16746a11c3ec0881263fa004793f40c2093b8ae502fa7e1f49657623221fad63/part0.json) |
| T4/code | T4_subset43_fivew | 0.0 | 1 | 79.431 | 82.662 | 3.040 | 4.834 | 618.70 | 51143 | 16784 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/1f3f490d868865fc9695d99c13c38f67ceb953bab6c9810073e6df4888ff5964/part0.json) |
| T4/code | T4_subset43_fivew | 0.0 | 2 | 79.235 | 82.403 | 3.040 | 4.849 | 620.64 | 51143 | 16784 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/1e2e23be64b3258f0f06c5a01751febbf0621ceb1ef5207336ad1855a94871c0/part0.json) |
| T4/code | T4_subset44_fivew | 0.0 | 0 | 79.898 | 83.109 | 3.058 | 4.808 | 615.37 | 51143 | 16681 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/76b6f169927bdfafe3153701b64c0ec5a59183791e9ff166a2c88811e6472fd7/part0.json) |
| T4/code | T4_subset44_fivew | 0.0 | 1 | 79.569 | 82.759 | 3.058 | 4.828 | 617.98 | 51143 | 16681 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/e1591a2ff9181937e2a701816639d723af6e381fdfad9096e44bd5c5f2b24ce8/part0.json) |
| T4/code | T4_subset44_fivew | 0.0 | 2 | 79.788 | 83.050 | 3.058 | 4.811 | 615.81 | 51143 | 16681 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/ee701eb4f7479aa7a1c0d0b29ae593a60f641c9be6403a6d06027fb7b1badd92/part0.json) |
| T4/code | native | 0.0 | 1 | 122.432 | 128.952 | 4.523 | 3.098 | 396.61 | 51143 | 11279 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/3311b27b3dfba0461e7c9f6974af11e13e0039aadf6a9aed5f77a6977f9241b3/part0.json) |
| T4/code | native | 0.0 | 2 | 122.234 | 128.828 | 4.523 | 3.101 | 396.99 | 51143 | 11279 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/e313148a17b9cea65ba30bc09945decc6843d12b651a67cbbe21c7fb9eccd007/part0.json) |
| T4/code | T4_subset43_fivew | 1.0 | 0 | 63.304 | 57.201 | 2.171 | 8.227 | 1053.07 | 60236 | 27681 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/0140e50f5c155a00e8bd4f5316606d9599a16a5199b693329806c47fc80849cd/part0.json) |
| T4/code | T4_subset43_fivew | 1.0 | 1 | 63.570 | 57.467 | 2.171 | 8.189 | 1048.19 | 60236 | 27681 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/034c97e2769867254463f3277bf0899becaf93119778c63cabe4fb6060444f87/part0.json) |
| T4/code | T4_subset43_fivew | 1.0 | 2 | 63.560 | 57.390 | 2.171 | 8.200 | 1049.59 | 60236 | 27681 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/4825d3e5eebdb42353026549af14728cfbee09c9fbb14e4aa725914e37712152/part0.json) |
| T4/code | T4_subset44_fivew | 1.0 | 0 | 64.633 | 56.674 | 2.149 | 8.549 | 1094.32 | 62019 | 28799 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/79cccbb90439d95a526f2f6dd00d558be8cebb8f351c95eb73ff6f925620d65a/part0.json) |
| T4/code | T4_subset44_fivew | 1.0 | 1 | 64.868 | 56.727 | 2.149 | 8.541 | 1093.30 | 62019 | 28799 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/bf5c458edf3104a80de6a3f5e9f99f695bb39bad2513fbe392cf79a9f633b6ba/part0.json) |
| T4/code | T4_subset44_fivew | 1.0 | 2 | 64.457 | 56.445 | 2.149 | 8.584 | 1098.75 | 62019 | 28799 | 5 / 123 | [JSON](experiments/paper_expansion_20260919/evaluations/a8f951c9e953bc36f1a54c87b632afd4eeb54a10aa5c4dce917ad01e64459893/part0.json) |
| T4/code | native | 1.0 | 0 | 93.500 | 84.986 | 3.032 | 5.894 | 754.39 | 64112 | 21103 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/00a2532c4c9d4183adbc39581c89d38af8b2483d1d438e0b9500226d59702101/part0.json) |
| T4/code | native | 1.0 | 1 | 93.497 | 84.997 | 3.032 | 5.893 | 754.28 | 64112 | 21103 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/91d5b00fbf80fc73b78033c7f92819231950016f3ebf07b8f37dd4266e97792b/part0.json) |
| T4/code | native | 1.0 | 2 | 93.601 | 85.086 | 3.032 | 5.887 | 753.50 | 64112 | 21103 | 3 / 125 | [JSON](experiments/paper_expansion_20260919/evaluations/7891a067568f544beb44b93481ed1956aa2f41f2e1cd294d6d6a4921f085c59f/part0.json) |
| T4/gsm | T4_subset43_fivew | 0.0 | 0 | 90.371 | 93.589 | 3.213 | 2.304 | 294.85 | 27595 | 8549 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/c719ff6d12f223192b0c2183e1a961d241745b8e79fd02f86a60992098eecf3b/part0.json) |
| T4/gsm | T4_subset43_fivew | 0.0 | 1 | 90.002 | 93.204 | 3.213 | 2.313 | 296.07 | 27595 | 8549 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/42ad91b8bbfcb8786acf03f9f4ae1c8c91fffdc83c3bd71b56999e5a770e6153/part0.json) |
| T4/gsm | T4_subset43_fivew | 0.0 | 2 | 89.527 | 92.726 | 3.213 | 2.325 | 297.60 | 27595 | 8549 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/650c959396753793f1d51f78b370d4d11b5307548e35359aabf1c63104e3a54a/part0.json) |
| T4/gsm | T4_subset44_fivew | 0.0 | 0 | 90.561 | 93.768 | 3.216 | 2.299 | 294.29 | 27595 | 8540 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/ea341b812959167271a4edd1282215140bf47111b52cbf4d9d8c9abdda1da7f0/part0.json) |
| T4/gsm | T4_subset44_fivew | 0.0 | 1 | 89.839 | 93.068 | 3.216 | 2.316 | 296.50 | 27595 | 8540 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/20569e586623e261d1b10902d43c0685437c915c9974a0e4febe5ddf6af4f7a2/part0.json) |
| T4/gsm | T4_subset44_fivew | 0.0 | 2 | 89.650 | 92.903 | 3.216 | 2.321 | 297.03 | 27595 | 8540 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/a98f7c52688a9b512cc3eae2c313dc9a00b9078f96e2d918ed451bc647b38f9b/part0.json) |
| T4/gsm | native | 0.0 | 1 | 127.021 | 131.497 | 4.424 | 1.639 | 209.85 | 27595 | 6208 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/fdb71ae5a5b67f142cdb58064ac7b4ebe593f48dc8681d4411aecda65504da41/part0.json) |
| T4/gsm | native | 0.0 | 2 | 126.988 | 131.479 | 4.424 | 1.640 | 209.88 | 27595 | 6208 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/7aa4de5ca853fa23da5a555df2a1bf554cac5271d8255f5b836779dbcd4a3f6a/part0.json) |
| T4/gsm | T4_subset43_fivew | 1.0 | 0 | 77.385 | 59.120 | 2.119 | 3.635 | 465.26 | 27506 | 12921 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/4f7e652cc7262edb14cd480126ca106f5096bf8de6c61e7ee2173f7c6e2f4c13/part0.json) |
| T4/gsm | T4_subset43_fivew | 1.0 | 1 | 77.415 | 59.123 | 2.119 | 3.635 | 465.24 | 27506 | 12921 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/3acb3477e7b93bb07bc03d9d85843f1afa29e1530b8654979e0426c10452e970/part0.json) |
| T4/gsm | T4_subset43_fivew | 1.0 | 2 | 76.606 | 58.577 | 2.119 | 3.668 | 469.57 | 27506 | 12921 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/a851def2d4a87a956259d97219ff2254d8cb1e54d7797c1ca8d8ed95f8647226/part0.json) |
| T4/gsm | T4_subset44_fivew | 1.0 | 0 | 74.691 | 51.868 | 1.901 | 4.961 | 634.98 | 32935 | 17254 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/8860ca427b9ca44d46c0e21bf6ce1a8770b6f5d7fcf713d727a265298a37aa0c/part0.json) |
| T4/gsm | T4_subset44_fivew | 1.0 | 1 | 74.883 | 51.889 | 1.901 | 4.959 | 634.72 | 32935 | 17254 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/bd84c084ac4cc22677b0b859e9bfefa42b05caef197dc3480dbcb8befc0c7b7f/part0.json) |
| T4/gsm | T4_subset44_fivew | 1.0 | 2 | 74.694 | 51.911 | 1.901 | 4.957 | 634.45 | 32935 | 17254 | 4 / 124 | [JSON](experiments/paper_expansion_20260919/evaluations/e05afed70eb421f4498141a29902738d8bf14329c26081657ac55ecc3759fd83/part0.json) |
| T4/gsm | native | 1.0 | 0 | 98.875 | 83.302 | 2.851 | 2.763 | 353.64 | 29459 | 10287 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/56b4c811797b13e74deb32495f42d2a30f6f823461573bdd266eb0357ffaed02/part0.json) |
| T4/gsm | native | 1.0 | 1 | 98.887 | 83.307 | 2.851 | 2.763 | 353.62 | 29459 | 10287 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/cdc12efbebe3a3e73a6a004e6016affb36154a8d498d6eda58416ce5f7a1e599/part0.json) |
| T4/gsm | native | 1.0 | 2 | 98.996 | 83.405 | 2.851 | 2.759 | 353.21 | 29459 | 10287 | 2 / 126 | [JSON](experiments/paper_expansion_20260919/evaluations/a691a74253967ad58c33edd937dfc8559112df33dc28e92541f54f7a168473ac/part0.json) |
| T4/math | T4_subset43_fivew | 0.0 | 0 | 122.018 | 129.413 | 4.628 | 5.041 | 645.18 | 83495 | 18013 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/3394f9782f738bc0402fde2d5158f69fe328e4aa725a0be938c45ede6006bc2c/part0.json) |
| T4/math | T4_subset43_fivew | 0.0 | 1 | 122.333 | 129.754 | 4.628 | 5.027 | 643.49 | 83495 | 18013 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/edac9742ac47e07573a12e4eb345b95854ed2069e06f977e4e7c5310336d4fd0/part0.json) |
| T4/math | T4_subset43_fivew | 0.0 | 2 | 122.699 | 130.106 | 4.628 | 5.014 | 641.75 | 83495 | 18013 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/79eedca646ba4d123f24a5b5c1978803a4cacebf54a4bc3dc0434c8f120d237b/part0.json) |
| T4/math | T4_subset44_fivew | 0.0 | 0 | 122.365 | 130.145 | 4.638 | 5.012 | 641.55 | 83495 | 17973 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/89a8a83a1aba548ea6a9f6f58193d02f37794a6e30ac6bf972be8244670c1581/part0.json) |
| T4/math | T4_subset44_fivew | 0.0 | 1 | 121.911 | 129.648 | 4.638 | 5.031 | 644.01 | 83495 | 17973 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/4b062851b267d95a5e1a223dff45d5008f29322e88e8bb16a505b4297f8b48d9/part0.json) |
| T4/math | T4_subset44_fivew | 0.0 | 2 | 121.843 | 129.634 | 4.638 | 5.032 | 644.08 | 83495 | 17973 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/aa3020bae40f64e309efb423470f875092a695492ef32184d90c236373e19e54/part0.json) |
| T4/math | native | 0.0 | 1 | 128.596 | 147.478 | 5.121 | 4.423 | 566.15 | 83495 | 16279 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/d4858db626e9e280476e3aeb37528d1c4be3d3bcf9f566a76b732eb0d99b15e3/part0.json) |
| T4/math | native | 0.0 | 2 | 128.760 | 147.658 | 5.121 | 4.418 | 565.46 | 83495 | 16279 | 23 / 105 | [JSON](experiments/paper_expansion_20260919/evaluations/6b90d6e427aba7e2873981eafd42e99fa8dc170f15e0b4a80fa1979c4a5d5726/part0.json) |
| T4/math | T4_subset43_fivew | 1.0 | 0 | 74.873 | 45.844 | 1.720 | 14.056 | 1799.17 | 82481 | 47878 | 18 / 110 | [JSON](experiments/paper_expansion_20260919/evaluations/2819d9e6d052a49436978de00240c0e1a9eaca219ee5c3c475f0562e7ccd1287/part0.json) |
| T4/math | T4_subset43_fivew | 1.0 | 1 | 74.796 | 45.771 | 1.720 | 14.078 | 1802.02 | 82481 | 47878 | 18 / 110 | [JSON](experiments/paper_expansion_20260919/evaluations/33833fdb13eeb73f121b74a1db7bb7b60afba4fc799cba582c77f87d754599b4/part0.json) |
| T4/math | T4_subset43_fivew | 1.0 | 2 | 75.255 | 46.213 | 1.720 | 13.944 | 1784.81 | 82481 | 47878 | 18 / 110 | [JSON](experiments/paper_expansion_20260919/evaluations/37f9057db3fa2b0298468acba86f1dd4228c27d7a68388d9e9a4366077e9440d/part0.json) |
| T4/math | T4_subset44_fivew | 1.0 | 0 | 75.553 | 46.150 | 1.727 | 14.612 | 1870.31 | 86314 | 49895 | 20 / 108 | [JSON](experiments/paper_expansion_20260919/evaluations/ebf310978db980d0bf06cc52597f3cbc30969834e63d40e6e204829e519ad958/part0.json) |
| T4/math | T4_subset44_fivew | 1.0 | 1 | 75.720 | 46.212 | 1.727 | 14.592 | 1867.79 | 86314 | 49895 | 20 / 108 | [JSON](experiments/paper_expansion_20260919/evaluations/51a7077712a3678245672d4df6b606fe99388d0ecdb6871c1cab061a98060ee8/part0.json) |
| T4/math | T4_subset44_fivew | 1.0 | 2 | 74.620 | 45.559 | 1.727 | 14.801 | 1894.53 | 86314 | 49895 | 20 / 108 | [JSON](experiments/paper_expansion_20260919/evaluations/2b93228032c9d2013406fb035f80b7b3b2f0b23a869ab9b153f795ac846393e3/part0.json) |
| T4/math | native | 1.0 | 0 | 80.639 | 62.264 | 2.226 | 9.862 | 1262.30 | 78596 | 35248 | 17 / 111 | [JSON](experiments/paper_expansion_20260919/evaluations/4561e86142d063b7b80908a5ca05f2390af80831fbab9ee3e66dd7dbe773ecd0/part0.json) |
| T4/math | native | 1.0 | 1 | 81.241 | 62.707 | 2.226 | 9.792 | 1253.39 | 78596 | 35248 | 17 / 111 | [JSON](experiments/paper_expansion_20260919/evaluations/50778c4c5dbde7df95a011aa71adc47dc50e2b7d33f9403caae8ae4d163679d9/part0.json) |
| T4/math | native | 1.0 | 2 | 81.267 | 62.774 | 2.226 | 9.782 | 1252.04 | 78596 | 35248 | 17 / 111 | [JSON](experiments/paper_expansion_20260919/evaluations/65369f6dc043abc344fd9ad12ceed97fc78d2e93476eceff930e16cdbf614561/part0.json) |

## T1 same-domain cross-transfer robustness extension

This control replaces the original NuminaMath fitting corpus with a fitting
corpus from the evaluation family while keeping the canonical T1 five-map MSE
recipe. Code uses CodeAlpaca and Chat uses a ShareGPT-derived UltraFeedback
pool. Each domain has three deterministic 16,384-example fitting subsets,
three timing passes per checkpoint, and the same disjoint fixed 128-prompt
greedy evaluation cohort. Optimization and feature-position seeds remain 42;
the reported seed is the fitting-subset selection seed.

The headline metric remains mean per-request TPS. Pooled TPS is shown as a
separate metric. Native controls are compatible saved measurements and were
not rerun: one pass for CodeAlpaca and three passes for Chat.

| Domain | Seed | Request TPS ± timing SD | × native request TPS | Pooled TPS ± timing SD | × native pooled TPS | Avg acceptance |
|---|---:|---:|---:|---:|---:|---:|
| CodeAlpaca | 20260922 | 150.802 ± 0.972 | 0.9349 | 134.296 ± 0.719 | 0.9457 | 4.9050 |
| CodeAlpaca | 20260923 | 150.424 ± 3.092 | 0.9325 | 133.881 ± 2.252 | 0.9427 | 4.8940 |
| CodeAlpaca | 20260924 | 150.692 ± 0.831 | 0.9342 | 134.124 ± 0.603 | 0.9444 | 4.9021 |
| Chat | 20260922 | 89.530 ± 0.981 | 0.9983 | 87.447 ± 0.748 | 0.9960 | 3.2353 |
| Chat | 20260923 | 88.488 ± 0.778 | 0.9867 | 86.694 ± 0.595 | 0.9874 | 3.2338 |
| Chat | 20260924 | 89.199 ± 0.190 | 0.9946 | 87.284 ± 0.131 | 0.9941 | 3.2301 |

| Domain | Three-checkpoint request TPS ± SD | × native | Three-checkpoint pooled TPS ± SD | × native | Acceptance ± SD |
|---|---:|---:|---:|---:|---:|
| CodeAlpaca | 150.639 ± 0.194 | 0.9338 | 134.100 ± 0.208 | 0.9443 | 4.9003 ± 0.0057 |
| Chat | 89.072 ± 0.533 | 0.9932 | 87.141 ± 0.396 | 0.9925 | 3.2330 ± 0.0027 |

All 2,304 complete trajectories agree exactly across seeds and timing passes.
The finite source pools create substantial subset overlap, disclosed with the
exact intersections in [the complete robustness report](matched_domain_robustness.md).
The [machine-readable summary](experiments/dflash_matched_domain_20260922/results/robustness_summary.json)
contains both timing metrics and every pass.

All six T1 fits use the same 6,144-update recipe. Losses are the first and
last logged training minibatches, not heldout losses.

| Domain | Fitting-subset seed | Fit min | Fit GPU-h | First logged loss | Final logged loss |
|---|---:|---:|---:|---:|---:|
| CodeAlpaca | 20260922 | 6.262 | 0.2087 | 7.64059 | 0.23379 |
| CodeAlpaca | 20260923 | 5.910 | 0.1970 | 7.57613 | 0.27686 |
| CodeAlpaca | 20260924 | 6.204 | 0.2068 | 14.19673 | 0.26596 |
| Chat | 20260922 | 11.183 | 0.3728 | 9.86845 | 0.34915 |
| Chat | 20260923 | 9.588 | 0.3196 | 8.45610 | 0.29224 |
| Chat | 20260924 | 9.037 | 0.3012 | 10.22912 | 0.29808 |

## T2/T4 same-domain cross-transfer controls

This later control applies the same canonical five-map MSE recipe to the two
remaining transfer pairs. T2 maps Qwen3-4B target streams into the interface
expected by the Qwen3-8B DFlash drafter; each map is
$4096\times2560$. T4 maps Llama-3.1-8B target streams into the interface
expected by the Qwen3-4B drafter; each map is $2560\times4096$ and inference
uses the live shared-prefix tokenizer bridge.

CodeAlpaca and Chat each use one fixed 16,384-example fitting cohort: the
released 20260922 cohort from the T1 matched-domain study. Each target
generated its own continuation, so no T1 target response or feature tensor
was reused. Rollouts use BF16 vLLM, greedy decoding, seed 42, a 4,096-token
response maximum, an 8,192-token context limit, no prefix cache, 128 active
sequences and an 8,192-token batch budget. Transformers BF16 SDPA captures
paired features by teacher forcing each target's saved token sequence. T2
uses identical Qwen token IDs; T4 uses exact shared-text-prefix alignment.

Training uses 25% of eligible prompt positions and 25% of eligible response
positions, fixed across epochs, three epochs, 6,144 updates, global batch 8 on
two GPUs, AdamW with peak LR $10^{-3}$, and Xavier-uniform maps at seed 42.
All optimizer, schedule and loss details match the cross-transfer headline
recipe above. The final checkpoint is used without evaluation-based
selection.

Evaluation uses Transformers BF16 SDPA, greedy decoding, seed 42 and a
2,048-token maximum on the fixed disjoint 128-prompt heldout cohort. Every
pair/domain has three fitted checkpoints, and every checkpoint receives three
timing passes. T2 Chat reuses the exact input-compatible AR control and the two new-boundary
native timing passes from E2. The other three pair/domain cohorts use new
one-pass controls. The reported uncertainty below is the sample standard deviation across the
three checkpoint means; each checkpoint mean itself averages three timing
passes.

| Pair / domain | Mapped request TPS $\pm$ timing SD | $\times$ native request TPS | $\times$ AR request TPS | Mapped pooled TPS $\pm$ timing SD | $\times$ native pooled TPS | Avg acceptance | Native acceptance | Cap hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T2 / CodeAlpaca | 155.073 $\pm$ 1.843 | 0.8941 | 3.8957 | 142.072 $\pm$ 1.756 | 0.8887 | 4.9151 | 5.4102 | 1 / 128 |
| T2 / Chat | 93.947 $\pm$ 1.082 | 0.9030 | 2.3209 | 92.934 $\pm$ 1.110 | 0.9097 | 3.1892 | 3.3608 | 5 / 128 |
| T4 / CodeAlpaca | 114.036 $\pm$ 0.373 | 0.7598 | 2.7829 | 106.739 $\pm$ 0.320 | 0.7140 | 3.6767 | 4.9930 | 0 / 128 |
| T4 / Chat | 77.287 $\pm$ 0.346 | 0.6652 | 1.8915 | 77.506 $\pm$ 0.334 | 0.6538 | 2.7243 | 4.0137 | 3 / 128 |

| Pair / domain | Checkpoint-mean request TPS (20260922 / 23 / 24) | Native request TPS | AR request TPS | Mapped/native output tokens | Exact outputs across all mapped passes |
|---|---|---:|---:|---:|---:|
| T2 / CodeAlpaca | 156.811 / 153.141 / 155.266 | 173.432 | 39.806 | 40,104 | 1,152 / 1,152 |
| T2 / Chat | 94.590 / 92.698 / 94.554 | 104.268, 103.799 (mean 104.034) | 40.479 | 91,021 | 1,152 / 1,152 |
| T4 / CodeAlpaca | 114.071 / 114.390 / 113.647 | 150.091 | 40.977 | 45,779 | 1,152 / 1,152 |
| T4 / Chat | 77.092 / 77.686 / 77.083 | 116.192 | 40.861 | 65,295 | 1,152 / 1,152 |

Across three fitting subsets, same-domain fitting improves T2 Chat but leaves
a 9.70% mean request-TPS gap; it also does not close T2 Code or either T4
workload. Compared with the earlier cross-domain request-TPS ratios, the
matched-domain ratio rises from the E2 three-checkpoint value of 0.7574 to
0.8941 for T2 Code and from 0.6529 to 0.7598 for T4 Code. These are
comparisons across different heldout
cohorts, so the percentage-point changes are descriptive rather than paired
per-prompt effects. T4 remains substantially below native, showing that
training-domain mismatch does not explain the full cross-family gap.

Full provenance is in the [robustness experiment log](experiment_logs/2026-09-25_dflash_matched_domain_t2_t4_robustness.md) and the [three-checkpoint robustness summary](experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json).

| Fit | Fit min | Fit GPU-h | First logged loss | Final logged loss |
|---|---:|---:|---:|---:|
| T2 / CodeAlpaca | 6.756 | 0.2252 | 5.28823 | 0.27001 |
| T2 / Chat | 11.468 | 0.3823 | 5.55152 | 0.39869 |
| T4 / CodeAlpaca | 6.461 | 0.2154 | 4.92968 | 0.36832 |
| T4 / Chat | 8.260 | 0.2753 | 4.61205 | 0.54915 |

All full mapped/native artifacts contain 128 rows, and mapped/native outputs
agree exactly on all 512 pair/domain prompts. One two-token T4 Chat rollout
had no eligible aligned response endpoint. The raw record was preserved and
quarantined; a pinned disjoint reserve row was audited and substituted,
leaving 16,384 unique training examples. One T2 Code timing submission failed
before measurement during concurrent archive extraction; its clean
replacement is the pass reported here. No partial or failed measurement is
included.

Sources: [experiment log](experiment_logs/2026-09-24_dflash_matched_domain_t2_t4.md),
[machine-readable summary](experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json),
[execution inventory](experiments/dflash_matched_domain_t2_t4_20260923/fit_eval_plan.json).

## Bounded validation-only launches

Several jobs were launched to validate future stages without producing a
paper result. They remain separate from the result tables above:

| Stage | What ran | Result | Scientific status |
|---|---|---|---|
| E0/E1 | Contract freezing, sampler distribution/boundary tests, bounded same-tokenizer and T4 bridge trajectories, timer-boundary checks | Final preflights passed after manual review; jobs 35730/35732/35735 validate the final timer | Supports E2 execution only |
| Retired E3 prototype | CPU references and one bounded original cross-domain solver/export check for T1/T2/T4 | All three historical checks passed | Superseded; no result used |
| Revised E3 | Same-domain T1/T2/T4 × CodeAlpaca/Chat; six full-width weighted feature-only solves, six feature/context diagnostics and six eight-prompt mapped decodes | CPU references and all 18 machine audits passed; 48/48 outputs manually reviewed; zero unresolved discrepancies | Complete: six solves, six diagnostics and 18 full 128-prompt mapped timing passes |
| E4 | Tokenizer instrumentation plus bounded CPU/GPU attribution checks | Instrumentation prepared; complete attribution audit remains pending | No 128-prompt profiling cohort was launched |
| E5 | Bounded vLLM runtime/counter checks for 78 Qwen serving cells; 24 T4 cells remained dependency-deferred | Available Qwen checks passed the bounded gates | No 8k/16k 128-prompt scientific cohort was launched |

Two-step fit preflights, bounded serving checks and repaired infrastructure
jobs are validation evidence, not shortened training runs or paper results.
Their loss and timing values are therefore intentionally excluded from the
scientific tables.

## Launched jobs that do not contribute a scientific result

For completeness, the execution history also contains the following launched
or submitted work that is deliberately absent from result aggregates:

| Activity | Disposition | Effect on reported results |
|---|---|---|
| Early T2/T4 matched-domain no-cache fitting attempts | Canceled before producing a validated fit; the implementation was retired in favor of persisted target-specific features | None |
| E2 collection scripts whose executable command was omitted | Detected while still pending; corrected scripts were separately validated and submitted | None from the defective submissions |
| Two CPU snapshot requests rewritten by Slurm to include a GPU | Canceled while held, before allocation or computation; replaced with verified zero-GPU snapshots | None |
| Original temperature-1 and T2/T4 collection jobs reaching wall-time | Resumed from exact saved records and skipped completed units | Only complete final artifacts are aggregated |
| One T2 CodeAlpaca mapped timing job | Failed at zero measured seconds during concurrent archive extraction; replaced by a clean full pass | Failed job excluded; replacement included |

This table records execution provenance rather than experimental conditions.
The raw/replacement receipts remain in the validation and launch artifacts;
failed, partial and preflight outputs are never promoted into scientific rows.

## Remaining work and provenance

E2 and every reported matched-domain extension have no missing fit or
evaluation cell. E2c's fresh untouched confirmation cohort has an agreed
policy but no frozen scope and was not launched. E3 closed-form fitting and mapped evaluation are complete. E4 bridge profiling and E5 long-output serving remain unlaunched. No result is filled
from an incompatible cap, temperature, cohort or timing boundary.

Canonical plan: [expanion_plan.md](expanion_plan.md). Scientific inventory and timing schedule: [matrix](experiments/paper_expansion_20260919/matrix.json), [timing matrix](experiments/paper_expansion_20260919/timing_matrix.json), [missing original-sampled addendum](experiments/paper_expansion_20260919/validation/e2_original_temperature1_addendum.json). Per-fit summaries and immutable raw evaluation contracts are the authoritative metric sources.

Completed E2 LoRA feature tensors were removed after provenance/dependency checks; raw rollouts, trained artifacts, results and metadata remain. This does not remove any measured result. [Cleanup receipts](maintenance/cache_cleanup_20260921/README.md).
