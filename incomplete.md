# Stopped studies: retained measurements

These are deliberately excluded from the paper. Nothing here is a request to resume jobs. Original raw files remain at the linked paths; `paper/data/stopped/measurements.json` preserves every per-request scalar metric, token count and source hash. Partial cohorts are descriptive only and must not be compared as full 128-prompt benchmarks.


## Final stop — 16 September 2026

All eight running workers and all eight queued follow-on jobs (34625–34640) were cancelled by explicit user request. The local monitor was stopped. **606/2,999 missing prompt evaluations were completed during this resume.** No jobs are authorized to restart. All 17 new small gates completed (34 requests); these are not benchmark measurements.

The table combines retained original rows and resumed rows by unique prompt ID. Complete cohorts have TPS and pooled acceptance; partial cohorts have counts only. Four previously complete interventions (full mapper, native, reparameterized, whole-map rank 1) were not rerun. The remaining legacy tables below preserve their earlier snapshot; use this table for the stopped intervention counts.

| Intervention | Previously saved | Newly saved | Total | Status | Mean TPS (complete only) | Acceptance (complete only) |
|---|---:|---:|---:|---|---:|---:|
| kicad_10_leave_out | 0 | 128 | 128/128 | Complete | 292.668 | 10.417 |
| kicad_11_leave_out | 0 | 128 | 128/128 | Complete | 251.873 | 9.144 |
| kicad_12_full | 0 | 0 | 0/128 | Not started | — | — |
| kicad_13_full | 0 | 0 | 0/128 | Not started | — | — |
| kicad_14_full | 0 | 0 | 0/128 | Not started | — | — |
| kicad_15_full | 0 | 0 | 0/128 | Not started | — | — |
| kicad_16_strength | 0 | 0 | 0/128 | Not started | — | — |
| kicad_17_strength | 0 | 0 | 0/128 | Not started | — | — |
| kicad_18_strength | 0 | 0 | 0/128 | Not started | — | — |
| kicad_19_full | 0 | 0 | 0/128 | Not started | — | — |
| kicad_20_full | 0 | 0 | 0/128 | Not started | — | — |
| kicad_4_whole_rank | 123 | 5 | 128/128 | Complete | 32.981 | 1.160 |
| kicad_5_delta_rank | 62 | 66 | 128/128 | Complete | 176.637 | 6.473 |
| kicad_6_delta_rank | 16 | 112 | 128/128 | Complete | 189.015 | 6.881 |
| kicad_7_leave_out | 0 | 105 | 105/128 | Partial | — | — |
| kicad_8_leave_out | 0 | 58 | 58/128 | Partial | — | — |
| kicad_9_leave_out | 0 | 4 | 4/128 | Partial | — | — |
| kicad_cal_delta_rank_128 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_delta_rank_256 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_delta_rank_64 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_fusion_complement_404 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_fusion_top_404 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_output_scale_2 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_shift_complement_287 | 0 | 0 | 0/128 | Not started | — | — |
| kicad_cal_shift_top_287 | 0 | 0 | 0/128 | Not started | — | — |

Raw resumed outputs and source metadata: `experiments/dflash_ready_20260913/resume20260916/measurements/`. Merge inventory: `stopped_summary.json`; job receipts: `launches.json`. Complete merged cohorts are also retained under `merged/`. These stopped-study results remain excluded from the papers.

## Scaling timing repeats

The original 96-cell scaling study is complete and remains in the paper. This separate optional repeat study was stopped; KiCad jobs 33716/33717 were cancelled. Completed GSM8K/NanoCoder repeats are retained here as well.

| Domain | Repeat | Method | Mean TPS | Gain vs native | 95% CI | Fit min |
|---|---:|---|---:|---:|---|---:|
| math | 0 | native | 132.721 | +0.000% | 0.000–0.000 | 0.000 |
| math | 0 | scale_maps_n12288_a32 | 194.574 | +46.604% | 42.272–51.315 | 7.783 |
| math | 0 | scale_body_n16384_a32 | 194.587 | +46.614% | 42.691–50.992 | 10.811 |
| math | 0 | scale_ce_maps_full_n16384_a32 | 187.779 | +41.485% | 37.934–45.403 | 10.264 |
| math | 1 | scale_ce_maps_full_n16384_a32 | 186.806 | +43.825% | 40.123–47.795 | 10.264 |
| math | 1 | scale_body_n16384_a32 | 190.225 | +46.456% | 42.498–50.867 | 10.811 |
| math | 1 | scale_maps_n12288_a32 | 190.620 | +46.761% | 42.353–51.532 | 7.783 |
| math | 1 | native | 129.885 | +0.000% | 0.000–0.000 | 0.000 |
| nanocoder | 0 | native | 155.973 | +0.000% | 0.000–0.000 | 0.000 |
| nanocoder | 0 | scale_maps_n8192_a32 | 177.223 | +13.624% | 11.356–16.082 | 5.455 |
| nanocoder | 0 | scale_body_n12288_a32 | 178.568 | +14.486% | 12.246–16.891 | 8.488 |
| nanocoder | 0 | scale_ce_body_r128_n16384_a32 | 173.126 | +10.997% | 8.742–13.312 | 11.158 |
| nanocoder | 1 | scale_ce_body_r128_n16384_a32 | 172.394 | +15.210% | 12.661–17.768 | 11.158 |
| nanocoder | 1 | scale_body_n12288_a32 | 174.991 | +16.946% | 14.541–19.549 | 8.488 |
| nanocoder | 1 | scale_maps_n8192_a32 | 170.422 | +13.893% | 11.645–16.327 | 5.455 |
| nanocoder | 1 | native | 149.634 | +0.000% | 0.000–0.000 | 0.000 |

## KiCad mechanisms

All KiCad mechanism outputs, including completed interventions and offline geometry, are reserved here. The canonical fit used 4,096 examples, 32 anchors, one epoch, five full matrices and AUF; 32,768,000 parameters, 319.25 seconds on two GPUs. Evaluation used 128 prompts, an 8,192-token cap and Transformers. Whole-map truncation and identity-preserving correction truncation are different interventions.

| Intervention | Mean TPS | Gain vs native | Acceptance | Retained latency reduction |
|---|---:|---:|---:|---:|
| kicad_0_full | 312.470 | +85.465% | 11.256 | 1.000 |
| kicad_1_native | 168.479 | +0.000% | 5.991 | 0.000 |
| kicad_2_reparameterized | 318.107 | +88.811% | 11.251 | 1.021 |
| kicad_3_whole_rank | 32.357 | -80.795% | 1.142 | -9.512 |

Offline paired-feature geometry: 1024 positions; radial correction-energy fraction 0.216264; RMSNorm Jacobian relative error 0.279842; shift cosine -0.074064, shuffled -0.052867. Full singular spectra, overlaps and provenance: [geometry](experiments/dflash_ready_20260913/results/kicad_geometry.json).

## Every captured file and partial cohort

File completeness is the worker flag, not proof of a full 128-prompt intervention: sharded workers can complete 16 prompts. Counts below must be assembled by prompt identity before resuming. Gate measurements are retained separately from full evaluations.

| Study | Method | Prompts in file | File complete | Mean TPS | Timed seconds | Raw file |
|---|---|---:|---|---:|---:|---|
| Scaling timing repeats | native | 124 | False | 165.513 | 3827.54 | [kicad_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_ce_body_r128_n16384_a32 | 128 | False | 344.045 | 1895.24 | [kicad_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | scale_ce_maps_full_n8192_a32 | 128 | False | 347.408 | 1878.62 | [kicad_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | scale_maps_n16384_a32 | 3 | False | 378.360 | 20.35 | [kicad_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/kicad_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | native | 128 | True | 132.721 | 148.20 | [math_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_maps_n12288_a32 | 128 | True | 194.574 | 108.62 | [math_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_body_n16384_a32 | 128 | True | 194.587 | 107.94 | [math_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_ce_maps_full_n16384_a32 | 128 | True | 187.779 | 111.45 | [math_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_ce_maps_full_n16384_a32 | 128 | True | 186.806 | 112.06 | [math_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | scale_body_n16384_a32 | 128 | True | 190.225 | 110.51 | [math_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | scale_maps_n12288_a32 | 128 | True | 190.620 | 110.93 | [math_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | native | 128 | True | 129.885 | 151.49 | [math_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/math_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | native | 128 | True | 155.973 | 185.07 | [nanocoder_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_maps_n8192_a32 | 128 | True | 177.223 | 167.42 | [nanocoder_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_body_n12288_a32 | 128 | True | 178.568 | 167.05 | [nanocoder_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_ce_body_r128_n16384_a32 | 128 | True | 173.126 | 171.38 | [nanocoder_bfloat16_full_frontier_repeat0_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat0_part0.json) |
| Scaling timing repeats | scale_ce_body_r128_n16384_a32 | 128 | True | 172.394 | 172.62 | [nanocoder_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | scale_body_n12288_a32 | 128 | True | 174.991 | 170.56 | [nanocoder_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | scale_maps_n8192_a32 | 128 | True | 170.422 | 174.33 | [nanocoder_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat1_part0.json) |
| Scaling timing repeats | native | 128 | True | 149.634 | 193.56 | [nanocoder_bfloat16_full_frontier_repeat1_part0.json](experiments/dflash_transformers_20260912/measurements/nanocoder_bfloat16_full_frontier_repeat1_part0.json) |
| KiCad mechanisms | probe | 128 | True | 312.470 | 2074.97 | [kicad_bfloat16_full_kicad_0_full_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_0_full_part0.json) |
| KiCad mechanisms | probe | 128 | True | 168.479 | 3810.01 | [kicad_bfloat16_full_kicad_1_native_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_1_native_part0.json) |
| KiCad mechanisms | probe | 128 | True | 318.107 | 2038.53 | [kicad_bfloat16_full_kicad_2_reparameterized_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_2_reparameterized_part0.json) |
| KiCad mechanisms | probe | 16 | True | 32.696 | 2674.88 | [kicad_bfloat16_full_kicad_3_whole_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part0.json) |
| KiCad mechanisms | probe | 16 | True | 32.171 | 2785.75 | [kicad_bfloat16_full_kicad_3_whole_rank_part1.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part1.json) |
| KiCad mechanisms | probe | 16 | True | 32.128 | 2735.07 | [kicad_bfloat16_full_kicad_3_whole_rank_part2.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part2.json) |
| KiCad mechanisms | probe | 16 | True | 31.943 | 2555.56 | [kicad_bfloat16_full_kicad_3_whole_rank_part3.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part3.json) |
| KiCad mechanisms | probe | 16 | True | 32.436 | 2110.95 | [kicad_bfloat16_full_kicad_3_whole_rank_part4.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part4.json) |
| KiCad mechanisms | probe | 16 | True | 32.324 | 2384.29 | [kicad_bfloat16_full_kicad_3_whole_rank_part5.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part5.json) |
| KiCad mechanisms | probe | 16 | True | 32.468 | 2503.67 | [kicad_bfloat16_full_kicad_3_whole_rank_part6.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part6.json) |
| KiCad mechanisms | probe | 16 | True | 32.688 | 2562.99 | [kicad_bfloat16_full_kicad_3_whole_rank_part7.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_3_whole_rank_part7.json) |
| KiCad mechanisms | probe | 16 | True | 33.040 | 2649.06 | [kicad_bfloat16_full_kicad_4_whole_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part0.json) |
| KiCad mechanisms | probe | 16 | True | 32.906 | 2730.45 | [kicad_bfloat16_full_kicad_4_whole_rank_part1.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part1.json) |
| KiCad mechanisms | probe | 16 | True | 33.507 | 2632.73 | [kicad_bfloat16_full_kicad_4_whole_rank_part2.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part2.json) |
| KiCad mechanisms | probe | 16 | True | 32.498 | 2516.51 | [kicad_bfloat16_full_kicad_4_whole_rank_part3.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part3.json) |
| KiCad mechanisms | probe | 16 | True | 33.788 | 2046.36 | [kicad_bfloat16_full_kicad_4_whole_rank_part4.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part4.json) |
| KiCad mechanisms | probe | 16 | True | 32.931 | 2347.64 | [kicad_bfloat16_full_kicad_4_whole_rank_part5.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part5.json) |
| KiCad mechanisms | probe | 14 | False | 32.321 | 2218.42 | [kicad_bfloat16_full_kicad_4_whole_rank_part6.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part6.json) |
| KiCad mechanisms | probe | 13 | False | 32.684 | 2192.25 | [kicad_bfloat16_full_kicad_4_whole_rank_part7.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part7.json) |
| KiCad mechanisms | probe | 62 | False | 175.599 | 1732.79 | [kicad_bfloat16_full_kicad_5_delta_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part0.json) |
| KiCad mechanisms | probe | 16 | False | 178.142 | 354.58 | [kicad_bfloat16_full_kicad_6_delta_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part0.json) |
| KiCad mechanisms | probe | 2 | True | 334.057 | 25.33 | [kicad_bfloat16_gate_kicad_0_full_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_0_full_part0.json) |
| KiCad mechanisms | probe | 2 | True | 299.524 | 27.86 | [kicad_bfloat16_gate_kicad_10_leave_out_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_10_leave_out_part0.json) |
| KiCad mechanisms | probe | 2 | True | 230.683 | 33.86 | [kicad_bfloat16_gate_kicad_11_leave_out_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_11_leave_out_part0.json) |
| KiCad mechanisms | probe | 2 | True | 130.478 | 59.18 | [kicad_bfloat16_gate_kicad_1_native_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_1_native_part0.json) |
| KiCad mechanisms | probe | 2 | True | 327.765 | 25.76 | [kicad_bfloat16_gate_kicad_2_reparameterized_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_2_reparameterized_part0.json) |
| KiCad mechanisms | probe | 2 | True | 29.722 | 299.89 | [kicad_bfloat16_gate_kicad_3_whole_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_3_whole_rank_part0.json) |
| KiCad mechanisms | probe | 2 | True | 31.440 | 285.49 | [kicad_bfloat16_gate_kicad_4_whole_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_4_whole_rank_part0.json) |
| KiCad mechanisms | probe | 2 | True | 140.491 | 53.53 | [kicad_bfloat16_gate_kicad_5_delta_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_5_delta_rank_part0.json) |
| KiCad mechanisms | probe | 2 | True | 152.749 | 48.61 | [kicad_bfloat16_gate_kicad_6_delta_rank_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_6_delta_rank_part0.json) |
| KiCad mechanisms | probe | 2 | True | 324.041 | 26.71 | [kicad_bfloat16_gate_kicad_7_leave_out_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_7_leave_out_part0.json) |
| KiCad mechanisms | probe | 2 | True | 324.436 | 26.09 | [kicad_bfloat16_gate_kicad_8_leave_out_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_8_leave_out_part0.json) |
| KiCad mechanisms | probe | 2 | True | 326.689 | 26.36 | [kicad_bfloat16_gate_kicad_9_leave_out_part0.json](experiments/dflash_ready_20260913/measurements/kicad_bfloat16_gate_kicad_9_leave_out_part0.json) |
| KiCad resumed mechanisms | probe | 16 | True | 296.267 | 291.30 | [kicad_bfloat16_full_kicad_10_leave_out_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part0.json) |
| KiCad resumed mechanisms | probe | 16 | True | 280.417 | 316.55 | [kicad_bfloat16_full_kicad_10_leave_out_part1.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part1.json) |
| KiCad resumed mechanisms | probe | 16 | True | 295.021 | 298.31 | [kicad_bfloat16_full_kicad_10_leave_out_part2.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part2.json) |
| KiCad resumed mechanisms | probe | 16 | True | 304.170 | 260.60 | [kicad_bfloat16_full_kicad_10_leave_out_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part3.json) |
| KiCad resumed mechanisms | probe | 16 | True | 297.471 | 221.43 | [kicad_bfloat16_full_kicad_10_leave_out_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part4.json) |
| KiCad resumed mechanisms | probe | 16 | True | 296.798 | 249.31 | [kicad_bfloat16_full_kicad_10_leave_out_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part5.json) |
| KiCad resumed mechanisms | probe | 16 | True | 274.178 | 288.32 | [kicad_bfloat16_full_kicad_10_leave_out_part6.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part6.json) |
| KiCad resumed mechanisms | probe | 16 | True | 297.022 | 277.19 | [kicad_bfloat16_full_kicad_10_leave_out_part7.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_10_leave_out_part7.json) |
| KiCad resumed mechanisms | probe | 16 | True | 248.444 | 338.54 | [kicad_bfloat16_full_kicad_11_leave_out_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part0.json) |
| KiCad resumed mechanisms | probe | 16 | True | 246.819 | 358.31 | [kicad_bfloat16_full_kicad_11_leave_out_part1.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part1.json) |
| KiCad resumed mechanisms | probe | 16 | True | 251.399 | 346.31 | [kicad_bfloat16_full_kicad_11_leave_out_part2.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part2.json) |
| KiCad resumed mechanisms | probe | 16 | True | 261.034 | 299.82 | [kicad_bfloat16_full_kicad_11_leave_out_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part3.json) |
| KiCad resumed mechanisms | probe | 16 | True | 244.557 | 262.51 | [kicad_bfloat16_full_kicad_11_leave_out_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part4.json) |
| KiCad resumed mechanisms | probe | 16 | True | 264.514 | 277.92 | [kicad_bfloat16_full_kicad_11_leave_out_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part5.json) |
| KiCad resumed mechanisms | probe | 16 | True | 240.325 | 324.56 | [kicad_bfloat16_full_kicad_11_leave_out_part6.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part6.json) |
| KiCad resumed mechanisms | probe | 16 | True | 257.890 | 310.49 | [kicad_bfloat16_full_kicad_11_leave_out_part7.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_11_leave_out_part7.json) |
| KiCad resumed mechanisms | probe | 1 | True | 33.303 | 96.96 | [kicad_bfloat16_full_kicad_4_whole_rank_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part0.json) |
| KiCad resumed mechanisms | probe | 1 | True | 30.696 | 259.68 | [kicad_bfloat16_full_kicad_4_whole_rank_part1.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part1.json) |
| KiCad resumed mechanisms | probe | 1 | True | 33.329 | 148.61 | [kicad_bfloat16_full_kicad_4_whole_rank_part2.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part2.json) |
| KiCad resumed mechanisms | probe | 1 | True | 33.193 | 39.38 | [kicad_bfloat16_full_kicad_4_whole_rank_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part3.json) |
| KiCad resumed mechanisms | probe | 1 | True | 34.941 | 106.49 | [kicad_bfloat16_full_kicad_4_whole_rank_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_4_whole_rank_part4.json) |
| KiCad resumed mechanisms | probe | 9 | True | 164.498 | 187.26 | [kicad_bfloat16_full_kicad_5_delta_rank_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part0.json) |
| KiCad resumed mechanisms | probe | 9 | True | 190.062 | 265.79 | [kicad_bfloat16_full_kicad_5_delta_rank_part1.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part1.json) |
| KiCad resumed mechanisms | probe | 8 | True | 170.306 | 270.91 | [kicad_bfloat16_full_kicad_5_delta_rank_part2.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part2.json) |
| KiCad resumed mechanisms | probe | 8 | True | 178.458 | 259.26 | [kicad_bfloat16_full_kicad_5_delta_rank_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part3.json) |
| KiCad resumed mechanisms | probe | 8 | True | 173.244 | 250.75 | [kicad_bfloat16_full_kicad_5_delta_rank_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part4.json) |
| KiCad resumed mechanisms | probe | 8 | True | 176.990 | 213.41 | [kicad_bfloat16_full_kicad_5_delta_rank_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part5.json) |
| KiCad resumed mechanisms | probe | 8 | True | 174.781 | 227.71 | [kicad_bfloat16_full_kicad_5_delta_rank_part6.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part6.json) |
| KiCad resumed mechanisms | probe | 8 | True | 192.644 | 189.69 | [kicad_bfloat16_full_kicad_5_delta_rank_part7.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_5_delta_rank_part7.json) |
| KiCad resumed mechanisms | probe | 14 | True | 192.474 | 424.95 | [kicad_bfloat16_full_kicad_6_delta_rank_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part0.json) |
| KiCad resumed mechanisms | probe | 14 | True | 199.450 | 407.79 | [kicad_bfloat16_full_kicad_6_delta_rank_part1.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part1.json) |
| KiCad resumed mechanisms | probe | 14 | True | 191.969 | 408.56 | [kicad_bfloat16_full_kicad_6_delta_rank_part2.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part2.json) |
| KiCad resumed mechanisms | probe | 14 | True | 189.098 | 366.26 | [kicad_bfloat16_full_kicad_6_delta_rank_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part3.json) |
| KiCad resumed mechanisms | probe | 14 | True | 186.632 | 327.54 | [kicad_bfloat16_full_kicad_6_delta_rank_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part4.json) |
| KiCad resumed mechanisms | probe | 14 | True | 199.391 | 329.58 | [kicad_bfloat16_full_kicad_6_delta_rank_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part5.json) |
| KiCad resumed mechanisms | probe | 14 | True | 167.516 | 371.21 | [kicad_bfloat16_full_kicad_6_delta_rank_part6.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part6.json) |
| KiCad resumed mechanisms | probe | 14 | True | 198.016 | 354.48 | [kicad_bfloat16_full_kicad_6_delta_rank_part7.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_6_delta_rank_part7.json) |
| KiCad resumed mechanisms | probe | 12 | False | 313.473 | 198.41 | [kicad_bfloat16_full_kicad_7_leave_out_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part0.json) |
| KiCad resumed mechanisms | probe | 3 | False | 310.873 | 45.50 | [kicad_bfloat16_full_kicad_7_leave_out_part1.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part1.json) |
| KiCad resumed mechanisms | probe | 10 | False | 320.759 | 171.22 | [kicad_bfloat16_full_kicad_7_leave_out_part2.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part2.json) |
| KiCad resumed mechanisms | probe | 16 | True | 328.583 | 243.79 | [kicad_bfloat16_full_kicad_7_leave_out_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part3.json) |
| KiCad resumed mechanisms | probe | 16 | True | 315.182 | 211.19 | [kicad_bfloat16_full_kicad_7_leave_out_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part4.json) |
| KiCad resumed mechanisms | probe | 16 | True | 326.780 | 230.14 | [kicad_bfloat16_full_kicad_7_leave_out_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part5.json) |
| KiCad resumed mechanisms | probe | 16 | True | 294.783 | 272.26 | [kicad_bfloat16_full_kicad_7_leave_out_part6.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part6.json) |
| KiCad resumed mechanisms | probe | 16 | True | 314.738 | 261.86 | [kicad_bfloat16_full_kicad_7_leave_out_part7.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_7_leave_out_part7.json) |
| KiCad resumed mechanisms | probe | 12 | False | 332.170 | 173.94 | [kicad_bfloat16_full_kicad_8_leave_out_part3.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_8_leave_out_part3.json) |
| KiCad resumed mechanisms | probe | 14 | False | 306.526 | 182.36 | [kicad_bfloat16_full_kicad_8_leave_out_part4.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_8_leave_out_part4.json) |
| KiCad resumed mechanisms | probe | 16 | True | 325.300 | 230.24 | [kicad_bfloat16_full_kicad_8_leave_out_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_8_leave_out_part5.json) |
| KiCad resumed mechanisms | probe | 6 | False | 302.939 | 138.93 | [kicad_bfloat16_full_kicad_8_leave_out_part6.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_8_leave_out_part6.json) |
| KiCad resumed mechanisms | probe | 10 | False | 301.716 | 161.40 | [kicad_bfloat16_full_kicad_8_leave_out_part7.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_8_leave_out_part7.json) |
| KiCad resumed mechanisms | probe | 4 | False | 316.208 | 61.90 | [kicad_bfloat16_full_kicad_9_leave_out_part5.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_full_kicad_9_leave_out_part5.json) |
| KiCad resumed mechanisms | probe | 2 | True | 135.650 | 57.46 | [kicad_bfloat16_gate_kicad_12_full_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_12_full_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 331.111 | 25.56 | [kicad_bfloat16_gate_kicad_13_full_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_13_full_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 129.802 | 59.03 | [kicad_bfloat16_gate_kicad_14_full_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_14_full_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 322.845 | 25.72 | [kicad_bfloat16_gate_kicad_15_full_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_15_full_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 246.629 | 32.14 | [kicad_bfloat16_gate_kicad_16_strength_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_16_strength_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 326.335 | 25.87 | [kicad_bfloat16_gate_kicad_17_strength_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_17_strength_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 279.993 | 28.84 | [kicad_bfloat16_gate_kicad_18_strength_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_18_strength_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 138.864 | 56.19 | [kicad_bfloat16_gate_kicad_19_full_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_19_full_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 134.496 | 58.64 | [kicad_bfloat16_gate_kicad_20_full_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_20_full_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 314.093 | 26.97 | [kicad_bfloat16_gate_kicad_cal_delta_rank_128_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_delta_rank_128_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 328.086 | 26.09 | [kicad_bfloat16_gate_kicad_cal_delta_rank_256_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_delta_rank_256_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 287.187 | 28.43 | [kicad_bfloat16_gate_kicad_cal_delta_rank_64_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_delta_rank_64_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 181.360 | 43.37 | [kicad_bfloat16_gate_kicad_cal_fusion_complement_404_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_fusion_complement_404_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 268.823 | 29.78 | [kicad_bfloat16_gate_kicad_cal_fusion_top_404_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_fusion_top_404_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 330.434 | 25.66 | [kicad_bfloat16_gate_kicad_cal_output_scale_2_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_output_scale_2_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 261.207 | 32.10 | [kicad_bfloat16_gate_kicad_cal_shift_complement_287_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_shift_complement_287_part0.json) |
| KiCad resumed mechanisms | probe | 2 | True | 184.226 | 41.59 | [kicad_bfloat16_gate_kicad_cal_shift_top_287_part0.json](experiments/dflash_ready_20260913/resume20260916/measurements/kicad_bfloat16_gate_kicad_cal_shift_top_287_part0.json) |

## Resume pointers

- Scaling repeat definitions: `experiments/dflash_scaling_decay_20260913/setup/frontier_repeats.json`; do not rerun completed original scaling cells.
- KiCad task/cancellation inventory: `experiments/dflash_ready_20260913/setup/probe_tasks.json` and `cancelled_kicad_probes.json`.
- Preserve raw prompt IDs and complete records; resume only missing IDs with the same checkpoint, timing contract and method order. Do not overwrite existing results.
- A100 and DGX Spark are deferred, not partially measured studies; no results are invented for them.


---

# Incomplete work (paused 2026-09-25 ~14:00 IST so Spec-Bench could take priority)

## Fresh T1 confirmation cohort — `experiments/fresh_cohort_20260925/`

Two running jobs were allowed to finish; the 11 queued jobs below were cancelled (`scancel`) before starting.
Nothing was deleted; releases for every pass already exist in the package, so the cancelled jobs can be
resubmitted unchanged from `/home/yashas.kotre/spec_decode/fresh_cohort_jobs/` (same `.sbatch` files).

**Chat: complete** — AR p0; native p0/p1/p2 (p2 was running at pause time); mapped original/subset43/subset44 × p0/p1/p2.

**Math: incomplete**

| State at pause | Jobs |
|---|---|
| done | `fc-math_ar-p0` (37688), `fc-math_mapped_original-p0` (37695) |
| cancelled, still to run (11) | `fc-math_mapped_original-p1` (37682), `-p2` (37696); `fc-math_mapped_subset43-p0` (37683), `-p1` (37697), `-p2` (37684); `fc-math_mapped_subset44-p0` (37698), `-p1` (37685), `-p2` (37699); `fc-math_native-p0` (37686), `-p1` (37700), `-p2` (37687) |

To resume (≤2 GPUs, node08), on the Turing master:
```
cd /home/yashas.kotre/spec_decode/fresh_cohort_jobs
for t in math_native-p0 math_native-p1 math_native-p2 math_mapped_original-p1 math_mapped_original-p2 \
         math_mapped_subset43-p0 math_mapped_subset43-p1 math_mapped_subset43-p2 \
         math_mapped_subset44-p0 math_mapped_subset44-p1 math_mapped_subset44-p2; do ls *${t}*.sbatch; done
```
then chain them in two dependency lanes (check exact file names first). Aggregate with
`experiments/fresh_cohort_20260925/aggregate.py` after fetching `node08 .../fresh_cohort_20260925/evaluations`.
Chat-only results can be aggregated and reported as soon as `fc-chat_native-p2` finishes.

**Resumed 2026-09-25 ~19:20 IST** (4 dependency lanes on node08, same `.sbatch` files, releases already on node08):
`math_native_p0` 37923, `math_native_p1` 37926, `math_native_p2` 37929, `math_mapped_original_p1` 37924, `math_mapped_original_p2` 37927,
`math_mapped_subset43_p0` 37928, `_p1` 37930, `_p2` 37932, `math_mapped_subset44_p0` 37931, `_p1` 37933, `_p2` 37925.
**Completed 2026-09-25 ~20:20 IST**: all 11 resumed math jobs finished (26/26 fresh-cohort runs). Aggregated in `experiments/fresh_cohort_20260925/summary.json`.
