# Existing evidence per reviewer item (read-only audit, 2026-11-06)

| Item | Existing evidence | Key numbers | Sources | Still needed |
|---|---|---|---|---|
| Fusion update / drafter LoRA tuning | Same-LR comparison only, no sweep (AdamW 1e-4, 512 updates, all variants) | KiCad +107.5 / +36.7 / +88.3 %; HM 1.445 / 1.263 / 1.418 | expansion_results.md:91-99, 201-240 | E1 LR sweep |
| F_i spectra | A1 done (rebuttal/a1_fusion_spectra); older 50%-energy ranks [55,202,122,172,404]; one-step AdamW update cosine W vs ΔF 0.24–0.52, SGD identity ΔG = −η F Fᵀ H verified | see A1 json | experiments/dflash_ready_20260913/results/*_rank_calibration.json, *_gradient_analysis.json | — |
| Fresh cohorts | T1 MATH/Chat only: MATH 1.003–1.007, Chat 0.916–0.923 ×native | | experiments/fresh_cohort_20260925 | E2 code + T2/T4 |
| Design provenance | Documented: T1 recipe (16k, 25%, 3 epochs, LR 1e-3) chosen on repeatedly inspected cohorts; 25%/Xavier/added maps chosen in cross-size sweep on NuminaMath reserve prompts (different cohort); LoRA anchors/examples/AUF/placement chosen on Table 2 prompts | | phase2.md:121-123; phase2_results.md:464,499; dflash_cross_size.md:39-63; scaling.md:5 | D1 table |
| T4 mixed fit | None (T1 mixed only, 0.994) ; T4 Chat 0.665, Code 0.761 | | x_specbench.tex; expansion_results.md:860-880 | E3 |
| Eq. 5 / hybrid | Context-only replacement 1.015 vs both 1.025 (old cross-size, parameterization differs); feature-only closed form keeps 96.97–99.59 % of iterative; sequential MSE→AUF on T1: GSM8K 1.0445 vs 0.9422, Code 0.742 vs 0.832, Chat 0.844 vs 0.888 (partial) | | dflash_cross_size.md; expansion_results.md:40-66; phase2_results.md:270-330 | E5, E6 |
| Objective recipes | LoRA: AUF vs decay is loss-only; MSE differs in positions + feature backend; MSE at 32 anchors, LR 1e-4: 1.007/1.202/0.952. Cross: MSE LR 1e-3 25 % positions vs AUF/decay LR 1e-4 32 anchors; equal-LR identity retry exists | | dflash_reconstruction_20260913; dflash_identity_20260915 | E10 |
| Baselines with AUF | SD²+AUF frozen 1.249; SD² full FT used KL (LR 2e-5); OmniDraft reverse KL 1.225 | | sd2_comparison2.md; omnidraft_results.md | E4 |
| Drafter LoRA vs maps | 36.7M vs 32.8M params; GSM8K +43.0 vs +43.6, KiCad +88.3 vs +107.5, NanoCoder +12.9 vs +11.3; no drafter-LoRA cross-model attempt; old serving test (r56 mapper) drafter LoRA faster (0.87×) | | placement_rows.tex; dflash_body_mixture_20260911 | E8 |
| KiCad dominance | DFlash ×unadapted 1.41/2.09/1.09/1.36/1.05, τ gains everywhere; EAGLE-3 1.67/2.05/1.47; other targets only with old fusion-r56 recipe (1.008–1.066) | | lora_rows.tex; eagle_rows.tex; phase1_results.md:1119 | E9 |
| Drafter choice | Proxy only: closed-form context error vs ×native Pearson −0.91; final fit loss orders T1<T2<T4 | | theory.tex; expansion_results.md:805-880 | E7 |
| Alignment vs output supervision | LoRA MSE 1.01–1.19 vs AUF 1.08–1.90; T4 stays low even matched (Chat 0.665) | | theory.tex; objectives_table.tex | E5 |
| Checkpoints | Local: AUF maps_full FP32 (experiments/dflash_auf32_20260912/modules/*). Turing home: transformers_20260912_assets (18 LoRA-target exports), eagle_seed42_stage, ~/rebuttal_backup_20261006 (node09 fits). T1 original + subset43/44 were on node08 scratch (likely expired); T2 fits location unverified | | assets/manifest.json; specbench_t1_20260925/README.md:31-45 | Verify on Turing |
| Costs | LoRA fit 0.15 GPU-h; cross fit 0.60; T1 end-to-end 5.04; KiCad end-to-end 2.89; fresh 2-workload eval package 14.45; Spec-Bench 17.4 | | fit_times.json; cost_data.json | — |
