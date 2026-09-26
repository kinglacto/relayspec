# Manuscript evidence audit (ICLR_v2)

Updated 25 September 2026. `verify_evidence.py` writes `verification.json`; the current build passes all checks.
Main-text sources: Table 1 and Figure 1 — three-fit E2 aggregates (`../../experiments/paper_expansion_20260919/results/`);
Table 2 — matched-domain T1/T2/T4 three-fit summaries, E3 closed-form summaries (`sources/e3/`) and the P1 paired
code comparison (`sources/p1_summary.json`, recomputed from raw outputs); Table 3 — measured generation/capture/fit
times from the cited logs and the anchor-scaling sweep (`cost_data.json`); Table 4 — `../../sd2_comparison.md`;
Table 5 — E2 placement repeats; Appendix B.2 — E4 bridge profiling (`sources/e4_bridge_summary.json`);
Appendix B.3 — DGX Spark (`sources/spark_summary.json`). The 19 September audit notes below describe the
original single-fit tables that remain in Appendix J.

# Manuscript evidence audit

The delivered document is `../main.pdf`. This audit checks the manuscript against saved results, experimental reports, training code and cited primary papers. It does not represent newly rerun experiments. The original Table 1 tabular body is retained verbatim in `table1_original.tex` and checked on each build.

## Main-paper coverage

| Main item | Evidence checked | Appendix support |
|---|---|---|
| Table 1; Figure 1; abstract throughput claims | Original Transformers Qwen3-4B result JSON, Qwen3-8B standalone records, selected T1/T2/T4 transfer table; mean-TPS denominators and pooled acceptance | A, H; `main4b`, `main8b`, `transfer`, `transferfits` |
| Figure 2, method equations and parameter counts | Frozen fusion blocks, five independent maps, folding dimensions; normalized reconstruction and token-support implementations | A.1–A.3, H.1 |
| Table 2, related-work budgets | Authors' own reported data, exposure, runtime and denominator; not a matched speed comparison | E, including exact source locations |
| Table 3 | All 42 placement/objective cells; harmonic means computed from ratios, not percentages | B.1, H.2 |
| Table 4 | AUF/decay five-map results, completed 50% LoRA MSE, original T1 8k MSE50/MSE100/token-loss cells | B.2, H.2 |
| Figure 3 and small-data claims | All 16/128/512/1024/2048 points, larger AUF presentation/anchor grid, original cross-transfer coverage sweep | B.5, H.3 |
| Table 5 | EAGLE AUF run and its own saved native/AR controls, acceptance counters, fit cost; cross-transfer EAGLE separately | B.6, H.4 |
| Figure 4 and serving claims | Dense five-map mixed-LoRA measurements; aggregate and mean-client denominators; earlier rank-56 pooled-bank comparisons separately | C, H.5 |
| Table 6 and mechanistic claims | Matched dynamic interventions; reconstruction errors/cosines; full probe parents, rank/strength/rescaling/foreign-bank tables; held-out prediction and identity retry | G, H.6 |
| Output-cap and timing qualifications | Same-checkpoint 2048/8192 measurements; completed KiCad BF16/FP32 checks and publisher ERC score | D.3, H.7 |

## Minimal corrections to main text

- A foreign bank's near-neutral throughput is relative to the **unadapted** drafter. It does not preserve the destination's own trained-bank gain. Pooled training is a different experiment.
- Table 6 now uses matched **dynamic** full controls: GSM8K acceptance 5.988 and NanoCoder 5.552, rather than full controls from a separate static timing pass.
- The identity retry has MSE's highest acceptance on all four tasks. AUF has the highest retry GSM8K TPS. AUF/decay changed learning rate as well as initialization.
- Folding removes a separate map operation; it does not imply identical projection cost when cross-transfer changes the input width.
- Main captions link to appendix evidence. Scaling panels reproduce recorded points and explicitly distinguish the cross-transfer 25% and 50% portions; no power-law fit or synthetic interpolation was introduced.

All Table 1 values are unchanged. Its 2048-cap measurements are preserved, with the existing KiCad 8192 exception explicit. New 8192/FP32 measurements appear separately.

## Appendix corrections and additions

The detailed appendix states model/dataset revisions, splits and prompts, frozen/trainable components, AUF/MSE/decay losses, initialization, coverage selection, batch reduction, scheduler, fitting times, final-checkpoint selection and timer boundaries. LoRA MSE uses LR **1e-4**; cross-transfer MSE uses **1e-3**. CPU token conversion/text decoding follows the synchronized standalone timer. Output caps are distinguished from total cache capacity. The appendix distinguishes whole-map rank restriction from correction compression, static from dynamic probe controls, and live acceptance from offline correct-prefix diagnostics.

It includes 45 generated tables. Missing measurements are not filled with estimates. Reported single-pass timing and training-position probes do not establish statistical significance or universal mechanisms; confounds are stated at their relevant tables.

## Primary-source locations checked for the literature table

- [OmniDraft, final v3](https://arxiv.org/pdf/2507.02659v3): Tables 1/4, Section 4 (Qwen2-7B 1.61/1.36; 7473/910 items).
- [EDA](https://arxiv.org/html/2603.09527v1): Table 1, Section 5.1, Appendix A (3.27 math mean; 50% of 68k; 20 epochs).
- [SD²](https://arxiv.org/html/2511.09844v1): Section 4 (six plus one epochs; +19.5% relative to pretrained drafting).
- [PARD-2](https://arxiv.org/html/2605.08632v1): Table 2 (4.82 target-independent versus 5.81 target-dependent).
- [RepSpec](https://proceedings.iclr.cc/paper_files/paper/2026/file/d70ea003729b440b89a2f958a5554c1f-Paper-Conference.pdf): Table 1, Appendix A.1 (EAGLE-3 chain 68/64 TPS; ten epochs).
- [DFlash](https://arxiv.org/html/2602.06036v1): Section 5, Appendix A.1 (roughly 800k, six epochs, decay gamma 7 at block size 16).

## Reproducibility and rendering

`source_hashes.json` fingerprints the local sources. `table_data.json` preserves generated table data without TeX rounding beyond each recorded display precision. `verification.json` contains the latest checks, including all Table 1 rows, placement/objective harmonic means, EAGLE comparisons, matched direction controls, serving TPS, caption links and PDF references.

The PDF was built with pdfLaTeX/BibTeX. The main text ends on page 9. Main result/figure/probe pages and dense appendix pages were rendered and visually inspected; the final build has no overfull boxes or unresolved references/citations.
