# Phase 2 manuscript

**Teach the Interface, Keep the Drafter: Cross-Model Speculative Decoding**

The anonymous ICLR-format manuscript is built as [phase2.pdf](../../papers/phase2.pdf). It is separate from the existing LoRA manuscript. No author block is supplied.

[phase2_source.zip](../../papers/phase2_source.zip) contains self-contained LaTeX sources, tables, figures, bibliography and the ICLR style for recompilation. It omits the internal raw evidence files.

## Included evidence

- Selected T1–T4 Transformers results: throughput, native ratios where available, acceptance and output-agreement qualifications.
- All eight approved T1 size/coverage settings (32 workload results), fitting time, pooled throughput and acceptance; scaling and cost plots use saved output rows.
- The complete architecture comparison and fitting-cost table, including native-body and native EAGLE-3 controls, with their different backbones identified.
- Final and additional complete MSE→AUF refinements, including overlapping/disjoint data and cumulative fitting costs.
- All 15 numerical probe tables: feature geometry, common-input token diagnostics, live interpolation, all complete AUF interventions, spectra, and the identity/LR retry.
- Earlier complete Phase 2 evaluations and fit inventories, kept separate from the selected recipe.
- The approved independent five-map Appendix J confirmation, explicitly separated from our checkpoints, cohorts and timing definitions. The excluded short-context scaling and other independent campaigns are not imported.
- Exact MSE/AUF/decay objectives, reductions, sampling, optimizer schedule, export algebra, model pins, timing boundaries, and assumptions behind the analytical interpretation.
- Complete vLLM serving tables: T1 at 1/8/16/32 clients; T2–T4 at 16, four workloads, no T3 native arm. **All 52 optimized cells are included.**

## Build

From the repository root:

```bash
bash paper/phase2/build.sh
```

Dependencies: Python 3, matplotlib, Tectonic, and Poppler (`pdftotext`). The ICLR style is the existing `paper/style/iclr2027_conference` bundle. No GPU jobs are launched.

- `main.tex`: main narrative.
- `appendix.tex`: methods, complete tables, theory assumptions, and serving protocol.
- `references.bib`: cited references.
- `build_assets.py`: tables and five plots from frozen source snapshots and saved numerical outputs.
- `data/`: source reports, raw scaling measurements, parsed table inventory and scaling records.
- `generated/`, `figures/`: generated publication assets.
- `evidence_manifest.json`: SHA-256 provenance for the source snapshots, measurements and relevant local implementation/workload files.
- `check_paper.py`, `build_checks.json`: evidence-coverage and build checks. These verify table coverage, complete 128-request scaling cohorts, complete serving cells, file hashes, and resolved typesetting references.

The generator uses existing snapshots rather than silently refreshing reports edited by another agent. Full scaling values come from saved measurements, so they may have more precision than rounded Markdown tables.

## Remaining before actual submission

The paper is a complete formatted draft, not an assertion that all scientific release requirements are already met. The requested non-AR serving results are complete. Dataset reconstruction gaps, one-seed evidence, repeated use of the evaluation cohorts, and finite-precision AR disagreements are disclosed rather than hidden. They must remain visible when the draft is incorporated into the joint LoRA paper.

This internal evidence package contains provenance paths and raw generated text. The manuscript PDF is anonymous; the internal evidence directory should not be treated as an anonymized public artifact without a separate release review.

The final coverage audit is in `result_coverage.json`: every original result-table block has an inclusion location or explicit reason for exclusion (e.g. partial cohorts or user-rejected sparse MSE). Complete older serving profiles and the six separate LoRA coverage controls appear in the appendix.

`collect_serving.py` verifies all52 full cells and their profiles; `update_serving_report.py` updates the optimized section of the root results Markdown from the same numerical source.
