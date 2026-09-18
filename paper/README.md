# ICLR 2027 manuscript

Submission PDF: [phase1.pdf](../papers/phase1.pdf). Main source: [main.tex](main.tex).

**Title:** One Drafter, Many LoRAs: Shared Drafting through Feature Adaptation.

The manuscript uses the official ICLR 2027 review style, anonymous author block, required AI-use disclosure, and a main-text end marker checked against the initial nine-page limit. References and appendices follow the disclosure statements. `submission_audit.json` records the current mechanical checks; it is not a certificate of acceptance or experimental correctness.

## Evidence and story

The core claim is adaptation localized to a shared draft body's feature interface. Five maps, direct fusion, draft-body LoRA and low-rank replacements are separate architectures. AUF is credited to Spec-AUF. EDA and RepSpec are close prior work and are discussed without claiming unperformed reproductions.

Included completed LoRA evidence:

- 42 matched architecture/objective cells, with fitting times, native/AR ratios and acceptance.
- 96 Transformers supervision-budget cells, including dominated and negative outcomes.
- 24 output-matched five-map vLLM size/anchor cells, separate from Transformers measurements.
- Six 50%/100% prompt-plus-response feature/context MSE controls.
- 52 optimized serving measurements at 4B/8B, routing and operational metrics. Output disagreements remain explicit; these curves are observed generation rather than certified lossless speedups.
- Earlier output-matched rank-56 shared serving and pooled-adapter controls, with distinct architecture, recipe and measurement boundaries.
- Ten 8B standalone entries and the published EAGLE standalone/serving baselines with runtime, proposal-budget and cap limitations.
- 76 completed GSM8K/NanoCoder five-map mechanism rows; incomplete KiCad extensions do not support generalization claims.
- 29 historical LoRA reports: 71 complete tables (493 rows), including rank/seed/compression, workload and steering controls, NanoCoder continuation/dense/objective negatives, pooled deployment, and all 57 AUF fixed-prefix intervention rows. Four additional AUF diagnostic tables report geometry, finite differences, cross-domain cosines and survival.
- The original 25% stratified paired-feature pilot is identified separately from the six corrected MSE50/MSE100 controls; it is not a matched loss-only comparison. No 32-position MSE results are included. Cross-size results remain separate.
- Deliberately excluded workloads and stopped studies remain excluded; `data/history/scope_audit.md` records coverage.

`../wmech.md` is the **canonical interpretation of the five-map mechanism study**. The build records its hash in `data/sweep/interpretation_provenance.json`. The paper uses matching dynamic controls, distinguishes radial energy from normalized-feature error and speed retention, and distinguishes projection before fusion from projection after fusion. Rank-56 diagnostics must not be silently attributed to five-map AUF.

RelaySpec is being submitted separately. It is cited as related work; its imported numerical tables are **not included in this PDF**. Joint-transfer source files and data are excluded from the submission source package. Running cross-size scaling jobs do not supply uncompleted results to this manuscript.

## Build and audit

Run `bash paper/build.sh`. It regenerates result tables and figures, compiles, checks references/overflow, verifies evidence counts and every historical table cell, checks official style and the main-page limit, and packages internal sources. It launches no experiments. `papers/phase1.pdf` is a convenience symlink to this PDF.

`paper_sources.zip` is an **internal reproduction archive**, not an anonymity-audited OpenReview supplement: retained JSON may include local provenance paths. Submit the PDF; prepare and separately audit any code/data upload. Authors must review the final manuscript and AI disclosure, register the abstract/authors and complete OpenReview declarations themselves.

## Official rules checked on 14 September 2026

- [Author guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines): initial main text at most nine pages, double-blind formatting, appendix after references, abstract 18 September and paper 25 September (AoE).
- [AI-use policy](https://iclr.cc/Conferences/2027/AIPolicyForAuthors): disclose substantive AI assistance in the paper and submission form; author responsibility remains.
- [Official template](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip): downloaded style/BibTeX files are retained unchanged, with hashes enforced by `check_submission.py`.

Remaining scientific limitations are reported, not repaired by prose: optimized five-map output disagreement, no full matched EDA/RepSpec/DFlare reproduction, one-family LoRA evaluation, limited seeds, and repeated inspection of held-out cohorts. Parameter savings alone do not imply equal compute savings; cache construction is excluded from fitting timings.
