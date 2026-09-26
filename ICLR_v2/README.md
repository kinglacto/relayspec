# RelaySpec — ICLR 2027 submission (ICLR_v2)

`main.pdf` is the manuscript: nine-page main text, AI-use and reproducibility statements,
references, and appendices A–J. This folder is a copy of `../ICLR/` (left unchanged) with the
expansion results integrated.

Rebuild everything from saved measurements and verify:

```bash
bash ICLR_v2/build.sh
```

Pipeline (no experiment is launched; no GPU is used):

| Step | Script | Produces |
|---|---|---|
| Original single-fit appendix tables | `build_evidence.py` | `generated/*.tex` (Appendix J), `audit/table_data.json` |
| Repeated fits, sampling, placement repeats, in-domain fitting, closed form | `build_expansion.py` | Table 1/2/5 rows, `generated/x_*.tex`, `audit/expansion_data.json` |
| Adaptation cost vs native drafter | `build_costs.py` | Table 3 rows, `audit/cost_data.json` |
| SD² comparison | `build_sd2.py` | Table 4 rows, Appendix C tables |
| Tokenizer-bridge profiling (E4) | `build_e4.py` | Appendix B.2 table |
| DGX Spark hardware check | `build_spark.py` | Appendix B.3 table |
| Figures | `build_figures.py` | Figure 1, scaling panels |
| Compile + checks | `pdflatex`/`bibtex`, `verify_evidence.py` | `main.pdf`, `audit/verification.json` |

`verify_evidence.py` recomputes every main-text table value and every quoted number from the
raw result files (including source hashes) and checks the nine-page limit, references and
caption links. Result sources: `experiments/paper_expansion_20260919/results/`,
`experiments/dflash_matched_domain_*`, `experiments/dflash_matched_domain_closed_form_20260924/`,
`experiments/e4_bridge_20260925/`, `experiments/p1_code_pairing_20260925/`,
`experiments/dgx_spark_20260924/`, `sd2_comparison.md`, and copied summaries in `audit/sources/`.

Requires Python 3 with Matplotlib, pdfLaTeX/BibTeX and `pdftotext`.
