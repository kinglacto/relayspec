# RelaySpec joint manuscript

`main.pdf` is the compiled manuscript. The main text remains nine pages; expanded evidence is in the appendices. Table 1 retains its original values and output budgets (2,048 except the explicitly identified KiCad 8,192 row).

To rebuild the self-contained LaTeX document from the supplied generated tables and figures:

```bash
cd ICLR
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

To regenerate evidence and the three scaling panels from this repository, then compile and verify:

```bash
bash ICLR/build.sh
```

This requires Python 3, Matplotlib, pdfLaTeX/BibTeX and `pdftotext`. Use pdfLaTeX so the supplied ICLR style selects its intended Times fonts.

- `sections/`: manuscript and detailed appendix recipes.
- `generated/`: full result tables rendered from saved repository measurements and reports.
- `audit/verification.json`: arithmetic, caption-link, preservation and build checks.
- `audit/source_hashes.json`: exact source-file fingerprints for this build.
- `audit/table_data.json`: machine-readable appendix tables.
- `audit/README.md`: evidence coverage and the narrowly scoped corrections.

The build launches no experiments, downloads no model assets and uses no GPUs.
