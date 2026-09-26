#!/usr/bin/env bash
# Write PDF dates in UTC so the PDF carries no local time-zone offset (anonymity).
export TZ=UTC
set -euo pipefail
cd "$(dirname "$0")"
python3 build_evidence.py
python3 build_expansion.py
python3 build_costs.py
python3 build_sd2.py
python3 build_e4.py
python3 build_spark.py
python3 build_longbench.py
python3 build_eagle.py
python3 build_fresh.py
python3 build_specbench.py
python3 build_figures.py
python3 normalize_tables.py generated/*.tex sections/evidence_detail.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log
bibtex main >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
python3 verify_evidence.py
