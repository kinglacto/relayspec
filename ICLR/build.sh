#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 build_evidence.py
python3 build_figures.py
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log
bibtex main >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >> build.log
python3 verify_evidence.py
