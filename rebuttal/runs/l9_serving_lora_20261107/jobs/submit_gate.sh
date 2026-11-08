#!/bin/bash
# Submit L9 gate from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l9
OUT=submitted_gate.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep gate/body_gate_c1.sbatch); ID[body_gate_c1]=$prev; echo "body_gate_c1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/body_gate_c32.sbatch); ID[body_gate_c32]=$prev; echo "body_gate_c32 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/mapped_gate_c1.sbatch); ID[mapped_gate_c1]=$prev; echo "mapped_gate_c1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/mapped_gate_c32.sbatch); ID[mapped_gate_c32]=$prev; echo "mapped_gate_c32 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/pooled_maps_gate_c1_kicad.sbatch); ID[pooled_maps_gate_c1_kicad]=$prev; echo "pooled_maps_gate_c1_kicad $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep gate/body_gate_c1_kicad.sbatch); ID[body_gate_c1_kicad]=$prev; echo "body_gate_c1_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/body_gate_c32_permuted.sbatch); ID[body_gate_c32_permuted]=$prev; echo "body_gate_c32_permuted $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/mapped_gate_c1_kicad.sbatch); ID[mapped_gate_c1_kicad]=$prev; echo "mapped_gate_c1_kicad $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep gate/pooled_body_gate_c1_kicad.sbatch); ID[pooled_body_gate_c1_kicad]=$prev; echo "pooled_body_gate_c1_kicad $prev" | tee -a "$OUT"
