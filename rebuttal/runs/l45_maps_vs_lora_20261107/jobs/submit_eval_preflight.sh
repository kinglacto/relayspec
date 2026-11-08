#!/bin/bash
# Submit stage eval_preflight (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. the last L1 job,
# so that L1 + L4/L5 never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l45
OUT=submitted_eval_preflight.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_preflight/evpf_kicad_kicad_mapped.sbatch); ID[evpf_kicad_kicad_mapped]=$prev; echo "evpf_kicad_kicad_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nanocoder_kicad_mapped.sbatch); ID[evpf_nanocoder_kicad_mapped]=$prev; echo "evpf_nanocoder_kicad_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_math_math_mapped.sbatch); ID[evpf_math_math_mapped]=$prev; echo "evpf_math_math_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nanocoder_math_mapped.sbatch); ID[evpf_nanocoder_math_mapped]=$prev; echo "evpf_nanocoder_math_mapped $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_preflight/evpf_kicad_kicad_native.sbatch); ID[evpf_kicad_kicad_native]=$prev; echo "evpf_kicad_kicad_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nanocoder_kicad_native.sbatch); ID[evpf_nanocoder_kicad_native]=$prev; echo "evpf_nanocoder_kicad_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_math_math_native.sbatch); ID[evpf_math_math_native]=$prev; echo "evpf_math_math_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nanocoder_math_native.sbatch); ID[evpf_nanocoder_math_native]=$prev; echo "evpf_nanocoder_math_native $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_preflight/evpf_math_kicad_mapped.sbatch); ID[evpf_math_kicad_mapped]=$prev; echo "evpf_math_kicad_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_kicad_math_mapped.sbatch); ID[evpf_kicad_math_mapped]=$prev; echo "evpf_kicad_math_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_kicad_nanocoder_mapped.sbatch); ID[evpf_kicad_nanocoder_mapped]=$prev; echo "evpf_kicad_nanocoder_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_math_nanocoder_mapped.sbatch); ID[evpf_math_nanocoder_mapped]=$prev; echo "evpf_math_nanocoder_mapped $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nanocoder_nanocoder_mapped.sbatch); ID[evpf_nanocoder_nanocoder_mapped]=$prev; echo "evpf_nanocoder_nanocoder_mapped $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep eval_preflight/evpf_math_kicad_native.sbatch); ID[evpf_math_kicad_native]=$prev; echo "evpf_math_kicad_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_kicad_math_native.sbatch); ID[evpf_kicad_math_native]=$prev; echo "evpf_kicad_math_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_kicad_nanocoder_native.sbatch); ID[evpf_kicad_nanocoder_native]=$prev; echo "evpf_kicad_nanocoder_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_math_nanocoder_native.sbatch); ID[evpf_math_nanocoder_native]=$prev; echo "evpf_math_nanocoder_native $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep eval_preflight/evpf_nanocoder_nanocoder_native.sbatch); ID[evpf_nanocoder_nanocoder_native]=$prev; echo "evpf_nanocoder_nanocoder_native $prev" | tee -a "$OUT"
