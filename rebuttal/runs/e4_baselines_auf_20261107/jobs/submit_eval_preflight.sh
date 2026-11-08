#!/bin/bash
# E4: submit the eval_preflight stage from /home/yashas.kotre/spec_decode/rebuttal/e4/jobs on the Turing login node. Launches only this stage.
# Preconditions (README 8): the previous gate passed, the stage flag is true in the bundled execution_policy.json,
# the bundle was rebuilt and uploaded after the last release. Check `squeue -u yashas.kotre` first (<= 4 GPUs in total).
# Optional: SKIP_RELAYSPEC=1 (case A1: drop A2-only RelaySpec preflights).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e4
OUT=submitted_eval_preflight.txt; : > "$OUT"
prev=""  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_omnidraft_auf_gsm8k.sbatch); echo "evalpf_omnidraft_auf_gsm8k $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_relayspec_auf_kicad.sbatch); echo "evalpf_relayspec_auf_kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_sd2ft_auf_nanocoder.sbatch); echo "evalpf_sd2ft_auf_nanocoder $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_omnidraft_auf_kicad.sbatch); echo "evalpf_omnidraft_auf_kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_relayspec_auf_nanocoder.sbatch); echo "evalpf_relayspec_auf_nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_unadapted_gsm8k.sbatch); echo "evalpf_unadapted_gsm8k $prev" | tee -a "$OUT"
prev=""  # lane 2
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_omnidraft_auf_nanocoder.sbatch); echo "evalpf_omnidraft_auf_nanocoder $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_sd2ft_auf_gsm8k.sbatch); echo "evalpf_sd2ft_auf_gsm8k $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_unadapted_kicad.sbatch); echo "evalpf_unadapted_kicad $prev" | tee -a "$OUT"
prev=""  # lane 3
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_relayspec_auf_gsm8k.sbatch); echo "evalpf_relayspec_auf_gsm8k $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_sd2ft_auf_kicad.sbatch); echo "evalpf_sd2ft_auf_kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval_preflight/evalpf_unadapted_nanocoder.sbatch); echo "evalpf_unadapted_nanocoder $prev" | tee -a "$OUT"
