#!/bin/bash
# E4: submit the fit_preflight stage from /home/yashas.kotre/spec_decode/rebuttal/e4/jobs on the Turing login node. Launches only this stage.
# Preconditions (README 8): the previous gate passed, the stage flag is true in the bundled execution_policy.json,
# the bundle was rebuilt and uploaded after the last release. Check `squeue -u yashas.kotre` first (<= 4 GPUs in total).
# Optional: SKIP_RELAYSPEC=1 (case A1: drop A2-only RelaySpec preflights).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e4
OUT=submitted_fit_preflight.txt; : > "$OUT"
prev=""  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_sd2ft_auf_gsm8k.sbatch); echo "fitpf_sd2ft_auf_gsm8k $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_sd2ft_auf_kicad.sbatch); echo "fitpf_sd2ft_auf_kicad $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_sd2ft_auf_nanocoder.sbatch); echo "fitpf_sd2ft_auf_nanocoder $prev" | tee -a "$OUT"
if [ -z "${SKIP_RELAYSPEC:-}" ]; then dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_relayspec_auf_gsm8k.sbatch); echo "fitpf_relayspec_auf_gsm8k $prev" | tee -a "$OUT"; fi
if [ -z "${SKIP_RELAYSPEC:-}" ]; then dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_relayspec_auf_kicad.sbatch); echo "fitpf_relayspec_auf_kicad $prev" | tee -a "$OUT"; fi
if [ -z "${SKIP_RELAYSPEC:-}" ]; then dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_relayspec_auf_nanocoder.sbatch); echo "fitpf_relayspec_auf_nanocoder $prev" | tee -a "$OUT"; fi
prev=""  # lane 1
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_omnidraft_auf_gsm8k.sbatch); echo "fitpf_omnidraft_auf_gsm8k $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_omnidraft_auf_nanocoder.sbatch); echo "fitpf_omnidraft_auf_nanocoder $prev" | tee -a "$OUT"
prev=""  # lane 2
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep fit_preflight/fitpf_omnidraft_auf_kicad.sbatch); echo "fitpf_omnidraft_auf_kicad $prev" | tee -a "$OUT"
