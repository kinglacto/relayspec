#!/bin/bash
# E4: submit the retime stage from /home/yashas.kotre/spec_decode/rebuttal/e4/jobs on the Turing login node. Launches only this stage.
# Preconditions (README 8): the previous gate passed, the stage flag is true in the bundled execution_policy.json,
# the bundle was rebuilt and uploaded after the last release. Check `squeue -u yashas.kotre` first (<= 4 GPUs in total).
# Optional: SKIP_RELAYSPEC=1 (case A1: drop A2-only RelaySpec preflights).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e4
OUT=submitted_retime.txt; : > "$OUT"
prev=""  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_kicad_s42.sbatch); echo "retime_sd2ft_kl_kicad_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_nanocoder_s44.sbatch); echo "retime_sd2ft_kl_nanocoder_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_gsm8k_s44.sbatch); echo "retime_sd2ft_kl_gsm8k_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_gsm8k_s44.sbatch); echo "retime_omnidraft_rkl_gsm8k_s44 $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_kicad_s42.sbatch); echo "retime_omnidraft_rkl_kicad_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_nanocoder_s43.sbatch); echo "retime_sd2ft_kl_nanocoder_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_gsm8k_s43.sbatch); echo "retime_sd2ft_kl_gsm8k_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_gsm8k_s43.sbatch); echo "retime_omnidraft_rkl_gsm8k_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_kicad_s44.sbatch); echo "retime_omnidraft_rkl_kicad_s44 $prev" | tee -a "$OUT"
prev=""  # lane 2
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_nanocoder_s42.sbatch); echo "retime_sd2ft_kl_nanocoder_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_gsm8k_s42.sbatch); echo "retime_omnidraft_rkl_gsm8k_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_kicad_s43.sbatch); echo "retime_omnidraft_rkl_kicad_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_nanocoder_s43.sbatch); echo "retime_omnidraft_rkl_nanocoder_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_kicad_s44.sbatch); echo "retime_sd2ft_kl_kicad_s44 $prev" | tee -a "$OUT"
prev=""  # lane 3
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_gsm8k_s42.sbatch); echo "retime_sd2ft_kl_gsm8k_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_nanocoder_s42.sbatch); echo "retime_omnidraft_rkl_nanocoder_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_sd2ft_kl_kicad_s43.sbatch); echo "retime_sd2ft_kl_kicad_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep retime/retime_omnidraft_rkl_nanocoder_s44.sbatch); echo "retime_omnidraft_rkl_nanocoder_s44 $prev" | tee -a "$OUT"
