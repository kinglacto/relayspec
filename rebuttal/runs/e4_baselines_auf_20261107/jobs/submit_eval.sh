#!/bin/bash
# E4: submit the eval stage from /home/yashas.kotre/spec_decode/rebuttal/e4/jobs on the Turing login node. Launches only this stage.
# Preconditions (README 8): the previous gate passed, the stage flag is true in the bundled execution_policy.json,
# the bundle was rebuilt and uploaded after the last release. Check `squeue -u yashas.kotre` first (<= 4 GPUs in total).
# Optional: SKIP_RELAYSPEC=1 (case A1: drop A2-only RelaySpec preflights).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e4
OUT=submitted_eval.txt; : > "$OUT"
prev=""  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_kicad_p0.sbatch); echo "eval_unadapted_kicad_p0 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_kicad_s43.sbatch); echo "eval_relayspec_auf_kicad_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_nanocoder_s43.sbatch); echo "eval_sd2ft_auf_nanocoder_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_gsm8k_s43.sbatch); echo "eval_sd2ft_auf_gsm8k_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_nanocoder_s43.sbatch); echo "eval_omnidraft_auf_nanocoder_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_gsm8k_s43.sbatch); echo "eval_relayspec_auf_gsm8k_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_gsm8k_s43.sbatch); echo "eval_omnidraft_auf_gsm8k_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_kicad_s44.sbatch); echo "eval_relayspec_auf_kicad_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_nanocoder_s44.sbatch); echo "eval_sd2ft_auf_nanocoder_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_gsm8k_s44.sbatch); echo "eval_sd2ft_auf_gsm8k_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_gsm8k_p2.sbatch); echo "eval_unadapted_gsm8k_p2 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_nanocoder_s44.sbatch); echo "eval_relayspec_auf_nanocoder_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_gsm8k_s44.sbatch); echo "eval_omnidraft_auf_gsm8k_s44 $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_kicad_s42.sbatch); echo "eval_sd2ft_auf_kicad_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_kicad_s43.sbatch); echo "eval_omnidraft_auf_kicad_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_nanocoder_p1.sbatch); echo "eval_unadapted_nanocoder_p1 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_gsm8k_p1.sbatch); echo "eval_unadapted_gsm8k_p1 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_nanocoder_s43.sbatch); echo "eval_relayspec_auf_nanocoder_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_kicad_p2.sbatch); echo "eval_unadapted_kicad_p2 $prev" | tee -a "$OUT"
prev=""  # lane 2
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_kicad_s42.sbatch); echo "eval_omnidraft_auf_kicad_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_nanocoder_p0.sbatch); echo "eval_unadapted_nanocoder_p0 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_nanocoder_s42.sbatch); echo "eval_omnidraft_auf_nanocoder_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_gsm8k_s42.sbatch); echo "eval_relayspec_auf_gsm8k_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_kicad_p1.sbatch); echo "eval_unadapted_kicad_p1 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_kicad_s44.sbatch); echo "eval_omnidraft_auf_kicad_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_nanocoder_p2.sbatch); echo "eval_unadapted_nanocoder_p2 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_nanocoder_s44.sbatch); echo "eval_omnidraft_auf_nanocoder_s44 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_gsm8k_s44.sbatch); echo "eval_relayspec_auf_gsm8k_s44 $prev" | tee -a "$OUT"
prev=""  # lane 3
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_kicad_s42.sbatch); echo "eval_relayspec_auf_kicad_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_nanocoder_s42.sbatch); echo "eval_sd2ft_auf_nanocoder_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_gsm8k_s42.sbatch); echo "eval_sd2ft_auf_gsm8k_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_unadapted_gsm8k_p0.sbatch); echo "eval_unadapted_gsm8k_p0 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_relayspec_auf_nanocoder_s42.sbatch); echo "eval_relayspec_auf_nanocoder_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_omnidraft_auf_gsm8k_s42.sbatch); echo "eval_omnidraft_auf_gsm8k_s42 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_kicad_s43.sbatch); echo "eval_sd2ft_auf_kicad_s43 $prev" | tee -a "$OUT"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep eval/eval_sd2ft_auf_kicad_s44.sbatch); echo "eval_sd2ft_auf_kicad_s44 $prev" | tee -a "$OUT"
