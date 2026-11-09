#!/bin/bash
# Table 5 re-evaluation with the corrected stop rule (eval_v2.py). 1 GPU + 8 CPUs per eval on node07.
set -euo pipefail
cd ~/sd2_baseline
declare -A OMNI_FIT=( [kicad_42]=38213 [kicad_43]=38214 [kicad_44]=38215 )
job() {  # name, dependency, args
  cat > logs_v2/job_$1.sh <<JOB
#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=01:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_v2/$1.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 5100 python3 eval_v2.py $3
JOB
  if [ -n "$2" ]; then sbatch --parsable --dependency=afterok:$2 logs_v2/job_$1.sh; else sbatch --parsable logs_v2/job_$1.sh; fi
}
for d in nanocoder gsm8k kicad; do
  for s in 42 43 44; do
    ref=$(job unadapted_${d}_s${s} "" "--method unadapted --domain $d --seed $s")
    echo "unadapted $d s$s $ref" >> logs_v2/jobs.txt
    for m in relayspec sd2_auf sd2_kl sd2_full omnidraft; do
      dep=$ref
      if [ $m = omnidraft ] && [ -n "${OMNI_FIT[${d}_${s}]:-}" ]; then dep="$ref:${OMNI_FIT[${d}_${s}]}"; fi
      j=$(job ${m}_${d}_s${s} "$dep" "--method $m --domain $d --seed $s --draft-latency 200")
      echo "$m $d s$s $j (after $dep)" >> logs_v2/jobs.txt
    done
  done
done
