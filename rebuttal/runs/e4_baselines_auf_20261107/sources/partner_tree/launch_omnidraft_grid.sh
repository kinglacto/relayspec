#!/bin/bash
# OmniDraft baseline grid: 9 fits (3 tasks x seeds 42/43/44, 2 GPUs each) on node07,
# each followed by its single-GPU eval (afterok). Usage: launch_eda_grid.sh <lr>
set -euo pipefail
LR=$1
cd ~/sd2_baseline
mkdir -p logs_omnidraft
port=29960
for domain in gsm8k nanocoder kicad; do
  for seed in 42 43 44; do
    port=$((port + 1))
    cat > logs_omnidraft/job_fit_${domain}_s${seed}.sh <<JOB
#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:2 -c 4 --mem=48G --time=01:00:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/fit_${domain}_s${seed}.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 3300 torchrun --nproc_per_node=2 --master_port=${port} train_omnidraft.py --domain ${domain} --seed ${seed} --lr ${LR}
JOB
    cat > logs_omnidraft/job_eval_${domain}_s${seed}.sh <<JOB
#!/bin/bash
#SBATCH -p u22 -A priyesh.shukla --qos=high -w node07 --gres=gpu:1 -c 8 --mem=32G --time=01:30:00
#SBATCH -o /home/mukund.hebbar/sd2_baseline/logs_omnidraft/eval_${domain}_s${seed}.log
cd ~/sd2_baseline && export HF_HOME=/tmp/mukund.hebbar/hf_home && source .venv/bin/activate
PYTHONPATH=SpecForge:. timeout 5100 python3 eval_omnidraft.py --domain ${domain} --seed ${seed} --draft-latency 200 --skip-ar
JOB
    fit=$(sbatch --parsable logs_omnidraft/job_fit_${domain}_s${seed}.sh)
    ev=$(sbatch --parsable --dependency=afterok:${fit} logs_omnidraft/job_eval_${domain}_s${seed}.sh)
    echo "${domain} s${seed}: fit ${fit} eval ${ev}" | tee -a logs_omnidraft/grid_jobs.txt
  done
done
