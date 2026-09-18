"""Write launch scripts, never submit. Allocation/budget approval remains external."""
import argparse,json,shlex
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--node',choices=['node08','node09'],default='node09');p.add_argument('--account',required=True);p.add_argument('--minutes',type=int,default=120);a=p.parse_args()
x=next(t for t in json.loads((R/'setup/launch_plan.json').read_text())['tasks'] if t['id']==a.task)
assert x['platform']=='l40s','A100/Spark allocation settings await access details'
assert not x['unresolved'],x['unresolved']
for phase in ['gate','full']:
 p=R/'setup/slurm'/f'{a.task}_{phase}.sh';p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(f'''#!/usr/bin/env bash
#SBATCH --account={a.account}
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={a.node}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time={a.minutes}
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_ready_20260913/run_task.py {shlex.quote(a.task)} --phase {phase} --execute
''');print(p)
print('Scripts only. Reserve GPU-hours and enforce total8-GPU cap before later submission; full script requires audited gate evidence.')
