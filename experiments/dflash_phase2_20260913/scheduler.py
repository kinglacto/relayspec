"""Emit a Slurm submission plan only. Explicit launch authorization is still required.
Two four-GPU worker allocations cap concurrency at eight, with ready jobs leased
from a filesystem queue. No actual submit operation is implemented here.
"""
import argparse,shlex
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--nodes',nargs=2,default=['node08','node09']);p.add_argument('--account',required=True);p.add_argument('--partition',required=True);p.add_argument('--minutes',type=int,default=720);a=p.parse_args()
 for node in a.nodes:
  script=f'''#!/bin/bash
#SBATCH --job-name=phase2-{node}
#SBATCH --account={a.account}
#SBATCH --partition={a.partition}
#SBATCH --qos=high
#SBATCH --nodelist={node}
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time={a.minutes}
set -euo pipefail
: "${{SPEC_DECODE_ROOT:?}}"
cd "$SPEC_DECODE_ROOT"
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
python3 experiments/dflash_phase2_20260913/worker.py --queue "${{PHASE2_SHARED_QUEUE:?}}" --gpus 4
'''
  if not all(x.replace('-','').replace('_','').replace('.','').isalnum() for x in [node,a.account,a.partition]):raise ValueError('Invalid Slurm name')
  out=R/'scripts'/f'worker_{node}.sbatch';out.write_text(script);print(out)
if __name__=='__main__':main()
