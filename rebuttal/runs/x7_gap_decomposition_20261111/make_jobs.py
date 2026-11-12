#!/usr/bin/env python3
"""Render jobs/*.sbatch and required_files.sha256 (local). node08, account priyesh.shukla, partition u22, qos high."""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x7 as X  # noqa: E402
sys.path.insert(0, str(X.T1O))
import common_t1o as T  # noqa: E402

HEAD = """#!/bin/bash
#SBATCH --job-name=x7-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={logs}/%x-%j.out
#SBATCH --error={logs}/%x-%j.err
set -euo pipefail
cd {root}
flock {root}/.rebuttal-extract.lock tar -xf {bundle} -C {root}
for i in 1 2 3 4 5 6; do if flock {root}/.rebuttal-extract.lock sha256sum --quiet -c {rel}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f {root}/model_staging/rebuttal_stage_receipt.json
export X7_BUNDLE_SHA256=$(sha256sum {bundle} | cut -c1-64)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.used --format=csv
"""
TORCHRUN = f'{X.PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/fit_x7.py'
PY = f'{X.PY} {X.REL}/x7_gaps.py'


def job(name, body, gpus, minutes, mem, cpus):
    text = HEAD.format(name=name, gpus=gpus, cpus=cpus, mem=mem, minutes=minutes, logs=X.LOGS, root=X.NODE_ROOT,
                       bundle=X.BUNDLE, rel=X.REL) + body.strip() + '\n'
    (PKG / 'jobs' / f'{name}.sbatch').write_text(text)


def main():
    (PKG / 'jobs').mkdir(exist_ok=True)
    job('p1_gaps_preflight', f"""
{PY} --part A --set t1 --preflight
for d in math kicad nanocoder; do {PY} --part A --set lora --domain $d --preflight; done
""", 1, 40, '64G', 8)
    job('p2_fit_preflight', f"""
for a in e5_hybrid_l0.1 e5_hybrid_l1 e10_mse25_lr1e-3; do {TORCHRUN} --arm $a --preflight; done
{PY} --part B --arms e5_hybrid_l0.1,e5_hybrid_l1,e10_mse25_lr1e-3 --preflight
""", 2, 45, '128G', 18)
    job('a_t1', f'{PY} --part A --set t1', 1, 60, '64G', 8)
    job('a_t1_auf', f'{PY} --part A --set t1 --auf', 1, 30, '64G', 8)
    job('a_lora', '\n'.join(f'{PY} --part A --set lora --domain {d}' for d in X.LORA), 1, 90, '64G', 8)
    for arm in X.B_ARMS:
        mins = 50 if arm.startswith('e10') else 110
        job(f'f_{arm}', f'timeout --signal=TERM {(mins - 5) * 60} {TORCHRUN} --arm {arm}', 2, mins, '128G', 18)
    for arms in ('e5_hybrid_l0.1,e5_hybrid_l1', 'e10_mse25_lr1e-3', 'e5_hybrid_l0.1,e5_hybrid_l1,e10_mse25_lr1e-3'):
        job(f"b_gaps_{arms.replace(',', '+')}", f'{PY} --part B --arms {arms}', 1, 90, '64G', 8)
    files = [f'{X.REL}/{n}' for n in ('x7_gaps.py', 'fit_x7.py', 'common_x7.py', 'execution_policy.json', 'data/sequences.json')]
    files += [f'{T.REL}/{n}' for n in ('common_t1o.py', 't1o_losses.py', 'fit_phase2.py')]
    files += sorted(set(T.verify_pins('fit')) | set(T.verify_pins('eval')))
    lines = [f'{X.sha(X.ROOT / f)}  {f}' for f in files]
    (PKG / 'required_files.sha256').write_text('\n'.join(lines) + '\n')
    print(len(list((PKG / 'jobs').glob('*.sbatch'))), 'jobs;', len(lines), 'required files')


if __name__ == '__main__':
    main()
