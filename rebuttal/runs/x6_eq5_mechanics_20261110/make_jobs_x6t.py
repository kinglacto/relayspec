#!/usr/bin/env python3
"""A6 same-session re-timing jobs (local): one x6t_eval.py job per task, rendered with make_jobs_x6b's header.
  make_jobs_x6t.py name@node[=sha] ...   (name = x6t checkpoint or 'native') -> jobs_x6b/t_<name>_<node>_<task>.sbatch
node09 jobs relay a missing export from node08 (sha256 checked, own temp name); every mapped job checks the export sha256.
Copy-back goes to ~/spec_decode/rebuttal/x6b/x6t_evals_<node>/ (cp -n); the authoritative complete records are read from
the node's /tmp x6t_eval/evaluations (A6: the cp -rn copy-back can capture other jobs' partial records)."""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import make_jobs_x6b as M  # noqa: E402
import x6t_eval  # noqa: E402

X, T = M.X, M.T
for spec in sys.argv[1:]:
    head, _, sha = spec.partition('=')
    name, node = head.split('@')
    pre = ''
    if name != 'native':
        exp = f'{X.NODE_ROOT}/{x6t_eval.checkpoints()[name]}'
        if node == 'node09':
            pre = (f'if [ ! -f {exp} ]; then mkdir -p $(dirname {exp}); ssh -o BatchMode=yes node08 cat {exp} > {exp}.relay.$SLURM_JOB_ID; '
                   f'echo "{sha}  {exp}.relay.$SLURM_JOB_ID" | sha256sum -c - && mv -n {exp}.relay.$SLURM_JOB_ID {exp}; fi\n')
        pre += f'echo "{sha}  {exp}" | sha256sum -c -\n'
    flag = '--native' if name == 'native' else f'--ckpt {name}'
    for t in T.TASKS:
        cb = f'mkdir -p {M.HOME_OUT}/x6t_evals_{node} && cp -rn {X.REL}/x6t_eval/evaluations/. {M.HOME_OUT}/x6t_evals_{node}/ && echo COPIED_BACK\n'
        M.job(f't_{name}_{node}_{t}', pre + f'timeout --signal=TERM 1800 {M.PYRUN}/x6t_eval.py {flag} --task {t}\n' + cb,
              node, gpus=1, minutes=45)
        print(f't_{name}_{node}_{t}')
