#!/usr/bin/env python3
"""Render jobs_x6b/*.sbatch and required_files_x6b.sha256 (local). Fits and analysis on node08 (data there); dev
evaluations (incl. the native drafter and the eval preflight) all on node09, so every timing in the x native ratio comes
from the same node/GPU type. node09 jobs copy the export from node08 (ssh cat, sha256 = fit export checked) as X6's
make_relay_jobs.py, and copy the evaluator's JSON results back to ~/spec_decode/rebuttal/x6b/ (cp -n, never overwrite).

  make_jobs_x6b.py                       -> preflight, fit, analysis and native/preflight eval jobs
  make_jobs_x6b.py --eval <arm>=<sha256> ... -> d_<arm>.sbatch for fits whose export sha256 is known
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402

X = B.X
T = X.T
HEAD = """#!/bin/bash
#SBATCH --job-name=x6b-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
{gres}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={logs}/%x-%j.out
#SBATCH --error={logs}/%x-%j.err
set -euo pipefail
cd {root}
mkdir -p {logs}
flock {root}/.rebuttal-extract.lock tar -xf {bundle} -C {root}
for i in 1 2 3 4 5 6; do if flock {root}/.rebuttal-extract.lock sha256sum --quiet -c {rel}/required_files_x6b.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f {root}/model_staging/rebuttal_stage_receipt.json
export X6_BUNDLE_SHA256=$(sha256sum {bundle} | cut -c1-64)
export OMP_NUM_THREADS={omp} MKL_NUM_THREADS={omp} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.used --format=csv || true
"""
TORCHRUN = f'{X.PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/fit_x6b.py'
PYRUN = f'{X.PY} {X.REL}'
HOME_OUT = B.TURING_DIR


def job(name, body, node, gpus=0, minutes=30, mem=None, cpus=None):
    cpus = cpus or (6 * gpus if gpus else 2)
    mem = mem or ('128G' if gpus >= 2 else '64G' if gpus else '15G')
    gres = f'#SBATCH --gres=gpu:{gpus}\n' if gpus else ''
    text = HEAD.format(name=name, node=node, gres=gres, cpus=cpus, mem=mem, minutes=minutes, logs=B.LOGS, root=X.NODE_ROOT,
                       bundle=B.BUNDLE, rel=X.REL, omp=2) + body.strip() + '\n'
    (PKG / 'jobs_x6b' / f'{name}.sbatch').write_text(text)


def copy_back(tree, sub):
    src = f'{X.REL}/x6b_eval/{tree}'
    return f'mkdir -p {HOME_OUT}/{sub} && cp -rn {src}/. {HOME_OUT}/{sub}/ && echo COPIED_BACK\n'


def copy_back_s(tree, sub):
    src = f'{X.REL}/x6s_eval/{tree}'
    return f'mkdir -p {HOME_OUT}/{sub} && cp -rn {src}/. {HOME_OUT}/{sub}/ && echo COPIED_BACK\n'


def evals(prefix, tasks, preflight=False):
    flag = ' --preflight' if preflight else ''
    return ''.join(f'timeout --signal=TERM 1800 {PYRUN}/x6b_eval.py {prefix} --task {t}{flag} || echo EVAL_FAILED {t}\n' for t in tasks)


def main():
    (PKG / 'jobs_x6b').mkdir(exist_ok=True)
    if '--screen' in sys.argv:   # A4: 4,096-trajectory LR screen fits (node08) + x6s evaluations (rows[0::4])
        for arm in B.SCREEN:
            job(f's_{arm}', f'timeout --signal=TERM {25 * 60} {TORCHRUN} --arm {arm}', 'node08', gpus=2, minutes=30)
        for node in ('node08', 'node09'):
            job(f'n_native_{node}', ''.join(f'timeout --signal=TERM 1800 {PYRUN}/x6s_eval.py --native --task {t} || echo EVAL_FAILED {t}\n'
                                            for t in T.TASKS) + copy_back_s('evaluations', f'x6s_evals_{node}'), node, gpus=1, minutes=90)
        return
    if '--screen-eval' in sys.argv:   # GSM8K x6s evaluation of screen fits on node09 (export relayed from node08)
        for spec in sys.argv[sys.argv.index('--screen-eval') + 1:]:
            arm, sha = spec.split('=')
            rel = B.exports()[arm] if arm in B.SCREEN else X.checkpoints()[arm]
            exp = f'{X.NODE_ROOT}/{rel}'
            relay = (f'if [ ! -f {exp} ]; then mkdir -p $(dirname {exp}); ssh -o BatchMode=yes node08 cat {exp} > {exp}.relay; '
                     f'echo "{sha}  {exp}.relay" | sha256sum -c - && mv -n {exp}.relay {exp}; fi\n'
                     f'echo "{sha}  {exp}" | sha256sum -c -\n')
            job(f'g_{arm}', relay + f'timeout --signal=TERM 1500 {PYRUN}/x6s_eval.py --ckpt {arm} --task gsm\n'
                + copy_back_s('evaluations', 'x6s_evals_node09'), 'node09', gpus=1, minutes=40)
        return
    if '--split' in sys.argv:   # A5: one x6s evaluation job per task: spec = name@node[=sha] (name = checkpoint or 'native')
        for spec in sys.argv[sys.argv.index('--split') + 1:]:
            head, _, sha = spec.partition('=')
            name, node = head.split('@')
            pre = ''
            if sha:
                import x6s_eval
                exp = f'{X.NODE_ROOT}/{x6s_eval.checkpoints()[name]}'
                if node == 'node09':
                    pre = (f'if [ ! -f {exp} ]; then mkdir -p $(dirname {exp}); ssh -o BatchMode=yes node08 cat {exp} > {exp}.relay.$SLURM_JOB_ID; '
                           f'echo "{sha}  {exp}.relay.$SLURM_JOB_ID" | sha256sum -c - && mv -n {exp}.relay.$SLURM_JOB_ID {exp}; fi\n')
                pre += f'echo "{sha}  {exp}" | sha256sum -c -\n'
            flag = '--native' if name == 'native' else f'--ckpt {name}'
            for t in T.TASKS:
                job(f'e_{name}_{node}_{t}', pre + f'timeout --signal=TERM 1800 {PYRUN}/x6s_eval.py {flag} --task {t}\n'
                    + copy_back_s('evaluations', f'x6s_evals_{node}'), node, gpus=1, minutes=45)
        return
    if '--eval' in sys.argv:
        for spec in sys.argv[sys.argv.index('--eval') + 1:]:
            arm, sha = spec.split('=')
            exp = f'{X.NODE_ROOT}/{B.exports()[arm]}'
            relay = (f'if [ ! -f {exp} ]; then mkdir -p $(dirname {exp}); ssh -o BatchMode=yes node08 cat {exp} > {exp}.relay; '
                     f'echo "{sha}  {exp}.relay" | sha256sum -c - && mv -n {exp}.relay {exp}; fi\n'
                     f'echo "{sha}  {exp}" | sha256sum -c -\n')
            job(f'd_{arm}', relay + evals(f'--ckpt {arm}', T.TASKS) + copy_back('evaluations', 'evals'), 'node09', gpus=1,
                minutes=150)
        return
    pf = ['both_lr1e-3', 'fused_lr1e-3', 'perstream_lr1e-3', 'both_lr1e-2']
    job('p1_fit_preflight', '\n'.join(f'{TORCHRUN} --arm {a} --preflight' for a in pf), 'node08', gpus=2, minutes=60)
    job('p2_eval_preflight', evals('--ckpt e6_both_ref', T.TASKS, True) + evals('--native', T.TASKS, True)
        + copy_back('preflight_eval', 'preflight_eval'), 'node09', gpus=1, minutes=90)
    for arm in B.ARMS:
        job(f'f_{arm}', f'timeout --signal=TERM {75 * 60} {TORCHRUN} --arm {arm}', 'node08', gpus=2, minutes=80)
    job('d_native', evals('--native', T.TASKS) + copy_back('evaluations', 'evals'), 'node09', gpus=1, minutes=150)
    runs = ' '.join(f"{X.NODE_ROOT}/{X.REL}/runs/{B.ARMS[a]['cell']}" for a in B.ARMS)
    job('a_dyn', f'{PYRUN}/x6b_scale.py dyn {runs}', 'node08', gpus=1, minutes=120, mem='96G')
    files = [f'{X.REL}/{n}' for n in X.PACKAGE_CODE + ('audit_x6.py', 'execution_policy.json', 'common_x6b.py', 'fit_x6b.py',
                                                       'x6b_eval.py', 'x6b_scale.py', 'execution_policy_x6b.json',
                                                       'x6s_eval.py')]
    files += sorted(set(T.verify_pins('eval')) | set(T.verify_pins('fit')))
    files += [f'{T.REL}/common_t1o.py', f'{T.REL}/t1o_losses.py']
    lines = [f'{X.sha(X.ROOT / f)}  {f}' for f in files]
    (PKG / 'required_files_x6b.sha256').write_text('\n'.join(lines) + '\n')
    print(len(list((PKG / 'jobs_x6b').glob('*.sbatch'))), 'jobs;', len(lines), 'required files')


if __name__ == '__main__':
    main()
