#!/usr/bin/env python3
"""Render jobs/*.sbatch and required_files.sha256 (local). All jobs on node08 (the S2 half cache and the T1o fits live
there), account priyesh.shukla, partition u22, qos high. GPU jobs request 6 CPUs per GPU (account CPU quota)."""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402

T = X.T
HEAD = """#!/bin/bash
#SBATCH --job-name=x6-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
{gres}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={logs}/%x-%j.out
#SBATCH --error={logs}/%x-%j.err
set -euo pipefail
cd {root}
mkdir -p {logs}
flock {root}/.rebuttal-extract.lock tar -xf {bundle} -C {root}
for i in 1 2 3 4 5 6; do if flock {root}/.rebuttal-extract.lock sha256sum --quiet -c {rel}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f {root}/model_staging/rebuttal_stage_receipt.json
export X6_BUNDLE_SHA256=$(sha256sum {bundle} | cut -c1-64)
export OMP_NUM_THREADS={omp} MKL_NUM_THREADS={omp} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""
TORCHRUN = f'{X.PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/fit_x6.py'
PYRUN = f'{X.PY} {X.REL}'


def job(name, body, gpus=0, minutes=30, mem=None, cpus=None):
    cpus = cpus or (6 * gpus if gpus else 2)
    mem = mem or ('128G' if gpus >= 2 else '96G' if gpus else '15G')
    gres = f'#SBATCH --gres=gpu:{gpus}\n' if gpus else ''
    text = HEAD.format(name=name, gres=gres, cpus=cpus, mem=mem, minutes=minutes, logs=X.LOGS, root=X.NODE_ROOT,
                       bundle=X.BUNDLE, rel=X.REL, omp=2) + body.strip() + '\n'
    (PKG / 'jobs' / f'{name}.sbatch').write_text(text)


def main():
    (PKG / 'jobs').mkdir(exist_ok=True)
    # preflight
    body = '\n'.join(f'{TORCHRUN} --arm {arm} --preflight' for arm in X.ARMS)
    job('p1_fit_preflight', body, gpus=2, minutes=60)
    job('p2_analysis_preflight', f"""
{PYRUN}/audit_x6.py --stage init_maps
{PYRUN}/s3_capture.py --preflight
{PYRUN}/s3_errors.py --preflight
{PYRUN}/s1_spectra.py --preflight
""", gpus=1, minutes=60)
    job('p3_preflight_audit', f'{PYRUN}/audit_x6.py --stage preflight', minutes=30)
    job('p4_eval_preflight', '\n'.join(f'{PYRUN}/x6_eval.py --ckpt both_s42 --task {t} --preflight' for t in T.TASKS),
        gpus=1, minutes=60, mem='64G')
    # full
    for arm in X.ARMS:
        n = X.ARMS[arm]['examples']
        mins = {16384: 80, 4096: 30, 2048: 20}[n]
        job(f'f_{arm}', f'timeout --signal=TERM {(mins - 5) * 60} {TORCHRUN} --arm {arm}', gpus=2, minutes=mins)
    job('s1_spectra', f'{PYRUN}/s1_spectra.py', gpus=1, minutes=90)
    job('s3_capture', f'{PYRUN}/s3_capture.py', gpus=1, minutes=60)
    job('s3_errors', f'{PYRUN}/s3_errors.py', gpus=1, minutes=60, mem='128G')
    job('a_fits_audit', f'{PYRUN}/audit_x6.py --stage fits', minutes=30)
    for ck in X.checkpoints():
        job(f'd_{ck}', '\n'.join(f'timeout --signal=TERM 1500 {PYRUN}/x6_eval.py --ckpt {ck} --task {t}' for t in T.TASKS),
            gpus=1, minutes=105, mem='64G')
    for ck in ('both_s42', 'fused_s42'):   # T1o's seed-42 exports were relayed to node09 by T1o (sha256-verified there)
        t = (PKG / 'jobs' / f'd_{ck}.sbatch').read_text().replace('--nodelist=node08', '--nodelist=node09')
        (PKG / 'jobs' / f'd_{ck}_n09.sbatch').write_text(t.replace(f'x6-d_{ck}', f'x6-d_{ck}_n09'))
    # required files: X6 code + imported T1o code + pinned paper sources (fit group) + data
    files = [f'{X.REL}/{n}' for n in X.PACKAGE_CODE + ('audit_x6.py', 'execution_policy.json')]
    files += sorted(T.verify_pins('eval'))
    files += [f'{X.REL}/data/s3_sequences.json', f'{X.REL}/data/s3_sequences_receipt.json']
    files += [f'{T.REL}/common_t1o.py', f'{T.REL}/t1o_losses.py']
    files += sorted(T.verify_pins('fit'))
    lines = [f'{X.sha(X.ROOT / f)}  {f}' for f in files]
    (PKG / 'required_files.sha256').write_text('\n'.join(lines) + '\n')
    print(len(list((PKG / 'jobs').glob('*.sbatch'))), 'jobs;', len(lines), 'required files')


if __name__ == '__main__':
    main()
