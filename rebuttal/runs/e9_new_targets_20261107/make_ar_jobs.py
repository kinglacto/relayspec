#!/usr/bin/env python3
"""E9 Amendment A3: render the AR overlay tar and the Slurm scripts of one AR stage (launches nothing; never
overwrites: refuses if any output already exists).

  python3 make_ar_jobs.py --stage ar_preflight --out <dir>   overlay (wrapper + policy) + prep job + 2 bounded preflights
  python3 make_ar_jobs.py --stage ar --out <dir>             overlay (+ the 6 audited AR releases) + prep job + 48 shards

Outputs: <dir>/e9_ar_overlay_<stage>.tar (copied to ~/spec_decode/rebuttal/e9_ar/ on Turing) and, in this package,
jobs/<stage>/*.sbatch, jobs/submit_<stage>.sh, jobs/schedule_<stage>.json.
The prep job (CPU, node09) SHA-256-checks the unchanged e9_code_bundle.tar and the overlay, extracts both under the
package's extraction lock and checks the overlay members on the node. Evaluation jobs extract nothing: they re-check
the overlay members' SHA-256 on the node and the two staging receipts, then run e9_ar_eval.py.
"""
import argparse
import copy
import hashlib
import io
import json
import shlex
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import PKG_REL, DOMAINS, NATIVE_PASSES, NODE_ROOT, digest, read, sha  # noqa: E402

NODE = 'node09'                      # node of every E9 test record (Amendment A1; jobs 60329-60350)
WORKERS = 8                          # 16-prompt shards
LANES = 4                            # node09 has 4 L40S
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar'
BUNDLE_SHA = '15d06a4929dc6a38348d39906f7227990091dd9f19fe249bbb6357765f07a589'
REMOTE = '/home/yashas.kotre/spec_decode/rebuttal/e9_ar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs'
PY = '/home/yashas.kotre/.venv/bin/python'
P = PKG_REL
EST = {'nacha': (15, 40), 'medical': (5, 20)}      # (estimate, limit) minutes per 16-prompt shard
PF = (4, 20)


def ar_contract(d, p):
    c = copy.deepcopy(read(HERE / 'validation/eval_templates.json')[f'{d}/native'])
    c['method'] = 'ar'; c['timing_pass'] = p; c['code']['e9/e9_ar_eval.py'] = sha(HERE / 'e9_ar_eval.py')
    return c


def overlay_members(stage):
    m = [f'{P}/e9_ar_eval.py', f'{P}/execution_policy.json']
    if stage == 'ar':
        for d in DOMAINS:
            for p in NATIVE_PASSES:
                k = digest(ar_contract(d, p))
                f = HERE / 'validation' / f'eval_{k}_release.json'
                assert f.exists(), f'missing AR release {f.name} (run audit_ar.py --stage preflight first)'
                m.append(f'{P}/validation/{f.name}')
    return m


def build_overlay(stage, out):
    tar = out / f'e9_ar_overlay_{stage}.tar'
    assert not tar.exists(), tar
    root = HERE.parents[2]
    members = overlay_members(stage)
    with tarfile.open(tar, 'w', format=tarfile.PAX_FORMAT) as t:
        for m in members:
            t.add(root / m, arcname=m)
    return tar, {m: sha(root / m) for m in members}


def header(name, minutes, gpus, cpus, mem):
    h = ['#!/bin/bash', f'#SBATCH --job-name=e9ar-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
         '#SBATCH --qos=high', f'#SBATCH --nodelist={NODE}']
    if gpus:
        h.append(f'#SBATCH --gres=gpu:{gpus}')
    h += [f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}', f'#SBATCH --time={minutes}',
          f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err', 'set -euo pipefail', f'cd {NODE_ROOT}']
    return h


def check_lines(sums):
    body = '\n'.join(f'{v}  {k}' for k, v in sums.items())
    return [f"sha256sum --strict -c - <<'SUMS'", body, 'SUMS']


def prep(stage, tar_name, tar_sha, sums):
    lines = header(f'prep_{stage}', 15, 0, 2, '8G')
    ov = f'{REMOTE}/{tar_name}'
    lines += [f'echo "{BUNDLE_SHA}  {BUNDLE}" | sha256sum --strict -c -', f'echo "{tar_sha}  {ov}" | sha256sum --strict -c -',
              f"flock {NODE_ROOT}/.rebuttal-extract.lock sh -c 'tar -xf {BUNDLE} -C {NODE_ROOT} && tar -xf {ov} -C {NODE_ROOT}'",
              f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json', f'test -f {NODE_ROOT}/model_staging/e9_stage_receipt.json']
    lines += check_lines(sums)
    lines += ['export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1',
              f'cd {NODE_ROOT}/{P} && {PY} -c "import pinned; print(len(pinned.verify(\'eval\')), \'pinned files verified\')"',
              'echo E9_AR_PREP_OK']
    return '\n'.join(lines) + '\n'


def ev(name, args, minutes, sums):
    lines = header(name, minutes, 1, 8, '64G')
    lines += [f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json', f'test -f {NODE_ROOT}/model_staging/e9_stage_receipt.json']
    lines += check_lines(sums)
    lines.append('export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1')
    lines.append(f'exec timeout --signal=TERM {minutes * 60 - 60} {shlex.join([PY, f"{P}/e9_ar_eval.py"] + args)}')
    return '\n'.join(lines) + '\n'


def jobs_of(stage):
    out = []
    if stage == 'ar_preflight':
        for d in DOMAINS:
            out.append(dict(name=f'arpf_{d}', args=['--domain', d, '--method', 'ar', '--temperature', '0', '--timing-pass', '0', '--preflight'],
                            est=PF[0], limit=PF[1]))
    else:
        for d in DOMAINS:
            for p in NATIVE_PASSES:
                for w in range(WORKERS):
                    out.append(dict(name=f'ar_{d}_p{p}_w{w}', args=['--domain', d, '--method', 'ar', '--temperature', '0', '--timing-pass', str(p),
                                                                    '--worker', str(w), '--workers', str(WORKERS)], est=EST[d][0], limit=EST[d][1]))
    return out


def lanes_of(jobs):
    # longest first, greedy least-loaded lane (NACHA shards first in every lane, then medical)
    lanes, load = [[] for _ in range(LANES)], [0] * LANES
    for j in sorted(jobs, key=lambda x: (-x['est'], x['name'])):
        i = load.index(min(load)); lanes[i].append(j['name']); load[i] += j['est']
    return [x for x in lanes if x], max(load)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['ar_preflight', 'ar'], required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jdir = HERE / 'jobs' / a.stage; sub = HERE / 'jobs' / f'submit_{a.stage}.sh'; sch = HERE / 'jobs' / f'schedule_{a.stage}.json'
    for f in (jdir, sub, sch):
        assert not f.exists(), f'refusing to overwrite {f}'
    tar, sums = build_overlay(a.stage, out)
    tar_sha = sha(tar)
    jobs = jobs_of(a.stage)
    jdir.mkdir(parents=True)
    (jdir / f'prep_{a.stage}.sbatch').write_text(prep(a.stage, tar.name, tar_sha, sums))
    for j in jobs:
        (jdir / f"{j['name']}.sbatch").write_text(ev(j['name'], j['args'], j['limit'], sums))
    lanes, wall = lanes_of(jobs)
    s = ['#!/bin/bash', f'# Submit E9 A3 stage {a.stage} (Turing login node, from {REMOTE}/jobs). Copy the overlay to {REMOTE}/{tar.name} first.',
         'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{a.stage}.txt; test ! -e "$OUT"; : > "$OUT"',
         f'prep=$(sbatch --parsable {a.stage}/prep_{a.stage}.sbatch); echo "prep_{a.stage} $prep" | tee -a "$OUT"']
    for i, lane in enumerate(lanes):
        s.append(f'prev=""  # lane {i}')
        for k, name in enumerate(lane):
            dep = '--dependency=afterok:$prep' if k == 0 else '--dependency=afterany:$prev'
            s.append(f'prev=$(sbatch --parsable {dep} {a.stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    sub.write_text('\n'.join(s) + '\n'); sub.chmod(0o755)
    keys = {f'{d}/p{p}': digest(ar_contract(d, p)) for d in DOMAINS for p in NATIVE_PASSES}
    sch.write_text(json.dumps(dict(stage=a.stage, node=NODE, lanes=lanes, workers=WORKERS if a.stage == 'ar' else 1, jobs=len(jobs),
                                   estimated_gpu_hours=round(sum(j['est'] for j in jobs) / 60, 2),
                                   time_limit_envelope_gpu_hours=round(sum(j['limit'] for j in jobs) / 60, 2), estimated_wall_minutes=wall,
                                   overlay=dict(file=tar.name, sha256=tar_sha, members=sums), bundle=dict(path=BUNDLE, sha256=BUNDLE_SHA),
                                   expected_ar_keys=keys,
                                   commands={j['name']: j['args'] for j in jobs}), indent=1) + '\n')
    print(tar, tar_sha, len(jobs), 'jobs', f'wall ~{wall} min')


if __name__ == '__main__':
    main()
