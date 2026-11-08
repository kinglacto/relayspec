#!/usr/bin/env python3
"""The single node entry point of E4 (capture / fit / evaluation). It runs the partner's UNCHANGED Table 6 code with the argv
that bind_check.py approved, and records everything needed for the audit and the contract diff.

  e4_run.py --stage {capture,fit,eval} --arm <arm> --task <task> --key <seed | pass | all> [--preflight] [--timeout-s N]

Order of checks: policy flag + Slurm allocation -> approved bind_check release for the current binding -> node stage receipt ->
stage releases (full runs need the approved preflight release; evaluations of E4 checkpoints need the approved fit release) ->
partner pins re-hashed on the node, staged model files unchanged since staging -> fresh run directory. Then: run_contract.json,
<run>/rebind.json, the partner command(s) (stdout/stderr logged), e4_receipt.json, and a normalized e4_fit.json /
e4_result.json / e4_capture.json for the audit and aggregate.

Amendment 2 (2026-11-07): every partner command runs through e4_partner_exec.py with the per-run path rebinding (all
partner locations -> this run's folder, the staged copy (read-only) or the E4 capture/fit folders; nothing under
/tmp/mukund.hebbar or /home/mukund.hebbar). A capture cell is a list of commands. The staged partner tree is snapshotted
(paths, sizes, mtimes) before and after the run and its pins are re-hashed after the run: any change fails the run.
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binding_lib as bl  # noqa: E402
from common_e4 import (NEW_ARMS, NODE_MODELS, NODE_PARTNER, NODE_PKG, NODE_RUNS, OPTIONAL_O1, PKG, SEEDS, guard, read,  # noqa: E402
                       require_release, run_dir, verify_pins, write)

CAPTURE_MANIFEST = r'''
import json, sys, torch
from pathlib import Path
run = Path(sys.argv[1]); out = {}
for cache in ("sd2_features", "sd2_target_hidden"):
    for d in sorted(p for p in (run / cache).glob("*") if p.is_dir()):
        for split in ("train", "eval"):
            files = sorted(d.glob(f"{split}_shard*.pt"))
            if not files:
                continue
            gids, dims, dtypes = [], set(), set()
            for f in files:
                s = torch.load(f, weights_only=True, mmap=True)
                gids += [r["group_id"] for r in s["rows"]]
                for x, r in zip(s["features"], s["rows"]):
                    dims.add(int(x.shape[-1])); dtypes.add(str(x.dtype))
                    assert x.shape[0] == len(r["full_ids"]), (f.name, x.shape, len(r["full_ids"]))
            out[f"{cache}/{d.name}/{split}"] = dict(files=[f.name for f in files], rows=len(gids), group_ids=gids,
                                                     dims=sorted(dims), dtypes=sorted(dtypes),
                                                     bytes=sum(f.stat().st_size for f in files))
print(json.dumps(out))
'''


def flag(stage, arm, preflight):
    if stage == 'capture':
        return 'capture_preflight_authorized' if preflight else 'capture_authorized'
    if stage == 'fit':
        if preflight:
            return 'fit_preflight_authorized'
        return 'relayspec_refit_authorized' if arm == 'relayspec_auf' else 'fit_authorized'
    if arm in OPTIONAL_O1:
        return 'retime_own_loss_authorized'
    return 'eval_preflight_authorized' if preflight else 'eval_authorized'


def key_path(obj, path):
    """'a.b[0].c' -> obj['a']['b'][0]['c'] (None if absent)."""
    cur = obj
    for part in path.replace(']', '').split('.'):
        for j, seg in enumerate(part.split('[')):
            if cur is None:
                return None
            if j == 0 and seg != '':
                cur = cur.get(seg) if isinstance(cur, dict) else None
            elif j > 0:
                cur = cur[int(seg)] if isinstance(cur, list) and int(seg) < len(cur) else None
    return cur


def apply_overrides(argv, overrides):
    argv = list(argv)
    for k, v in overrides.items():
        if k in argv:
            argv[argv.index(k) + 1] = str(v)
        else:
            argv += [k, str(v)]
    return argv


def mapping_for(stage, arm, task, key, preflight):
    """Placeholders of one run. {FIT}: the E4 fit folder an evaluation reads its checkpoint from (fit_pf for preflights);
    {FEATURES}: the E4 capture folder of the task (fits always read the full capture); {MODELS}: node model staging."""
    seed = int(key) if stage in ('fit', 'eval') and arm != 'unadapted' else None
    pass_ = int(key) if arm == 'unadapted' else None
    rd = run_dir(stage, arm, task, seed, pass_, preflight)
    eff = seed if seed is not None else (SEEDS[pass_] if pass_ is not None else '')
    fit_stage = 'fit_pf' if (preflight and stage == 'eval') else 'fit'
    return rd, {'{PARTNER}': NODE_PARTNER, '{RUN}': rd, '{PKG}': NODE_PKG, '{NODE_RUNS}': NODE_RUNS, '{MODELS}': NODE_MODELS,
                '{FIT}': f'{NODE_RUNS}/{fit_stage}/{arm}/{task}/s{eff}', '{FEATURES}': f'{NODE_RUNS}/capture/capture/{task}',
                '{TASK}': task, '{SEED}': str(eff), '{ARM}': arm}


def plan_run(b, stage, arm, task, key, preflight):
    """Pure function: the exact commands, rebinding spec and folders of one run (audit_runs.py recomputes it)."""
    c = b['cells']['capture'][task][str(key)] if stage == 'capture' else bl.cell(b, stage, arm, task, key)
    rd, m = mapping_for(stage, arm, task, key, preflight)
    if stage == 'capture':
        argvs = [list(x) for x in (c['preflight_commands'] if preflight else c['commands'])]
    else:
        argv = list(c['argv'])
        if preflight:
            argv = apply_overrides(argv, b['preflight_overrides'].get(stage, {}))
            if stage == 'eval':   # bounded evaluation of the bounded fit's checkpoint
                argv = [str(x).replace('{NODE_RUNS}/fit/', '{NODE_RUNS}/fit_pf/') for x in argv]
        argvs = [argv]
    argvs = [bl.resolve(a, m) for a in argvs]
    rules = {f: [dict(r, new=bl.resolve([r['new']], m)[0]) for r in rs]
             for f, rs in sorted(bl.merged_rules(b, stage, 'capture' if stage == 'capture' else arm).items())}
    sw = b['loss_switch'].get(arm, {}) if stage == 'fit' else {}
    loss = (dict(file=sw['trainer_file'], target=sw['target'], module=sw['replacement_module'], name=sw['replacement_name'])
            if sw.get('mode') == 'substitution' else None)
    spec = dict(partner=NODE_PARTNER, rules=rules, loss=loss)
    spec_path = f'{rd}/rebind.json'
    cmds = [[b['python']] + c.get('launcher', []) + [f'{NODE_PKG}/e4_partner_exec.py', '--spec', spec_path, '--'] + a for a in argvs]
    return dict(rd=rd, commands=cmds, spec=spec, spec_path=spec_path, cell=c, mapping=m)


def tree_snapshot(root):
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            st = p.lstat()
            snap[str(p.relative_to(root))] = [st.st_size, st.st_mtime_ns]
    return snap


def check_models(b, receipt):
    """Model files were fully hashed by e4_stage.py; here: same size and mtime as recorded there."""
    bad = {}
    for path in b.get('model_pins', {}):
        rec = receipt.get('model_files', {}).get(path)
        p = Path(path)
        st = p.stat() if p.is_file() else None
        if not rec or not st or [st.st_size, st.st_mtime_ns] != rec:
            bad[path] = rec
    return bad


def per_arm(b, stage, arm):
    return b['result_schema']['per_arm'].get('capture' if stage == 'capture' else arm, {})


def versions(py):
    code = ('import json,importlib\nout={}\nfor m in ("torch","transformers","peft","vllm","accelerate"):\n'
            '    try: out[m]=importlib.import_module(m).__version__\n    except Exception as e: out[m]=None\nprint(json.dumps(out))')
    r = subprocess.run([py, '-c', code], capture_output=True, text=True, timeout=600)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return dict(error=r.stderr[-500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=bl.STAGES, required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--task', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--timeout-s', type=int, default=3600)
    a = ap.parse_args()
    guard(flag(a.stage, a.arm, a.preflight))
    bpath = PKG / 'binding/partner_binding.json'
    rel = require_release('bind_check.json')
    b = bl.load_binding(bpath)
    if rel['binding_sha256'] != bl.binding_sha(bpath):
        raise RuntimeError('binding changed after the approved bind_check')
    stage_receipt = read(Path(NODE_PKG) / 'validation/stage_receipt.json')
    if not stage_receipt.get('passed') or stage_receipt.get('binding_sha256') != rel['binding_sha256']:
        raise RuntimeError('node stage receipt missing, failed or for another binding (run e4_stage.py)')
    if not a.preflight:
        require_release(f'{a.stage}_preflight_release.json')
    if a.stage == 'fit' and b['case'] == 'A2':
        require_release('capture_release.json')     # A2: every fit reads the audited recapture
    if a.stage == 'eval' and (a.arm in NEW_ARMS or (a.arm == 'relayspec_auf' and b['case'] == 'A2')) and not a.preflight:
        require_release('fit_release.json' if a.arm in NEW_ARMS else 'relayspec_refit_release.json')
    pins = dict(b['pins'], **b.get('remote_pins', {}))
    bad = verify_pins(NODE_PARTNER, pins)
    if bad:
        raise RuntimeError(f'partner pins differ on the node: {list(bad)[:5]}')
    bad = check_models(b, stage_receipt)
    if bad:
        raise RuntimeError(f'staged model files changed since e4_stage.py: {list(bad)[:3]}')
    plan = plan_run(b, a.stage, a.arm, a.task, a.key, a.preflight)
    rd = Path(plan['rd'])
    if (rd / 'e4_receipt.json').exists() and read(rd / 'e4_receipt.json').get('exit') == 0:
        raise SystemExit(f'{rd} already completed; outputs are immutable')
    if rd.exists():
        rd.rename(rd.with_name(rd.name + f'.incomplete-{int(time.time())}'))   # keep the evidence of an interrupted attempt
    rd.mkdir(parents=True)
    write(plan['spec_path'], plan['spec'])
    m = plan['mapping']
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    env.update({k: bl.resolve([v], m)[0] for k, v in b.get('env', {}).items()})
    env['PYTHONPATH'] = os.pathsep.join(x for x in [env.get('PYTHONPATH'), NODE_PKG] if x)
    for k in ('HF_HOME',):
        if env.get(k):
            Path(env[k]).mkdir(parents=True, exist_ok=True)
    gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip().splitlines()
    c = plan['cell']
    contract = dict(stage=a.stage, arm=a.arm, task=a.task, key=a.key, preflight=a.preflight, commands=plan['commands'],
                    rebind_sha256=bl.binding_sha(plan['spec_path']), cwd=NODE_PARTNER, paper_record=c.get('paper_record'),
                    paper_argv=c.get('paper_argv', c.get('paper_commands')), binding_sha256=rel['binding_sha256'], case=b['case'],
                    loss_switch=(b['loss_switch'].get(a.arm) if a.stage == 'fit' else None), pins_verified=len(pins),
                    python=b['python'], versions=versions(b['python']), host=platform.node(), gpus=gpus,
                    slurm=dict(job=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURMD_NODENAME')),
                    bundle_sha256=os.environ.get('E4_BUNDLE_SHA256'), started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write(rd / 'run_contract.json', contract)
    before = tree_snapshot(NODE_PARTNER)
    t0 = time.time()
    code = 0
    with (rd / 'stdout.log').open('w') as so, (rd / 'stderr.log').open('w') as se:
        for i, cmd in enumerate(plan['commands']):
            left = a.timeout_s - (time.time() - t0)
            print(f'E4 command {i + 1}/{len(plan["commands"])}', file=se, flush=True)
            try:
                code = subprocess.run(cmd, cwd=NODE_PARTNER, env=env, stdout=so, stderr=se, timeout=max(1, left)).returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
            if code != 0:
                break
    after = tree_snapshot(NODE_PARTNER)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    bad_after = verify_pins(NODE_PARTNER, pins, retries=1)
    receipt = dict(exit=code, seconds=round(time.time() - t0, 1), ended=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                   partner_tree_changed=changed[:50], n_partner_tree_changed=len(changed), pins_after=list(bad_after)[:10])
    if code == 0 and (changed or bad_after):
        receipt['exit'] = code = 'partner_tree_modified'
    rs = per_arm(b, a.stage, a.arm)
    res = lambda key: bl.resolve([rs[key]], m)[0]   # noqa: E731
    if code == 0 and a.stage == 'capture':
        r = subprocess.run([b['python'], '-c', CAPTURE_MANIFEST, str(rd)], capture_output=True, text=True, env=env, timeout=3600)
        try:
            cap = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            cap = dict(error=r.stderr[-2000:])
        write(rd / 'e4_capture.json', cap)
        receipt['capture'] = {k: dict(rows=v['rows'], dims=v['dims'], files=len(v['files']), bytes=v['bytes'])
                              for k, v in cap.items() if isinstance(v, dict)}
    if code == 0 and a.stage == 'fit':
        p = Path(res('fit_summary'))
        s = read(p) if p.exists() else {}
        receipt['fit'] = {k: key_path(s, v) for k, v in b['result_schema']['fit_keys'].items()}
        receipt['checkpoints'] = {f: (p.parent / f).exists() for f in rs.get('checkpoint_files', [])}
        receipt['fit_summary'] = str(p)
        write(rd / 'e4_fit.json', receipt['fit'])
    if code == 0 and a.stage == 'eval':
        p = Path(res('eval_result'))
        s = read(p) if p.exists() else {}
        arm_res = s.get(rs['arm_key'], {}) if isinstance(s, dict) else {}
        rows = arm_res.get('rows') or []
        per = [x['tokens'] / x['seconds'] for x in rows if x.get('seconds')]
        r = dict(per_request_tps=per, tps_mean=arm_res.get('tokens_per_second'), tau=arm_res.get('tau'), n_prompts=len(rows),
                 output_tokens=arm_res.get('total_tokens'), cap=None, prompt_sha256=None, result_file=str(p), arm_key=rs['arm_key'])
        if per:
            r['tps_mean_recomputed'] = sum(per) / len(per)
        r['finite'] = bool(per) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in per)
        for k in rs.get('secondary_keys', []):   # e.g. the SD2+AUF frozen re-timing inside the unadapted cells
            sec = s.get(k, {}) if isinstance(s, dict) else {}
            r.setdefault('secondary', {})[k] = dict(tps_mean=sec.get('tokens_per_second'), tau=sec.get('tau'))
        write(rd / 'e4_result.json', r)
        receipt['result'] = {k: v for k, v in r.items() if k != 'per_request_tps'}
    write(rd / 'e4_receipt.json', receipt)
    print(json.dumps(receipt, indent=1))
    sys.exit(0 if code == 0 else 1)


if __name__ == '__main__':
    main()
