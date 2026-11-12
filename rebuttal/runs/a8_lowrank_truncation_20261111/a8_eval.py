#!/usr/bin/env python3
"""A8 evaluation wrapper (README section 3): the canonical evaluator through L1's l1_eval.py, dev split.

  python a8_eval.py --session <arm>_<domain> --cell <native_p0|native_p1|full|k8..k512> [--campaign a8|a8pre] \
      --domain d --method {mapped,native} [--checkpoint X] --temperature 0 --timing-pass P --workers 2 --worker 0

Imports (does not edit) rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py, which itself rebinds the unchanged
experiments/paper_expansion_20260919/evaluate.py, sets its SPLIT to 'dev' and its CAMPAIGN to 'a8' ('a8pre' for the
preflight). Rebinds on the canonical module: HERE (A8 node package), execution_guard (A8 policy + Slurm),
source_hashes (L1's + this file), require_release (the A8 contract gate below), digest (records the contract).
Gate: the contract must equal the A3 dev contract of the same target and method (data/a3_dev_templates.json) except
case.l1_campaign, case.a8_session, timing_pass, code['l1/l1_eval.py'], code['a8/a8_eval.py'] (added) and
checkpoint_sha (must equal the intended export's SHA-256 from the build manifest / the audited original).
"""
import json
import os
import sys
from pathlib import Path

HERE_A8 = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE_A8))
import common_a8 as C  # noqa: E402


def pop(name, default=None):
    if name not in sys.argv:
        if default is None:
            raise SystemExit(f'{name} is required')
        return default
    i = sys.argv.index(name); v = sys.argv[i + 1]; del sys.argv[i:i + 2]
    return v


SESSION = pop('--session')
CELL = pop('--cell')
CAMPAIGN = pop('--campaign', 'a8')
DRY = '--dry-gate' in sys.argv   # CPU-only check: build the canonical contract, run the gate, stop before any GPU work
if DRY:
    sys.argv.remove('--dry-gate')
assert CAMPAIGN in ('a8', 'a8pre'), CAMPAIGN
arm, dom = SESSION.split('_')
assert arm in C.ARMS and dom in C.DOMAINS, SESSION
assert sys.argv[sys.argv.index('--domain') + 1] == dom
assert ('--workers' in sys.argv and sys.argv[sys.argv.index('--workers') + 1] == '2'
        and sys.argv[sys.argv.index('--worker') + 1] == '0'), 'dev split = rows[0::2]'
assert '--preflight' not in sys.argv

L1_DIR = C.NODE_ROOT / C.L1_REL
sys.path.insert(0, str(L1_DIR))
import l1_eval  # noqa: E402  (imports and rebinds the canonical evaluator; its own __main__ block does not run)
canonical = l1_eval.canonical
assert l1_eval.ROOT == C.NODE_ROOT, l1_eval.ROOT
l1_eval.SPLIT = 'dev'
l1_eval.CAMPAIGN = CAMPAIGN

_l1_resolve = l1_eval.resolve_case
_l1_hashes = l1_eval.source_hashes
_digest = canonical.digest
CAPTURED = {}


def resolve_case(a):
    case = _l1_resolve(a)
    case['a8_session'] = SESSION
    return case


def source_hashes():
    return dict(_l1_hashes(), **{'a8/a8_eval.py': C.sha(__file__)})


def execution_guard(preflight=False):
    assert not preflight
    if DRY:
        return C.guard('build_authorized')
    C.guard('preflight_authorized' if CAMPAIGN == 'a8pre' else 'eval_authorized')


def capture_digest(value):
    key = _digest(value)
    if isinstance(value, dict) and 'checkpoint_sha' in value:
        CAPTURED['contract'] = json.loads(json.dumps(value))
        CAPTURED['key'] = key
    return key


def expected_checkpoint_sha():
    if CELL.startswith('native'):
        return None
    run = C.RUNS[(arm, dom)]
    if CELL == 'full':
        return C.ORIGINAL_SHA[run]
    k = CELL[1:]
    man = C.read(C.NODE_PKG / 'exports' / 'manifest.json')
    return man['fits'][run]['ranks'][k]['sha256']


def gate(path, key):
    c = CAPTURED.get('contract')
    assert c is not None and CAPTURED['key'] == key == C.digest(c), 'contract capture failed'
    tpl = C.read(HERE_A8 / 'data' / 'a3_dev_templates.json')['domains'][dom]
    t = json.loads(json.dumps(tpl['native_template' if c['method'] == 'native' else 'mapped_template']))
    problems = []
    want_tp = {'native_p0': 0, 'native_p1': 1}.get(CELL, 0)
    if c['timing_pass'] != want_tp:
        problems.append(f'timing_pass {c["timing_pass"]} != {want_tp}')
    if (c['method'] == 'native') != CELL.startswith('native'):
        problems.append('method/cell mismatch')
    if c['checkpoint_sha'] != expected_checkpoint_sha():
        problems.append('checkpoint_sha is not the intended export')
    if c['case'].get('l1_campaign') != CAMPAIGN or c['case'].get('a8_session') != SESSION:
        problems.append('campaign/session')
    if c['code'].get('a8/a8_eval.py') != C.sha(__file__):
        problems.append('a8 wrapper hash')
    if c['code'].get('l1/l1_eval.py') != C.sha(L1_DIR / 'l1_eval.py'):
        problems.append('l1 wrapper hash')
    # everything else must equal the A3 template
    a, b = json.loads(json.dumps(c)), t
    for d in (a, b):
        d['case'].pop('l1_campaign', None); d['case'].pop('a8_session', None)
        d['code'].pop('l1/l1_eval.py', None); d['code'].pop('a8/a8_eval.py', None)
        for f in ('timing_pass', 'checkpoint_sha'):
            d.pop(f, None)
    if a != b:
        diff = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
        sub = {x: sorted(y for y in set(a.get(x) or {}) | set(b.get(x) or {})
                         if (a.get(x) or {}).get(y) != (b.get(x) or {}).get(y))
               for x in diff if isinstance(a.get(x), dict) or isinstance(b.get(x), dict)}
        problems.append(f'differs from A3 template in {diff} {sub}')
    rec = dict(key=key, session=SESSION, cell=CELL, campaign=CAMPAIGN, passed=not problems, problems=problems,
               checkpoint_sha=c['checkpoint_sha'], slurm_job=os.environ.get('SLURM_JOB_ID'))
    print('A8_GATE', 'DRY' if DRY else 'RUN', json.dumps(rec), flush=True)
    if problems:
        raise RuntimeError(f'A8 contract gate failed: {problems}')
    if DRY:
        print('A8_DRY_GATE_PASS', SESSION, CELL, flush=True)
        raise SystemExit(0)
    gdir = C.NODE_PKG / 'gate'
    gdir.mkdir(parents=True, exist_ok=True)
    gp = gdir / f'{CAMPAIGN}_{SESSION}_{CELL}_{key[:16]}.json'
    if not gp.exists():
        C.write_new(gp, rec)


canonical.resolve_case = resolve_case
canonical.HERE = C.NODE_PKG
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes
canonical.digest = capture_digest
canonical.require_release = gate

if __name__ == '__main__':
    import pinned
    pinned.verify('eval')
    canonical.main()
    print('A8_EVAL_DONE', SESSION, CELL, CAPTURED.get('key'), flush=True)
