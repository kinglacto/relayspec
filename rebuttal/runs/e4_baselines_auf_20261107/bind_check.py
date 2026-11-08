#!/usr/bin/env python3
"""G1 static contract diff: every E4 command vs the recorded command of the paper cell it copies. CPU, local, reads only
(writes validation/bind_check.json).

  python3 bind_check.py --tree <local copy of the partner share> [--binding binding/partner_binding.json] [--o1] [--approve]

Checks
  B1 structure: every pre-registered cell is bound (2 new arms x 3 tasks x 3 seeds for fit and eval; unadapted 3 tasks x 3
     passes; RelaySpec control 9; A2: capture 3 (commands + preflight_commands) + RelaySpec refits 9; --o1: own-loss re-time 18).
  B2 pins: every pinned partner file has its intake SHA-256 in the local copy; every paper_record and the AUF file are pinned;
     remote pins (files absent from the local copy) equal the read-only Turing hash record; model pins, staging excludes and
     the partner-venv freeze hash are present.
  B3 fits: argv == paper argv of the base arm's same (task, seed) cell except the loss switch (required, exact values) and output
     options. Substitution mode: the AST proof of binding_lib.ast_diff on the path-rebound pinned trainer source.
  B4 evaluations: argv == paper argv except output and checkpoint options; checkpoints point at this package's fits (new arms,
     A2 RelaySpec) or at the pinned paper checkpoints (A1 RelaySpec, O1): through a checkpoint option or (Amendment 2) a
     path-rebind rule with role 'checkpoint' whose target is {FIT} = {NODE_RUNS}/fit/<arm>/<task>/s<seed>.
  B5 seeds: within an arm, the paper argv of different seeds differ only in seed/output options (one recipe), except recorded
     waivers (binding b5_waivers).
  B6 preflight overrides exist for fit/eval and never appear in a full-run argv; capture preflight commands equal full capture
     commands except --worker/--workers and cover at most 8 rows per split.
  B7 AUF: the E4 loss is the partner's AUF function used by the Table 6 RelaySpec/SD2+AUF runs (pinned file); its numerical
     equivalence with the paper AUF (validation/auf_equivalence.json) is reported (a difference is recorded, not hidden).
  B8 path rebinding (Amendment 2): for every (stage, arm) rule set, every pinned partner source in exec_files is transformed
     with its rules; the AST proof shows that only the listed constants change, and afterwards no /tmp/mukund.hebbar or
     /home/mukund.hebbar constant, un-rebound ROOT or bare Path.home() remains. Rule targets by role: write -> {RUN}/...,
     unused -> {RUN}/partner_tmp/..., checkpoint -> {FIT}/..., input -> {FEATURES}/..., model -> {MODELS}/..., root -> {PARTNER}.
--approve (after a human has read the report) sets manual_audit=true when every check passed.
"""
import argparse
import hashlib
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binding_lib as bl  # noqa: E402
from common_e4 import NEW_ARMS, OPTIONAL_O1, PKG, SEEDS, TASKS, read, verify_pins, write  # noqa: E402

SEED_OPTION_HINTS = ('seed',)
# placeholder values for the static proof (absolute, like the node values e4_run.mapping_for substitutes)
DUMMY = {'{PARTNER}': '/e4/partner', '{RUN}': '/e4/runs/stage/arm/task/s0', '{FIT}': '/e4/runs/fit/arm/task/s0',
         '{FEATURES}': '/e4/runs/capture/capture/task', '{MODELS}': '/e4/model_staging', '{NODE_RUNS}': '/e4/runs',
         '{PKG}': '/e4', '{TASK}': 'task', '{SEED}': '0', '{ARM}': 'arm'}
ROLE_PREFIX = {'write': '{RUN}/', 'unused': '{RUN}/partner_tmp/', 'checkpoint': '{FIT}/', 'input': '{FEATURES}/',
               'model': '{MODELS}', 'root': '{PARTNER}'}


def expected_cells(case, o1):
    exp = []
    for arm in NEW_ARMS:
        exp += [('fit', arm, d, str(s)) for d in TASKS for s in SEEDS] + [('eval', arm, d, str(s)) for d in TASKS for s in SEEDS]
    exp += [('eval', 'unadapted', d, str(p)) for d in TASKS for p in (0, 1, 2)]
    exp += [('eval', 'relayspec_auf', d, str(s)) for d in TASKS for s in SEEDS]
    if case == 'A2':
        exp += [('capture', 'capture', d, 'all') for d in TASKS] + [('fit', 'relayspec_auf', d, str(s)) for d in TASKS for s in SEEDS]
    if o1:
        exp += [('eval', a, d, str(s)) for a in OPTIONAL_O1 for d in TASKS for s in SEEDS]
    return exp


def get(b, stage, arm, task, key):
    if stage == 'capture':
        return b['cells']['capture'].get(task, {}).get(key)
    return b['cells'].get(stage, {}).get(arm, {}).get(task, {}).get(key)


def cell_pairs(x, stage):
    """[(paper argv, e4 argv)] of one cell (a capture cell is a list of commands)."""
    if stage == 'capture':
        p, e = x.get('paper_commands', []), x.get('commands', [])
        return list(zip(p, e)) if len(p) == len(e) else None
    return [(x.get('paper_argv', []), x['argv'])]


def remote_record(path):
    out = {}
    if path and Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            if line and not line.startswith('#'):
                h, f = line.split(None, 1)
                out[f.strip()] = h
    return out


def check_rebinding(b, tree, used, P, report):
    rel_files = b.get('exec_files', [])
    for f in rel_files:
        if f not in b['pins']:
            P.append(f'B8: exec file {f} is not pinned')
    for stage, arm in used:
        rules = bl.merged_rules(b, stage, arm)
        tag = f'{stage}/{arm}'
        for f, rs in rules.items():
            if f not in rel_files:
                P.append(f'B8: {tag}: rules for {f}, which is not an exec file')
            for r in rs:
                pre = ROLE_PREFIX.get(r.get('role'))
                if pre is None or not str(r['new']).startswith(pre):
                    P.append(f"B8: {tag}: {f} {r['scope']} {r['value']!r} -> {r['new']!r} violates role {r.get('role')!r}")
                if any(s in str(r['new']) for s in bl.FORBIDDEN_SUBSTRINGS):
                    P.append(f"B8: {tag}: {f} rebinds into a partner location: {r['new']}")
        if not tree:
            P.append('B8: the rebinding proof needs --tree'); return
        sw = b['loss_switch'].get(arm, {}) if stage == 'fit' else {}
        rep = {}
        for f in rel_files:
            src = (Path(tree) / f).read_text()
            loss = (dict(target=sw['target'], module=sw['replacement_module'], name=sw['replacement_name'])
                    if sw.get('mode') == 'substitution' and sw.get('trainer_file') == f else None)
            resolved = [dict(r, new=bl.resolve([r['new']], DUMMY)[0]) for r in rules.get(f, [])]
            try:
                _, r = bl.prepare_partner_source(src, resolved, loss)
                rep[f] = dict(rebound=r['rebind']['rebound'], loss=r.get('loss'))
            except ValueError as e:
                P.append(f'B8: {tag}: {f}: {e}')
                rep[f] = dict(error=str(e))
        report['rebind'][tag] = rep


def check(b, tree, o1):
    P = []   # problems
    report = dict(case=b['case'], cells={}, seeds={}, ast={}, auf={}, rebind={}, waived=[])
    exp = expected_cells(b['case'], o1)
    # B1
    missing = [c for c in exp if not (get(b, *c) or {}).get('commands' if c[0] == 'capture' else 'argv')]
    missing += [c for c in exp if c[0] == 'capture' and not (get(b, *c) or {}).get('preflight_commands')]
    if missing:
        P.append(f'B1: {len(missing)} unbound cells, e.g. {missing[:4]}')
    # B2
    pins = b['pins']
    if tree:
        bad = verify_pins(tree, pins, retries=1)
        if bad:
            P.append(f'B2: {len(bad)} pinned files differ/missing in the local copy: {list(bad)[:5]}')
    rpins = b.get('remote_pins', {})
    if rpins:
        rec = remote_record(PKG / b.get('remote_pins_record', ''))
        wrong = [k for k, v in rpins.items() if rec.get(k) != v]
        if wrong:
            P.append(f'B2: {len(wrong)} remote pins differ from {b.get("remote_pins_record")}: {wrong[:3]}')
    for c in exp:
        x = get(b, *c) or {}
        for rec in ([x.get('paper_record')] if x.get('paper_record') else []):
            if rec not in pins and rec not in rpins:
                P.append(f'B2: paper_record {rec} of {c} is not pinned')
    af = b.get('auf_function', {})
    if af.get('file') not in pins or pins.get(af.get('file')) != af.get('sha256_of_file'):
        P.append('B2/B7: the AUF function file is not pinned with its intake hash')
    if not b.get('model_pins') or not b.get('python_freeze_sha256') or '.venv/' not in b.get('stage_excludes', []):
        P.append('B2: model_pins, python_freeze_sha256 and the .venv staging exclude are required (Amendment 2)')
    fr = PKG / b.get('python_freeze_record', '')
    if b.get('python_freeze_record') and (not fr.is_file() or hashlib.sha256(fr.read_bytes()).hexdigest() != b.get('python_freeze_sha256')):
        P.append('B2: python_freeze_sha256 does not match the recorded pip freeze')
    out_opts = set(b['output_options'])
    ckpt_opts = set(b.get('checkpoint_options', []))
    pf_keys = {k for s, v in b['preflight_overrides'].items() if s != 'capture' for k in v}
    if not b['preflight_overrides'].get('fit') or not b['preflight_overrides'].get('eval'):
        P.append('B6: preflight overrides for fit and eval are required (bounded preflights)')
    for c in exp:
        x = get(b, *c) or {}
        stage, arm = c[0], c[1]
        pairs = cell_pairs(x, stage) if (x.get('argv') or x.get('commands')) else None
        if not pairs:
            if x.get('commands'):
                P.append(f"B1: {'/'.join(c)}: paper and E4 command lists differ in length")
            continue
        allowed = set(b['allowed_changes'].get(arm, [])) | out_opts
        required = {}
        if stage == 'fit' and arm in NEW_ARMS:
            sw = b['loss_switch'][arm]
            if sw['mode'] == 'option':
                required = {sw['option']: (sw['paper_value'], sw['e4_value'])}
                allowed |= {sw['option']}
            elif sw['mode'] != 'substitution':
                P.append(f'B3: unknown loss switch mode for {arm}')
        if stage == 'eval':
            allowed |= ckpt_opts
            _, opts = bl.parse_argv(x['argv'])
            ck = [opts[k] for k in ckpt_opts if k in opts]
            fit_arm = arm in NEW_ARMS or (arm == 'relayspec_auf' and b['case'] == 'A2')
            ck_rules = [r for rs in bl.merged_rules(b, 'eval', arm).values() for r in rs if r.get('role') == 'checkpoint']
            if fit_arm:
                want = '{NODE_RUNS}/fit/' + f'{arm}/{c[2]}/s{c[3]}'
                by_opt = bool(ck) and all(str(v).startswith(want) for v in ck)
                by_rule = bool(ck_rules) and all(str(r['new']).startswith('{FIT}/') for r in ck_rules)
                if not (by_opt or by_rule):
                    P.append(f'B4: {c} checkpoint {ck or [r["new"] for r in ck_rules]} does not point at {want}')
            elif arm != 'unadapted' and not (ck and all(str(v).startswith('{PARTNER}') for v in ck)):
                P.append(f'B4: {c} checkpoint {ck} does not point at the pinned paper checkpoint')
            if arm == 'unadapted' and (ck or ck_rules):
                P.append(f'B4: {c} unadapted cell names a checkpoint {ck or ck_rules}')
        probs, diffs = [], {}
        for pa, ea in pairs:
            probs += bl.check_cell(pa, ea, allowed, required, b.get('path_map', {}))
            if any(k in pf_keys for k in bl.parse_argv(ea)[1]):
                probs.append('B6: a preflight override appears in a full-run argv')
            for k, v in bl.argv_diff(bl.normalize(pa, b.get('path_map', {})), ea).items():
                diffs[k] = list(v)
        report['cells']['/'.join(c)] = dict(diff=diffs, problems=probs)
        P += [f"{'/'.join(c)}: {p}" for p in probs]
        if stage == 'capture':
            P += check_capture_preflight(x, '/'.join(c))
    # B5: one recipe per arm across seeds (recorded waivers excepted)
    waivers = {(w['stage'], w['arm'], w['task'], int(s)): set(w['options']) for w in b.get('b5_waivers', []) for s in w['seeds']}
    for stage in ('fit', 'eval'):
        for arm in list(NEW_ARMS) + ['relayspec_auf']:
            for d in TASKS:
                xs = [get(b, stage, arm, d, str(s)) or {} for s in SEEDS]
                if not all(x.get('paper_argv') for x in xs):
                    continue
                for s, x in zip(SEEDS[1:], xs[1:]):
                    diff = bl.argv_diff(xs[0]['paper_argv'], x['paper_argv'])
                    extra = [k for k in diff if k not in out_opts | ckpt_opts and not any(h in k.lower() for h in SEED_OPTION_HINTS)]
                    w = waivers.get((stage, arm, d, s), set())
                    if set(extra) & w:
                        report['waived'].append(dict(cell=f'{stage}/{arm}/{d}/{s}', options=sorted(set(extra) & w)))
                    extra = [k for k in extra if k not in w]
                    report['seeds'][f'{stage}/{arm}/{d}/42-vs-{s}'] = sorted(diff)
                    if extra:
                        P.append(f'B5: {stage}/{arm}/{d}: paper seeds 42 and {s} differ in {extra}')
    # B3 substitution proof (on the path-rebound trainer source)
    for arm, sw in b['loss_switch'].items():
        if sw.get('mode') != 'substitution':
            continue
        if sw.get('trainer_file') not in pins:
            P.append(f'B3: substitution trainer of {arm} is not pinned'); continue
        if not tree:
            P.append(f'B3: substitution proof of {arm} needs --tree'); continue
        src = (Path(tree) / sw['trainer_file']).read_text()
        rules = bl.merged_rules(b, 'fit', arm).get(sw['trainer_file'], [])
        src = bl.ast_rebind(src, rules) if rules else src
        new, n = bl.ast_substitute(src, sw['target'], sw['replacement_module'], sw['replacement_name'])
        ok, det = bl.ast_diff(src, new, sw['target'], sw['replacement_module'], sw['replacement_name'])
        report['ast'][arm] = dict(ok=ok, details=det, rebound=n)
        if not ok:
            P.append(f'B3: AST proof failed for {arm}: {det}')
    # B8
    used = sorted({(c[0], c[1]) for c in exp})
    check_rebinding(b, tree, used, P, report)
    # B7
    eq = PKG / 'validation/auf_equivalence.json'
    report['auf'] = read(eq) if eq.exists() else None
    if report['auf'] is None:
        P.append('B7: run auf_reference.py --adapter binding/auf_adapter.py first (equivalence is reported either way)')
    return P, report


def check_capture_preflight(x, tag, n_rows=None):
    """Each preflight command = a full command of the same split with only --worker/--workers changed, <= 8 rows."""
    n_rows = n_rows or {'train': 4096, 'eval': 128}
    P = []
    full = {}
    for argv in x.get('commands', []):
        _, o = bl.parse_argv(argv)
        full.setdefault(o.get('--split'), []).append(argv)
    for argv in x.get('preflight_commands', []):
        _, o = bl.parse_argv(argv)
        sp = o.get('--split')
        same = [f for f in full.get(sp, []) if set(bl.argv_diff(f, argv)) <= {'--worker', '--workers'}]
        rows = math.ceil(n_rows.get(sp, 0) / max(1, int(o.get('--workers', 1))))
        if not same or rows > 8 or o.get('--worker') != '0':
            P.append(f'B6: {tag}: capture preflight command {argv[1:]} is not a bounded copy of a full capture command')
    if not x.get('preflight_commands'):
        P.append(f'B6: {tag}: no capture preflight')
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--binding', default=str(PKG / 'binding/partner_binding.json'))
    ap.add_argument('--tree', help='local copy of the partner share (code, records, manifests)')
    ap.add_argument('--o1', action='store_true', help='also require the optional own-loss re-time cells')
    ap.add_argument('--approve', action='store_true')
    a = ap.parse_args()
    b = bl.load_binding(a.binding)
    problems, report = check(b, a.tree, a.o1)
    out = PKG / 'validation/bind_check.json'
    prev = read(out) if out.exists() else {}
    sha = bl.binding_sha(a.binding)
    approved = a.approve and not problems
    if a.approve and problems:
        print('not approving: problems remain')
    write(out, dict(passed=not problems, manual_audit=bool(approved or (prev.get('manual_audit') and prev.get('binding_sha256') == sha
                                                                       and not problems)),
                    binding_sha256=sha, case=b['case'], o1=a.o1, problems=problems, report=report))
    for p in problems[:40]:
        print('PROBLEM', p)
    print('BIND_CHECK_PASSED' if not problems else f'BIND_CHECK_FAILED ({len(problems)} problems)')
    sys.exit(0 if not problems else 1)


if __name__ == '__main__':
    main()
