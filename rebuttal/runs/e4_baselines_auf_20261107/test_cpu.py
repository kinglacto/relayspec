#!/usr/bin/env python3
"""CPU tests of the E4 package (local, no GPU, nothing written outside a temporary directory except audit/cpu_tests.json).

  python3 test_cpu.py        -> ALL_TESTS_PASSED (writes audit/cpu_tests.json)

T1  paper reference == the paper's audit record; HMs 1.406 / 1.332 / 1.250 / 1.249 / 1.225
T2  aggregate.summarize reproduces Table 6; TPS / unadapted TPS reproduces the OmniDraft per-seed ratios
T3  reference AUF == the paper's objectives.py (SpecForge types, stub self)
T4  the AUF equivalence check accepts the paper AUF and rejects a near-miss (mean over all valid positions)
T5  binding_lib: argv diff, path map, loss-switch rule, AST substitution proof (and detection of any extra change)
T6  e4_loss_swap.py end to end on a toy trainer (only the loss is rebound; argv and __file__ preserved)
T7  bind_check on a synthetic complete binding: passes; an LR change, an unpinned record, a missing cell and a preflight
    override in a full run are each caught
T8  audit_runs on a synthetic node copy: passes; a changed command, wrong LR, wrong param count, 127 prompts are caught
T9  intake_partner locates Table 6 cells by value in a synthetic partner tree
T10 make_jobs: <= 4 GPUs per stage, node09 (common_e4.NODE), account, limits >= 2x estimate, only e4_run / e4_stage entry points;
    GPU-h core estimate <= 16 (Amendment 2: in-process unadapted / SD2-frozen passes included)
T11 execution_policy.json: every flag false
T12 (Amendment 2) path rebinding on the real partner sources: every rule set of the binding proves; an extra code change, a
    wrong match count and an un-rebound /tmp/mukund.hebbar literal are each caught
T13 (Amendment 2) e4_partner_exec.py end to end on a toy partner tree: imported module and script constants rebound, __file__
    and argv preserved, nothing written into the tree; a module that keeps a partner location is refused
T14 (Amendment 2) bind_check on the real binding and the local partner copy passes (G1)
"""
import contextlib
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import binding_lib as bl  # noqa: E402
import common_e4 as C  # noqa: E402

RESULTS = {}


def test(fn):
    name = fn.__name__
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
        RESULTS[name] = 'PASS'
    except Exception as e:  # noqa: BLE001
        RESULTS[name] = f'FAIL: {e!r}'
        traceback.print_exc()
    return fn


@test
def t1_paper_reference():
    import paper_reference
    ref = paper_reference.build()
    saved = C.read(HERE / 'data/paper_reference.json')
    assert json.loads(json.dumps(ref)) == saved, 'data/paper_reference.json is stale'
    hm = {k: round(v['hm'], 3) for k, v in ref['summary'].items()}
    assert hm == dict(sd2_auf_frozen=1.249, sd2_kl_frozen=1.25, sd2ft_kl=1.332, relayspec_auf=1.406, omnidraft_rkl=1.225), hm


@test
def t2_aggregate_arithmetic():
    import aggregate
    ref = C.read(HERE / 'data/paper_reference.json')
    for arm, s in ref['summary'].items():
        r = {d: {x: ref['cells'][arm][d][str(x)]['x_unadapted'] for x in C.SEEDS} for d in C.TASKS}
        got = aggregate.summarize(r)
        assert abs(got['hm'] - s['hm']) < 1e-12 and got['means'] == s['means'], arm
    for d in C.TASKS:
        for x in C.SEEDS:
            m = ref['omnidraft_measurements'][d][str(x)]
            assert abs(m['tps'] / m['unadapted_tps'] - m['x_unadapted']) < 0.0015, (d, x)


@test
def t3_auf_reference_equals_paper():
    import torch
    import auf_reference as A
    for t in range(6):
        logits, target, mask = A.random_blocks(t)
        n1, d1 = A.auf_terms(logits, target, mask)
        n2, d2 = A.paper_terms(logits, target, mask)
        assert torch.allclose(n1, n2) and torch.equal(d1, d2)


@test
def t4_equivalence_is_discriminative():
    import torch
    from torch.nn import functional as F
    import auf_reference as A
    assert A.compare(A.auf_loss, trials=6)['passed']

    def mean_over_valid(logits, target, mask):   # forward CE over every valid position: not AUF
        nl = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction='none').reshape_as(target)
        return (nl * mask).sum() / mask.sum()
    assert not A.compare(mean_over_valid, trials=6)['passed']

    def per_block_mean(logits, target, mask):    # AUF terms but normalized per block, not per support count
        num, den = A.auf_terms(logits, target, mask)
        return num / max(1, logits.shape[0] * logits.shape[1])
    assert not A.compare(per_block_mean, trials=6)['passed']


TOY_TRAINER = '''"""toy trainer"""
import sys, json
def reverse_kl_loss(q, p):
    return "rkl"
def main():
    out = {"loss": reverse_kl_loss(1, 2), "argv": sys.argv, "file": __file__}
    print(json.dumps(out))
if __name__ == "__main__":
    main()
'''
TOY_AUF = 'def auf(q, p):\n    return "auf"\n'


@test
def t5_binding_lib():
    p = ['/home/partner/sd2/train.py', '--task', 'gsm8k', '--seed', '42', '--objective', 'kl', '--lr', '2e-5', '--out', '/home/partner/sd2/out/x']
    e = ['{PARTNER}/train.py', '--task', 'gsm8k', '--seed', '42', '--objective', 'auf', '--lr', '2e-5', '--out', '{RUN}']
    pm = {'/home/partner/sd2': '{PARTNER}'}
    assert bl.check_cell(p, e, {'--objective', '--out'}, {'--objective': ('kl', 'auf')}, pm) == []
    e2 = list(e); e2[e2.index('2e-5')] = '1e-4'
    assert any('--lr' in x for x in bl.check_cell(p, e2, {'--objective', '--out'}, {'--objective': ('kl', 'auf')}, pm))
    assert bl.check_cell(p, e, {'--objective', '--out'}, {'--objective': ('kl', 'auf')}, {}) != []   # unmapped path differs
    assert bl.parse_argv(['a', '--x=1', '--f', '--y', '2']) == (['a'], {'--x': '1', '--f': True, '--y': '2'})
    new, n = bl.ast_substitute(TOY_TRAINER, 'reverse_kl_loss', 'toy_auf', 'auf')
    ok, det = bl.ast_diff(TOY_TRAINER, new, 'reverse_kl_loss', 'toy_auf', 'auf')
    assert ok and n == 1, det
    bad = new.replace('json.dumps(out)', 'json.dumps(out, indent=1)')
    assert not bl.ast_diff(TOY_TRAINER, bad, 'reverse_kl_loss', 'toy_auf', 'auf')[0]


@test
def t6_loss_swap_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tr = Path(tmp) / 'trainer.py'; tr.write_text(TOY_TRAINER)
        (Path(tmp) / 'toy_auf.py').write_text(TOY_AUF)
        env = dict(os.environ, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE='1')
        r = subprocess.run([sys.executable, str(HERE / 'e4_loss_swap.py'), '--trainer', str(tr), '--target', 'reverse_kl_loss',
                            '--module', 'toy_auf', '--name', 'auf', '--', '--seed', '42'], capture_output=True, text=True, env=env)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert out == {'loss': 'auf', 'argv': [str(tr), '--seed', '42'], 'file': str(tr)}, (out, r.stderr)
        r0 = subprocess.run([sys.executable, str(tr), '--seed', '42'], capture_output=True, text=True, env=env)
        assert json.loads(r0.stdout)['loss'] == 'rkl'


ROOT_OLD = '/home/partner/sd2'


def synthetic(case='A1'):
    """A complete binding (all pre-registered cells) + matching partner tree files, in memory."""
    files = {'train_sd2.py': 'print(1)\n', 'train_omni.py': TOY_TRAINER, 'evaluate.py': 'print(2)\n', 'losses.py': 'def auf(): pass\n'}
    recs = {}
    cells = {'fit': {}, 'eval': {}, 'capture': {}}
    fit_lr = {'sd2ft_auf': '2e-5', 'omnidraft_auf': '1e-4', 'relayspec_auf': '1e-4'}
    for arm in list(C.NEW_ARMS) + ['relayspec_auf']:
        for d in C.TASKS:
            for s in C.SEEDS:
                rec = f'records/{arm}_{d}_{s}_fit.json'
                recs[rec] = json.dumps(dict(args=dict(lr=float(fit_lr[arm]), clip=0.5 if arm == 'sd2ft_auf' else 1.0,
                                                      wd=0.01 if arm == 'omnidraft_auf' else 0.0, seed=s, objective='kl'),
                                            params=dict(sd2ft_auf=626_571_200, omnidraft_auf=9_175_040, relayspec_auf=32_768_000)[arm]))
                script = 'train_sd2.py' if arm != 'omnidraft_auf' else 'train_omni.py'
                pa = [f'{ROOT_OLD}/{script}', '--task', d, '--seed', str(s), '--lr', fit_lr[arm], '--out', f'{ROOT_OLD}/out/{arm}{d}{s}']
                ea = [f'{{PARTNER}}/{script}', '--task', d, '--seed', str(s), '--lr', fit_lr[arm], '--out', '{RUN}']
                if arm == 'sd2ft_auf':
                    pa += ['--objective', 'kl']; ea += ['--objective', 'auf']
                launcher = ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if arm != 'omnidraft_auf' else []
                cells['fit'].setdefault(arm, {}).setdefault(d, {})[str(s)] = dict(paper_record=rec, paper_argv=pa, argv=ea, launcher=launcher)
    eval_arms = list(C.NEW_ARMS) + ['relayspec_auf']
    for arm in eval_arms + ['unadapted']:
        for d in C.TASKS:
            for k in (C.SEEDS if arm != 'unadapted' else [0, 1, 2]):
                rec = f'records/{arm}_{d}_{k}_eval.json'
                recs[rec] = json.dumps(dict(cap=2048, prompt_sha='p' * 64))
                pa = [f'{ROOT_OLD}/evaluate.py', '--task', d, '--out', f'{ROOT_OLD}/ev/{arm}{d}{k}']
                ea = ['{PARTNER}/evaluate.py', '--task', d, '--out', '{RUN}']
                if arm != 'unadapted':
                    pa += ['--ckpt', f'{ROOT_OLD}/ck/{arm}{d}{k}']
                    ck = (f'{{NODE_RUNS}}/fit/{arm}/{d}/s{k}/ckpt.pt' if (arm in C.NEW_ARMS or case == 'A2')
                          else f'{{PARTNER}}/ck/{arm}{d}{k}')
                    ea += ['--ckpt', ck]
                cells['eval'].setdefault(arm, {}).setdefault(d, {})[str(k)] = dict(paper_record=rec, paper_argv=pa, argv=ea)
    files.update(recs)
    import hashlib
    pins = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
    b = dict(case=case, share_path='/scratch/x', path_map={ROOT_OLD: '{PARTNER}'}, python='/venv/python', env={}, pins=pins,
             auf_function=dict(file='losses.py', name='auf', sha256_of_file=pins['losses.py']), auf_adapter='binding/auf_adapter.py',
             loss_switch={'sd2ft_auf': dict(mode='option', option='--objective', paper_value='kl', e4_value='auf'),
                          'omnidraft_auf': dict(mode='substitution', trainer_file='train_omni.py', target='reverse_kl_loss',
                                                replacement_module='losses', replacement_name='auf')},
             allowed_changes={'sd2ft_auf': ['--objective'], 'omnidraft_auf': []}, output_options=['--out'], checkpoint_options=['--ckpt'],
             preflight_overrides={'fit': {'--max-steps': '2'}, 'eval': {'--limit': '8'}}, cells=cells,
             path_rebind={'common': {}}, exec_files=[], model_pins={'/node/models/x.safetensors': 'm' * 64},
             python_freeze_sha256='f' * 64, stage_excludes=['.venv/'],
             result_schema=dict(fit_summary='summary.json', fit_keys=dict(steps='steps', final_loss='loss', trainable_params='params',
                                                                          lr='args.lr', grad_clip='args.clip', weight_decay='args.wd',
                                                                          seed='args.seed', objective='args.objective'),
                                checkpoint_files=['ckpt.pt'], eval_result='result.json', per_arm={},
                                eval_keys=dict(per_request_tps='tps', tps_mean=None, tau='tau', n_prompts='n', prompt_sha256='prompt_sha',
                                               cap='cap', output_tokens=None)))
    return b, files


def write_tree(tmp, files):
    for k, v in files.items():
        p = Path(tmp) / k; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(v)


@test
def t7_bind_check():
    import bind_check
    b, files = synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        write_tree(tmp, files)
        vdir = Path(tmp) / 'pkg/validation'; vdir.mkdir(parents=True)
        (vdir / 'auf_equivalence.json').write_text('{"passed": true}')
        old = bind_check.PKG; bind_check.PKG = Path(tmp) / 'pkg'
        try:
            P, rep = bind_check.check(b, tmp, False)
            assert P == [], P[:5]
            assert rep['ast']['omnidraft_auf']['ok']
            b2 = copy.deepcopy(b); c = b2['cells']['fit']['sd2ft_auf']['kicad']['43']; c['argv'][c['argv'].index('2e-5')] = '1e-4'
            assert any('--lr' in p for p in bind_check.check(b2, tmp, False)[0])
            b3 = copy.deepcopy(b); del b3['pins']['records/sd2ft_auf_gsm8k_42_fit.json']
            assert any('not pinned' in p for p in bind_check.check(b3, tmp, False)[0])
            b4 = copy.deepcopy(b); del b4['cells']['eval']['unadapted']['nanocoder']['2']
            assert any(p.startswith('B1') for p in bind_check.check(b4, tmp, False)[0])
            b5 = copy.deepcopy(b); b5['cells']['eval']['unadapted']['gsm8k']['1']['argv'] += ['--limit', '8']
            assert any('B6' in p for p in bind_check.check(b5, tmp, False)[0])
            b6 = copy.deepcopy(b); b6['cells']['eval']['sd2ft_auf']['gsm8k']['42']['argv'][-1] = '{PARTNER}/ck/other'
            assert any('B4' in p for p in bind_check.check(b6, tmp, False)[0])
        finally:
            bind_check.PKG = old


@test
def t8_audit_runs():
    import audit_runs
    from e4_run import plan_run
    b, files = synthetic()
    rel = dict(binding_sha256='s' * 64)
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / 'tree'; write_tree(tree, files)
        cp = Path(tmp) / 'copy'

        def fake(stage, arm, d, key, pf, mutate=None):
            plan = plan_run(b, stage, arm, d, key, pf)
            rd = Path(plan['rd'].replace(C.NODE_PKG, str(cp))); rd.mkdir(parents=True, exist_ok=True)
            c = plan['cell']
            ct = dict(commands=plan['commands'], binding_sha256=rel['binding_sha256'], python=b['python'], versions={'torch': '2.13.0'})
            C.write(rd / 'rebind.json', plan['spec'])
            sw = b['loss_switch'].get(arm, {}) if stage == 'fit' else {}
            if sw.get('mode') == 'substitution':
                (rd / 'stderr.log').write_text('E4_PARTNER_EXEC ' + json.dumps(dict(loss=plan['spec']['loss']), sort_keys=True) + '\n')
            rec = json.loads(files[c['paper_record']])
            rc = dict(exit=0, seconds=1.0, n_partner_tree_changed=0, pins_after=[])
            if stage == 'fit':
                rc['fit'] = dict(steps=2 if pf else 512, final_loss=1.5, trainable_params=rec['params'], lr=rec['args']['lr'],
                                 grad_clip=rec['args']['clip'], weight_decay=rec['args']['wd'], seed=int(key),
                                 objective='AUF' if arm == 'sd2ft_auf' else 'RKL')
                rc['checkpoints'] = {'ckpt.pt': True}
            else:
                res = dict(per_request_tps=[100.0] * (8 if pf else 128), tps_mean_recomputed=100.0, tau=5.0, n_prompts=8 if pf else 128,
                           prompt_sha256='p' * 64, cap=2048, finite=True)
                C.write(rd / 'e4_result.json', res)
            if mutate:
                mutate(ct, rc)
            C.write(rd / 'run_contract.json', ct); C.write(rd / 'e4_receipt.json', rc)
        for st_ in ('fit_preflight', 'fit', 'eval'):
            for (s, arm, d, key, pf) in audit_runs.expected(st_, 'A1'):
                fake(s, arm, d, key, pf)
            P, rows, soft = audit_runs.audit(st_, cp, str(tree), b, rel)
            assert P == [], (st_, P[:5])
        fake('fit', 'sd2ft_auf', 'kicad', '43', False, lambda ct, rc: rc['fit'].update(lr=1e-4))
        fake('fit', 'omnidraft_auf', 'gsm8k', '44', False, lambda ct, rc: rc['fit'].update(trainable_params=9_175_041))
        fake('fit', 'sd2ft_auf', 'nanocoder', '42', False, lambda ct, rc: ct['commands'][0].append('--extra'))
        P = audit_runs.audit('fit', cp, str(tree), b, rel)[0]
        assert any('kicad/43: lr' in p for p in P) and any('params' in p for p in P) and any('executed command' in p for p in P), P
        fake('fit', 'omnidraft_auf', 'kicad', '42', False, lambda ct, rc: rc.update(n_partner_tree_changed=1))
        assert any('kicad/42: the staged partner tree changed' in p for p in audit_runs.audit('fit', cp, str(tree), b, rel)[0])
        rd = Path(C.run_dir('eval', 'unadapted', 'kicad', None, 1).replace(C.NODE_PKG, str(cp)))
        r = C.read(rd / 'e4_result.json'); r['n_prompts'] = 127; C.write(rd / 'e4_result.json', r)
        assert any('n_prompts 127' in p for p in audit_runs.audit('eval', cp, str(tree), b, rel)[0])


@test
def t9_intake_finds_cells():
    with tempfile.TemporaryDirectory() as tmp:
        ref = C.read(HERE / 'data/paper_reference.json')
        rec = {}
        for d in C.TASKS:
            for s in C.SEEDS:
                c = ref['cells']['sd2ft_kl'][d][str(s)]
                rec[f'res/sd2ft_{d}_{s}.json'] = dict(metrics=dict(tok_s=round(c['tps'], 2), tau=c['tau']), cfg=dict(lr=2e-5, grad_clip=0.5))
        rec['data/gsm8k_train.json'] = [dict(i=i) for i in range(4096)]
        rec['data/gsm8k_eval.json'] = [dict(i=i) for i in range(128)]
        for k, v in rec.items():
            p = Path(tmp) / 'tree' / k; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(v))
        (Path(tmp) / 'tree/train.py').write_text('import argparse\np=argparse.ArgumentParser()\np.add_argument("--objective", choices=["auf","kl"])\n'
                                                  'def auf_loss(x):\n    return x\n# steering W_hml kl_div\n')
        import intake_partner as I
        out = Path(tmp) / 'pkg'
        (out / 'data').mkdir(parents=True); (out / 'data/paper_reference.json').write_text((HERE / 'data/paper_reference.json').read_text())
        old = I.PKG; I.PKG = out
        argv = sys.argv
        try:
            sys.argv = ['intake_partner.py', '--tree', str(Path(tmp) / 'tree')]
            with contextlib.redirect_stdout(io.StringIO()):
                I.main()
        finally:
            I.PKG = old; sys.argv = argv
        rep = C.read(out / 'intake/intake_report.json')['requirements']
        loc = rep['R3_eval_records']['located']
        assert all(f'sd2ft_kl/{d}/{s}' in loc for d in C.TASKS for s in C.SEEDS), sorted(loc)[:5]
        assert rep['R3_eval_records']['missing']['sd2ft_kl'] == []
        assert {x['records'] for x in rep['R4_data']['files_with_4096_or_128_records']} == {128, 4096}
        assert 'train.py' in rep['R7_auf']['files'] and rep['R2_fit_records']['sd2ft_like']


@test
def t10_jobs():
    import make_jobs
    J = make_jobs.jobs(C.NODE)
    e = __import__('costs').estimate()
    for t, j in J.items():
        txt = j['text']
        assert f'#SBATCH --nodelist={C.NODE}' in txt and C.NODE == 'node09' and '#SBATCH --account=priyesh.shukla' in txt and 'scancel' not in txt
        assert ('/e4_run.py ' in txt) or ('/e4_stage.py' in txt), t
        assert j['limit'] >= 2 * j['est'] - 1e-9 or j['stage'] == 'stage', (t, j['limit'], j['est'])
        if j['res']['gpus'] == 0:
            assert j['res']['cpus'] <= 2 and int(j['res']['mem'].rstrip('G')) <= 16
        assert int(j['res']['mem'].rstrip('G')) <= 8 * j['res']['cpus'], t   # u22: >= 1 CPU per 8 GB
    for stage in make_jobs.STAGE_ORDER:
        lanes = make_jobs.lane_plan(J, stage)
        assert sum(max((J[t]['gpus'] for t in l), default=0) for l in lanes) <= 4, stage
    n = {s: sum(1 for j in J.values() if j['stage'] == s) for s in make_jobs.STAGE_ORDER}
    assert n['fit'] == 18 and n['eval'] == 36 and n['retime'] == 18 and n['relayspec_refit'] == 9 and n['eval_preflight'] == 12, n
    assert e['totals']['core'] <= 16.0, e['totals']


@test
def t11_policy():
    pol = C.read(HERE / 'execution_policy.json')
    assert set(k for k in pol if k != 'note') == set(C.POLICY_KEYS)
    assert all(pol[k] is False for k in C.POLICY_KEYS)



PARTNER = HERE / 'sources/partner_tree'


@test
def t12_rebinding_real_sources():
    b = C.read(HERE / 'binding/partner_binding.json')
    dummy = {'{PARTNER}': '/e4/p', '{RUN}': '/e4/r', '{FIT}': '/e4/f', '{FEATURES}': '/e4/c', '{MODELS}': '/e4/m',
             '{NODE_RUNS}': '/e4', '{PKG}': '/e4', '{TASK}': 't', '{SEED}': '0', '{ARM}': 'a'}
    keys = {'common'} | set(b['path_rebind']['by_cell'])
    for key in keys:
        stage, arm = key.split('/') if '/' in key else ('fit', 'sd2ft_auf')
        rules = bl.merged_rules(b, stage, arm)
        for f in b['exec_files']:
            src = (PARTNER / f).read_text()
            rs = [dict(r, new=bl.resolve([r['new']], dummy)[0]) for r in rules.get(f, [])]
            new, rep = bl.prepare_partner_source(src, rs)
            assert rep['rebind']['rebound'] == sum(r['count'] for r in rs) and not rep['forbidden'], (key, f, rep)
    src = (PARTNER / 'eval_speedup.py').read_text()
    rs = [dict(r, new=bl.resolve([r['new']], dummy)[0]) for r in bl.merged_rules(b, 'eval', 'sd2ft_auf')['eval_speedup.py']]
    new = bl.ast_rebind(src, rs)
    assert bl.ast_rebind_diff(src, new, rs)[0]
    assert not bl.ast_rebind_diff(src, new.replace('max_new_tokens=32', 'max_new_tokens=33'), rs)[0]       # extra code change
    assert not bl.ast_rebind_diff(src, new.replace("'/e4/r/results'", "'/e4/r/other'"), rs)[0]           # different target
    assert not bl.ast_rebind_diff(src, new, rs[:-1])[0]                                                   # unlisted constant change
    try:
        bl.ast_rebind(src, [dict(rs[0], count=2)]); raise AssertionError('count mismatch not caught')
    except ValueError:
        pass
    try:
        bl.prepare_partner_source(src, [r for r in rs if r['scope'] != 'assign:OUT_FULL']); raise AssertionError('literal kept')
    except ValueError as e:
        assert '/tmp/mukund.hebbar/sd2_full_ckpts' in str(e)


TOY_BUILD = 'from pathlib import Path\nROOT = Path.home() / "sd2_baseline"\nOUT = Path("/tmp/mukund.hebbar/toy_out")\n'
TOY_MAIN = ('"""toy"""\nimport sys, json\nimport toybuild\nfrom pathlib import Path\nRES = Path("/tmp/mukund.hebbar/res")\n'
            'def main():\n    print(json.dumps(dict(root=str(toybuild.ROOT), out=str(toybuild.OUT), res=str(RES), file=__file__, argv=sys.argv)))\n'
            'if __name__ == "__main__":\n    main()\n')
TOY_BAD = 'from pathlib import Path\nX = Path("/tmp/mukund.hebbar/elsewhere")\n'


@test
def t13_partner_exec_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'partner'; root.mkdir()
        (root / 'toybuild.py').write_text(TOY_BUILD); (root / 'toymain.py').write_text(TOY_MAIN)
        (root / 'toybad.py').write_text(TOY_BAD); (root / 'toymain_bad.py').write_text('import toybad\n')
        run = Path(tmp) / 'run'
        rules = {'toybuild.py': [dict(scope='assign:ROOT', value='sd2_baseline', new=str(root), count=1, role='root'),
                                 dict(scope='assign:OUT', value='/tmp/mukund.hebbar/toy_out', new=f'{run}/out', count=1, role='write')],
                 'toymain.py': [dict(scope='assign:RES', value='/tmp/mukund.hebbar/res', new=f'{run}/res', count=1, role='write')]}
        spec = Path(tmp) / 'rebind.json'; spec.write_text(json.dumps(dict(partner=str(root), rules=rules, loss=None)))
        before = sorted((p.name, p.stat().st_mtime_ns) for p in root.iterdir())
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        r = subprocess.run([sys.executable, str(HERE / 'e4_partner_exec.py'), '--spec', str(spec), '--', str(root / 'toymain.py'), '--x', '1'],
                           capture_output=True, text=True, env=env, cwd=tmp)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert out == dict(root=str(root), out=f'{run}/out', res=f'{run}/res', file=str(root / 'toymain.py'),
                           argv=[str(root / 'toymain.py'), '--x', '1']), (out, r.stderr[-800:])
        assert 'E4_PARTNER_EXEC' in r.stderr
        assert sorted((p.name, p.stat().st_mtime_ns) for p in root.iterdir()) == before
        r = subprocess.run([sys.executable, str(HERE / 'e4_partner_exec.py'), '--spec', str(spec), '--', str(root / 'toymain_bad.py')],
                           capture_output=True, text=True, env=env, cwd=tmp)
        assert r.returncode != 0 and 'partner locations remain' in r.stderr, r.stderr[-800:]


@test
def t14_real_binding_passes():
    import bind_check
    b = bl.load_binding(HERE / 'binding/partner_binding.json')
    P, rep = bind_check.check(b, str(PARTNER), False)
    assert P == [], P[:5]
    assert rep['ast']['omnidraft_auf']['ok'] and rep['waived'] == [dict(cell='eval/sd2ft_auf/gsm8k/44', options=['--no-cache'])]
    assert C.PAPER_RECIPE['sd2ft_kl']['trainable_params'] == 581_996_800

def main():
    for k, v in RESULTS.items():
        print(f'{k:32s} {v}')
    ok = all(v == 'PASS' for v in RESULTS.values())
    C.write(HERE / 'audit/cpu_tests.json', dict(results=RESULTS, passed=ok, python=sys.version.split()[0]))
    print('ALL_TESTS_PASSED' if ok else 'TESTS_FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
