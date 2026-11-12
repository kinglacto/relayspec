#!/usr/bin/env python3
"""Amendment A1 tests (local; temporary files only under --tmp, an empty directory OUTSIDE the repository; nothing is
removed). Re-runs the prepared test_cpu.py tests T1-T8, T10, T11 with their temporary folder redirected (T9 is replaced by
A3 because CPU jobs now use 15G) and adds:

A1  shard_rows partitions the frozen order; shard_writer redirects the canonical summary and skips an identical contract.
A2  finalize_generation: writes run_pair_collection's summary only when every rollout matches; refuses a second write and a
    missing/short shard.
A3  make_jobs: every stage renders with a bundle into jobs_run/, bash -n, sha/lock/required-files lines, CPU jobs 2 CPUs/15G,
    shard counts, dependencies, refusal of an existing folder.
A4  e7_closed_form end to end on synthetic features (local GPU if present, else skipped): the paper's regression.py and
    diagnose.py run through the wrapper; CF equals an independent float64 recomputation of the weighted least squares and of
    the fused-context error; run folders are never reused.
A5  e7_proxy.closed_form reads a release and checks the diagnostics sha; aggregate scores the CF ranking.

  python3 -B test_a1.py --tmp <dir>   -> <dir>/a1_tests.json (copied to audit/a1_tests_<stamp>.json by the operator)
"""
import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

RESULTS = {}


def run(name, fn):
    try:
        fn()
        RESULTS[name] = 'PASS'
    except (Exception, SystemExit):
        RESULTS[name] = 'FAIL\n' + traceback.format_exc()


def A1_shards():
    import e7_collect as C
    rows = [dict(id=i) for i in range(103)]
    parts = [C.shard_rows(rows, k, 4) for k in range(4)]
    assert sorted(r['id'] for p in parts for r in p) == list(range(103)) and all(parts)
    assert C.shard_rows(rows, 0, 1) == rows
    for bad in ((4, 4), (-1, 2), (0, 0)):
        try:
            C.shard_rows(rows, *bad); raise AssertionError(bad)
        except RuntimeError:
            pass
    calls = []
    w = C.shard_writer(lambda p, v: calls.append((Path(p).name, v)), 2, 4, 'generation_summary.json')
    w(TMP / 'x' / 'generation_summary.json', 1)
    w(TMP / 'x' / 'rollouts' / 'a.json', 2)
    (TMP / 'x').mkdir(parents=True, exist_ok=True)
    (TMP / 'x' / 'contract.json').write_text(json.dumps({'a': 1}))
    w(TMP / 'x' / 'contract.json', {'a': 1})
    assert calls == [('generation_summary_shard02of04.json', 1), ('a.json', 2)], calls
    try:
        w(TMP / 'x' / 'contract.json', {'a': 2}); raise AssertionError('differing contract accepted')
    except RuntimeError:
        pass


def A2_finalize():
    import e7_collect as C
    rpc = C.rpc
    folder = TMP / 'fin' / 'key0'
    (folder / 'rollouts').mkdir(parents=True)
    prepared = [dict(id=f'r{i}', prompt_token_ids=[1, i]) for i in range(10)]
    for r in prepared:
        rpc.write(folder / 'rollouts' / f"{rpc.digest(r['id'])}.json",
                  dict(r, output_ids=[5, 6], full_ids=r['prompt_token_ids'] + [5, 6], contract='key0'))
    saved = C.prepare, E.require_release
    C.prepare = lambda pair, domain, pre: (None, None, prepared, {}, 'key0', folder)
    E.require_release = lambda *a, **k: {}
    os.environ['SLURM_JOB_ID'] = 'test'
    try:
        for k in range(3):
            if k < 2:
                rpc.write(folder / f'generation_summary_shard{k:02d}of03.json',
                          dict(complete=True, preflight=False, records=len(C.shard_rows(prepared, k, 3)), contract='key0', gpu_job_id=str(k)))
        try:
            C.finalize_generation(3); raise AssertionError('missing shard accepted')
        except (FileNotFoundError, RuntimeError):
            pass
        rpc.write(folder / 'generation_summary_shard02of03.json', dict(complete=True, preflight=False, records=3, contract='key0', gpu_job_id='2'))
        C.finalize_generation(3)
        s = json.loads((folder / 'generation_summary.json').read_text())
        assert s['complete'] and s['records'] == 10 and s['contract'] == 'key0' and s['shards'] == 3 and not s['preflight'], s
        try:
            C.finalize_generation(3); raise AssertionError('overwrite accepted')
        except RuntimeError:
            pass
        # a corrupted rollout must fail
        folder2 = TMP / 'fin' / 'key1'
        (folder2 / 'rollouts').mkdir(parents=True)
        for r in prepared:
            rpc.write(folder2 / 'rollouts' / f"{rpc.digest(r['id'])}.json", dict(r, output_ids=[5], full_ids=[9], contract='key1'))
        C.prepare = lambda pair, domain, pre: (None, None, prepared, {}, 'key1', folder2)
        rpc.write(folder2 / 'generation_summary_shard00of01.json', dict(complete=True, preflight=False, records=10, contract='key1', gpu_job_id='0'))
        try:
            C.finalize_generation(1); raise AssertionError('corrupt rollout accepted')
        except RuntimeError:
            pass
    finally:
        C.prepare, E.require_release = saved
        os.environ.pop('SLURM_JOB_ID', None)


def A3_make_jobs():
    import make_jobs as M
    bundle = dict(version='v99', base='e7_base_v99.tar', base_sha256='a' * 64, state='e7_state_v99.tar', state_sha256='b' * 64)
    old = M.HERE
    M.HERE = TMP / 'mj'
    try:
        for stage in M.STAGES:
            M.OPTS.update(gen_shards=4, align_shards=20, capture_shards=3, attempt=1)
            sched = M.render(stage, 'node08', 4, list(E.TASKS), bundle, 't')
            root = TMP / 'mj' / 'jobs_run' / f'{stage}_t'
            files = sorted((root / stage).glob('*.sbatch'))
            assert len(files) == sched['jobs'] > 0
            for f in files:
                txt = f.read_text()
                assert subprocess.run(['bash', '-n', str(f)]).returncode == 0
                assert f'{"a" * 64}  {E.BUNDLE_DIR}/e7_base_v99.tar' in txt and 'required_files.sha256' in txt and 'REQUIRED_FILES_CHECK_FAILED' in txt
                assert txt.index('tar -xf ' + E.BUNDLE_DIR + '/e7_base_v99.tar') < txt.index('tar -xf ' + E.BUNDLE_DIR + '/e7_state_v99.tar') < txt.index('required_files.sha256"')
                assert '--output=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/' in txt and 'scancel' not in txt and 'rm ' not in txt
            for j in sched['job_table']:
                assert j['gpus'] or (j['cpus'] == 2 and j['mem'] == '15G'), j
            sub = (root / f'submit_{stage}.sh').read_text()
            assert subprocess.run(['bash', '-n', str(root / f'submit_{stage}.sh')]).returncode == 0 and sub.count('sbatch --parsable') == sched['jobs']
            if stage == 'a2':
                assert sched['jobs'] == 6 and sched['gpu_jobs'] == 4 and 'afterok:${ID[gen_s00]}:${ID[gen_s01]}:${ID[gen_s02]}:${ID[gen_s03]}' in sub
                assert 'sleep 135' in (root / 'a2/gen_s03.sbatch').read_text()
            if stage == 'a4':
                assert sched['jobs'] == 20 and len(sched['lane_plan'][2]['lanes']) == 20
            if stage == 'a5T5':
                assert sched['jobs'] == 4 and 'cap_T5_final' in sub and '--shard-count 3' in (root / 'a5T5/cap_T5_s02.sbatch').read_text()
            if stage == 'cfT3':
                t = (root / 'cfT3/cf_T3.sbatch').read_text()
                assert 'build_manifest.py --pair T3' in t and 'e7_closed_form.py --pair T3 --attempt 1' in t
            try:
                M.render(stage, 'node08', 4, list(E.TASKS), bundle, 't'); raise AssertionError('existing folder accepted')
            except SystemExit:
                pass
    finally:
        M.HERE = old


CF_SCRIPT = r'''
import json, os, sys, hashlib
from pathlib import Path
sys.dont_write_bytecode = True
PKG, TMP = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(PKG))
import torch
from safetensors.torch import save_file
import common_e7 as E
torch.manual_seed(0)
dt, ds, eps = 12, 10, 1e-6
draft = TMP / 'draft'; draft.mkdir(parents=True)
fusion = torch.randn(ds, 5 * ds); gain = torch.rand(ds) + 0.5
save_file({'fc.weight': fusion.contiguous(), 'hidden_norm.weight': gain.contiguous()}, str(draft / 'model.safetensors'))
(draft / 'config.json').write_text(json.dumps({'rms_norm_eps': eps}))
cfg = dict(E.config('T5'), target_width_expected=dt, source_width_expected=ds, source_draft=str(draft))
here = TMP / 'here'
key = 'k' * 64
feats = here / 'preflight_pair_collection' / 'T3' / 'math' / key / 'capture_T5' / 'features'; feats.mkdir(parents=True)
(here / 'validation').mkdir(parents=True)
(here / 'validation' / f'pair_collection_T3_math_{key}_release.json').write_text(json.dumps(dict(passed=True, manual_audit=True, contract=key)))
Wtrue = torch.randn(5, ds, dt)
recs = []
for i in range(5):
    n = 30 + 7 * i
    x = torch.randn(n, 5 * dt)
    y = torch.einsum('nid,iod->nio', x.reshape(n, 5, dt), Wtrue).reshape(n, 5 * ds) + 0.3 * torch.randn(n, 5 * ds)
    rid = f'rec{i}'; s = E.stem(rid)
    torch.save(dict(id=rid, features=x.bfloat16(), positions=list(range(n)), fingerprint=key), feats / f'{s}_target.pt')
    torch.save(dict(id=rid, features=y.bfloat16(), positions=list(range(n)), fingerprint=key), feats / f'{s}_source.pt')
    recs.append((x.bfloat16().double(), y.bfloat16().double()))
import e7_closed_form as C
C.HERE = here; C.CF = here / 'closed_form'
E.guard = lambda flag: None
E.node_report = lambda rel, v: E.write(here / 'node_reports' / rel, v)
os.environ['SLURM_JOB_ID'] = 'local-test'
C.paper_bridge.redirect_read = lambda original: (lambda p: dict(cfg) if str(p).endswith('configs/T5.json') else original(p))
sys.argv = ['e7_closed_form.py', '--pair', 'T5', '--preflight', '--attempt', '7']
C.main()
out = here / 'closed_form' / 'preflight' / E.cf_run('T5', True, 7)
diag = json.loads((out / 'objective_diagnostics.json').read_text())
# independent float64 reference: weighted LS per stream, then the fused-context error
W = []
for i in range(5):
    A = torch.zeros(dt, dt, dtype=torch.float64); Cm = torch.zeros(ds, dt, dtype=torch.float64)
    for x, y in recs:
        xi, yi = x[:, i*dt:(i+1)*dt], y[:, i*ds:(i+1)*ds]
        a = 1.0 / (len(x) * (yi.square().sum(-1) + 1e-6))
        A += xi.T @ (xi * a[:, None]); Cm += yi.T @ (xi * a[:, None])
    W.append(Cm @ torch.linalg.pinv(A))
W = torch.stack(W).float()
rel = lambda l, r: (l - r).square().sum(-1) / (r.square().sum(-1) + 1e-6)
norm = lambda v: v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * gain
ctx, fe = [], []
for x, y in recs:
    x = x.float().reshape(len(x), 5, dt); y = y.float().reshape(len(y), 5, ds)
    z = torch.einsum('nid,iod->nio', x, W)
    fe.append(float(rel(z, y).mean(-1).mean()))
    ctx.append(float(rel(norm(z.reshape(len(x), 5 * ds) @ fusion.T), norm(y.reshape(len(y), 5 * ds) @ fusion.T)).mean()))
ref_ctx, ref_fe = sum(ctx) / 5, sum(fe) / 5
assert abs(diag['fused_context_loss'] - ref_ctx) < 1e-4 * max(1, ref_ctx), (diag, ref_ctx)
assert abs(diag['feature_loss'] - ref_fe) < 1e-4 * max(1, ref_fe), (diag, ref_fe)
rep = json.loads((here / 'node_reports' / 'closed_form' / f"{E.cf_run('T5', True, 7)}.json").read_text())
assert rep['CF'] == diag['fused_context_loss'] and rep['records'] == 5
try:
    sys.argv = ['e7_closed_form.py', '--pair', 'T5', '--preflight', '--attempt', '7']
    C.main(); raise AssertionError('run folder reused')
except RuntimeError as e:
    assert 'exists' in str(e)
print('CF_TEST_OK', diag['fused_context_loss'], ref_ctx, diag['feature_loss'], ref_fe)
'''


def A4_closed_form():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('SKIPPED: no local GPU')
    d = TMP / 'cf'
    d.mkdir()
    (d / 'cf_test.py').write_text(CF_SCRIPT)
    r = subprocess.run([sys.executable, '-B', str(d / 'cf_test.py'), str(HERE), str(d)], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    assert 'CF_TEST_OK' in r.stdout, r.stdout[-3000:] + r.stderr[-6000:]
    RESULTS['A4_detail'] = r.stdout.strip().splitlines()[-1]


def A5_proxy_aggregate():
    import e7_proxy as P
    here = TMP / 'px'
    diag = here / 'closed_form/fits/run' / 'objective_diagnostics.json'
    E.write(diag, dict(complete=True, pair='T3', records=E.COUNT, preflight=False, fused_context_loss=0.25, feature_loss=0.2))
    rel = dict(passed=True, manual_audit=True, folder='closed_form/fits/run', objective_diagnostics_sha256=E.sha(diag))
    E.write(here / 'validation/closed_form_T3_release.json', rel)
    old = P.HERE, E.HERE
    P.HERE = here; E.HERE = here
    try:
        out = P.closed_form('T3', False)
        assert out['CF'] == 0.25 and out['CF_feature'] == 0.2
        diag.write_text(diag.read_text().replace('0.25', '0.26'))
        try:
            P.closed_form('T3', False); raise AssertionError('changed diagnostics accepted')
        except RuntimeError:
            pass
    finally:
        P.HERE, E.HERE = old
    # aggregate: CF ranking scored with the same rule
    import test_cpu as T
    base = {t: 100.0 for t in E.TASKS}
    root = TMP / 'agg_cf'
    T.synth_copy(root, {'T3': {t: 120.0 for t in E.TASKS}, 'T5': base}, {p: {t: 4.0 for t in E.TASKS} for p in E.PAIRS}, 'T3')
    r = json.loads((root / 'validation/proxy_release.json').read_text())
    r['prediction'].update(by_closed_form='T5', by_P2='T3', by_step256='T3', by_final_objective='T3')
    (root / 'validation/proxy_release.json').write_text(json.dumps(r))
    p = subprocess.run([sys.executable, '-B', str(HERE / 'aggregate.py'), str(root), str(root)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    res = json.loads((root / 'results.json').read_text())
    pr = res['proxy_rankings']
    assert pr['P1']['throughput_verdict'] == 'CONFIRMED' and pr['CF']['throughput_verdict'] == 'REFUTED'
    assert pr['CF']['same_as_hm_tps_winner'] is False and pr['P1']['per_workload_tps'] == {t: True for t in E.TASKS}


def main():
    global TMP
    ap = argparse.ArgumentParser(); ap.add_argument('--tmp', required=True); a = ap.parse_args()
    TMP = Path(a.tmp)
    assert not TMP.exists() or not any(TMP.iterdir()), 'use an empty directory'
    assert E.ROOT not in TMP.resolve().parents
    TMP.mkdir(parents=True, exist_ok=True)
    import test_cpu as T
    T.TMP = TMP / 'prepared'
    T.TMP.mkdir()
    for t in (T.T1_static, T.T2_bridge_semantics, T.T3_prepare_equivalence, T.T4_alignment_memo, T.T5_probe, T.T6_proxy_matches_objective,
              T.T7_aggregate_decision, T.T8_release_derivation, T.T10_policy_guards_argv, T.T11_node_check_local):
        t()
    RESULTS.update({f'prepared_{k}': v for k, v in T.RESULTS.items()})
    for name, fn in (('A1_shards', A1_shards), ('A2_finalize', A2_finalize), ('A3_make_jobs', A3_make_jobs), ('A4_closed_form', A4_closed_form),
                     ('A5_proxy_aggregate', A5_proxy_aggregate)):
        run(name, fn)
    passed = sum(v == 'PASS' for k, v in RESULTS.items() if not k.endswith('_detail'))
    total = sum(1 for k in RESULTS if not k.endswith('_detail'))
    E.write(TMP / 'a1_tests.json', dict(passed=passed, total=total, results=RESULTS))
    for k, v in RESULTS.items():
        print(k, v if v == 'PASS' or k.endswith('_detail') else v[:3000])
    print(f'{passed}/{total} PASS')
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
