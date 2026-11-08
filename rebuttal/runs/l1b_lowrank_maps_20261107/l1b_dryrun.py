#!/usr/bin/env python3
"""End-to-end dry run of every CPU tool of this package on SYNTHETIC node outputs, in an isolated scratch root (CPU,
local; writes nothing inside the repository). Writes audit/dryrun.json in the real package.

  python3 -B l1b_dryrun.py --tmp <scratch directory outside the repository>

The scratch root mirrors the repository: this package is COPIED there; L1, L45, experiments/ and model_staging/ are
symlinked (read-only use). Synthetic node outputs (PCA comparison, fit-preflight summaries whose contracts are built
with the audits' own formula and whose step-1 losses equal L1's/L45's references, evaluation records with the paper's
prompt tokens / L1's dev tokens, export indexes) are generated gate by gate, and the real tools run in runbook order:
audit_pca -> audit_fits preflight -> audit_evals preflight -> audit_evals dev -> select -> audit_fits final ->
jobs final_fit -> audit_evals test/ref -> jobs test/ref_eval -> bind -> audit_fits s2_preflight/s2_release ->
jobs s2_fit -> audit_evals s2 -> jobs s2_eval -> aggregate -> verify. Negative checks: a mapsdelta preflight whose
step-1 loss is off by one float ulp, and an evaluation preflight whose contract lacks the l1b code entry, are refused.
This proves the plumbing (file names, keys, plans, releases, job rendering, aggregation), not any result.
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

ME = Path(__file__).resolve()
REAL_PKG = ME.parent
REAL_ROOT = REAL_PKG.parents[2]
PKG_REL = 'rebuttal/runs/l1b_lowrank_maps_20261107'


def build_root(tmp):
    root = tmp / 'root'
    if root.exists():
        shutil.rmtree(root)
    (root / 'rebuttal/runs').mkdir(parents=True)
    for rel in ('experiments', 'model_staging', 'rebuttal/runs/l1_lora_sweep_20261107', 'rebuttal/runs/l45_maps_vs_lora_20261107'):
        (root / rel).symlink_to(REAL_ROOT / rel)
    pkg = root / PKG_REL
    pkg.mkdir()
    for f in REAL_PKG.iterdir():
        if f.is_file() and f.suffix in ('.py', '.json'):
            shutil.copy2(f, pkg / f.name)
    for d in ('validation', 'audit', 'jobs'):
        (pkg / d).mkdir()
    return root, pkg


def inside(src):
    """Runs in the COPY (PKG = scratch copy). Generates synthetic outputs and runs the tools."""
    pkg = Path(__file__).resolve().parent
    sys.path.insert(0, str(pkg))
    import common_l1b as c
    log = []

    def tool(*args, expect=None):
        r = subprocess.run([sys.executable, '-B', *args], cwd=pkg, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        out = r.stdout + r.stderr
        ok = r.returncode == 0 and (expect is None or expect in out)
        log.append(dict(cmd=' '.join(args), ok=ok, tail=out.strip().splitlines()[-3:] if out.strip() else []))
        print(('OK   ' if ok else 'FAIL ') + ' '.join(args), '|', (out.strip().splitlines() or [''])[-1][:160], flush=True)
        if not ok:
            print(out[-3000:])
            raise SystemExit('dry run failed')
        return out

    rng = random.Random(0)

    def rows(ids_inputs, n, tps):
        out = []
        for i, (rid, inp) in enumerate(ids_inputs[:n]):
            toks = 40 + (i % 7)
            out.append(dict(id=rid, input_ids=inp, output_ids=list(range(toks)), seconds=toks / (tps * (1 + 0.01 * rng.random())),
                            acceptance_lengths=[4, 5, 6], finish_reason='stop'))
        return out

    def put_eval(folder, contract, rws, workers=1, worker=0, preflight=False):
        key = c.digest(contract)
        c.write(src / folder / key / 'part0.json', dict(contract=contract, key=key, rows=rws, complete=True, worker=worker,
                                                       workers=workers, preflight=preflight))
        return key

    # ---------------------------------------------------------------- G1 PCA
    c.write(src / 's1/pca_compare.json', dict(topk=768, pca_py_sha256='f558f26df2100e2fa378c9d4fbb29bb1efa04c8a7d3f6d43fa5c4032f17d424c', domains={
        d: dict(sha256=c.digest(['pca', d]), basis_shape=[5, 2560, 768], basis_dtype='torch.float32', l1_basis_shape=[5, 2560, 128],
                eigenvalues_identical=True, eigenvalues_max_rel_diff=0.0, first128_identical=True, first128_max_abs_diff=0.0,
                first128_min_abs_cosine=1.0, orthogonality_error=7e-7,
                validation=dict(samples=12288, positions='response first/midpoint/last', uncentered=True, orthogonality_error=7e-7))
        for d in c.DOMAINS}))
    tool('l1b_audit_pca.py', str(src), expect='PCA RELEASED')
    # ---------------------------------------------------------------- G2 preflights
    import l1b_audit_fits as af
    import l1b_audit_evals as ae
    l1_pf = {x['run']: x['loss'] for x in c.read(c.L1 / 'audit/fit_preflight_audit.json')['cases']}
    l45_pf = {x['run']: x['loss'] for x in c.read(c.L45 / 'audit/fit_preflight_audit.json')['cases']}
    pins = af.l1_audit.paper_pins('maps_full')

    def summary(stage, d, kind, n, loss):
        mc = af.manifest_contract(stage, d, 43 if stage == 1 else n)
        steps = 512 if stage == 1 else n // 8
        hist = [dict(step=t, total_steps=2, loss=loss[t - 1], seconds=1.0 * t,
                     lr=1e-3 * min(1, t / (.05 * steps)) * .5 * (1 + math.cos(math.pi * max(0, (t - .05 * steps) / (.95 * steps))))) for t in (1, 2)]
        return dict(complete=True, preflight=True, contract=c.digest(af.contract(stage, mc, kind, '1e-3', pins)), training_seconds=2.0,
                    training_gpu_hours=0.001, updates=2, source_hashes=pins, manifest_contract=mc,
                    recipe=dict(examples=4096 if stage == 1 else n, epochs=1, lr=1e-3, anchors=32, global_batch=8, microbatch=2,
                                accumulation=2, seed=42, objective='auf'),
                    trainable_parameters=c.KIND_PARAMS[kind], finite_gradients=True, frozen_parameters_unchanged=True,
                    peak_gpu_bytes=1, history=hist)

    def put_preflight(rid, s):
        c.write(src / 'preflight' / rid / 'summary.json', s)
        c.write(src / 'preflight' / rid / 'export/config.json', {})
    for d in c.DOMAINS:
        ref = l1_pf[c.run_id(d, 43, 'maps_full', '1e-3')]
        for kind in c.S1_KINDS + ['maps_full']:
            loss = ref if kind in c.DELTA_KINDS + ['maps_full'] else [2.0, 1.5]
            put_preflight(c.run_id(d, 43, kind, '1e-3'), summary(1, d, kind, None, loss))
    # negative: one ulp off -> refused
    bad = c.run_id('kicad', 43, 'mapsdelta_r384', '1e-3')
    s = c.read(src / 'preflight' / bad / 'summary.json'); good_loss = s['history'][0]['loss']
    s['history'][0]['loss'] = math.nextafter(good_loss, 10.0); c.write(src / 'preflight' / bad / 'summary.json', s)
    tool('l1b_audit_fits.py', '--stage', 'preflight', str(src), expect='NOT RELEASED')
    s['history'][0]['loss'] = good_loss; c.write(src / 'preflight' / bad / 'summary.json', s)
    tool('l1b_audit_fits.py', '--stage', 'preflight', str(src), expect='RELEASED 60 sweep fits')
    refs = ae.l1_audit.paper_refs()
    pf_ck = c.digest('preflight-export')
    for d in c.DOMAINS:
        for method in ('native', 'mapped'):
            con = ae.predicted(d, 'test', method, pf_ck if method == 'mapped' else None)
            pin = refs[(d, method)][0][2]
            put_eval('preflight_eval', con, rows(list(pin.items()), 8, 100.0), preflight=True)
    # negative: an evaluation-preflight contract without the l1b code entry -> refused
    con = ae.predicted('math', 'test', 'native'); con['code'].pop('l1b/l1b_eval.py')
    k_bad = put_eval('preflight_eval', con, rows(list(refs[('math', 'native')][0][2].items()), 8, 100.0), preflight=True)
    tool('l1b_audit_evals.py', '--stage', 'preflight', str(src), expect='NOT RELEASED')
    shutil.rmtree(src / 'preflight_eval' / k_bad)
    tool('l1b_audit_evals.py', '--stage', 'preflight', str(src), expect='RELEASED 9 native')
    tool('l1b_jobs.py', '--stage', 'renderable')
    # ---------------------------------------------------------------- G3 sweep -> dev releases
    def put_index(rid, secs=100.0):
        c.write(src / 'fits_index' / f'{rid}.json', dict(passed=True, run=rid, export_sha256=c.digest(['export', rid]), training_seconds=secs))
    for d in c.DOMAINS:
        for k in c.S1_KINDS:
            for lr in c.LRS:
                put_index(c.run_id(d, 43, k, lr))
    tool('l1b_audit_evals.py', '--stage', 'dev', str(src), expect='releases staged for 60')
    # ---------------------------------------------------------------- G4 dev evals -> selection
    prov = c.read(c.L1 / 'data/dev/dev_provenance.json')['domains']
    tpl = c.read(pkg / 'validation/eval_templates.json')
    dev_plan = c.read(pkg / 'validation/dev_plan.json')
    for rid, e in dev_plan.items():
        d, _, kind, lr, _ = c.parse_run(rid)
        con = json.loads(json.dumps(tpl[f'{d}/dev/mapped'])); con['checkpoint_sha'] = e['export_sha256']; con['timing_pass'] = 0
        tps = 100 + 10 * list(c.LRS).index(lr) + (5 if kind.startswith('mapsdelta') else 0)
        ids = [(i, prov[d]['dev_prompt_token_ids'][i]) for i in prov[d]['dev_ids']]
        assert put_eval('evaluations', con, rows(ids, 64, tps), workers=2, worker=0) == e['keys'][0]
    tool('l1b_select.py', str(src))
    tool('l1b_audit_fits.py', '--stage', 'final', expect='RELEASED 15 final fits')
    tool('l1b_jobs.py', '--stage', 'final_fit')
    chosen = c.read(pkg / 'selection.json')['chosen']
    for d in c.DOMAINS:
        for k in c.S1_KINDS:
            put_index(c.run_id(d, 44, k, chosen[k][d]))
    tool('l1b_audit_evals.py', '--stage', 'test', str(src), expect='releases staged for 30')
    tool('l1b_audit_evals.py', '--stage', 'ref', expect='RELEASED 7')
    tool('l1b_jobs.py', '--stage', 'test')
    tool('l1b_jobs.py', '--stage', 'ref_eval')
    # ---------------------------------------------------------------- G6 test + ref evaluations
    paper_in = {d: list(refs[(d, 'native')][0][2].items()) for d in c.DOMAINS}
    for name, scale in (('test_plan.json', 1.4), ('ref_plan.json', 1.2)):
        for rid, e in c.read(pkg / 'validation' / name).items():
            d = rid.split('_')[1]
            for key, p in zip(e['keys'], e['passes']):
                con = json.loads(json.dumps(tpl[f'{d}/test/mapped'])); con['checkpoint_sha'] = e['export_sha256']; con['timing_pass'] = p
                assert put_eval('evaluations', con, rows(paper_in[d], 128, 130 * scale)) == key
    for k, e in c.read(pkg / 'validation/native_plan.json').items():
        d, p = k.split('_')[1], int(k[-1])
        con = json.loads(json.dumps(tpl[f'{d}/test/native'])); con['timing_pass'] = p
        assert put_eval('evaluations', con, rows(paper_in[d], 128, 130)) == e['keys'][0]
    # ---------------------------------------------------------------- G7/G8 stage 2
    tool('l1b_bind.py', expect='S2 BOUND')
    for d, kind, n in c.S2_PREFLIGHTS:
        ref = l45_pf[c.s2_run(d, 'maps_full' if kind in c.DELTA_KINDS else 'body_r128', '1e-3', n)]
        put_preflight(c.s2_run(d, kind, '1e-3', n), summary(2, d, kind, n, ref))
    tool('l1b_audit_fits.py', '--stage', 's2_preflight', str(src), expect='S2_FIT_PREFLIGHTS_PASSED')
    tool('l1b_audit_fits.py', '--stage', 's2_release', expect='RELEASED 39 stage-2 fits')
    tool('l1b_jobs.py', '--stage', 's2_fit')
    lr = c.read(pkg / 'validation/s2_binding.json')['lr']
    for d, kind, n in c.S2_CELLS:
        put_index(c.s2_run(d, kind, lr[kind][d], n), secs=n / 40)
    tool('l1b_audit_evals.py', '--stage', 's2', str(src), expect='releases staged for 39')
    tool('l1b_jobs.py', '--stage', 's2_eval')
    for rid, e in c.read(pkg / 'validation/s2_plan.json').items():
        d, _, kind, _, n = c.parse_run(rid)
        con = json.loads(json.dumps(tpl[f'{d}/test/mapped'])); con['checkpoint_sha'] = e['export_sha256']; con['timing_pass'] = 0
        assert put_eval('evaluations', con, rows(paper_in[d], 128, 130 * (1 + 0.1 * math.log2(n) / 11))) == e['keys'][0]
    # ---------------------------------------------------------------- aggregate + verify
    l45 = src.parent / 'l45_results.json'
    c.write(l45, dict(l4=dict(targets={d: dict(arms={k: dict(points={str(n): dict(x_unadapted=1 + 0.05 * i, tau=5.0) for i, n in enumerate((16, 128, 512, 2048))})
                                                     for k in ('maps_full', 'body_r128', 'maps_r128', 'body_r11')}) for d in c.DOMAINS})))
    out = tool('l1b_aggregate.py', str(src), '--l45-results', str(l45))
    res = c.read(pkg / 'results.json')
    assert res['stage1'] and res['stage2'] and len(res['readout']['test']) == 7
    assert all(res['stage1']['arms'][k]['hm'] for k in c.S1_KINDS)
    assert set(res['stage2']['curves']) >= set(c.S2_KINDS) | {'maps_full', 'body_r128', 'maps_r128', 'body_r11', 'mapsdelta_r768', 'maps_r384'}
    tool('l1b_verify.py', str(src), expect='CONTRACTS IDENTICAL')
    return log, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tmp'); ap.add_argument('--inside', action='store_true'); ap.add_argument('--src')
    a = ap.parse_args()
    if a.inside:
        log, out = inside(Path(a.src))
        (Path(a.src).parent / 'dryrun_log.json').write_text(json.dumps(dict(log=log, results_md_head=out[:4000]), indent=1))
        print('DRYRUN_OK')
        return
    tmp = Path(a.tmp).resolve() / 'l1b_dryrun'
    assert REAL_ROOT not in tmp.parents, 'use a scratch directory outside the repository'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        root, pkg = build_root(tmp)
        src = tmp / 'node_copy'; src.mkdir()
        r = subprocess.run([sys.executable, '-B', str(pkg / ME.name), '--inside', '--src', str(src)], cwd=pkg, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        ok = r.returncode == 0 and (tmp / 'dryrun_log.json').exists()
        log = json.loads((tmp / 'dryrun_log.json').read_text()) if ok else None
        (REAL_PKG / 'audit').mkdir(exist_ok=True)
        (REAL_PKG / 'audit/dryrun.json').write_text(json.dumps(dict(passed=ok, steps=log['log'] if log else None,
                                                                    results_md_head=log['results_md_head'] if log else None), indent=1) + '\n')
        print('DRY RUN PASSED' if ok else 'DRY RUN FAILED')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
