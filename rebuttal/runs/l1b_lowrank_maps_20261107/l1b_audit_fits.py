#!/usr/bin/env python3
"""Fit gates (CPU, local): audit fit preflights / completed fits fetched read-only, then stage fit releases.

  python3 -B l1b_audit_fits.py --stage preflight <copy>      stage-1 preflights -> 60 sweep releases (gate G2)
  python3 -B l1b_audit_fits.py --stage final                 15 subset-44 releases at the selected LR (gate G4)
  python3 -B l1b_audit_fits.py --stage s2_preflight <copy>   stage-2 preflights (gate G7)
  python3 -B l1b_audit_fits.py --stage s2_release            39 stage-2 releases (needs validation/s2_binding.json)
  python3 -B l1b_audit_fits.py --stage check <copy>          report on completed fits (both stages)

Contract (fit_lora.py, unchanged): digest(dict(manifest, kind, size, pins, implementation=source_hashes(), lr,
epochs=1, batch=8, anchors=32)); the preflight flag is not part of it, so a preflight verifies the full-run formula.
  stage 1 implementation = L1's map (L1 audit_fits.implementation(): paper_expansion *.py, l1/l1_fit.py, l1/pinned.py,
                           l1/common_l1.py, L1 PCA) + l1b/l1b_fit.py, l1b/common_l1b.py, l1b/l1b_mapsdelta.py + l1b PCA
  stage 2 implementation = L45's map (L45 audit_fits.implementation() = L1's + l45/l4_fit.py, l45/common_l45.py) + the
                           same l1b entries; manifest = L45's prefix-manifest contract
  pins = the paper's pins of the model family (L1 audit_fits.paper_pins: dflash_auf32_20260912 for every L1b kind).
Standard preflight checks: complete, 2 updates, finite gradients, frozen parameters unchanged, trainable parameters =
the kind's count, recipe (epochs 1, batch 8, microbatch 2, accumulation 2, seed 42, AUF, 32 anchors, examples 4,096
or N), LR 1e-3 (stage 2: logged LRs of updates 1/2 = the warmup+cosine schedule over N/8 updates), pins, manifest
contract, export written, contract reconstructed exactly.
Identity gates (exact float equality of the logged step-1 loss, which is computed before any update):
  I1 mapsdelta_r<r> (stage 1) == L1's maps_full preflight of the same target (B = 0: forward = identity maps)
  I2 maps_full through l1b_fit.py == L1's maps_full preflight: contract minus the l1b/* entries == L1's contract
     (digest), step-1 loss identical; step-2 loss reported (|rel diff| > 1e-3 is flagged)
  I3 stage 2: mapsdelta_r<r> at N == L45's maps_full preflight at the same N; body_r16/64 == L45's body_r128 at N
     (LoRA with B = 0 leaves the drafter unchanged)
"""
import argparse
import datetime
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (L1, L45, DOMAINS, LRS, PREFLIGHT_LR, SWEEP_SUBSET, FINAL_SUBSET, S1_KINDS, DELTA_KINDS,  # noqa: E402
                        IDENTITY_KIND, KIND_PARAMS, S2_CELLS, S2_PREFLIGHTS, L1_MANIFEST, run_id, s2_run, parse_run, digest,
                        read, write, verify_pins, load_l1, load_l45, code_hashes, require)

verify_pins(('l1_node', 'l1_local', 'l45_node', 'l45_local'))
l1_audit = load_l1('audit_fits', 'l1_audit_fits')     # L1's contract pieces, unchanged
L1_PREFLIGHT = {c['run']: c for c in read(L1 / 'audit/fit_preflight_audit.json')['cases']}
L45_PREFLIGHT = {c['run']: c for c in read(L45 / 'audit/fit_preflight_audit.json')['cases']}


def l45_audit():
    return load_l45('audit_fits', 'l45_audit_fits')


def l1b_entries():
    return dict(code_hashes(), **require(PKG / 'validation/pca_sha256.json', 'gate G1 (l1b_audit_pca.py) first'))


def implementation(stage):
    impl = (l1_audit.implementation() if stage == 1 else l45_audit().implementation())
    impl.update(l1b_entries())
    return impl


def contract(stage, mc, kind, lr, pins):
    return dict(manifest=mc, kind=kind, size='4b', pins=pins, implementation=implementation(stage), lr=LRS[lr], epochs=1, batch=8, anchors=32)


def manifest_contract(stage, d, subset_or_n):
    return L1_MANIFEST[(d, subset_or_n)] if stage == 1 else l45_audit().manifest_contract(d, subset_or_n)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def stage_release(rid, key, review):
    write(PKG / 'validation' / f'{rid}_release.json', dict(passed=True, manual_audit=True, contract=key, timestamp=now(), review=review))


def standard(stage, src, rid, d, kind, n):
    f = src / 'preflight' / rid / 'summary.json'
    if not f.exists():
        return None, dict(run=rid, problems=['missing preflight'])
    s = read(f); rc = s['recipe']; lr = LRS[PREFLIGHT_LR]
    mc = manifest_contract(stage, d, SWEEP_SUBSET if stage == 1 else n)
    hist = {h['step']: h for h in s['history']}
    checks = dict(complete=s['complete'] and s['preflight'] and s['updates'] == 2, finite=s['finite_gradients'],
                  frozen_unchanged=s['frozen_parameters_unchanged'], params=s['trainable_parameters'] == KIND_PARAMS[kind],
                  recipe=(rc['epochs'], rc['global_batch'], rc['microbatch'], rc['accumulation'], rc['seed'], rc['objective'], rc['anchors'],
                          rc['examples']) == (1, 8, 2, 2, 42, 'auf', 32, 4096 if stage == 1 else n),
                  lr=rc['lr'] == lr and all(abs(h['lr']) <= lr for h in s['history']) and sorted(hist) == [1, 2],
                  pins_equal_paper=s['source_hashes'] == l1_audit.paper_pins(kind), manifest=s['manifest_contract'] == mc,
                  export=(src / 'preflight' / rid / 'export/config.json').exists(),
                  contract_reconstructed=digest(contract(stage, mc, kind, PREFLIGHT_LR, s['source_hashes'])) == s['contract'])
    if stage == 2:
        checks['schedule_over_n_over_8'] = all(abs(hist[t]['lr'] - l45_audit().schedule_lr(lr, t, n // 8)) <= 1e-15 + 1e-12 * lr
                                               and hist[t]['total_steps'] == 2 for t in (1, 2))
    item = dict(run=rid, checks=checks, loss=[hist[t]['loss'] for t in sorted(hist)], trainable_parameters=s['trainable_parameters'],
                peak_gpu_bytes=s['peak_gpu_bytes'], seconds=s['training_seconds'], problems=[c for c, v in checks.items() if not v])
    return s, item


def preflight(src):
    report = []
    for d in DOMAINS:
        ref = L1_PREFLIGHT[run_id(d, SWEEP_SUBSET, 'maps_full', PREFLIGHT_LR)]['loss']
        for kind in S1_KINDS + [IDENTITY_KIND]:
            rid = run_id(d, SWEEP_SUBSET, kind, PREFLIGHT_LR)
            s, item = standard(1, src, rid, d, kind, None)
            if s is not None and kind in DELTA_KINDS:
                item['I1_step1_equals_L1_maps_full'] = item['loss'][0] == ref[0]
                if not item['I1_step1_equals_L1_maps_full']:
                    item['problems'].append(f"I1 step-1 loss {item['loss'][0]!r} != L1 maps_full {ref[0]!r}")
            if s is not None and kind == IDENTITY_KIND:
                c = contract(1, L1_MANIFEST[(d, SWEEP_SUBSET)], kind, PREFLIGHT_LR, s['source_hashes'])
                c['implementation'] = {k: v for k, v in c['implementation'].items() if not k.startswith('l1b/')}
                l1_key = read(L1 / 'validation' / f'{rid}_release.json')['contract']
                rel = abs(item['loss'][1] - ref[1]) / abs(ref[1])
                item.update(I2_contract_equals_L1=digest(c) == l1_key, I2_step1_equal=item['loss'][0] == ref[0],
                            I2_step2_rel_diff=rel, I2_step2_flag=rel > 1e-3, l1_loss=ref)
                if not (item['I2_contract_equals_L1'] and item['I2_step1_equal']):
                    item['problems'].append('I2 identity with L1 maps_full failed')
            report.append(item)
    ok = all(not i['problems'] for i in report)
    write(PKG / 'audit/fit_preflight_audit.json', dict(stage='preflight', passed=ok, cases=report, timestamp=now()))
    for i in report:
        extra = ' I1 ok' if i.get('I1_step1_equals_L1_maps_full') else (f" I2 contract={i['I2_contract_equals_L1']} step1={i['I2_step1_equal']} "
                                                                           f"step2 rel {i['I2_step2_rel_diff']:.2e}" if 'I2_step1_equal' in i else '')
        print(f"{i['run']:<48} {'PASS' if not i['problems'] else 'FAIL'}{extra} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    n = 0
    for d in DOMAINS:
        mc = L1_MANIFEST[(d, SWEEP_SUBSET)]
        for kind in S1_KINDS:
            for lr in LRS:
                rid = run_id(d, SWEEP_SUBSET, kind, lr)
                stage_release(rid, digest(contract(1, mc, kind, lr, l1_audit.paper_pins(kind))),
                              f'L1b sweep {rid}: contract reconstruction and identity gates I1/I2 verified on the 18 stage-1 '
                              f'preflights (LR 1e-3); only lr differs from the audited preflight of the same kind and target.')
                n += 1
    print('RELEASED', n, 'sweep fits')


def final():
    chosen = require(PKG / 'selection.json', 'run l1b_select.py first (gate G4)')['chosen']
    assert read(PKG / 'audit/fit_preflight_audit.json')['passed']
    n = 0
    for d in DOMAINS:
        for kind in S1_KINDS:
            lr = chosen[kind][d]
            if not lr:
                continue
            rid = run_id(d, FINAL_SUBSET, kind, lr)
            stage_release(rid, digest(contract(1, L1_MANIFEST[(d, FINAL_SUBSET)], kind, lr, l1_audit.paper_pins(kind))),
                          f'L1b final {rid}: LR {lr} selected on L1\'s dev split by L1\'s rule (selection.json); subset-44 manifest = '
                          f'L1\'s audited S1 manifest; contract formula verified on the stage-1 preflights.')
            n += 1
    print('RELEASED', n, 'final fits')


def s2_preflight(src):
    report = []
    for d, kind, n in S2_PREFLIGHTS:
        rid = s2_run(d, kind, PREFLIGHT_LR, n)
        s, item = standard(2, src, rid, d, kind, n)
        if s is not None:
            ref_kind = 'maps_full' if kind in DELTA_KINDS else 'body_r128'
            ref = L45_PREFLIGHT.get(s2_run(d, ref_kind, PREFLIGHT_LR, n))
            item['I3_reference'] = ref['run'] if ref else None
            item['I3_step1_equal'] = bool(ref) and item['loss'][0] == ref['loss'][0]
            if not item['I3_step1_equal']:
                item['problems'].append(f'I3 step-1 loss differs from L45 {ref_kind} at N={n}')
        report.append(item)
    ok = all(not i['problems'] for i in report)
    write(PKG / 'audit/s2_fit_preflight_audit.json', dict(stage='s2_preflight', passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['run']:<52} {'PASS' if not i['problems'] else 'FAIL'} I3={i.get('I3_step1_equal')} {i['problems']}")
    print('S2_FIT_PREFLIGHTS_PASSED' if ok else 'NOT PASSED')


def s2_release():
    assert read(PKG / 'audit/s2_fit_preflight_audit.json')['passed'], 'stage-2 preflight audit did not pass'
    b = require(PKG / 'validation/s2_binding.json', 'run l1b_bind.py first (gate G7)')
    n_rel = 0
    for d, kind, n in S2_CELLS:
        lr = b['lr'][kind][d]
        if not lr:
            continue
        rid = s2_run(d, kind, lr, n)
        stage_release(rid, digest(contract(2, manifest_contract(2, d, n), kind, lr, l1_audit.paper_pins(kind))),
                      f'L1b stage 2 {rid}: LR {lr} = dev-selected LR (validation/s2_binding.json); L45 prefix manifest n={n}; '
                      f'contract formula and identity gate I3 verified on the stage-2 preflights.')
        n_rel += 1
    print('RELEASED', n_rel, 'stage-2 fits')


def check(src):
    rows = []
    for f in sorted(src.glob('fits/4b_*/summary.json')):
        s = read(f); rid = f.parent.name; d, sub, kind, lr, n = parse_run(rid)
        rel = read(PKG / 'validation' / f'{rid}_release.json')
        rows.append(dict(run=rid, complete=s['complete'], updates=s['updates'], updates_ok=s['updates'] == (512 if n is None else n // 8),
                         contract_released=s['contract'] == rel['contract'], params_ok=s['trainable_parameters'] == KIND_PARAMS[kind],
                         lr_ok=s['recipe']['lr'] == LRS[lr], final_loss=s['history'][-1]['loss'], fit_gpu_hours=s['training_gpu_hours'],
                         training_seconds=s['training_seconds'], subset=sub, domain=d, n=n))
    write(PKG / 'audit/fit_check.json', rows)
    bad = [r['run'] for r in rows if not (r['complete'] and r['updates_ok'] and r['contract_released'] and r['params_ok'] and r['lr_ok'])]
    print(len(rows), 'completed fits;', len(bad), 'problems', bad)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'final', 's2_preflight', 's2_release', 'check'], required=True)
    ap.add_argument('src', nargs='?')
    a = ap.parse_args()
    if a.stage in ('preflight', 's2_preflight', 'check'):
        assert a.src, 'a node package copy is required'
        dict(preflight=preflight, s2_preflight=s2_preflight, check=check)[a.stage](Path(a.src))
    else:
        dict(final=final, s2_release=s2_release)[a.stage]()


if __name__ == '__main__':
    main()
