#!/usr/bin/env python3
"""Fit gates (CPU, local): audit fit preflights / completed fits fetched read-only, then stage the fit releases.

  python3 audit_fits.py --stage preflight <node package copy>   -> validation/<run>_release.json for the 512-update fits
  python3 audit_fits.py --stage check <node package copy>       -> report only (completed fits)

fit_lora.py's contract = digest(dict(manifest=<manifest contract>, kind, size, pins=<model.py/objectives.py hashes keyed
by node path>, implementation=source_hashes(), lr=1e-4, epochs=1, batch=8, anchors=32)); the preflight flag is not
part of it, so a full fit's contract is the audited preflight's with the subset-44 manifest where applicable.
implementation = {name: sha256} of every experiments/paper_expansion_20260919/*.py + e9/e9_fit.py, e9/pinned.py,
e9/common_e9.py. Preflight checks (each target x kind): complete, 2 updates, finite gradients, frozen parameters
unchanged, trainable parameters = the pre-registered count, recipe (examples 4096, epochs 1, batch 8, microbatch 2,
accumulation 2, seed 42, AUF, 32 anchors, lr 1e-4), pins = the paper's E2 pins, manifest = the audited S1 manifest,
export present, contract reconstructed exactly.
Identity checks (fitpf_identity_math_{maps_full,body_r128}, the same wrapper on L1's audited math manifest): pins and
trainable parameters equal, and the step-1 loss (computed before any update, hence independent of the LR) equal
bit-for-bit to L1's math preflight of the same kind.
"""
import argparse
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import (ROOT, X, DOMAINS, SCOPE, SUBSETS, PRIMARY_KINDS, OPTIONAL_KINDS, KIND_PARAMS, PAPER_LR, run_id,  # noqa: E402
                       digest, read, sha, write)

PAPER_FITS = read(HERE / 'data/reference/paper_fit_contracts.json')
L1REF = read(HERE / 'data/reference/l1_reference.json')
L1_RECEIPT = ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/validation/s1_receipt.json'


def implementation():
    impl = {p.name: sha(p) for p in sorted(X.glob('*.py'))}
    impl.update({'e9/e9_fit.py': sha(HERE / 'e9_fit.py'), 'e9/pinned.py': sha(HERE / 'pinned.py'), 'e9/common_e9.py': sha(HERE / 'common_e9.py')})
    return impl


def paper_pins():
    return PAPER_FITS['4b_math_subset43_maps_full']['contract']['pins']


def contract(manifest_contract, kind, pins):
    return dict(manifest=manifest_contract, kind=kind, size='4b', pins=pins, implementation=implementation(), lr=PAPER_LR,
                epochs=1, batch=8, anchors=32)


def manifest_contract(d, s):
    return read(HERE / 'validation/s1_receipt.json')['manifests'][f'{SCOPE[d]}_subset{s}']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def checks_for(s, kind, mc):
    rc = s['recipe']
    return dict(complete=s['complete'] and s['preflight'] and s['updates'] == 2, finite=s['finite_gradients'],
                frozen_unchanged=s['frozen_parameters_unchanged'], params=s['trainable_parameters'] == KIND_PARAMS[kind],
                recipe=(rc['examples'], rc['epochs'], rc['global_batch'], rc['microbatch'], rc['accumulation'], rc['seed'], rc['objective'], rc['anchors'])
                == (4096, 1, 8, 2, 2, 42, 'auf', 32),
                lr=rc['lr'] == PAPER_LR and all(abs(h['lr']) <= PAPER_LR for h in s['history']),
                pins_equal_paper=s['source_hashes'] == paper_pins(), manifest=s['manifest_contract'] == mc,
                contract_reconstructed=digest(contract(mc, kind, s['source_hashes'])) == s['contract'])


def preflight(src):
    report, ok = [], True
    kinds_present = [k for k in PRIMARY_KINDS + OPTIONAL_KINDS
                     if all((src / 'preflight' / run_id(d, 43, k) / 'summary.json').exists() for d in DOMAINS)]
    for d in DOMAINS:
        mc = manifest_contract(d, 43)
        for k in PRIMARY_KINDS + [k for k in OPTIONAL_KINDS if k in kinds_present]:
            rid = run_id(d, 43, k); f = src / 'preflight' / rid / 'summary.json'
            item = dict(run=rid, problems=[])
            if not f.exists():
                item['problems'].append('missing preflight'); ok = False; report.append(item); continue
            s = read(f)
            c = checks_for(s, k, mc)
            c['export'] = (src / 'preflight' / rid / 'export/config.json').exists()
            item.update(checks=c, loss=[h['loss'] for h in s['history']], peak_gpu_bytes=s['peak_gpu_bytes'], seconds=s['training_seconds'])
            item['problems'] += [x for x, v in c.items() if not v]
            ok &= not item['problems']; report.append(item)
    l1_manifest = read(L1_RECEIPT)['manifests']['4b_math_subset43']
    for k in PRIMARY_KINDS:
        rid = run_id('math', 43, k); f = src / 'preflight' / rid / 'summary.json'
        item = dict(run=f'identity {rid}', problems=[])
        if not f.exists():
            item['problems'].append('missing identity preflight'); ok = False; report.append(item); continue
        s = read(f)
        ref = L1REF['fit_preflight'][f'{rid}_lr1e-3']
        c = checks_for(s, k, l1_manifest)
        c['step1_loss_equal_l1'] = s['history'][0]['step'] == 1 and s['history'][0]['loss'] == ref['loss'][0]
        c['params_equal_l1'] = s['trainable_parameters'] == ref['trainable_parameters']
        item.update(checks=c, step1_loss=s['history'][0]['loss'], l1_step1_loss=ref['loss'][0])
        item['problems'] += [x for x, v in c.items() if not v]
        ok &= not item['problems']; report.append(item)
    write(HERE / 'audit/fit_preflight_audit.json', dict(stage='preflight', passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['run']:<50} {'PASS' if not i['problems'] else 'FAIL'} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    n = 0
    for d in DOMAINS:
        for s in SUBSETS:
            for k in PRIMARY_KINDS + [k for k in OPTIONAL_KINDS if k in kinds_present]:
                rid = run_id(d, s, k)
                write(HERE / 'validation' / f'{rid}_release.json',
                      dict(passed=True, manual_audit=True, contract=digest(contract(manifest_contract(d, s), k, paper_pins())), timestamp=now(),
                           review=f'E9 fit {rid}: contract formula verified on the audited preflight of the same target and kind '
                                  f'(subset 43); paper recipe and LR 1e-4; manifest from the audited S1 receipt.'))
                n += 1
    print('RELEASED', n, 'fits')


def check(src):
    rows = []
    for f in sorted(src.glob('fits/4b_*/summary.json')):
        s = read(f); rid = f.parent.name
        kind = rid.split('_subset', 1)[1].split('_', 1)[1]
        rel = read(HERE / 'validation' / f'{rid}_release.json')
        rows.append(dict(run=rid, complete=s['complete'], updates=s['updates'], contract_released=s['contract'] == rel['contract'],
                         params_ok=s['trainable_parameters'] == KIND_PARAMS[kind], lr_ok=s['recipe']['lr'] == PAPER_LR,
                         final_loss=s['history'][-1]['loss'], fit_gpu_hours=s['training_gpu_hours']))
    write(HERE / 'audit/fit_check.json', rows)
    bad = [r for r in rows if not (r['complete'] and r['updates'] == 512 and r['contract_released'] and r['params_ok'] and r['lr_ok'])]
    print(len(rows), 'completed fits;', len(bad), 'problems', [r['run'] for r in bad])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'check'], required=True); ap.add_argument('src')
    a = ap.parse_args()
    dict(preflight=preflight, check=check)[a.stage](Path(a.src))


if __name__ == '__main__':
    main()
