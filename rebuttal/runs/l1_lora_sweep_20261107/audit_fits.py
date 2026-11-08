#!/usr/bin/env python3
"""Fit gates (CPU, local): audit fit preflights / completed fits fetched read-only, then stage fit releases.

  python3 audit_fits.py --stage preflight <node package copy>    -> releases for the 108 subset-43 sweep fits
  python3 audit_fits.py --stage final <node package copy>        -> releases for the subset-44 fits at the selected LR
  python3 audit_fits.py --stage check <node package copy>        -> report only (completed sweep/final fits)

fit_lora.py's contract is digest(dict(manifest=<manifest contract>, kind, size, pins=<model.py/objectives.py
hashes keyed by node path>, implementation=source_hashes(), lr, epochs=1, batch=8, anchors=32)). The preflight
contract equals the full-run contract (the preflight flag is not part of it), so the 27 preflights (every kind x
target at LR 1e-3) verify the reconstruction below exactly; the other 81 sweep contracts differ only in `lr`.
implementation = {name: sha256} of every experiments/paper_expansion_20260919/*.py (identical to the code bundle)
+ l1/l1_fit.py, l1/pinned.py, l1/common_l1.py + the three audited PCA files (validation/pca_sha256.json).
Preflight checks: complete, 2 updates, finite gradients, frozen parameters unchanged, trainable parameters equal to
the pre-registered count of the kind, recipe (epochs 1, batch 8, microbatch 2, accumulation 2, seed 42, AUF, 32
anchors), lr equal to the requested LR, pins equal to the paper's pins for the same model family, export present.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (X, DOMAINS, LRS, ARMS, KIND_PARAMS, SWEEP_SUBSET, FINAL_SUBSET, run_id, digest, read, sha, write)  # noqa: E402

KINDS = [a['kind'] for a in ARMS]
PAPER = read(HERE / 'data/reference/paper_fit_contracts.json')


def implementation():
    impl = {p.name: sha(p) for p in sorted(X.glob('*.py'))}
    impl.update({'l1/l1_fit.py': sha(HERE / 'l1_fit.py'), 'l1/pinned.py': sha(HERE / 'pinned.py'), 'l1/common_l1.py': sha(HERE / 'common_l1.py')})
    impl.update(read(HERE / 'validation/pca_sha256.json'))
    return impl


def paper_pins(kind):
    family = 'maps_r128' if kind == 'maps_r128' else 'maps_full'
    return PAPER[f'4b_math_subset43_{family}']['contract']['pins']


def contract(manifest_contract, kind, lr, pins):
    return dict(manifest=manifest_contract, kind=kind, size='4b', pins=pins, implementation=implementation(),
                lr=LRS[lr], epochs=1, batch=8, anchors=32)


def manifest_contract(src, d, s):
    m = read(src / f'manifests/4b_{d}_subset{s}.json')
    assert digest({k: v for k, v in m.items() if k != 'contract'}) == m['contract']
    s1 = read(HERE / 'validation/s1_receipt.json')
    assert s1['manifests'][f'4b_{d}_subset{s}'] == m['contract'], 'manifest differs from the audited S1 manifest'
    return m['contract']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def stage_release(rid, key, review):
    write(HERE / 'validation' / f'{rid}_release.json', dict(passed=True, manual_audit=True, contract=key, timestamp=now(), review=review))


def preflight(src):
    report, ok = [], True
    for d in DOMAINS:
        mc = manifest_contract(src, d, SWEEP_SUBSET)
        for k in KINDS:
            rid = run_id(d, SWEEP_SUBSET, k, '1e-3'); f = src / 'preflight' / rid / 'summary.json'
            item = dict(run=rid, problems=[])
            if not f.exists():
                item['problems'].append('missing preflight'); ok = False; report.append(item); continue
            s = read(f); rc = s['recipe']
            checks = dict(complete=s['complete'] and s['preflight'] and s['updates'] == 2, finite=s['finite_gradients'],
                          frozen_unchanged=s['frozen_parameters_unchanged'],
                          params=s['trainable_parameters'] == KIND_PARAMS[k],
                          recipe=(rc['epochs'], rc['global_batch'], rc['microbatch'], rc['accumulation'], rc['seed'], rc['objective'], rc['anchors'], rc['examples'])
                          == (1, 8, 2, 2, 42, 'auf', 32, 4096),
                          lr=rc['lr'] == LRS['1e-3'] and all(abs(h['lr']) <= LRS['1e-3'] for h in s['history']),
                          pins_equal_paper=s['source_hashes'] == paper_pins(k),
                          manifest=s['manifest_contract'] == mc,
                          export=(src / 'preflight' / rid / 'export/config.json').exists(),   # written after model.safetensors by export()
                          contract_reconstructed=digest(contract(mc, k, '1e-3', s['source_hashes'])) == s['contract'])
            item.update(checks=checks, trainable_parameters=s['trainable_parameters'], loss=[h['loss'] for h in s['history']],
                        peak_gpu_bytes=s['peak_gpu_bytes'], seconds=s['training_seconds'])
            if not all(checks.values()):
                item['problems'] += [c for c, v in checks.items() if not v]; ok = False
            report.append(item)
    out = dict(stage='preflight', passed=ok, cases=report, timestamp=now())
    write(HERE / 'audit/fit_preflight_audit.json', out)
    for i in report:
        print(f"{i['run']:<48} {'PASS' if not i['problems'] else 'FAIL'} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    n = 0
    for d in DOMAINS:
        mc = manifest_contract(src, d, SWEEP_SUBSET)
        for k in KINDS:
            for lr in LRS:
                rid = run_id(d, SWEEP_SUBSET, k, lr)
                stage_release(rid, digest(contract(mc, k, lr, paper_pins(k))),
                              f'L1 sweep {rid}: contract reconstruction verified on 27/27 preflights (LR 1e-3, every kind/target); '
                              f'only lr differs from the audited preflight of the same kind and target.')
                n += 1
    print('RELEASED', n, 'sweep fits')


def final(src):
    chosen = read(HERE / 'selection.json')['chosen']
    n = 0
    for d in DOMAINS:
        mc = manifest_contract(src, d, FINAL_SUBSET)
        for k in KINDS:
            lr = chosen[k][d]
            if not lr:
                continue
            rid = run_id(d, FINAL_SUBSET, k, lr)
            stage_release(rid, digest(contract(mc, k, lr, paper_pins(k))),
                          f'L1 final {rid}: LR {lr} selected on the dev split by the pre-registered rule (selection.json); '
                          f'subset-44 manifest audited in S1; contract formula verified on the 27 preflights.')
            n += 1
    print('RELEASED', n, 'final fits')


def check(src):
    rows = []
    for f in sorted(src.glob('fits/4b_*/summary.json')):
        s = read(f); rid = f.parent.name
        d = rid.split('_')[1]; sub = int(rid.split('_')[2][6:]); k = rid.split('_subset', 1)[1].split('_', 1)[1].rsplit('_lr', 1)[0]
        lr = rid.rsplit('_lr', 1)[1]
        rel = read(HERE / 'validation' / f'{rid}_release.json')
        row = dict(run=rid, complete=s['complete'], updates=s['updates'], contract_released=s['contract'] == rel['contract'],
                   params_ok=s['trainable_parameters'] == KIND_PARAMS[k], lr_ok=s['recipe']['lr'] == LRS[lr],
                   final_loss=s['history'][-1]['loss'], fit_gpu_hours=s['training_gpu_hours'], subset=sub, domain=d)
        paper_run = f'4b_{d}_subset{sub}_{k}'
        if lr == '1e-4' and paper_run in PAPER:   # replication check of the Table 21 fits (informational only)
            ph = {h['step']: h['loss'] for h in read(X / 'fits' / paper_run / 'summary.json')['history']}
            ours = {h['step']: h['loss'] for h in s['history']}
            common = sorted(set(ph) & set(ours))
            row['paper_loss_curve_max_abs_diff'] = max(abs(ph[t] - ours[t]) for t in common) if common else None
            row['paper_final_loss'] = PAPER[paper_run]['final_loss']
        rows.append(row)
    write(HERE / 'audit/fit_check.json', rows)
    bad = [r for r in rows if not (r['complete'] and r['updates'] == 512 and r['contract_released'] and r['params_ok'] and r['lr_ok'])]
    print(len(rows), 'completed fits;', len(bad), 'problems', [r['run'] for r in bad])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'final', 'check'], required=True); ap.add_argument('src')
    a = ap.parse_args(); src = Path(a.src)
    dict(preflight=preflight, final=final, check=check)[a.stage](src)


if __name__ == '__main__':
    main()
