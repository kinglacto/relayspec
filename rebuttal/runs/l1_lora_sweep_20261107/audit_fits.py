#!/usr/bin/env python3
"""Fit gates (CPU, local): audit fit preflights / completed fits fetched read-only, then stage fit releases.

  python3 audit_fits.py --stage preflight <node package copy>    -> releases for the 108 subset-43 sweep fits
  python3 audit_fits.py --stage final <node package copy>        -> releases for the subset-44 fits at the selected LR
  python3 audit_fits.py --stage check <node package copy>        -> report only (completed sweep/final fits)
  python3 audit_fits.py --stage a3_preflight <node package copy> -> Amendment A3: audit the 18 bounded preflights at
                                                                     LR 3e-3 -> releases for the 18 A3 sweep fits
  python3 audit_fits.py --stage a3_final <node package copy>     -> Amendment A3: subset-44 releases at 3e-3 for the
                                                                     (arm, target) cells whose selection changed

fit_lora.py's contract is digest(dict(manifest=<manifest contract>, kind, size, pins=<model.py/objectives.py
hashes keyed by node path>, implementation=source_hashes(), lr, epochs=1, batch=8, anchors=32)). The preflight
contract equals the full-run contract (the preflight flag is not part of it), so the 27 preflights (every kind x
target at LR 1e-3) verify the reconstruction below exactly; the other 81 sweep contracts differ only in `lr`.
implementation = {name: sha256} of every experiments/paper_expansion_20260919/*.py (identical to the code bundle)
+ l1/l1_fit.py, l1/pinned.py, l1/common_l1.py + the three audited PCA files (validation/pca_sha256.json).
Preflight checks: complete, 2 updates, finite gradients, frozen parameters unchanged, trainable parameters equal to
the pre-registered count of the kind, recipe (epochs 1, batch 8, microbatch 2, accumulation 2, seed 42, AUF, 32
anchors), lr equal to the requested LR, pins equal to the paper's pins for the same model family, export present.

Amendment A3 (2026-11-08): the A3 edit changed l1_fit.py and common_l1.py, so their hashes in `implementation` differ
by campaign. Runs on the original grid (LRS) were made by the pre-A3 files, whose hashes are PRE_A3 below (copies in
audit/pre_a3/); runs at 3e-3 use the current files. test_cpu.py T10 reconstructs all 135 original fit releases with
PRE_A3. The A3 preflight runs the same checks as the original preflight at LR 3e-3 for the six A3 kinds.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (X, DOMAINS, LRS, ALL_LRS, A3_LRS, A3_KINDS, ARMS, KIND_PARAMS, SWEEP_SUBSET, FINAL_SUBSET,  # noqa: E402
                       run_id, digest, read, sha, write)

KINDS = [a['kind'] for a in ARMS]
PAPER = read(HERE / 'data/reference/paper_fit_contracts.json')
# Amendment A3: hashes of the wrapper files that produced every original-grid fit (audit/pre_a3/SHA256SUMS)
PRE_A3 = {'l1/l1_fit.py': '717e9544039fe5f2f8a86f3b3da86df70a57fc822cf112a4847c6177f86558d6',
          'l1/common_l1.py': '993ecaee619d0c7f212f287f431797d90fd76bb88f776e31cfdce52ce358405e'}


def implementation(lr=None):
    impl = {p.name: sha(p) for p in sorted(X.glob('*.py'))}
    impl.update({'l1/l1_fit.py': sha(HERE / 'l1_fit.py'), 'l1/pinned.py': sha(HERE / 'pinned.py'), 'l1/common_l1.py': sha(HERE / 'common_l1.py')})
    if lr in LRS:   # original-grid run: made by the pre-A3 wrapper files
        impl.update(PRE_A3)
    impl.update(read(HERE / 'validation/pca_sha256.json'))
    return impl


def paper_pins(kind):
    family = 'maps_r128' if kind == 'maps_r128' else 'maps_full'
    return PAPER[f'4b_math_subset43_{family}']['contract']['pins']


def contract(manifest_contract, kind, lr, pins):
    return dict(manifest=manifest_contract, kind=kind, size='4b', pins=pins, implementation=implementation(lr),
                lr=ALL_LRS[lr], epochs=1, batch=8, anchors=32)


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


def preflight(src, plr='1e-3', kinds=KINDS, lrs=LRS, name='fit_preflight_audit.json', label='L1 sweep'):
    """Original G4: plr 1e-3, all 9 kinds, releases for the 4 grid LRs. A3: plr 3e-3, the 6 A3 kinds, releases for 3e-3."""
    report, ok = [], True
    for d in DOMAINS:
        mc = manifest_contract(src, d, SWEEP_SUBSET)
        for k in kinds:
            rid = run_id(d, SWEEP_SUBSET, k, plr); f = src / 'preflight' / rid / 'summary.json'
            item = dict(run=rid, problems=[])
            if not f.exists():
                item['problems'].append('missing preflight'); ok = False; report.append(item); continue
            s = read(f); rc = s['recipe']
            checks = dict(complete=s['complete'] and s['preflight'] and s['updates'] == 2, finite=s['finite_gradients'],
                          frozen_unchanged=s['frozen_parameters_unchanged'],
                          params=s['trainable_parameters'] == KIND_PARAMS[k],
                          recipe=(rc['epochs'], rc['global_batch'], rc['microbatch'], rc['accumulation'], rc['seed'], rc['objective'], rc['anchors'], rc['examples'])
                          == (1, 8, 2, 2, 42, 'auf', 32, 4096),
                          lr=rc['lr'] == ALL_LRS[plr] and all(abs(h['lr']) <= ALL_LRS[plr] for h in s['history']),
                          pins_equal_paper=s['source_hashes'] == paper_pins(k),
                          manifest=s['manifest_contract'] == mc,
                          export=(src / 'preflight' / rid / 'export/config.json').exists(),   # written after model.safetensors by export()
                          contract_reconstructed=digest(contract(mc, k, plr, s['source_hashes'])) == s['contract'])
            item.update(checks=checks, trainable_parameters=s['trainable_parameters'], loss=[h['loss'] for h in s['history']],
                        peak_gpu_bytes=s['peak_gpu_bytes'], seconds=s['training_seconds'])
            if not all(checks.values()):
                item['problems'] += [c for c, v in checks.items() if not v]; ok = False
            report.append(item)
    out = dict(stage='preflight', lr=plr, passed=ok, cases=report, timestamp=now())
    write(HERE / 'audit' / name, out)
    for i in report:
        print(f"{i['run']:<48} {'PASS' if not i['problems'] else 'FAIL'} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    n = 0
    for d in DOMAINS:
        mc = manifest_contract(src, d, SWEEP_SUBSET)
        for k in kinds:
            for lr in lrs:
                rid = run_id(d, SWEEP_SUBSET, k, lr)
                stage_release(rid, digest(contract(mc, k, lr, paper_pins(k))),
                              f'{label} {rid}: contract reconstruction verified on {len(report)}/{len(report)} preflights '
                              f'(LR {plr}, every kind/target); only lr differs from the audited preflight of the same kind and target.')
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


def a3_final(src):
    """Amendment A3: subset-44 fits at 3e-3 only for the cells whose selection changed (selection_a3.json)."""
    changed = read(HERE / 'selection_a3.json')['changed']
    n = 0
    for k, d in changed:
        assert k in A3_KINDS
        rid = run_id(d, FINAL_SUBSET, k, '3e-3')
        stage_release(rid, digest(contract(manifest_contract(src, d, FINAL_SUBSET), k, '3e-3', paper_pins(k))),
                      f'L1 A3 final {rid}: 3e-3 beat the re-measured incumbent on the A3 dev campaign under the unchanged rule '
                      f'(selection_a3.json); subset-44 manifest audited in S1; contract formula verified on the 18 A3 preflights.')
        n += 1
    print('RELEASED', n, 'A3 final fits')


def check(src):
    rows = []
    for f in sorted(src.glob('fits/4b_*/summary.json')):
        s = read(f); rid = f.parent.name
        d = rid.split('_')[1]; sub = int(rid.split('_')[2][6:]); k = rid.split('_subset', 1)[1].split('_', 1)[1].rsplit('_lr', 1)[0]
        lr = rid.rsplit('_lr', 1)[1]
        rel = read(HERE / 'validation' / f'{rid}_release.json')
        row = dict(run=rid, complete=s['complete'], updates=s['updates'], contract_released=s['contract'] == rel['contract'],
                   params_ok=s['trainable_parameters'] == KIND_PARAMS[k], lr_ok=s['recipe']['lr'] == ALL_LRS[lr],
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
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'final', 'check', 'a3_preflight', 'a3_final'], required=True)
    ap.add_argument('src')
    a = ap.parse_args(); src = Path(a.src)
    a3_preflight = lambda s: preflight(s, '3e-3', A3_KINDS, A3_LRS, 'a3_fit_preflight_audit.json', 'L1 A3 sweep')  # noqa: E731
    dict(preflight=preflight, final=final, check=check, a3_preflight=a3_preflight, a3_final=a3_final)[a.stage](src)


if __name__ == '__main__':
    main()
