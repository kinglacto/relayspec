#!/usr/bin/env python3
"""L4 fit gates (CPU, local): audit fit preflights / completed fits fetched read-only, then stage fit releases.

  python3 audit_fits.py --stage preflight <node package copy> [--o1]   audit the bounded fit preflights
  python3 audit_fits.py --stage release [--o1]                         stage the L4 fit releases (needs the preflight
                                                                       audit and validation/l1_binding.json lr)
  python3 audit_fits.py --stage check <node package copy>              report on completed L4 fits

The fit contract is fit_lora.py's digest(dict(manifest=<prefix-manifest contract>, kind, size, pins, implementation=
source_hashes(), lr, epochs=1, batch=8, anchors=32)); the preflight flag is not part of it, so a preflight verifies the
full-run formula exactly. implementation = L1's implementation map (every paper_expansion_20260919/*.py, l1/l1_fit.py,
l1/pinned.py, l1/common_l1.py, L1's audited PCA files; reused from L1's audit_fits.implementation(), unchanged) plus
l45/l4_fit.py and l45/common_l45.py. pins = the paper's pins of the same model family (L1 audit_fits.paper_pins).
Preflight checks (all must hold): complete, 2 updates, finite gradients, frozen parameters unchanged, trainable
parameters equal to the kind's count, recipe (epochs 1, batch 8, microbatch 2, accumulation 2, seed 42, AUF, 32
anchors, examples = N), learning rate 1e-3, the logged learning rates of updates 1 and 2 equal to the warmup+cosine
schedule over N/8 updates (runtime proof of the STEPS substitution), pins equal to the paper's, manifest contract
equal to this package's prefix manifest, export written, and the contract reconstructed exactly.
"""
import argparse
import datetime
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import (DOMAINS, SIZES, PRIMARY, O1, LRS, PREFLIGHT_LR, FIT_PREFLIGHTS, O1_FIT_PREFLIGHTS,  # noqa: E402
                        KIND_PARAMS, l4_run, digest, read, sha, write, verify_l1, binding, load_l1)

verify_l1()
l1_audit = load_l1('audit_fits', 'l1_audit_fits')   # L1's contract pieces (implementation, paper_pins, contract), unchanged


def implementation():
    impl = l1_audit.implementation()
    impl.update({'l45/l4_fit.py': sha(PKG / 'l4_fit.py'), 'l45/common_l45.py': sha(PKG / 'common_l45.py')})
    return impl


def paper_pins(kind):
    return l1_audit.paper_pins(kind)


def manifest_contract(d, n):
    m = read(PKG / f'manifests/4b_{d}_subset43_n{n}.json')
    assert digest({k: v for k, v in m.items() if k != 'contract'}) == m['contract']
    assert read(PKG / 'data/manifest_index.json')['manifests'][f'{d}_n{n}']['contract'] == m['contract']
    return m['contract']


def contract(mc, kind, lr, pins):
    return dict(manifest=mc, kind=kind, size='4b', pins=pins, implementation=implementation(), lr=LRS[lr], epochs=1, batch=8, anchors=32)


def schedule_lr(lr, k, steps):
    """fit_lora.py line 162 with 512 -> STEPS (= the small-data trainer's schedule; verify_contracts.py S3)."""
    return lr * min(1, k / (.05 * steps)) * .5 * (1 + math.cos(math.pi * max(0, (k - .05 * steps) / (.95 * steps))))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def preflight(src, o1):
    cells = FIT_PREFLIGHTS + (O1_FIT_PREFLIGHTS if o1 else [])
    report, ok = [], True
    for d, k, n in cells:
        rid = l4_run(d, k, PREFLIGHT_LR, n); f = src / 'preflight' / rid / 'summary.json'
        item = dict(run=rid, problems=[])
        if not f.exists():
            item['problems'].append('missing preflight'); ok = False; report.append(item); continue
        s = read(f); rc = s['recipe']; mc = manifest_contract(d, n); lr = LRS[PREFLIGHT_LR]
        hist = {h['step']: h for h in s['history']}
        checks = dict(complete=s['complete'] and s['preflight'] and s['updates'] == 2, finite=s['finite_gradients'],
                      frozen_unchanged=s['frozen_parameters_unchanged'], params=s['trainable_parameters'] == KIND_PARAMS[k],
                      recipe=(rc['epochs'], rc['global_batch'], rc['microbatch'], rc['accumulation'], rc['seed'], rc['objective'],
                              rc['anchors'], rc['examples']) == (1, 8, 2, 2, 42, 'auf', 32, n),
                      lr=rc['lr'] == lr,
                      schedule_over_n_over_8=sorted(hist) == [1, 2] and all(
                          abs(hist[t]['lr'] - schedule_lr(lr, t, n // 8)) <= 1e-15 + 1e-12 * lr and hist[t]['total_steps'] == 2 for t in (1, 2)),
                      pins_equal_paper=s['source_hashes'] == paper_pins(k), manifest=s['manifest_contract'] == mc,
                      export=(src / 'preflight' / rid / 'export/config.json').exists(),
                      contract_reconstructed=digest(contract(mc, k, PREFLIGHT_LR, s['source_hashes'])) == s['contract'])
        item.update(checks=checks, logged_lr=[hist[t]['lr'] for t in sorted(hist)], expected_lr=[schedule_lr(lr, t, n // 8) for t in (1, 2)],
                    loss=[h['loss'] for h in s['history']], peak_gpu_bytes=s['peak_gpu_bytes'], seconds=s['training_seconds'])
        if not all(checks.values()):
            item['problems'] += [c for c, v in checks.items() if not v]; ok = False
        report.append(item)
    primary = [i for i in report if (i['run'].split('_subset43_')[1].rsplit('_lr', 1)[0]) in PRIMARY]
    write(PKG / 'audit/fit_preflight_audit.json', dict(stage='preflight', passed=all(not i['problems'] for i in primary),
                                                      cases=primary, timestamp=now()))
    if o1:
        extra = [i for i in report if i not in primary]
        write(PKG / 'audit/fit_preflight_audit_o1.json', dict(stage='preflight', o1=True, passed=all(not i['problems'] for i in extra),
                                                             cases=extra, timestamp=now()))
    for i in report:
        print(f"{i['run']:<52} {'PASS' if not i['problems'] else 'FAIL'} {i['problems']}")
    print('FIT_PREFLIGHTS_PASSED' if ok else 'NOT PASSED')


def release(o1):
    a = read(PKG / 'audit/fit_preflight_audit.json')
    assert a['passed'], 'fit preflight audit did not pass'
    if o1:
        assert read(PKG / 'audit/fit_preflight_audit_o1.json')['passed'], 'O1 fit preflight audit did not pass'
    lr = binding()['lr']
    n_rel, skipped = 0, []
    for k in PRIMARY + (O1 if o1 else []):
        for d in DOMAINS:
            if not lr[k][d]:
                skipped.append((k, d)); continue
            for n in SIZES:
                rid = l4_run(d, k, lr[k][d], n)
                key = digest(contract(manifest_contract(d, n), k, lr[k][d], paper_pins(k)))
                write(PKG / 'validation' / f'{rid}_release.json',
                      dict(passed=True, manual_audit=True, contract=key, timestamp=now(),
                           review=f'L4 {rid}: LR {lr[k][d]} = L1 dev-selected LR (validation/l1_binding.json); prefix manifest '
                                  f'n={n}; contract formula verified on the audited fit preflights (only manifest/lr differ).'))
                n_rel += 1
    print('RELEASED', n_rel, 'L4 fits; no selected L1 configuration for', skipped or 'none')


def check(src):
    rows = []
    for f in sorted(src.glob('fits/4b_*_n*/summary.json')):
        s = read(f); rid = f.parent.name
        d = rid.split('_')[1]; rest = rid.split('_subset', 1)[1].split('_', 1)[1]
        k, tail = rest.rsplit('_lr', 1); tag, n = tail.rsplit('_n', 1); n = int(n)
        rel = read(PKG / 'validation' / f'{rid}_release.json')
        rows.append(dict(run=rid, domain=d, kind=k, lr=tag, n=n, complete=s['complete'], updates=s['updates'],
                         updates_ok=s['updates'] == n // 8, examples_ok=s['recipe']['examples'] == n,
                         contract_released=s['contract'] == rel['contract'], params_ok=s['trainable_parameters'] == KIND_PARAMS[k],
                         lr_ok=s['recipe']['lr'] == LRS[tag], final_loss=s['history'][-1]['loss'] if s['history'] else None,
                         fit_gpu_hours=s['training_gpu_hours']))
    write(PKG / 'audit/fit_check.json', rows)
    bad = [r['run'] for r in rows if not all(r[c] for c in ('complete', 'updates_ok', 'examples_ok', 'contract_released', 'params_ok', 'lr_ok'))]
    print(len(rows), 'completed L4 fits;', len(bad), 'problems', bad)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'release', 'check'], required=True)
    ap.add_argument('src', nargs='?'); ap.add_argument('--o1', action='store_true')
    a = ap.parse_args()
    if a.stage == 'preflight':
        preflight(Path(a.src), a.o1)
    elif a.stage == 'release':
        release(a.o1)
    else:
        check(Path(a.src))


if __name__ == '__main__':
    main()
