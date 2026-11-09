#!/usr/bin/env python3
"""X2 audits, releases and results (CPU, local, on a node copy of this package).
  x2_audit.py --stage preflight <copy> [--confirm --auditor A --note N]
        the 2 preflight fits (math_s8_maps, math_s8_direct_scaled): complete, 2 updates, finite losses, recipe LR =
        the arm's LR. Their logs must show the 'X2 scaled frozen fusion' line (checked by the lead, noted in --note).
        --confirm writes validation/fit_<arm>_release.json for all 18 arms.
  x2_audit.py --stage fit <copy> [--confirm --auditor A --note N]
        the 18 full fits: complete, 512 updates, finite losses, recipe LR, export present.
        --confirm writes validation/fit_<arm>_receipt.json (export sha256) for each passing fit (never overwritten).
  x2_audit.py --stage results <copy> <l1 copy>
        dev acceptance length (paper metric, 64 L1 dev prompts) of every X2 arm vs L1's s=1 dev table, and the
        training-loss curve of every X2 arm vs the s=1 L1 fit it is predicted to reproduce.
"""
import argparse, math, sys, time
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x2_common as X  # noqa: E402
C = X.C


def put(p, v):
    if p.exists():
        raise SystemExit(f'{p} exists; releases are never overwritten')
    X.write(p, v); print('wrote', p.relative_to(PKG))


def fit_check(src, arm, preflight):
    a = X.ARMS[arm]
    out = src / ('preflight' if preflight else 'fits') / X.run_id(arm)
    s = out / 'summary.json'
    if not s.is_file():
        return dict(arm=arm, passed=False, problems=['no summary.json'])
    v = X.read(s); probs = []
    losses = [h['loss'] for h in v.get('history') or [] if 'loss' in h]
    if not v.get('complete'): probs.append('incomplete')
    if v.get('updates') != (2 if preflight else 512): probs.append(f"updates {v.get('updates')}")
    if not losses or not all(math.isfinite(x) for x in losses): probs.append('non-finite or missing losses')
    if abs(v['recipe']['lr'] - a['lr']) > 1e-12: probs.append(f"recipe lr {v['recipe']['lr']} != {a['lr']}")
    exp = out / 'export/model.safetensors'
    digest = X.sha(exp) if exp.is_file() else remote_sha(src).get(f'{X.run_id(arm)}/export/model.safetensors')
    if not preflight and not digest: probs.append('no export')
    return dict(arm=arm, passed=not probs, problems=probs, updates=v.get('updates'), first_loss=losses[0] if losses else None,
                last_loss=losses[-1] if losses else None, export_sha256=digest, training_seconds=v.get('training_seconds'))


def remote_sha(src):
    """Exports (1.1 GB each) are hashed in place on node08 scratch: <copy>/export_sha256.txt = `sha256sum
    */export/model.safetensors` run in the node package's fits/ directory."""
    f = src / 'export_sha256.txt'
    return {k: h for h, k in (line.split() for line in f.read_text().splitlines())} if f.is_file() else {}


def curve(path):
    v = X.read(path)
    assert v['complete'] and v['updates'] == 512
    return {h['step']: h['loss'] for h in v['history']}


def results(src, l1):
    sys.path.insert(0, str(C.X))
    from aggregate import metrics   # paper metric definitions, unchanged (as L1's select_lr.py)
    prov = X.read(X.L1_DIR / 'data/dev/dev_provenance.json')['domains']
    sel = X.read(X.L1_DIR / 'selection.json')['dev_table']
    rid = {X.read(p)['export_sha256']: p.name[4:-len('_receipt.json')] for p in (PKG / 'validation').glob('fit_*_receipt.json')}
    tau = {}
    for f in sorted((src / 'evaluations').glob('*/part0.json')):
        j = X.read(f)
        arm = rid.get(j['contract']['checkpoint_sha'])
        if arm is None or not j['complete']:
            continue
        d = X.ARMS[arm]['domain']
        assert j['workers'] == 2 and j['worker'] == 0 and len(j['rows']) == 64
        assert [r['id'] for r in j['rows']] == prov[d]['dev_ids'], 'dev rows differ from the frozen L1 dev split'
        assert j['contract']['case']['eval'].endswith(f'data/dev/{d}_dev.json')
        tau[arm] = metrics(j['rows'])['average_acceptance']
    ref = lambda kind, d, lr: sel[kind][d][X.tag(lr)]['tau']
    l1run = lambda kind, d, lr: l1 / 'fits' / f'4b_{d}_subset{C.SWEEP_SUBSET}_{kind}_lr{X.tag(lr)}' / 'summary.json'
    rows, curves = [], []
    for st, s in X.SCALES.items():
        for d in C.DOMAINS:
            m, dl = X.BEST['maps_full'][d], X.BEST['fusion_delta'][d]
            g = lambda k: tau.get(f'{d}_{st}_{k}')
            rows.append(dict(scale=s, target=d, maps_lr=m, maps_s1=ref('maps_full', d, m), maps_s=g('maps'), direct_lr=dl,
                             direct_s1=ref('fusion_delta', d, dl), direct_same=g('direct_same'), direct_scaled=g('direct_scaled')))
            for arm, kind, lr in ((f'{d}_{st}_maps', 'maps_full', m), (f'{d}_{st}_direct_scaled', 'fusion_delta', dl)):
                f = src / 'fits' / X.run_id(arm) / 'summary.json'
                if f.is_file() and l1run(kind, d, lr).is_file():
                    a, b = curve(f), curve(l1run(kind, d, lr))
                    rel = sorted(abs(a[k] - b[k]) / abs(b[k]) for k in b)
                    curves.append(dict(arm=arm, reference=l1run(kind, d, lr).parent.name, steps=len(b), median_rel_loss_diff=rel[len(rel) // 2],
                                       step1_loss=a[1], step1_loss_s1=b[1], mean_loss=sum(a.values()) / len(a), mean_loss_s1=sum(b.values()) / len(b)))
            arm, kind, lr = f'{d}_{st}_direct_same', 'fusion_delta', dl
            f = src / 'fits' / X.run_id(arm) / 'summary.json'
            if f.is_file() and l1run(kind, d, lr).is_file():
                a, b = curve(f), curve(l1run(kind, d, lr))
                rel = sorted(abs(a[k] - b[k]) / abs(b[k]) for k in b)
                curves.append(dict(arm=arm, reference=l1run(kind, d, lr).parent.name + ' (not predicted equal)', steps=len(b),
                                   median_rel_loss_diff=rel[len(rel) // 2], step1_loss=a[1], step1_loss_s1=b[1],
                                   mean_loss=sum(a.values()) / len(a), mean_loss_s1=sum(b.values()) / len(b)))
    f2 = lambda x: '--' if x is None else f'{x:.2f}'
    gm = lambda xs: None if any(x is None for x in xs) else math.exp(sum(math.log(x) for x in xs) / len(xs))
    out = ['# X2 results: scale invariance (dev acceptance length, 64 L1 dev prompts, greedy)', '',
           'F is replaced by sF (same drafter function: fc feeds RMSNorm). LR columns are the s=1 dev-selected LRs (L1 selection.json).', '',
           '| s | Target | Maps, LR η_m (s=1 → s) | Direct, LR η_d (s=1) | Direct at s, LR η_d | Direct at s, LR s·η_d |',
           '|---|---|---|---:|---:|---:|']
    for r in rows:
        out.append(f"| {r['scale']:g} | {r['target']} | {f2(r['maps_s1'])} → {f2(r['maps_s'])} (η_m={X.tag(r['maps_lr'])}) | "
                   f"{f2(r['direct_s1'])} (η_d={X.tag(r['direct_lr'])}) | {f2(r['direct_same'])} | {f2(r['direct_scaled'])} |")
    for st, s in X.SCALES.items():
        sub = [r for r in rows if r['scale'] == s]
        out.append(f"| {s:g} | geo. mean | {f2(gm([r['maps_s1'] for r in sub]))} → {f2(gm([r['maps_s'] for r in sub]))} | "
                   f"{f2(gm([r['direct_s1'] for r in sub]))} | {f2(gm([r['direct_same'] for r in sub]))} | {f2(gm([r['direct_scaled'] for r in sub]))} |")
    out += ['', '## Training loss (logged steps) vs the s=1 L1 fit at the same LR (direct_same: same LR, not predicted equal)', '',
            '| Arm | s=1 reference | logged steps | step-1 loss (s / s=1) | mean loss (s / s=1) | median per-step relative difference |',
            '|---|---|---:|---:|---:|---:|']
    out += [f"| {c['arm']} | {c['reference']} | {c['steps']} | {c['step1_loss']:.5f} / {c['step1_loss_s1']:.5f} | "
            f"{c['mean_loss']:.4f} / {c['mean_loss_s1']:.4f} | {c['median_rel_loss_diff']:.3f} |" for c in curves]
    text = '\n'.join(out) + '\n'
    print(text)
    X.write(PKG / 'results/x2_results.json', dict(rows=rows, curves=curves, tau=tau))
    (PKG / 'results/x2_results.md').write_text(text)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['preflight', 'fit', 'results'])
    ap.add_argument('src'); ap.add_argument('l1', nargs='?'); ap.add_argument('--confirm', action='store_true')
    ap.add_argument('--auditor'); ap.add_argument('--note'); a = ap.parse_args(); src = Path(a.src)
    if a.stage == 'results':
        return results(src, Path(a.l1))
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, released_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    pf = a.stage == 'preflight'
    res = [fit_check(src, arm, pf) for arm in (('math_s8_maps', 'math_s8_direct_scaled') if pf else X.ARMS)]
    for r in res:
        print(r)
    ok = all(r['passed'] for r in res)
    print('X2', a.stage.upper(), 'PASS' if ok else 'FAIL', f'({sum(r["passed"] for r in res)}/{len(res)})')
    if a.confirm:
        assert a.auditor and a.note
        if pf and ok:
            for arm in X.ARMS:
                put(PKG / 'validation' / f'fit_{arm}_release.json', dict(base, arm=arm, spec=X.ARMS[arm], x2=X.package_hashes()))
        elif not pf:
            for r in res:
                if r['passed'] and not (PKG / 'validation' / f"fit_{r['arm']}_receipt.json").exists():
                    put(PKG / 'validation' / f"fit_{r['arm']}_receipt.json", dict(base, arm=r['arm'], export_sha256=r['export_sha256'], audit=r))


if __name__ == '__main__':
    main()
