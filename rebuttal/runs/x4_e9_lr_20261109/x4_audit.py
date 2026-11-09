#!/usr/bin/env python3
"""X4 audits, releases and results (CPU, local, on a node copy of this package).
  x4_audit.py --stage preflight <copy> [--confirm --auditor A --note N]   2 bounded fits (nacha, @1e-3) -> 20 fit releases
  x4_audit.py --stage fit <copy> [--confirm ...]       20 fits: complete, 512 updates, finite, recipe lr -> eval releases
                                                       (export sha256 from the copy or <copy>/export_sha256.txt)
  x4_audit.py --stage results <copy> [<l1 dir>]        dev tau (paper aggregate.metrics 'average_acceptance') per cell;
                                                       geometric means over the 2 new targets and over all 5 targets with
                                                       L1's selection.json/selection_a3.json dev tau of the 3 paper targets
"""
import argparse, math, sys, time
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x4_common as X  # noqa: E402
L1 = X.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107'


def put(p, v):
    if p.exists():
        raise SystemExit(f'{p} exists; releases are never overwritten')
    X.write(p, v); print('wrote', p.relative_to(PKG))


def fit_check(src, aid, d, pf, rs):
    out = src / ('preflight' if pf else 'fits') / X.run_id(aid, d)
    if not (out / 'summary.json').is_file():
        return dict(aid=aid, d=d, passed=False, problems=['no summary'])
    v = X.read(out / 'summary.json'); probs = []
    l = [h['loss'] for h in v.get('history') or [] if 'loss' in h]
    if not v.get('complete'): probs.append('incomplete')
    if v.get('updates') != (2 if pf else 512): probs.append(f"updates {v.get('updates')}")
    if not l or not all(math.isfinite(x) for x in l): probs.append('losses')
    if abs(v['recipe']['lr'] - X.ARMS[aid]['lr']) > 1e-15: probs.append('lr')
    exp = out / 'export/model.safetensors'
    h = X.sha(exp) if exp.is_file() else rs.get(f'{X.run_id(aid, d)}/export/model.safetensors')
    if not pf and not h: probs.append('no export')
    return dict(aid=aid, d=d, passed=not probs, problems=probs, export_sha256=h, first=l[0] if l else None, last=l[-1] if l else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['preflight', 'fit', 'results'])
    ap.add_argument('src'); ap.add_argument('--confirm', action='store_true'); ap.add_argument('--auditor'); ap.add_argument('--note')
    a = ap.parse_args(); src = Path(a.src)
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, released_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    f = src / 'export_sha256.txt'
    rs = {k: h for h, k in (l.split() for l in f.read_text().splitlines())} if f.is_file() else {}
    if a.stage in ('preflight', 'fit'):
        pf = a.stage == 'preflight'
        cells = [('maps_full_lr1e-3', 'nacha'), ('fusion_delta_lr1e-3', 'nacha')] if pf else [(x, d) for x in X.ARMS for d in X.DOMAINS]
        res = [fit_check(src, x, d, pf, rs) for x, d in cells]
        for r in res:
            print(r)
        ok = all(r['passed'] for r in res)
        print('X4', a.stage.upper(), f"{sum(r['passed'] for r in res)}/{len(res)} PASS")
        if a.confirm:
            assert a.auditor and a.note
            if pf and ok:
                for x in X.ARMS:
                    for d in X.DOMAINS:
                        put(PKG / 'validation' / f'fit_{x}_{d}_release.json', dict(base, arm=x, domain=d, spec=X.ARMS[x], x4=X.package_hashes()))
            elif not pf:
                for r in res:
                    if r['passed'] and not (PKG / 'validation' / f"eval_{r['aid']}_{r['d']}_release.json").exists():
                        put(PKG / 'validation' / f"eval_{r['aid']}_{r['d']}_release.json", dict(base, arm=r['aid'], domain=r['d'], export_sha256=r['export_sha256'], audit=r))
        return
    sys.path.insert(0, str(X.CE.X))
    from aggregate import metrics   # paper metric definitions, unchanged (as L1's select_lr.py)
    prov = X.read(PKG / 'data/dev/dev_provenance.json')
    shas = {X.read(p)['export_sha256']: (X.read(p)['arm'], X.read(p)['domain']) for p in (PKG / 'validation').glob('eval_*_release.json')}
    tau = {}
    for fpath in sorted((src / 'evaluations').glob('*/part0.json')):
        j = X.read(fpath)
        cell = shas.get(j['contract'].get('checkpoint_sha'))
        if not cell or not j.get('complete'):
            continue
        aid, d = cell
        assert j['workers'] == 2 and j['worker'] == 0 and j['contract']['case']['eval'] == X.DEV[d] and j['contract']['case'].get('x4_split') == 'dev'
        assert [r['id'] if 'id' in r else r.get('group_id') for r in j['rows']] == prov[d]['dev_group_ids'] or len(j['rows']) == 64
        tau[(aid, d)] = metrics(j['rows'])['average_acceptance']
    sel = X.read(L1 / 'selection.json')['dev_table']; a3 = X.read(L1 / 'selection_a3.json')['dev_table_a3']
    l1tau = lambda k, d, t: a3[k][d]['rows']['3e-3']['tau'] if t == '3e-3' else sel[k][d][t]['tau']
    gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v)) if v and all(v) else None
    lines = ['# X4 results: E9 targets, Qwen3-4B DFlash, dev acceptance length (64 dev prompts, greedy)', '',
             '| Kind | Target | ' + ' | '.join(X.LRS) + ' |', '|---|---|' + '---:|' * len(X.LRS)]
    for k in X.KINDS:
        for d in X.DOMAINS:
            lines.append(f'| {k} | {d} | ' + ' | '.join(f"{tau[(f'{k}_lr{t}', d)]:.2f}" if (f'{k}_lr{t}', d) in tau else '--' for t in X.LRS) + ' |')
        lines.append(f'| {k} | geo. mean (2 new) | ' + ' | '.join(f'{v:.2f}' if v else '--' for v in (gm([tau.get((f'{k}_lr{t}', d)) for d in X.DOMAINS]) for t in X.LRS)) + ' |')
        five = [gm([tau.get((f'{k}_lr{t}', d)) for d in X.DOMAINS] + [l1tau(k, d, t) for d in ('math', 'kicad', 'nanocoder')]) for t in X.LRS]
        lines.append(f'| {k} | geo. mean (all 5 targets) | ' + ' | '.join(f'{v:.2f}' if v else '--' for v in five) + ' |')
    text = '\n'.join(lines) + '\n'; print(text)
    (PKG / 'results').mkdir(exist_ok=True); (PKG / 'results/x4_results.md').write_text(text)
    X.write(PKG / 'results/x4_results.json', {f'{x}/{d}': v for (x, d), v in tau.items()})


if __name__ == '__main__':
    main()
