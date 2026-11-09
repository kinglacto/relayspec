#!/usr/bin/env python3
"""X3 audits, releases and results (CPU, local, on a node copy of this package).
  x3_audit.py --stage gate <copy> [--confirm --auditor A --note N]
        the 2 gate fits (maps_lr1e-3, direct_lr1e-3; math; 2 updates) + their gatecheck dev evaluations (64 rows, complete)
        --confirm: 30 fit releases (validation/fit_<aid>_<d>_release.json, bound to the X3 code hashes) and the paper-format
        receipts fit/<aid>/validation/<d>.json that the paper trainer asserts before a full fit
  x3_audit.py --stage fit <copy> [--confirm ...]
        30 full fits: summary complete (4,096 examples = 512 updates), lr = arm lr, 19,660,800 trainable, finite losses;
        export sha256 from the copy or <copy>/export_sha256.txt (hashed in place on node08)
        --confirm: eval releases (validation/eval_<aid>_<d>_release.json, export sha256) + eval/<aid>/validation/<d>.json
  x3_audit.py --stage results <copy>
        dev tau (= L7/Table 13 audit.stats: pooled accepted tokens / verification steps) per arm and target, geometric mean
        over targets, best LR per kind; the 64 rows must be the L1 dev split rows[0::2]
"""
import argparse, math, sys, time
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x3_common as X  # noqa: E402
PARAMS = 3 * 2560 * 2560


def put(p, v):
    if p.exists():
        raise SystemExit(f'{p} exists; releases are never overwritten')
    X.write(p, v); print('wrote', p.relative_to(PKG))


def losses(summary):
    return [r['mean_example_loss'] for r in summary.get('history', [])]


def dev_ids(d):
    return [r['group_id'] for r in X.read(X.ROOT / X.L1_DEV_REL / f'{d}_dev.json')][0::2]


def measurement(folder, d):
    m = X.read(folder / f'{d}_eagle_part0.json')
    ok = m.get('complete') and not m.get('preflight') and m.get('workers') == 2 and m.get('worker') == 0
    return m, ok and [r['group_id'] for r in m['rows']] == dev_ids(d)


def tau(rows):
    return sum(r['accepted_new_tokens_upstream'] for r in rows) / sum(r['verification_steps'] for r in rows)


def remote_sha(src):
    f = src / 'export_sha256.txt'
    return {k: h for h, k in (l.split() for l in f.read_text().splitlines())} if f.is_file() else {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['gate', 'fit', 'results'])
    ap.add_argument('src'); ap.add_argument('--confirm', action='store_true'); ap.add_argument('--auditor'); ap.add_argument('--note')
    a = ap.parse_args(); src = Path(a.src)
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, released_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if a.stage == 'gate':
        ok = True
        for aid in X.GATE_ARMS:
            s = X.read(src / 'fit' / aid / 'gate/math/summary.json'); l = losses(s)
            m, mok = measurement(src / 'eval' / f'{aid}_gatecheck' / 'measurements', 'math')
            good = s.get('gate') is True and l and all(math.isfinite(x) for x in l) and s['trainable_parameters'] == PARAMS and abs(s['lr'] - X.ARMS[aid]['lr']) < 1e-15 and mok
            ok &= bool(good)
            print(aid, 'gate fit losses', [round(x, 4) for x in l], 'trainable', s['trainable_parameters'], 'lr', s['lr'],
                  '| gatecheck dev rows', len(m['rows']), 'tau', round(tau(m['rows']), 3), 'PASS' if good else 'FAIL')
        print('X3 GATE', 'PASS' if ok else 'FAIL')
        if ok and a.confirm:
            assert a.auditor and a.note
            for aid in X.ARMS:
                for d in X.DOMAINS:
                    put(PKG / 'validation' / f'fit_{aid}_{d}_release.json', dict(base, arm=aid, domain=d, spec=X.ARMS[aid], x3=X.package_hashes()))
                    put(X.fit_dir(aid) / 'validation' / f'{d}.json', dict(base, stage='x3 fit release (paper-format receipt read by train.py)'))
        return
    if a.stage == 'fit':
        rs = remote_sha(src); res = []
        for aid in X.ARMS:
            for d in X.DOMAINS:
                f = src / 'fit' / aid / 'runs' / d / 'summary.json'
                if not f.is_file():
                    res.append(dict(aid=aid, d=d, passed=False, problems=['no summary'])); continue
                s = X.read(f); l = losses(s); probs = []
                if s.get('gate') or s.get('examples') != 4096: probs.append(f"examples {s.get('examples')}")
                if abs(s['lr'] - X.ARMS[aid]['lr']) > 1e-15: probs.append(f"lr {s['lr']}")
                if s['trainable_parameters'] != PARAMS: probs.append('trainable count')
                if not l or not all(math.isfinite(x) for x in l): probs.append('losses')
                exp = src / 'fit' / aid / 'runs' / d / 'export/model.safetensors'
                h = X.sha(exp) if exp.is_file() else rs.get(f'{aid}/runs/{d}/export/model.safetensors')
                if not h: probs.append('no export')
                res.append(dict(aid=aid, d=d, passed=not probs, problems=probs, export_sha256=h, first=l[0] if l else None, last=l[-1] if l else None))
        for r in res:
            print(r['aid'], r['d'], 'PASS' if r['passed'] else r['problems'], r.get('first'), r.get('last'))
        print('X3 FIT', f"{sum(r['passed'] for r in res)}/{len(res)} PASS")
        if a.confirm:
            assert a.auditor and a.note
            for r in res:
                if r['passed'] and not (PKG / 'validation' / f"eval_{r['aid']}_{r['d']}_release.json").exists():
                    put(PKG / 'validation' / f"eval_{r['aid']}_{r['d']}_release.json", dict(base, arm=r['aid'], domain=r['d'], export_sha256=r['export_sha256'], audit=r))
                    put(X.eval_dir(r['aid']) / 'validation' / f"{r['d']}.json", dict(base, stage='x3 eval release (paper-format receipt read by the evaluator)'))
        return
    cells = {}
    for aid in X.ARMS:
        for d in X.DOMAINS:
            folder = src / 'eval' / aid / 'measurements'
            if not (folder / f'{d}_eagle_part0.json').is_file():
                continue
            m, ok = measurement(folder, d)
            rel = X.read(PKG / 'validation' / f'eval_{aid}_{d}_release.json')
            assert ok and m['export_sha256'] == rel['export_sha256'], (aid, d)
            cells[(aid, d)] = dict(tau=tau(m['rows']), tps=sum(r['tokens_per_second'] for r in m['rows']) / len(m['rows']))
    lines = ['# X3 results: EAGLE-3 learning-rate sweep (dev acceptance length, 64 L1 dev prompts, greedy, Table 13 evaluator)', '',
             '| Kind | Target | ' + ' | '.join(X.LRS) + ' |', '|---|---|' + '---:|' * len(X.LRS)]
    best = {}
    for k in X.KINDS:
        for d in X.DOMAINS + ('geo. mean',):
            vals = []
            for t in X.LRS:
                aid = f'{k}_lr{t}'
                if d == 'geo. mean':
                    v = [cells.get((aid, x), {}).get('tau') for x in X.DOMAINS]
                    vals.append(math.exp(sum(math.log(x) for x in v) / 3) if all(v) else None)
                else:
                    vals.append(cells.get((aid, d), {}).get('tau'))
            done = [(v, t) for v, t in zip(vals, X.LRS) if v is not None]
            if done:
                best[(k, d)] = max(done)[1]
            lines.append(f'| {k} | {d} | ' + ' | '.join('--' if v is None else (f'**{v:.2f}**' if done and t == best[(k, d)] else f'{v:.2f}') for v, t in zip(vals, X.LRS)) + ' |')
    lines += ['', 'Best learning rate (max dev tau): ' + ', '.join(f'{k}/{d}: {t}' for (k, d), t in best.items())]
    text = '\n'.join(lines) + '\n'; print(text)
    (PKG / 'results').mkdir(exist_ok=True); (PKG / 'results/x3_results.md').write_text(text)
    X.write(PKG / 'results/x3_results.json', dict(cells={f'{a}/{d}': v for (a, d), v in cells.items()}, best={f'{k}/{d}': t for (k, d), t in best.items()}))


if __name__ == '__main__':
    main()
