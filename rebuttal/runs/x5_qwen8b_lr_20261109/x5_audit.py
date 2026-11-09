#!/usr/bin/env python3
"""X5 audits, releases and results (CPU, local, on a read-only node copy <copy> of this package).
  x5_audit.py --stage s1_preflight <copy> [--confirm --auditor A --note N]  -> collection_8b_<d>_<key>_release.json
  x5_audit.py --stage s1 <copy>            4,096 rollouts under the released key, capture complete, bound manifest
  x5_audit.py --stage fit_preflight <copy> [--confirm ...]  2 bounded fits (math, both kinds @1e-3) -> 20 fit releases
  x5_audit.py --stage fit <copy> [--confirm ...]  20 fits: complete, 512 updates, finite, recipe lr, params, export
                                                  -> eval releases (export sha256 from the copy or <copy>/export_sha256.txt)
  x5_audit.py --stage results <copy>       dev tau (paper aggregate.metrics 'average_acceptance') per cell
                                           -> results/X5_TABLE.md + results/x5_results.json
Every audit report is written to audit/<stage>_audit.json. Releases are never overwritten."""
import argparse, math, sys, time
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402
E9 = X.ROOT / 'rebuttal/runs/e9_new_targets_20261107'
NODE_ROOT = X.NODE
FOUR_B = dict(maps_full=[6.64, 7.06, 6.99, 6.44, 6.14], fusion_delta=[5.78, 6.14, 6.62, 7.09, 7.04])
FOUR_B_FIT = dict(maps_full=1.45e-4, fusion_delta=1.54e-3)
PRED = dict(maps_full=dict(best=['1e-4'], fitted=1.5e-4), fusion_delta=dict(best=['1e-3', '3e-3'], fitted=1.9e-3))


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def put(p, v):
    if p.exists():
        raise SystemExit(f'{p} exists; releases are never overwritten')
    X.write(p, v); print('wrote', p.relative_to(PKG))


def canonical_case(d):
    c = X.read(X.ROOT / 'experiments/dflash_ready_20260913/setup/qwen8b.json')
    return dict(target=c['pair'] + '/target', draft=c['pair'] + '/draft', adapter=c['adapters'][d], tokenizer=c['tokenizers'][d],
                eval=c['data_setup'] + f'/{d}_eval.json', warmup=c['data_setup'] + f'/{d}_train.json')


def expected_pins():
    """model_staging-relative path -> sha256: the 8B target/drafter (node_stage expected hashes) + E9's pinned adapters."""
    out = {f'model_staging/{k}': v for k, v in X.read(X.ROOT / 'rebuttal/runs/node_stage_20261106/expected_model_hashes.json').items()}
    import x5_stage as SA
    for rel, s in SA.EIGHT_B.items():
        out.update({f'{rel}/{n}': h for n, h in dict(s['hf'], **s['local']).items()})
    return out


def check_contract(d, c, key):
    scope = X.SCOPES[d]; probs = []
    sub = {s: X.read(X.S1_DATA / f'prompt_data/{scope}_subset{s}.json') for s in (43, 44)}
    if X.digest(c) != key: probs.append('contract digest != folder key')
    if c['scope'] != scope: probs.append('scope')
    if c['case'] != canonical_case(d): probs.append(f"case {c['case']}")
    if c['selected'] != [sub[43]['contract'], sub[44]['contract']]: probs.append('selected contracts')
    if c['missing_ids'] != sorted(r['group_id'] for r in sub[43]['rows']) or len(c['missing_ids']) != 4096: probs.append('missing_ids')
    if c['code'] != X.PINNED['experiments/paper_expansion_20260919/collect_missing.py']: probs.append('collector code')
    if c['response_cap'] != 4096 or c['seed'] != 42: probs.append('cap/seed')
    exp = expected_pins(); unchecked = []
    for path, h in c['artifacts'].items():
        rel = path[len(NODE_ROOT) + 1:] if path.startswith(NODE_ROOT + '/') else None
        if rel in exp:
            if exp[rel] != h: probs.append(f'artifact hash {rel}')
        elif rel and rel in X.PINNED:
            if X.PINNED[rel] != h: probs.append(f'code pin {rel}')
        else:
            unchecked.append(rel or path)
    adapter_pins = [p for p in c['artifacts'] if '/qwen3_8b_loras/' in p]
    if not adapter_pins: probs.append('no adapter pins')
    return probs, unchecked


def rollout_ok(g, key):
    return (g['contract'] == key and g['full_ids'] == g['prompt_token_ids'] + g['output_ids'] and 0 < len(g['output_ids']) <= g.get('cap', 4096)
            and g['finish_reason'] in ('stop', 'length') and (g['finish_reason'] == 'stop' or len(g['output_ids']) == g.get('cap', 4096)))


def s1_preflight(src, a):
    import torch
    report, ok, rel = {}, True, []
    for d in X.DOMAINS:
        scope = X.SCOPES[d]; r = report.setdefault(scope, dict(problems=[]))
        cs = sorted((src / f's1/preflight_collection/{scope}').glob('*/contract.json'))
        if len(cs) != 1:
            r['problems'].append(f'{len(cs)} preflight folders'); ok = False; continue
        folder = cs[0].parent; key = folder.name; c = X.read(cs[0])
        probs, unchecked = check_contract(d, c, key)
        r.update(key=key, unchecked_artifacts=unchecked, versions=c['versions'], problems=probs)
        rows = []
        for f in sorted((folder / 'rollouts').glob('*.json')):
            g = X.read(f)
            rows.append(dict(id=g['id'], cap=g['cap'], tokens=len(g['output_ids']), finish=g['finish_reason'], ok=rollout_ok(g, key)))
        r['rollouts'] = rows
        if sorted(x['cap'] for x in rows) != [1, 64, 256, 4096] or not all(x['ok'] for x in rows):
            r['problems'].append('bounded rollouts incomplete/inconsistent')
        s = X.read(folder / 'capture_summary.json') if (folder / 'capture_summary.json').is_file() else {}
        if not (s.get('complete') and s.get('preflight') and s.get('records') == 3 and s.get('contract') == key):
            r['problems'].append(f'capture summary {s}')
        shapes = []
        for f in sorted((folder / 'features').glob('*_target.pt')):
            t = torch.load(f, weights_only=True, map_location='cpu'); row, h = t['rows'][0], t['features'][0]
            shapes.append(list(h.shape))
            if t['fingerprint'] != key or list(h.shape) != [len(row['full_ids']), 20480] or h.dtype != torch.bfloat16 or not torch.isfinite(h).all():
                r['problems'].append(f'feature tensor {f.name}')
        r['feature_shapes'] = shapes
        if len(shapes) != 3: r['problems'].append(f'{len(shapes)} feature tensors')
        ok &= not r['problems']
        rel.append((scope, key))
        print(scope, key[:12], 'problems', r['problems'], 'unchecked', unchecked, 'rollouts', [(x['cap'], x['tokens'], x['finish']) for x in rows], 'shapes', shapes)
    X.write(PKG / 'audit/s1_preflight_audit.json', dict(stage='s1_preflight', passed=ok, report=report, timestamp=now()))
    print('X5 S1 PREFLIGHT', 'PASS' if ok else 'FAIL')
    if a.confirm and ok:
        assert a.auditor and a.note
        for scope, key in rel:
            put(PKG / f'validation/collection_{scope}_{key}_release.json',
                dict(passed=True, manual_audit=True, contract=key, auditor=a.auditor, note=a.note, released_at=now(),
                     review='unchanged collect_missing.py (4 audited substitutions); canonical 8B case; selected = paper subset 43/44 '
                            'contracts; missing_ids = the 4,096 subset-43 IDs; artifact pins = staged pinned files; bounded generation and capture complete.'))


def s1_full(src, a):
    report, ok = {}, True
    for d in X.DOMAINS:
        scope = X.SCOPES[d]; r = report.setdefault(scope, dict(problems=[]))
        rels = sorted((PKG / 'validation').glob(f'collection_{scope}_*_release.json'))
        if len(rels) != 1:
            r['problems'].append('no single collection release'); ok = False; continue
        key = X.read(rels[0])['contract']; folder = src / f's1/collection/{scope}/{key}'
        c = X.read(folder / 'contract.json')
        if X.digest(c) != key: r['problems'].append('contract')
        roll = {}
        for f in (folder / 'rollouts').glob('*.json'):
            g = X.read(f)
            if not rollout_ok(g, key) or f.stem != X.digest(g['id']): r['problems'].append(f'rollout {f.name}')
            roll[g['id']] = g
        if sorted(roll) != c['missing_ids']: r['problems'].append(f'{len(roll)} rollouts != 4096 missing ids')
        s = X.read(folder / 'capture_summary.json') if (folder / 'capture_summary.json').is_file() else {}
        if not (s.get('complete') and not s.get('preflight') and s.get('contract') == key and s.get('records') == 4096 and not s.get('skipped')):
            r['problems'].append(f"capture summary {({k: s.get(k) for k in ('complete', 'preflight', 'records')})}")
        mp = src / f's1/bind_root/manifests/{scope}_subset{X.SUBSET}.json'
        if not mp.is_file():
            r['problems'].append('no manifest')
        else:
            m = X.read(mp)
            if m['contract'] != X.digest({k: v for k, v in m.items() if k != 'contract'}): r['problems'].append('manifest digest')
            sel = X.read(X.S1_DATA / f'prompt_data/{scope}_subset{X.SUBSET}.json')
            if [i['id'] for i in m['items']] != [x['group_id'] for x in sel['rows']]: r['problems'].append('manifest order != selection')
            if not (m['size'] == '8b' and m['domain'] == d and m['presentations'] == 4096 and m['response_cap'] == 4096 and m['collection_contract'] == key):
                r['problems'].append('manifest fields')
            bad = [i['id'] for i in m['items'] if i['length'] != min(len(roll[i['id']]['full_ids']), len(roll[i['id']]['prompt_token_ids']) + 4096)] if len(roll) == 4096 else ['?']
            if bad: r['problems'].append(f'{len(bad)} item lengths')
            r['manifest'] = dict(contract=m['contract'], items=len(m['items']), tokens=sum(i['length'] for i in m['items']))
        out = [len(g['output_ids']) for g in roll.values()]
        r['rollouts'] = dict(n=len(roll), cap_hits=sum(g['finish_reason'] == 'length' for g in roll.values()),
                             mean_output_tokens=sum(out) / max(1, len(out)), max_output_tokens=max(out or [0]))
        ok &= not r['problems']
        print(scope, key[:12], r['problems'], r.get('manifest'), r['rollouts'])
    X.write(PKG / 'audit/s1_audit.json', dict(stage='s1', passed=ok, report=report, timestamp=now()))
    print('X5 S1', 'PASS' if ok else 'FAIL')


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
    if v.get('trainable_parameters') != X.PARAMS: probs.append(f"params {v.get('trainable_parameters')}")
    if pf and not v.get('frozen_parameters_unchanged'): probs.append('frozen parameters changed')
    hl = [h for h in v.get('history') or [] if h.get('step') == 30]   # schedule check: lr(30) = LR * 0.5(1+cos(pi(30-25.6)/486.4))
    if not pf and (len(hl) != 1 or abs(hl[0]['lr'] / (X.ARMS[aid]['lr'] * .5 * (1 + math.cos(math.pi * (30 - 25.6) / 486.4))) - 1) > 1e-9):
        probs.append('schedule')
    exp = out / 'export/model.safetensors'
    h = X.sha(exp) if exp.is_file() else rs.get(f'{X.run_id(aid, d)}/export/model.safetensors')
    if not pf and not h: probs.append('no export')
    return dict(aid=aid, d=d, passed=not probs, problems=probs, export_sha256=h, first=l[0] if l else None, last=l[-1] if l else None,
                training_seconds=v.get('training_seconds'), peak_gpu_bytes=v.get('peak_gpu_bytes'))


def fits(src, a):
    pf = a.stage == 'fit_preflight'
    f = src / 'export_sha256.txt'
    rs = {}
    if f.is_file():
        for line in f.read_text().splitlines():
            h, p = line.split()
            rs[p.split('fits/', 1)[-1]] = h
    cells = [('maps_full_lr1e-3', 'math'), ('fusion_delta_lr1e-3', 'math')] if pf else [(x, d) for x in X.ARMS for d in X.DOMAINS]
    res = [fit_check(src, x, d, pf, rs) for x, d in cells]
    for r in res:
        print(r)
    ok = all(r['passed'] for r in res)
    X.write(PKG / f'audit/{a.stage}_audit.json', dict(stage=a.stage, passed=ok, cells=res, timestamp=now()))
    print('X5', a.stage.upper(), f"{sum(r['passed'] for r in res)}/{len(res)} PASS")
    if not a.confirm:
        return
    assert a.auditor and a.note
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, released_at=now())
    if pf and ok:
        for x in X.ARMS:
            for d in X.DOMAINS:
                put(PKG / 'validation' / f'fit_{x}_{d}_release.json', dict(base, arm=x, domain=d, spec=X.ARMS[x], x5=X.package_hashes()))
    elif not pf:
        for r in res:
            if r['passed'] and not (PKG / 'validation' / f"eval_{r['aid']}_{r['d']}_release.json").exists():
                put(PKG / 'validation' / f"eval_{r['aid']}_{r['d']}_release.json", dict(base, arm=r['aid'], domain=r['d'], export_sha256=r['export_sha256'], audit=r))


def vertex(tags, vals):
    """Parabola in log10(LR) through the best grid point and its two neighbours; None if the best is at an edge."""
    i = max(range(len(vals)), key=lambda j: vals[j])
    if i in (0, len(vals) - 1):
        return None, i
    xs = [math.log10(X.LRS[tags[j]]) for j in (i - 1, i, i + 1)]; ys = [vals[j] for j in (i - 1, i, i + 1)]
    (x0, x1, x2), (y0, y1, y2) = xs, ys
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    return (10 ** (-B / (2 * A)) if A < 0 else None), i


def results(src, a):
    sys.path.insert(0, str(X.X))
    from aggregate import metrics   # paper metric definitions, unchanged
    prov = X.read(PKG / 'data/dev/dev_provenance.json')
    rel = {X.read(p)['export_sha256']: (X.read(p)['arm'], X.read(p)['domain']) for p in (PKG / 'validation').glob('eval_*_release.json')}
    tau, prov_rows, native = {}, [], {}
    for fpath in sorted((src / 'evaluations').glob('*/part0.json')):
        j = X.read(fpath); c = j['contract']
        if not j.get('complete'):
            continue
        d = next((x for x in X.DOMAINS if c['case']['eval'] == X.DEV[x]), None)
        assert d and j['workers'] == 2 and j['worker'] == 0 and c['case'].get('x5_split') == 'dev' and c['cap'] == 2048 and c['temperature'] == 0
        ids = [r['id'] for r in j['rows']]
        assert ids == prov[d]['dev_group_ids'], f'{fpath}: rows != the 64 dev ids'
        m = metrics(j['rows'])
        if c['method'] == 'native':
            native[d] = m['average_acceptance']; continue
        cell = rel.get(c['checkpoint_sha'])
        assert cell and cell[1] == d, f'{fpath}: checkpoint sha not released for this target'
        assert (cell[0], d) not in tau, f'duplicate cell {cell}'
        tau[cell] = m['average_acceptance']
        prov_rows.append(dict(arm=cell[0], domain=d, key=fpath.parent.name, tau=m['average_acceptance'], cap_hits=m['cap_hits'],
                              mean_output_tokens=m['mean_output_tokens'], gpu=j.get('gpu_name'), job=j.get('job_id')))
    tags = list(X.LRS)
    gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v)) if v and all(v) else None
    fmt = lambda v, b=False: '--' if v is None else (f'**{v:.3f}**' if b else f'{v:.3f}')
    summary = {}
    L = ['# X5 dev tau: Qwen3-8B DFlash LoRA targets, learning-rate sweep (maps vs direct update)', '',
         'tau = pooled accepted tokens / verification steps (paper `aggregate.metrics` `average_acceptance`) over the 64 dev '
         'prompts (`--workers 2 --worker 0`), greedy, cap 2,048, timing pass 0, node09 (L40S). **Bold** = best LR in the row. '
         'Fitted = vertex of the parabola in log10(LR) through the best grid point and its two neighbours ("edge" = best at a grid end, not extrapolated). '
         'Every cell: export sha256 = its eval release, rows = the 64 dev group ids.', '']
    rows_by = {}
    for scope_name, ds in [(d, [d]) for d in X.DOMAINS] + [('geo. mean (2 targets)', list(X.DOMAINS))]:
        L += [f'## {scope_name}', '', '| kind | ' + ' | '.join(f'lr {t}' for t in tags) + ' | best LR | fitted LR |', '|---|' + '---|' * (len(tags) + 2)]
        for k in X.KINDS:
            vals = [gm([tau.get((f'{k}_lr{t}', d)) for d in ds]) for t in tags]
            if all(v is not None for v in vals):
                fit, i = vertex(tags, vals); best = tags[i]
            else:
                fit, i, best = None, None, None
            rows_by[(scope_name, k)] = dict(values=dict(zip(tags, vals)), best=best, fitted=fit)
            L.append(f'| {k} | ' + ' | '.join(fmt(v, j == i) for j, v in enumerate(vals)) + f" | {best or '--'} | {('%.3g' % fit) if fit else ('edge' if best else '--')} |")
        if scope_name in native:
            L.append(f'| native drafter (reference) | {native[scope_name]:.3f} (LR-independent) |' + ' |' * (len(tags) + 1))
        L.append('')
    L += ['## Comparison with Qwen3-4B DFlash (geo. mean dev tau over the same grid; L1 + X4, 5 targets)', '',
          '| model | kind | ' + ' | '.join(f'lr {t}' for t in tags) + ' | best LR | fitted LR |', '|---|---|' + '---|' * (len(tags) + 2)]
    for k in X.KINDS:
        f4, i4 = vertex(tags, FOUR_B[k])
        L.append(f'| Qwen3-4B (5 targets) | {k} | ' + ' | '.join(fmt(v, j == i4) for j, v in enumerate(FOUR_B[k])) + f' | {tags[i4]} | {FOUR_B_FIT[k]:.3g} (recomputed {f4:.3g}) |')
        r8 = rows_by[('geo. mean (2 targets)', k)]
        vals = [r8['values'][t] for t in tags]
        i8 = tags.index(r8['best']) if r8['best'] else None
        L.append(f'| Qwen3-8B (2 targets) | {k} | ' + ' | '.join(fmt(v, j == i8) for j, v in enumerate(vals)) + f" | {r8['best'] or '--'} | {('%.3g' % r8['fitted']) if r8['fitted'] else ('edge' if r8['best'] else '--')} |")
    L += ['', '## Pre-registered predictions', '', '| prediction | observed | held |', '|---|---|---|']
    for k in X.KINDS:
        r8 = rows_by[('geo. mean (2 targets)', k)]
        held = None if r8['best'] is None else r8['best'] in PRED[k]['best']
        summary[k] = dict(best=r8['best'], fitted=r8['fitted'], predicted_best=PRED[k]['best'], predicted_fitted=PRED[k]['fitted'], best_held=held)
        L.append(f"| {k}: best LR in {{{', '.join(PRED[k]['best'])}}}, fitted ~{PRED[k]['fitted']:.2g} | best {r8['best'] or '--'}, fitted "
                 f"{('%.3g' % r8['fitted']) if r8['fitted'] else ('edge' if r8['best'] else '--')} | {'--' if held is None else ('yes' if held else 'no')} |")
    if all(rows_by[('geo. mean (2 targets)', k)]['fitted'] for k in X.KINDS):
        ratio = rows_by[('geo. mean (2 targets)', 'fusion_delta')]['fitted'] / rows_by[('geo. mean (2 targets)', 'maps_full')]['fitted']
        L += ['', '| quantity | Qwen3-4B | Qwen3-8B |', '|---|---|---|', f"| fitted direct / fitted maps | {FOUR_B_FIT['fusion_delta'] / FOUR_B_FIT['maps_full']:.1f} | {ratio:.1f} |"]
        summary['fitted_ratio_direct_over_maps'] = ratio
    L += ['', '## Provenance per cell', '', '| arm | target | tau | cap hits | mean output tokens | eval key | job |', '|---|---|---|---|---|---|---|']
    for r in sorted(prov_rows, key=lambda r: (r['domain'], r['arm'])):
        L.append(f"| {r['arm']} | {r['domain']} | {r['tau']:.3f} | {r['cap_hits']} | {r['mean_output_tokens']:.0f} | {r['key'][:12]} | {r['job']} |")
    missing = [(x, d) for x in X.ARMS for d in X.DOMAINS if (x, d) not in tau]
    if missing:
        L += ['', f'**Missing cells ({len(missing)}):** ' + ', '.join(f'{x}/{d}' for x, d in missing)]
    text = '\n'.join(L) + '\n'; print(text)
    (PKG / 'results').mkdir(exist_ok=True); (PKG / 'results/X5_TABLE.md').write_text(text)
    X.write(PKG / 'results/x5_results.json', dict(tau={f'{x}/{d}': v for (x, d), v in tau.items()}, native=native,
                                                  tables={f'{s}/{k}': v for (s, k), v in rows_by.items()}, predictions=summary,
                                                  cells=prov_rows, missing=[f'{x}/{d}' for x, d in missing], four_b=dict(values=FOUR_B, fitted=FOUR_B_FIT)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['s1_preflight', 's1', 'fit_preflight', 'fit', 'results'])
    ap.add_argument('src'); ap.add_argument('--confirm', action='store_true'); ap.add_argument('--auditor'); ap.add_argument('--note')
    a = ap.parse_args(); src = Path(a.src)
    dict(s1_preflight=s1_preflight, s1=s1_full, fit_preflight=fits, fit=fits, results=results)[a.stage](src, a)


if __name__ == '__main__':
    main()
