#!/usr/bin/env python3
"""L6 results (CPU; local read-only node copies). Writes results.json and results.md.

  python3 -B aggregate.py <l6 copy> <t1o copy>

<t1o copy> must hold t1o's evaluations/ and runs/<cell>/export/overrides.safetensors of the four reference cells (their
sha256 identifies the reference records). Every L6 and reference cell must be a complete 128-prompt, pass-0 record of
the canonical evaluator whose contract equals the audited L6 template of its task except the allowed fields
(checkpoint_sha; method/draft fields for natives; code[t1o/*] vs code[l6/*]). Natives: t1o's three same-campaign passes
per task, or this package's fallback natives if t1o has none (README 3.5).

Metrics (paper aggregate.metrics): tau = average acceptance length (pooled; deterministic under greedy decoding, the
primary between-arm metric), request TPS = mean over prompts; x native = arm request TPS / mean native request TPS of the
3 native passes; HM over the 4 tasks of x native; geometric-mean tau. Pre-registered reading (README 3.6): per task, a
LoRA arm "matches" RelaySpec if |delta x native| <= 0.02 (one-pass timing noise 1-3%) and its tau is within 2%;
otherwise RelaySpec "leads" / "trails". Every planned cell is reported; failures are listed, never dropped.

  python3 -B aggregate.py <l6 copy> <t1o copy> --l6b          (README Amendment A3; writes results_l6b.json/.md)

L6b: the dev-selected L6b arms (rectid, rectid_map), L6's dev-selected arms (xavier, lsq), lsq_only and whichever t1o
reference exports are in the t1o copy (missing ones are listed as pending). Natives: L6b arms use L6b same-campaign
natives if all three passes of a task exist (optional stage l6b_native), else the L6 denominator; every other cell uses
the L6 denominator (t1o natives, else L6's A2 natives). Pre-registered reading: per task, the L6 band rule for each
pair in L6B_PAIRS (|delta x native| <= 0.02 and |delta tau| <= 2% -> matches, else the faster cell leads).
L6 records and L6b records are told apart by the L6b code entries in the contract (find(..., l6b=...)), so the L6
aggregation is unchanged when L6b records are present in the same copy.
"""
import json
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
from select_lr import load_cells, paper_metrics, task_of  # noqa: E402

PAPER_T1 = {'math': (0.999, 7.99), 'gsm': (0.985, 6.23), 'code': (0.839, 4.76), 'chat': (0.897, 2.89)}   # Tables 3/4
NATIVE_FIELDS = {'method', 'case.draft', 'case.layers', 'draft_config_sha', 'artifact_sha256', 'checkpoint_sha', 'timing_pass'}
BAND = 0.02


def allowed(contract, tmpl, native=False):
    fields = C.field_diff({k: v for k, v in contract.items() if k != 'code'}, {k: v for k, v in tmpl.items() if k != 'code'})
    code = {k for k in set(contract['code']) | set(tmpl.get('code', {})) if contract['code'].get(k) != tmpl.get('code', {}).get(k)}
    ok_fields = set(fields) <= (NATIVE_FIELDS if native else {'checkpoint_sha'})
    ok_code = all(k.startswith(('l6/', 't1o/')) for k in code)
    return ok_fields and ok_code, fields, sorted(code)


def is_l6b(cell):
    return 'l6/l6b_eval.py' in cell['contract'].get('code', {})


def find(cells, task, sha=None, native=False, timing=0, l6b=False):
    hit = [c for c in cells.values() if is_l6b(c) == l6b and task_of(c['contract']) == task
           and c['contract'].get('case', {}).get('cohort') is None
           and c['contract']['timing_pass'] == timing and len(c['rows']) == 128 and
           (c['contract']['method'] == 'native' if native else c['contract']['checkpoint_sha'] == sha)]
    return hit[0] if len(hit) == 1 else None


def main():
    l6, t1o = Path(sys.argv[1]), Path(sys.argv[2])
    metrics = paper_metrics()
    templates = C.read(PKG / 'validation/eval_templates.json')['templates']
    cells_l6, cells_t1o = load_cells(l6), load_cells(t1o)
    arms = {C.LSQ_ONLY: C.read(l6 / 'audit/solve.json')['binding']['export_sha256']}
    sel = PKG / 'data/lr_selection.json'
    evaluated = list(C.read(sel)['selected'].values()) if sel.exists() else [k for k, v in C.ARMS.items() if v['core']]
    for arm in evaluated:
        arms[arm] = C.read(l6 / 'audit' / f'export_{arm}.json')['export_sha256']
    refs = {r: C.sha(t1o / 'runs' / cell / 'export/overrides.safetensors') for r, cell in C.T1O_REF_CELLS.items()}
    out, issues = dict(tasks={}, arms=list(arms), references=refs, evaluated_fit_arms=evaluated), []
    for t in C.TASKS:
        tmpl = dict(templates[t])
        natives = [find(cells_t1o, t, native=True, timing=p) for p in (0, 1, 2)]
        source = 't1o'
        if any(n is None for n in natives):
            natives = [find(cells_l6, t, native=True, timing=p) for p in (0, 1, 2)]; source = 'l6_fallback'
        if any(n is None for n in natives):
            issues.append(f'{t}: native passes missing'); continue
        for n in natives:
            ok, f, code = allowed(n['contract'], tmpl, native=True)
            if not ok:
                issues.append(f'{t}: native contract differs in {f} {code}')
        nat = [metrics(n['rows']) for n in natives]
        native_tps = sum(m['mean_request_tps'] for m in nat) / 3
        row = dict(native=dict(source=source, tps=[m['mean_request_tps'] for m in nat], tau=nat[0]['average_acceptance']), cells={})
        for name, sha, pool in [(a, s, cells_l6) for a, s in arms.items()] + [(f'ref:{r}', s, cells_t1o) for r, s in refs.items()]:
            c = find(pool, t, sha=sha) or (find(cells_l6, t, sha=sha) if pool is cells_t1o else None)
            if c is None:
                issues.append(f'{t}: {name} missing'); continue
            ok, f, code = allowed(c['contract'], tmpl)
            if not ok:
                issues.append(f'{t}: {name} contract differs in {f} {code}')
            m = metrics(c['rows'])
            row['cells'][name] = dict(x_native=m['mean_request_tps'] / native_tps, tau=m['average_acceptance'],
                                      tps=m['mean_request_tps'], cap_hits=m['cap_hits'], output_tokens=m['output_tokens'])
        out['tasks'][t] = row
    summary = {}
    for name in list(arms) + [f'ref:{r}' for r in refs]:
        xs = [out['tasks'][t]['cells'][name]['x_native'] for t in out['tasks'] if name in out['tasks'][t]['cells']]
        ts = [out['tasks'][t]['cells'][name]['tau'] for t in out['tasks'] if name in out['tasks'][t]['cells']]
        if len(xs) == len(C.TASKS):
            summary[name] = dict(hm_x_native=len(xs) / sum(1 / x for x in xs), gm_tau=math.exp(sum(map(math.log, ts)) / len(ts)))
    out['summary'] = summary
    reading = {}
    for arm in evaluated:
        for ref in ('ref:e6_both', 'ref:e10_mse25_lr1e-3'):
            for t in out['tasks']:
                cl = out['tasks'][t]['cells']
                if arm in cl and ref in cl:
                    d, dt = cl[arm]['x_native'] - cl[ref]['x_native'], cl[arm]['tau'] / cl[ref]['tau'] - 1
                    reading[f'{arm} vs {ref} / {t}'] = 'matches' if abs(d) <= BAND and abs(dt) <= BAND else (
                        'RelaySpec leads' if d < 0 else 'RelaySpec trails')
    out['reading'] = reading
    out['issues'] = issues
    out['paper_t1_numina'] = PAPER_T1
    C.write(PKG / 'results.json', out)
    lines = ['# L6 results (T1 = Qwen3-8B <- Qwen3-4B DFlash; NuminaMath; canonical evaluator, pass 0)', '',
             '| Cell | ' + ' | '.join(f'{t} x native | {t} tau' for t in C.TASKS) + ' | HM x native | GM tau |',
             '|---|' + '---:|' * (2 * len(C.TASKS) + 2)]
    for name in list(arms) + [f'ref:{r}' for r in refs]:
        vals = []
        for t in C.TASKS:
            c = out['tasks'].get(t, {}).get('cells', {}).get(name)
            vals += [f"{c['x_native']:.3f}" if c else '--', f"{c['tau']:.2f}" if c else '--']
        s = summary.get(name)
        lines.append(f'| {name} | ' + ' | '.join(vals) + f" | {s['hm_x_native']:.3f} | {s['gm_tau']:.2f} |" if s else
                     f'| {name} | ' + ' | '.join(vals) + ' | -- | -- |')
    lines += ['', 'Paper (Tables 3/4, three-fit mean): ' + ', '.join(f'{t} {v[0]:.3f}/{v[1]:.2f}' for t, v in PAPER_T1.items()),
              '', '## Pre-registered reading', ''] + [f'- {k}: {v}' for k, v in sorted(reading.items())]
    lines += ['', '## Issues', ''] + ([f'- {i}' for i in issues] or ['- none'])
    (PKG / 'results.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, indent=1)); print('issues:', issues)


L6B_PAIRS = [   # (cell A, cell B, question) -- README Amendment A3, fixed before any L6b output; names resolved in main_l6b
    ('rectid_map', 'rectid', 'what training the map adds (same identity init, LoRA, data, objective, schedule)'),
    ('rectid', 'xavier', 'frozen projection: rectangular identity vs the seed-42 Xavier init (both + drafter LoRA)'),
    ('rectid', 'lsq', 'frozen data-free identity map vs frozen least-squares map (both + drafter LoRA)'),
    ('rectid_map', 'lsq', 'trained identity map + LoRA vs frozen least-squares map + LoRA'),
    ('rectid', 'lsq_only', 'identity map + LoRA vs least-squares map alone'),
    ('rectid_map', 'lsq_only', 'trained identity map + LoRA vs least-squares map alone'),
    ('rectid_map', 'ref:e10_mse25_lr1e-3', 'vs RelaySpec, data-matched (Eq. 5, same 8,192 records, 3,072 updates)'),
    ('rectid_map', 'ref:e6_both', 'vs RelaySpec, canonical Table 3/4 recipe'),
    ('rectid_map', 'ref:e10_auf_lr1e-4', 'vs trained maps + AUF alone (Xavier init), LR 1e-4'),
    ('rectid_map', 'ref:e10_auf_lr1e-3', 'vs trained maps + AUF alone (Xavier init), LR 1e-3'),
    ('rectid', 'ref:e10_mse25_lr1e-3', 'vs RelaySpec, data-matched'),
    ('rectid', 'ref:e6_both', 'vs RelaySpec, canonical'),
]


def natives_for(cells_a, cells_b, task, l6b):
    for pool, flag, source in ([(cells_a, True, 'l6b')] if l6b else []) + [(cells_b, False, 't1o'), (cells_a, False, 'l6_fallback')]:
        nat = [find(pool, task, native=True, timing=p, l6b=flag) for p in (0, 1, 2)]
        if all(n is not None for n in nat):
            return nat, source
    return None, None


def main_l6b(l6, t1o):
    import common_l6b as B
    metrics = paper_metrics()
    tl6 = C.read(PKG / 'validation/eval_templates.json')['templates']
    tb = C.read(B.TEMPLATES)['templates']
    cells_l6 = load_cells(l6)
    cells_t1o = load_cells(t1o) if (t1o / 'evaluations').is_dir() else {}
    selb, sel6 = C.read(B.SELECTION), C.read(B.L6_SELECTION)['selected']
    arms, issues, alias = {}, [], {}
    for i in B.INTERFACES:
        arm = selb['selected'][i]
        if arm is None:
            issues.append(f'L6b {i}: no candidate (both learning rates stopped; README A3)'); continue
        arms[arm] = dict(sha=C.read(l6 / 'audit' / f'export_{arm}.json')['export_sha256'], tmpl=tb, l6b=True, role=f'L6b {i}')
        alias[i] = arm
    for i, arm in sel6.items():
        arms[arm] = dict(sha=C.read(l6 / 'audit' / f'export_{arm}.json')['export_sha256'], tmpl=tl6, l6b=False,
                         role=f'L6 {i} + LoRA (dev-selected)')
        alias[i] = arm
    arms[C.LSQ_ONLY] = dict(sha=C.read(l6 / 'audit/solve.json')['binding']['export_sha256'], tmpl=tl6, l6b=False,
                            role='L6 least-squares map alone')
    alias['lsq_only'] = C.LSQ_ONLY
    for r, cell in C.T1O_REF_CELLS.items():
        f = t1o / 'runs' / cell / 'export/overrides.safetensors'
        if f.is_file():
            arms[f'ref:{r}'] = dict(sha=C.sha(f), tmpl=tl6, l6b=False, role=C.T1O_REFERENCES[r]); alias[f'ref:{r}'] = f'ref:{r}'
        else:
            issues.append(f'reference {r}: t1o export not in the t1o copy (pending)')
    out = dict(amendment=B.AMENDMENT, tasks={}, arms={k: {kk: vv for kk, vv in v.items() if kk != 'tmpl'} for k, v in arms.items()},
               l6b_selection=selb['selected'], l6b_dev_geometric_mean_tau=selb['geometric_mean_tau'], l6_selection=sel6)
    for t in C.TASKS:
        row = dict(natives={}, cells={})
        dens = {}
        for flag in (False, True):
            nat, source = natives_for(cells_l6, cells_t1o, t, flag)
            if nat is None:
                issues.append(f'{t}: native passes missing'); continue
            for n in nat:
                ok, f, code = allowed(n['contract'], (tb if source == 'l6b' else tl6)[t], native=True)
                if not ok:
                    issues.append(f'{t}: native ({source}) contract differs in {f} {code}')
            ms = [metrics(n['rows']) for n in nat]
            dens[flag] = sum(m['mean_request_tps'] for m in ms) / 3
            row['natives']['l6b_arms' if flag else 'l6_and_reference_cells'] = dict(source=source, tps=[m['mean_request_tps'] for m in ms],
                                                                                     tau=ms[0]['average_acceptance'])
        for name, spec in arms.items():
            if spec['l6b'] not in dens:
                continue
            pool = cells_t1o if name.startswith('ref:') else cells_l6
            c = find(pool, t, sha=spec['sha'], l6b=spec['l6b']) or (find(cells_l6, t, sha=spec['sha']) if pool is cells_t1o else None)
            if c is None:
                issues.append(f'{t}: {name} missing'); continue
            ok, f, code = allowed(c['contract'], spec['tmpl'][t])
            if not ok:
                issues.append(f'{t}: {name} contract differs in {f} {code}')
            m = metrics(c['rows'])
            row['cells'][name] = dict(x_native=m['mean_request_tps'] / dens[spec['l6b']], tau=m['average_acceptance'],
                                      tps=m['mean_request_tps'], cap_hits=m['cap_hits'], output_tokens=m['output_tokens'])
        out['tasks'][t] = row
    summary = {}
    for name in arms:
        xs = [out['tasks'][t]['cells'][name]['x_native'] for t in out['tasks'] if name in out['tasks'][t]['cells']]
        ts = [out['tasks'][t]['cells'][name]['tau'] for t in out['tasks'] if name in out['tasks'][t]['cells']]
        if len(xs) == len(C.TASKS):
            summary[name] = dict(hm_x_native=len(xs) / sum(1 / x for x in xs), gm_tau=math.exp(sum(map(math.log, ts)) / len(ts)))
    out['summary'] = summary
    reading = {}
    for a_key, b_key, question in L6B_PAIRS:
        A, Bc = alias.get(a_key), alias.get(b_key)
        if A is None or Bc is None:
            reading[f'{a_key} vs {b_key}'] = dict(question=question, status='not available'); continue
        per = {}
        for t in out['tasks']:
            cl = out['tasks'][t]['cells']
            if A in cl and Bc in cl:
                d, dt = cl[A]['x_native'] - cl[Bc]['x_native'], cl[A]['tau'] / cl[Bc]['tau'] - 1
                per[t] = dict(label='matches' if abs(d) <= BAND and abs(dt) <= BAND else (f'{A} leads' if d > 0 else f'{Bc} leads'),
                              delta_x_native=d, relative_delta_tau=dt)
        hm = {k: summary[k]['hm_x_native'] for k in (A, Bc) if k in summary}
        reading[f'{A} vs {Bc}'] = dict(question=question, per_task=per, hm_x_native=hm)
    out['reading'] = reading
    out['issues'] = issues
    C.write(PKG / 'results_l6b.json', out)
    lines = ['# L6b results (README Amendment A3; T1 = Qwen3-8B <- Qwen3-4B DFlash; canonical evaluator, pass 0)', '',
             '| Cell | Role | ' + ' | '.join(f'{t} x native | {t} tau' for t in C.TASKS) + ' | HM x native | GM tau |',
             '|---|---|' + '---:|' * (2 * len(C.TASKS) + 2)]
    for name, spec in arms.items():
        vals = []
        for t in C.TASKS:
            c = out['tasks'].get(t, {}).get('cells', {}).get(name)
            vals += [f"{c['x_native']:.3f}" if c else '--', f"{c['tau']:.2f}" if c else '--']
        sm = summary.get(name)
        lines.append(f"| {name} | {spec['role']} | " + ' | '.join(vals) +
                     (f" | {sm['hm_x_native']:.3f} | {sm['gm_tau']:.2f} |" if sm else ' | -- | -- |'))
    lines += ['', 'Natives per task: ' + '; '.join(f"{t}: " + ', '.join(f"{k} from {v['source']}" for k, v in r['natives'].items())
                                                   for t, r in out['tasks'].items()),
              '', '## L6b dev selection (geometric-mean dev tau)', '',
              *[f'- {k}: {v:.3f}' for k, v in sorted(selb['geometric_mean_tau'].items())],
              f"- selected: {selb['selected']}", '', '## Pre-registered reading (README A3)', '']
    for k, v in reading.items():
        if 'per_task' not in v:
            lines.append(f"- {k} ({v['question']}): {v['status']}"); continue
        lines.append(f"- {k} ({v['question']}): " + '; '.join(f"{t} {r['label']}" for t, r in v['per_task'].items()) +
                     ('; HM ' + ' / '.join(f'{x:.3f}' for x in v['hm_x_native'].values()) if v['hm_x_native'] else ''))
    lines += ['', '## Issues', ''] + ([f'- {i}' for i in issues] or ['- none'])
    (PKG / 'results_l6b.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, indent=1)); print('issues:', issues)


if __name__ == '__main__':
    if '--l6b' in sys.argv:
        args = [x for x in sys.argv[1:] if x != '--l6b']
        main_l6b(Path(args[0]), Path(args[1]))
    else:
        main()
