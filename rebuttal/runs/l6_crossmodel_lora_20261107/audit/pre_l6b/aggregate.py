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


def find(cells, task, sha=None, native=False, timing=0):
    hit = [c for c in cells.values() if task_of(c['contract']) == task and c['contract'].get('case', {}).get('cohort') is None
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


if __name__ == '__main__':
    main()
