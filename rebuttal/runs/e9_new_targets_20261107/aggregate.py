#!/usr/bin/env python3
"""Aggregate E9/L8 (CPU, local): results.json + results.md from a fetched node copy. Reports every run.

  python3 aggregate.py <node package copy>

Metrics are the paper's (experiments/paper_expansion_20260919/aggregate.metrics, unchanged): mean request TPS, tau
(average acceptance length), cap hits. Per target: native = mean over its 3 timing passes; per arm and subset: mean
over that checkpoint's passes; x-native(subset) = mean TPS(arm, subset) / native mean TPS; the arm's x-native is the
mean over subsets 43/44 (both values are reported). Headroom (README 2.6): H_tau = 1 - tau_native(LoRA target) /
tau_native(base target, same 128 prompts) where base-target runs exist, H_w from headroom/static.json; the gain is the
maps_full x-native (Table 2 values from data/reference/table2.json for the five paper targets, this package for the
two new ones); Spearman rho over the targets with both numbers, and the pre-registered two-target ordering check.
"""
import copy
import importlib.util
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import (X, DOMAINS, TARGETS, SUBSETS, PRIMARY_KINDS, OPTIONAL_KINDS, NATIVE_PASSES, HEADROOM_TARGETS, digest, read, write)  # noqa: E402
import pinned  # noqa: E402


def paper_metrics():
    pinned.verify('aggregate')
    sys.path.insert(0, str(X))
    spec = importlib.util.spec_from_file_location('paper_aggregate', X / 'aggregate.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.metrics


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def main():
    src = Path(sys.argv[1])
    metrics = paper_metrics()
    runs = {}
    for f in src.glob('evaluations/*/part0.json'):
        j = read(f)
        if j.get('complete') and len(j['rows']) == 128:
            runs[j['key']] = j
    templates = read(HERE / 'validation/eval_templates.json')
    plan = read(HERE / 'validation/test_plan.json') if (HERE / 'validation/test_plan.json').exists() else {}
    out = dict(targets={}, headroom={}, missing=[])
    for d in DOMAINS:
        nat = []
        for p in NATIVE_PASSES:
            c = copy.deepcopy(templates[f'{d}/native']); c['timing_pass'] = p; k = digest(c)
            if k in runs:
                nat.append(metrics(runs[k]['rows']))
            else:
                out['missing'].append(f'{d} native pass {p}')
        if not nat:
            continue
        native_tps = st.mean(m['mean_request_tps'] for m in nat)
        t = dict(native=dict(mean_request_tps=native_tps, tau=nat[0]['average_acceptance'], passes=len(nat), cap_hits=nat[0]['cap_hits'],
                             mean_output_tokens=nat[0]['mean_output_tokens']), arms={})
        for kind in PRIMARY_KINDS + OPTIONAL_KINDS:
            per = {}
            for s in SUBSETS:
                rid = f'4b_{d}_subset{s}_{kind}'
                e = plan.get(rid)
                if not e or 'keys' not in e:
                    if kind in PRIMARY_KINDS:
                        out['missing'].append(f'{rid}: {e.get("skipped") if e else "no release"}')
                    continue
                ms = [metrics(runs[k]['rows']) for k in e['keys'] if k in runs]
                if len(ms) != len(e['keys']):
                    out['missing'].append(f'{rid}: {len(e["keys"]) - len(ms)} passes missing')
                if ms:
                    tps = st.mean(m['mean_request_tps'] for m in ms)
                    per[s] = dict(mean_request_tps=tps, x_native=tps / native_tps, tau=ms[0]['average_acceptance'], passes=len(ms),
                                  cap_hits=ms[0]['cap_hits'])
            if per:
                t['arms'][kind] = dict(subsets=per, x_native=st.mean(v['x_native'] for v in per.values()),
                                       tau=st.mean(v['tau'] for v in per.values()))
        out['targets'][d] = t
    table2 = read(HERE / 'data/reference/table2.json')['cells']
    static = read(src / 'headroom/static.json')['targets'] if (src / 'headroom/static.json').exists() else {}
    base_tau = {}
    for j in runs.values():
        c = j['contract']
        if c['case'].get('e9_headroom') == 'base_target':
            for name, (size, d) in HEADROOM_TARGETS.items():
                ev = (f'rebuttal/runs/e9_new_targets_20261107/data/eval/4b_{d}_eval.json' if d in DOMAINS else None)
                if c['case']['eval'] == ev or (d not in DOMAINS and c['case']['eval'].endswith(f'{d}_eval.json')
                                               and ('qwen3_8b' in c['case']['target']) == (size == '8b')):
                    base_tau[name] = metrics(j['rows'])['average_acceptance']
    for name, (size, d) in HEADROOM_TARGETS.items():
        if d in DOMAINS:
            t = out['targets'].get(d, {})
            gain = t.get('arms', {}).get('maps_full', {}).get('x_native'); lora_tau = t.get('native', {}).get('tau')
        else:
            gain, lora_tau = table2[name]['x_native'], table2[name]['native_tau']
        h_tau = (1 - lora_tau / base_tau[name]) if (name in base_tau and lora_tau) else None
        out['headroom'][name] = dict(gain_maps_full_x_native=gain, native_tau_lora_target=lora_tau, native_tau_base_target=base_tau.get(name),
                                     H_tau=h_tau, H_w=static.get(name, {}).get('H_w'), new_target=d in DOMAINS)
    for stat in ('H_tau', 'H_w'):
        pts = [(v[stat], v['gain_maps_full_x_native']) for v in out['headroom'].values() if v[stat] is not None and v['gain_maps_full_x_native'] is not None]
        new = [out['headroom'][f'4b_{d}'] for d in DOMAINS]
        order = None
        if all(v[stat] is not None and v['gain_maps_full_x_native'] is not None for v in new):
            order = (new[0][stat] > new[1][stat]) == (new[0]['gain_maps_full_x_native'] > new[1]['gain_maps_full_x_native'])
        out[f'prediction_{stat}'] = dict(n=len(pts), spearman_rho=spearman([p[0] for p in pts], [p[1] for p in pts]),
                                         new_targets_order_as_predicted=order)
    write(HERE / 'results.json', out)
    lines = ['# E9 / L8 results (generated by aggregate.py; every run reported)', '',
             '| Target | Arm | x-native (s43 / s44 / mean) | tau | passes |', '|---|---|---|---|---|']
    for d, t in out['targets'].items():
        lines.append(f"| {d} | native (unadapted DFlash) | 1.000 | {t['native']['tau']:.3f} | {t['native']['passes']} |")
        for kind, a in t['arms'].items():
            s = a['subsets']
            lines.append(f"| {d} | {kind} | {s.get(43, {}).get('x_native', float('nan')):.3f} / {s.get(44, {}).get('x_native', float('nan')):.3f} / "
                         f"{a['x_native']:.3f} | {a['tau']:.3f} | {'/'.join(str(v['passes']) for v in s.values())} |")
    lines += ['', '| LoRA target | maps_full x-native | native tau (LoRA) | native tau (base) | H_tau | H_w |', '|---|---|---|---|---|---|']
    fmt = lambda v, n=3: '--' if v is None else f'{v:.{n}f}'
    for name, h in out['headroom'].items():
        lines.append(f"| {name}{' (new)' if h['new_target'] else ''} | {fmt(h['gain_maps_full_x_native'])} | {fmt(h['native_tau_lora_target'])} | "
                     f"{fmt(h['native_tau_base_target'])} | {fmt(h['H_tau'])} | {fmt(h['H_w'], 5)} |")
    for stat in ('H_tau', 'H_w'):
        p = out[f'prediction_{stat}']
        lines.append(f"\n{stat}: Spearman rho over {p['n']} targets = {fmt(p['spearman_rho'])}; new-target order as predicted: {p['new_targets_order_as_predicted']}")
    if out['missing']:
        lines += ['', 'Missing / skipped: ' + '; '.join(out['missing'])]
    (HERE / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
