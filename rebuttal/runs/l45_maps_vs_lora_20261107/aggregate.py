#!/usr/bin/env python3
"""Aggregate L4 and L5 (CPU, local). Writes results.json and results.md. Reports every run; never drops a cell.

  python3 aggregate.py <L4/L5 node package copy> <L1 node package copy>

Metrics are the paper's (experiments/paper_expansion_20260919/aggregate.metrics, unchanged): mean request TPS (mean
over prompts of output tokens / CUDA-synchronized generation seconds) and pooled acceptance tau.

L4 (pre-registered, README 2.3): x unadapted(arm, target, N) = TPS of the N-example fit (1 timing pass) / mean TPS of
L1's same-campaign unadapted ("native") drafter on the same 128 Table-2 prompts (3 passes, L1 test). N = 4,096 is
L1's subset-43 fit at the same selected LR (L1 test, timing pass 0; the 3-pass mean of maps_full is shown too).
Reported per target and N: x unadapted and tau for maps_full and body_r128, the difference maps - LoRA, the
fraction of the N = 4,096 gain reached, (x(N) - 1) / (x(4096) - 1), and the harmonic mean over the three targets.
Drift check: the L4 campaign's own unadapted pass 0 / L1's unadapted mean (reported; not used as denominator).

L5 (pre-registered, README 2.4): for target LoRA t and off-task workload w, x unadapted(arm) = mean over the arm's two
L1 checkpoints (subsets 43/44, 1 pass each) of TPS / mean TPS of the unadapted drafter on the same (t, w) (3 passes);
tau ratio likewise. On-task diagonal: L1's test cells with the same definition (pass 0 per checkpoint; L1's own
3-pass maps_full value shown too). Summary per arm: harmonic mean over the 6 off-task cells, the number of off-task
cells below 1 - 0.02 (outside one-pass timing noise), and per-cell maps - LoRA. Every L5 row's prompt tokens are
required to equal the workload's paper Table-2 inputs; output identity with the unadapted run is reported (greedy
speculative decoding is lossless up to BF16 numerics).
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import (X, DOMAINS, NAMES, SIZES, FULL, PRIMARY, O1, L5_KINDS, L5_CELLS, NOISE_BAND, read, write, binding)  # noqa: E402

def _paper_metrics():
    """experiments/paper_expansion_20260919/aggregate.metrics, unchanged (loaded under a non-colliding name)."""
    import importlib.util
    sys.path.insert(1, str(X))   # its 'from common import *' -> paper_expansion common
    spec = importlib.util.spec_from_file_location('paper_aggregate', X / 'aggregate.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.metrics


metrics = _paper_metrics()

ADAPTER = {'model_staging/qwen3_4b_math_lora_20260906/math_grpo': 'math', 'experiments/dflash_kicad_mechanism_20260908/adapter': 'kicad',
           'experiments/dflash_nanocoder_20260909/adapter': 'nanocoder'}


def load(src, key, workload=None):
    j = read(src / 'evaluations' / key / 'part0.json')
    assert j['key'] == key and j['complete'] and not j['preflight'] and len(j['rows']) == 128
    return j


def paper_inputs():
    out = {}
    for f in sorted(glob.glob(str(X / 'evaluations/*/part0.json'))):
        j = json.loads(Path(f).read_text()); c = j['contract']; d = ADAPTER.get(c['case'].get('adapter') or '')
        if d and c['temperature'] == 0 and not j.get('preflight') and len(j['rows']) == 128 and c['method'] == 'native':
            out.setdefault(d, {r['id']: r['input_ids'] for r in j['rows']})
    return out


def m(j):
    x = metrics(j['rows'])
    return dict(tps=x['mean_request_tps'], tau=x['average_acceptance'], cap_hits=x['cap_hits'], mean_output_tokens=x['mean_output_tokens'])


def hm(xs):
    return st.harmonic_mean(xs) if xs and all(x and x > 0 for x in xs) else None


def l4(src, l1src, b, keys):
    plan = read(PKG / 'validation/l4_eval_plan.json')['jobs']
    kinds = PRIMARY + (O1 if any(e.get('kind') in O1 for e in plan.values()) else [])   # O1 only when it was run
    out = {}
    for d in DOMAINS:
        nat = [m(load(l1src, k)) for k in keys[d]['native']]
        den = st.mean(x['tps'] for x in nat)
        drift_key = plan.get(f'l4_{d}_native_p0', {}).get('key')
        drift = m(load(src, drift_key)) if drift_key and (src / 'evaluations' / drift_key / 'part0.json').exists() else None
        row = dict(native_l1=dict(tps=den, passes=[x['tps'] for x in nat], tau=st.mean(x['tau'] for x in nat)),
                   drift_check=dict(tps=drift['tps'], ratio_to_l1=drift['tps'] / den) if drift else None, arms={})
        for kind in kinds:
            lr = b['lr'][kind][d]
            if not lr:
                continue
            pts = {}
            for n in SIZES:
                e = plan.get(f'l4_{d}_{kind}_n{n}_p0')
                if not e or not (src / 'evaluations' / e['key'] / 'part0.json').exists():
                    pts[n] = None; continue
                x = m(load(src, e['key'])); pts[n] = dict(x, x_unadapted=x['tps'] / den)
            l1e = keys[d]['arms'].get(kind, {}).get('43')
            if l1e and l1e.get('keys'):
                ms = [m(load(l1src, k)) for k in l1e['keys']]
                pts[FULL] = dict(ms[0], x_unadapted=ms[0]['tps'] / den, x_unadapted_all_passes=st.mean(x['tps'] for x in ms) / den,
                                 passes=len(ms), source='L1 test')
            full = pts.get(FULL)
            for n, p in pts.items():
                if p and full and n != FULL and full['x_unadapted'] != 1:
                    p['fraction_of_4096_gain'] = (p['x_unadapted'] - 1) / (full['x_unadapted'] - 1)
            row['arms'][kind] = dict(lr=lr, points=pts)
        out[d] = row
    summary = {}
    for kind in kinds:
        summary[kind] = {n: hm([(out[d]['arms'].get(kind, {}).get('points', {}).get(n) or {}).get('x_unadapted') for d in DOMAINS])
                         for n in SIZES + [FULL]}
    return dict(targets=out, hm=summary)


def l5(src, l1src, keys):
    plan = read(PKG / 'validation/l5_eval_plan.json')['jobs']
    inputs = paper_inputs()
    cells = {}
    for t, w in L5_CELLS:
        nat_j = [load(src, plan[f'l5_{t}_{w}_native_p{p}']['key']) for p in (0, 1, 2)
                 if f'l5_{t}_{w}_native_p{p}' in plan and (src / 'evaluations' / plan[f'l5_{t}_{w}_native_p{p}']['key'] / 'part0.json').exists()]
        for j in nat_j:
            assert all(r['input_ids'] == inputs[w][r['id']] for r in j['rows']), f'{t}->{w}: prompt tokens differ'
        nat = [m(j) for j in nat_j]
        cell = dict(target=t, workload=w, unadapted=dict(tps=st.mean(x['tps'] for x in nat) if nat else None, passes=[x['tps'] for x in nat],
                                                         tau=st.mean(x['tau'] for x in nat) if nat else None,
                                                         mean_output_tokens=nat[0]['mean_output_tokens'] if nat else None,
                                                         cap_hits=nat[0]['cap_hits'] if nat else None), arms={})
        ref_out = {r['id']: r['output_ids'] for r in nat_j[0]['rows']} if nat_j else {}
        for kind in L5_KINDS:
            subs = {}
            for s in (43, 44):
                e = plan.get(f'l5_{t}_{w}_{kind}_s{s}_p0')
                if not e or not (src / 'evaluations' / e['key'] / 'part0.json').exists():
                    subs[s] = None; continue
                j = load(src, e['key'])
                assert all(r['input_ids'] == inputs[w][r['id']] for r in j['rows'])
                x = m(j)
                x['outputs_identical_to_unadapted'] = sum(ref_out.get(r['id']) == r['output_ids'] for r in j['rows'])
                if cell['unadapted']['tps']:
                    x.update(x_unadapted=x['tps'] / cell['unadapted']['tps'], tau_ratio=x['tau'] / cell['unadapted']['tau'])
                subs[s] = dict(x, run=e['run'], lr=e['lr'])
            ok = [v for v in subs.values() if v and 'x_unadapted' in v]
            cell['arms'][kind] = dict(subsets=subs, x_unadapted=st.mean(v['x_unadapted'] for v in ok) if ok else None,
                                      tau_ratio=st.mean(v['tau_ratio'] for v in ok) if ok else None)
        xm, xb = cell['arms']['maps_full']['x_unadapted'], cell['arms']['body_r128']['x_unadapted']
        cell['maps_minus_lora'] = xm - xb if xm is not None and xb is not None else None
        cells[f'{t}->{w}'] = cell
    diag = {}
    for t in DOMAINS:
        nat = [m(load(l1src, k)) for k in keys[t]['native']]; den = st.mean(x['tps'] for x in nat)
        diag[t] = {}
        for kind in L5_KINDS:
            vals, alls = [], []
            for s in ('43', '44'):
                e = keys[t]['arms'].get(kind, {}).get(s)
                if e and e.get('keys'):
                    ms = [m(load(l1src, k)) for k in e['keys']]
                    vals.append(ms[0]['tps'] / den); alls.append(st.mean(x['tps'] for x in ms) / den)
            diag[t][kind] = dict(x_unadapted_pass0=st.mean(vals) if vals else None, x_unadapted_l1_convention=st.mean(alls) if alls else None)
    summary = {}
    for kind in L5_KINDS:
        xs = [c['arms'][kind]['x_unadapted'] for c in cells.values()]
        summary[kind] = dict(hm_offtask=hm(xs), cells_below_noise=sum(1 for x in xs if x is not None and x < 1 - NOISE_BAND),
                             cells_above_noise=sum(1 for x in xs if x is not None and x > 1 + NOISE_BAND), cells=len(xs),
                             hm_ontask=hm([diag[t][kind]['x_unadapted_pass0'] for t in DOMAINS]))
    return dict(cells=cells, on_task=diag, summary=summary)


def fmt(x, n=3):
    return '--' if x is None else f'{x:.{n}f}'


def main():
    src, l1src = Path(sys.argv[1]), Path(sys.argv[2])
    b = binding(); keys = b['l1_test_keys']
    res = dict(l4=l4(src, l1src, b, keys), l5=l5(src, l1src, keys))
    write(PKG / 'results.json', res)
    L = ['# L4/L5 results (generated by aggregate.py; every run reported)', '',
         '## L4: data efficiency (x unadapted on the 128 Table-2 prompts; tau in brackets; LR = L1 dev-selected)', '']
    for d in DOMAINS:
        t = res['l4']['targets'][d]
        dc = t['drift_check']
        L += [f"### {NAMES[d]} (unadapted {t['native_l1']['tps']:.1f} TPS, L1 3 passes; L4 drift check "
              f"{fmt(dc['ratio_to_l1']) if dc else '--'})", '',
              '| N | ' + ' | '.join(t['arms']) + ' | maps - LoRA | fraction of the 4,096 gain (maps / LoRA) |',
              '|---:|' + '---|' * (len(t['arms']) + 2)]
        for n in SIZES + [FULL]:
            cells, xs = [], {}
            for kind, a in t['arms'].items():
                p = a['points'].get(n)
                cells.append(f"{fmt(p['x_unadapted'])} [{fmt(p['tau'], 2)}]" if p else '--'); xs[kind] = p['x_unadapted'] if p else None
            delta = xs['maps_full'] - xs['body_r128'] if xs.get('maps_full') is not None and xs.get('body_r128') is not None else None
            fr = [((t['arms'].get(k, {}).get('points', {}).get(n) or {}).get('fraction_of_4096_gain')) for k in PRIMARY]
            L.append(f'| {n:,} | ' + ' | '.join(cells) + f' | {fmt(delta)} | {fmt(fr[0], 2)} / {fmt(fr[1], 2)} |')
        L.append('')
    L += ['HM over targets: ' + '; '.join(f"{k} " + ', '.join(f"{n}: {fmt(v)}" for n, v in res['l4']['hm'][k].items())
                                          for k in res['l4']['hm']), '',
          '## L5: off-task robustness (same target LoRA, other targets\' Table-2 prompts)', '',
          '| Target LoRA | Workload | unadapted TPS (tau) | maps_full x unadapted [43, 44] (tau ratio) | body_r128 x unadapted [43, 44] (tau ratio) | maps - LoRA |',
          '|---|---|---:|---|---|---:|']
    for key, c in res['l5']['cells'].items():
        row = [NAMES[c['target']], NAMES[c['workload']], f"{fmt(c['unadapted']['tps'], 1)} ({fmt(c['unadapted']['tau'], 2)})"]
        for kind in L5_KINDS:
            a = c['arms'][kind]
            subs = ', '.join(fmt(v['x_unadapted']) if v and 'x_unadapted' in v else '--' for v in a['subsets'].values())
            row.append(f"{fmt(a['x_unadapted'])} [{subs}] ({fmt(a['tau_ratio'])})")
        row.append(fmt(c['maps_minus_lora']))
        L.append('| ' + ' | '.join(row) + ' |')
    L += ['', 'On-task diagonal (L1 test, pass 0): ' + '; '.join(
        f"{NAMES[t]} " + ', '.join(f"{k} {fmt(v['x_unadapted_pass0'])}" for k, v in res['l5']['on_task'][t].items()) for t in DOMAINS), '',
          'Summary: ' + '; '.join(f"{k}: off-task HM {fmt(v['hm_offtask'])}, {v['cells_below_noise']}/{v['cells']} cells below 0.98, "
                                  f"{v['cells_above_noise']}/{v['cells']} above 1.02, on-task HM {fmt(v['hm_ontask'])}"
                                  for k, v in res['l5']['summary'].items())]
    (PKG / 'results.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
