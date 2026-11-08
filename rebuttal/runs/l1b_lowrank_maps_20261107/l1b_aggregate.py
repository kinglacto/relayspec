#!/usr/bin/env python3
"""Aggregate L1b (CPU, local). Writes results.json and results.md; every run is reported, no cell is dropped.

  python3 -B l1b_aggregate.py <L1b node copy> [--l1-copy <L1 node copy>] [--l45-results <L45 results.json>]

Metrics are the paper's (experiments/paper_expansion_20260919/aggregate.metrics, unchanged): mean request TPS and pooled
acceptance tau per evaluation; a checkpoint's TPS is the mean over its timing passes (1 here).

Stage 1 (README 2.5, L1's protocol): x native = checkpoint TPS / mean of THIS campaign's 3 native passes (L1's
same-campaign rule); per target the two subsets are averaged (both shown); HM over the three targets. Secondary column:
x L1 native (L1's same-campaign native, results.json) for side-by-side reading with L1's rows, which are reprinted from
L1's results.json. Native drift = this campaign's native / L1's native.

Default-LR readout (README 2.7): (a) dev, from data that already exists: L1's dev table (selection.json) at LR 1e-4 vs
the dev-selected LR for every L1 arm, x L1 dev native; (b) test: the 7 L1 subset-43 sweep fits at LR 1e-4 (one pass,
x L1 native) beside L1's tuned subset-43 test cell of the same arm.

Stage 2 (README 2.6, L4's protocol): x unadapted(method, target, N) = TPS (subset 43, pass 0) / L1's native mean
(3 passes, L1 test). N = 4,096: L1's subset-43 test cell (L1 arms; maps_full pass 0 from L45's results when given,
else L1's 3-pass value, flagged) or this package's stage-1 subset-43 cell (L1b arms). L4 curves (maps_full,
body_r128, maps_r128, body_r11 at N <= 2,048) come from L45's results.json. Targets (pre-registered): L1 test x native
of body_r128 and body_r64 per target and HM; a method "reaches" a target at N if x >= 0.98 x target. Reported: for
every method the smallest N reaching each target (per task and HM), for every family and N the smallest parameter
count reaching it, the full x-vs-N and x-vs-params tables, and training time (fit summaries) where available.
"""
import argparse
import importlib.util
import statistics as st
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (X, L1, DOMAINS, NAMES, S1_KINDS, KIND_PARAMS, SWEEP_SUBSET, FINAL_SUBSET, S2_SIZES, FULL, TARGETS,  # noqa: E402
                        REACH, REF_CELLS, LORA_REF, BODY_PER_RANK, run_id, s2_run, read, sha, write)

L45_KINDS = ['maps_full', 'body_r128', 'maps_r128', 'body_r11']
FAMILY = {'maps_full': 'full maps', 'mapsdelta_r180': 'correction maps', 'mapsdelta_r384': 'correction maps',
          'mapsdelta_r768': 'correction maps', 'maps_r128': 'factorized maps', 'maps_r384': 'factorized maps',
          'maps_r768': 'factorized maps', 'body_r11': 'drafter LoRA', 'body_r16': 'drafter LoRA', 'body_r64': 'drafter LoRA',
          'body_r128': 'drafter LoRA', 'body_r256': 'drafter LoRA', 'fusion_delta': 'fusion update', 'mapsfull_body_r128': 'maps + LoRA'}
PARAMS = dict(KIND_PARAMS, maps_r128=3_276_800, fusion_delta=32_768_000, mapsfull_body_r128=32_768_000 + 128 * BODY_PER_RANK,
              **{f'body_r{r}': r * BODY_PER_RANK for r in (11, 16, 64, 128, 256)})
L1_ARM = {'maps_full+body_r128': 'mapsfull_body_r128'}


def _metrics():
    sys.path.insert(1, str(X))
    spec = importlib.util.spec_from_file_location('paper_aggregate', X / 'aggregate.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.metrics


metrics = _metrics()


def load(src, key):
    f = src / 'evaluations' / key / 'part0.json'
    if not f.exists():
        return None
    j = read(f)
    assert j['key'] == key and j['complete'] and not j['preflight'] and len(j['rows']) == 128
    x = metrics(j['rows'])
    return dict(tps=x['mean_request_tps'], tau=x['average_acceptance'], cap_hits=x['cap_hits'])


def hm(xs):
    return st.harmonic_mean(xs) if xs and all(x is not None and x > 0 for x in xs) else None


def fmt(x, n=3):
    return '--' if x is None else f'{x:.{n}f}'


def l1_results():
    r = read(L1 / 'results.json')
    arms = {L1_ARM.get(a, a): v for a, v in r['arms'].items()}
    return r['native'], arms


# ------------------------------------------------------------------------------------------------ stage 1
def stage1(src):
    plan, nplan, sel = (PKG / 'validation/test_plan.json'), (PKG / 'validation/native_plan.json'), (PKG / 'selection.json')
    if not (plan.exists() and nplan.exists() and sel.exists()):
        return None
    plan, nplan, chosen = read(plan), read(nplan), read(sel)['chosen']
    l1_native, _ = l1_results()
    native = {}
    for d in DOMAINS:
        ps = [load(src, nplan[f'native_{d}_p{p}']['keys'][0]) for p in (0, 1, 2)]
        ps = [p for p in ps if p]
        native[d] = dict(tps=st.mean(p['tps'] for p in ps) if ps else None, passes=[p['tps'] for p in ps],
                         tau=st.mean(p['tau'] for p in ps) if ps else None, l1_tps=l1_native[d]['tps'],
                         drift=(st.mean(p['tps'] for p in ps) / l1_native[d]['tps']) if ps else None)
    arms = {}
    for k in S1_KINDS:
        a = arms[k] = dict(params=KIND_PARAMS[k], targets={})
        for d in DOMAINS:
            lr = chosen[k][d]
            if not lr:
                a['targets'][d] = dict(status='no selected configuration'); continue
            subs = {}
            for s in (SWEEP_SUBSET, FINAL_SUBSET):
                p = plan.get(run_id(d, s, k, lr), {})
                ms = [m for m in (load(src, key) for key in p.get('keys', [])) if m]
                if not ms:
                    subs[s] = dict(status=p.get('skipped', 'missing')); continue
                tps = st.mean(m['tps'] for m in ms)
                subs[s] = dict(tps=tps, tau=st.mean(m['tau'] for m in ms), cap_hits=ms[0]['cap_hits'], passes=len(ms),
                               x_native=tps / native[d]['tps'] if native[d]['tps'] else None, x_l1_native=tps / l1_native[d]['tps'])
            ok = [v for v in subs.values() if v.get('x_l1_native')]
            a['targets'][d] = dict(lr=lr, subsets=subs, x_native=st.mean(v['x_native'] for v in ok) if ok and all(v['x_native'] for v in ok) else None,
                                   x_l1_native=st.mean(v['x_l1_native'] for v in ok) if ok else None,
                                   tau=st.mean(v['tau'] for v in ok) if ok else None)
        a['hm'] = hm([a['targets'][d].get('x_native') for d in DOMAINS])
        a['hm_l1_native'] = hm([a['targets'][d].get('x_l1_native') for d in DOMAINS])
    return dict(native=native, arms=arms, selection=read(PKG / 'selection.json'))


# ------------------------------------------------------------------------------------------------ default-LR readout
def readout(src, l1src):
    sel = read(L1 / 'selection.json'); l1_native, l1_arms = l1_results()
    dev = {}
    for k, row in sel['dev_table'].items():
        dev[k] = {d: dict(at_1e4=row[d]['1e-4']['tps'] / sel['dev_native'][d]['tps'], selected_lr=sel['chosen'][k][d],
                          at_selected=row[d][sel['chosen'][k][d]]['tps'] / sel['dev_native'][d]['tps'],
                          tau_1e4=row[d]['1e-4']['tau'], tau_selected=row[d][sel['chosen'][k][d]]['tau']) for d in DOMAINS}
    test = {}
    rp = PKG / 'validation/ref_plan.json'
    if rp.exists():
        rp = read(rp)
        l1_plan = read(L1 / 'validation/test_plan.json')
        for d, k in REF_CELLS:
            rid = run_id(d, SWEEP_SUBSET, k, '1e-4'); m = load(src, rp[rid]['keys'][0])
            t = l1_arms[k]['targets'][d]; tuned = t['subsets'][str(SWEEP_SUBSET)]
            tuned_p0 = None
            if l1src:   # pass 0 of L1's tuned subset-43 cell (maps_full has 3 passes in L1)
                keys = l1_plan.get(run_id(d, SWEEP_SUBSET, k, t['lr']), {}).get('keys', [])
                m0 = load(l1src, keys[0]) if keys else None
                tuned_p0 = m0['tps'] / l1_native[d]['tps'] if m0 else None
            test[f'{d}/{k}'] = dict(x_l1_native_1e4=m['tps'] / l1_native[d]['tps'] if m else None, tau_1e4=m['tau'] if m else None,
                                    tuned_lr=t['lr'], x_l1_native_tuned=tuned['x_native'], tuned_passes=tuned['passes'],
                                    x_l1_native_tuned_pass0=tuned_p0, tau_tuned=tuned['tau'])
    return dict(dev=dev, test=test)


# ------------------------------------------------------------------------------------------------ stage 2
def reach_and_frontier(curves):
    """Adds curves[k]['hm'][N]; returns (reach, frontier): for each target t and method k the smallest N with
    x >= REACH * target (per task and HM; None = not reached), and for each target, family and N the smallest
    parameter count reaching it (per task and HM)."""
    for k in curves:
        ns = sorted({n for d in DOMAINS for n in curves[k].get(d, {})})
        curves[k]['hm'] = {n: hm([(curves[k].get(d, {}).get(n) or {}).get('x') for d in DOMAINS]) for n in ns}
    reach = {}
    for t, tv in TARGETS.items():
        reach[t] = {}
        for k in curves:
            row = {}
            for d in DOMAINS + ['hm']:
                pts = curves[k]['hm'] if d == 'hm' else {n: (p or {}).get('x') for n, p in curves[k].get(d, {}).items()}
                ok = sorted(n for n, x in pts.items() if x is not None and x >= REACH * tv[d])
                row[d] = ok[0] if ok else None
            reach[t][k] = row
    frontier = {}
    for t, tv in TARGETS.items():
        frontier[t] = {}
        for fam in sorted(set(FAMILY.values())):
            frontier[t][fam] = {}
            for n in sorted({n for k in curves for n in curves[k]['hm']}):
                for d in DOMAINS + ['hm']:
                    ks = [k for k in curves if FAMILY.get(k) == fam and
                          ((curves[k]['hm'].get(n) if d == 'hm' else (curves[k].get(d, {}).get(n) or {}).get('x')) or 0) >= REACH * tv[d]]
                    frontier[t][fam].setdefault(str(n), {})[d] = min((PARAMS[k] for k in ks), default=None)
    return reach, frontier


def stage2(src, s1, l45_results, l1src):
    bp, pp = PKG / 'validation/s2_binding.json', PKG / 'validation/s2_plan.json'
    if not (bp.exists() and pp.exists()):
        return None
    b, plan = read(bp), read(pp)
    assert sha(L1 / 'selection.json') == b['l1_selection_sha256'] and sha(PKG / 'selection.json') == b['l1b_selection_sha256']
    l1_native, l1_arms = l1_results()
    for t, v in TARGETS.items():   # the pre-registered targets are L1's reported values
        assert all(abs(v[d] - l1_arms[t]['targets'][d]['x_native']) < 5e-4 for d in DOMAINS) and abs(v['hm'] - l1_arms[t]['hm']) < 5e-4
    den = {d: l1_native[d]['tps'] for d in DOMAINS}
    curves = {}                    # method -> target -> N -> dict(x, tau, source)
    for d, k, n in [(d, k, n) for k in S2_SIZES for d in DOMAINS for n in S2_SIZES[k]]:
        lr = b['lr'][k][d]
        e = plan.get(s2_run(d, k, lr, n), {}) if lr else {}
        m = load(src, e['keys'][0]) if e.get('keys') else None
        idx = src / 'fits_index' / f'{s2_run(d, k, lr, n)}.json'
        curves.setdefault(k, {}).setdefault(d, {})[n] = dict(x=m['tps'] / den[d], tau=m['tau'], source='L1b s2',
                                                             training_seconds=read(idx)['training_seconds'] if idx.exists() else None) if m else None
    if l45_results:
        l4 = read(l45_results)['l4']['targets']
        for d in DOMAINS:
            for k, a in l4[d]['arms'].items():
                for n, p in a['points'].items():
                    curves.setdefault(k, {}).setdefault(d, {})[int(n)] = dict(x=p['x_unadapted'], tau=p['tau'], source='L45 L4') if p else None
    for k, a in l1_arms.items():   # N = 4,096 endpoints of L1 arms (subset 43)
        for d in DOMAINS:
            t = a['targets'][d]
            if 'subsets' not in t:
                continue
            c = curves.setdefault(k, {}).setdefault(d, {})
            if FULL not in c or c[FULL] is None:
                s43 = t['subsets'][str(SWEEP_SUBSET)]
                c[FULL] = dict(x=s43['x_native'], tau=s43['tau'], source=f"L1 test ({s43['passes']} pass{'es' if s43['passes'] > 1 else ''})",
                               x_two_subsets=t['x_native'])
            idx = l1src / 'fits_index' / f"{run_id(d, SWEEP_SUBSET, k, t['lr'])}.json" if l1src else None
            if c[FULL] is not None and idx is not None and idx.exists():
                c[FULL]['training_seconds'] = read(idx)['training_seconds']
    if s1:
        for k, a in s1['arms'].items():
            for d in DOMAINS:
                t = a['targets'][d]
                s43 = t.get('subsets', {}).get(SWEEP_SUBSET, {})
                idx = src / 'fits_index' / f"{run_id(d, SWEEP_SUBSET, k, t.get('lr'))}.json"
                curves.setdefault(k, {}).setdefault(d, {})[FULL] = dict(
                    x=s43['x_l1_native'], tau=s43['tau'], source='L1b stage 1', x_two_subsets=t['x_l1_native'],
                    training_seconds=read(idx)['training_seconds'] if idx.exists() else None) if s43.get('x_l1_native') else None
    reach, frontier = reach_and_frontier(curves)
    drift = {d: s1['native'][d]['drift'] for d in DOMAINS} if s1 else None
    return dict(curves=curves, reach=reach, frontier=frontier, targets=TARGETS, reach_fraction=REACH, drift_check=drift,
                binding=b, l45_results_sha256=sha(l45_results) if l45_results else None)


# ------------------------------------------------------------------------------------------------ report
def report(res):
    L = ['# L1b results (generated by l1b_aggregate.py; every run reported)', '']
    s1 = res.get('stage1')
    _, l1_arms = l1_results()
    if s1:
        L += ['## Stage 1: small maps under L1\'s protocol (dev-selected LR; test, 128 Table-2 prompts, 1 pass per checkpoint)', '',
              'x native = TPS / this campaign\'s native (3 passes); mean over subsets 43/44 [both]; HM over targets. '
              'Last column: HM with L1\'s native (for reading beside L1\'s rows).', '',
              '| Arm | Params (M) | ≈ LoRA | GSM8K | KiCad | NanoCoder | HM | HM (x L1 native) |', '|---|---:|---|---|---|---|---:|---:|']
        for k, a in s1['arms'].items():
            cells = []
            for d in DOMAINS:
                t = a['targets'][d]
                if 'subsets' not in t:
                    cells.append('--'); continue
                vals = [fmt(v.get('x_native')) for v in t['subsets'].values()]
                cells.append(f"{fmt(t['x_native'])} [{', '.join(vals)}] lr {t['lr']} tau {fmt(t['tau'], 2)}")
            L.append(f"| {k} | {a['params'] / 1e6:.2f} | {LORA_REF[k]} | " + ' | '.join(cells) + f" | {fmt(a['hm'])} | {fmt(a['hm_l1_native'])} |")
        L += ['', 'L1 rows (L1 campaign, x L1 native; reprinted from L1 results.json):', '',
              '| Arm | Params (M) | GSM8K | KiCad | NanoCoder | HM |', '|---|---:|---:|---:|---:|---:|']
        for k, a in l1_arms.items():
            L.append(f"| {k} | {a['params'] / 1e6:.2f} | " + ' | '.join(fmt(a['targets'][d].get('x_native')) for d in DOMAINS) + f" | {fmt(a['hm'])} |")
        L += ['', '| Target | native TPS this campaign (passes) | tau | L1 native TPS | drift |', '|---|---|---:|---:|---:|']
        for d, n in s1['native'].items():
            L.append(f"| {NAMES[d]} | {fmt(n['tps'], 2)} ({', '.join(f'{x:.1f}' for x in n['passes'])}) | {fmt(n['tau'])} | {n['l1_tps']:.2f} | {fmt(n['drift'])} |")
        L += ['', '### Dev sweep (subset 43, L1\'s 64 dev prompts, one pass): TPS / tau -> selected', '']
        for k, row in s1['selection']['dev_table'].items():
            for d in DOMAINS:
                L.append(f'- {k} {d}: ' + '; '.join(f"{lr} {v['tps']:.1f}/{v['tau']:.2f}" if v.get('status') == 'ok' else f"{lr} {v['status']}"
                                                    for lr, v in row[d].items()) + f" -> {s1['selection']['chosen'][k][d]}")
        L.append('')
    r = res['readout']
    L += ['## Default-LR readout (paper LR 1e-4 vs dev-selected LR)', '', '### Dev (L1 selection.json; x L1 dev native)', '',
          '| L1 arm | GSM8K 1e-4 / selected | KiCad 1e-4 / selected | NanoCoder 1e-4 / selected |', '|---|---|---|---|']
    for k, row in r['dev'].items():
        L.append(f'| {k} | ' + ' | '.join(f"{row[d]['at_1e4']:.3f} / {row[d]['at_selected']:.3f} ({row[d]['selected_lr']})" for d in DOMAINS) + ' |')
    if r['test']:
        L += ['', '### Test (subset-43 fit, 1 pass, x L1 native)', '', '| Cell | LR 1e-4 | tuned (LR, passes) | tuned pass 0 |', '|---|---:|---|---:|']
        for c, v in r['test'].items():
            L.append(f"| {c} | {fmt(v['x_l1_native_1e4'])} | {fmt(v['x_l1_native_tuned'])} ({v['tuned_lr']}, {v['tuned_passes']}) | {fmt(v['x_l1_native_tuned_pass0'])} |")
    s2 = res.get('stage2')
    if s2:
        ns = sorted({n for k in s2['curves'] for n in s2['curves'][k]['hm']})
        L += ['', '## Stage 2: efficiency frontier (subset 43, 1 pass, x L1 native; N = training examples)', '',
              f"Targets: body_r128 {s2['targets']['body_r128']}, body_r64 {s2['targets']['body_r64']}; reach = x >= {REACH} x target. "
              f"Drift check (this campaign's native / L1's): {s2['drift_check']}", '']
        for d in DOMAINS + ['hm']:
            L += [f"### {NAMES.get(d, 'HM over targets')}", '', '| Method | Params (M) | ' + ' | '.join(f'N={n:,}' for n in ns) + ' |',
                  '|---|---:|' + '---:|' * len(ns)]
            for k in sorted(s2['curves'], key=lambda k: (FAMILY.get(k, ''), PARAMS.get(k, 0))):
                c = s2['curves'][k]
                vals = [c['hm'].get(n) if d == 'hm' else (c.get(d, {}).get(n) or {}).get('x') for n in ns]
                L.append(f"| {k} | {PARAMS.get(k, 0) / 1e6:.2f} | " + ' | '.join(fmt(v) for v in vals) + ' |')
            L.append('')
        for t in s2['reach']:
            L += [f'### Smallest N reaching {REACH} x {t} (per target and HM)', '', '| Method | Params (M) | GSM8K | KiCad | NanoCoder | HM |',
                  '|---|---:|---:|---:|---:|---:|']
            for k, row in s2['reach'][t].items():
                L.append(f"| {k} | {PARAMS.get(k, 0) / 1e6:.2f} | " + ' | '.join(f'{row[d]:,}' if row[d] else 'not reached' for d in DOMAINS + ['hm']) + ' |')
            L += ['', f'Smallest parameter count (M) reaching {REACH} x {t}, per family and N (HM):', '',
                  '| Family | ' + ' | '.join(f'N={n}' for n in ns) + ' |', '|---|' + '---:|' * len(ns)]
            for fam, row in s2['frontier'][t].items():
                L.append(f'| {fam} | ' + ' | '.join(fmt((row.get(str(n)) or {}).get('hm') and row[str(n)]['hm'] / 1e6, 2) for n in ns) + ' |')
            L.append('')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('--l1-copy'); ap.add_argument('--l45-results')
    a = ap.parse_args()
    src, l1src = Path(a.src), (Path(a.l1_copy) if a.l1_copy else None)
    s1 = stage1(src)
    res = dict(stage1=s1, readout=readout(src, l1src), stage2=stage2(src, s1, Path(a.l45_results) if a.l45_results else None, l1src))
    write(PKG / 'results.json', res)
    (PKG / 'results.md').write_text(report(res))
    print((PKG / 'results.md').read_text()[:3000])


if __name__ == '__main__':
    main()
