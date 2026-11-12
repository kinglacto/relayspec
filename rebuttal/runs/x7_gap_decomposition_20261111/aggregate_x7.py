#!/usr/bin/env python3
"""Aggregate X7 node results into results/X7_RESULTS.md + .json (local, CPU).

  python3 aggregate_x7.py <dir with partA_*.json, partB_*.json, fit summaries/instrumentation> [--gpu-hours FILE]
Pooling: position-weighted (every anchor of every sequence counts once). Shares = gap / (output gap + native error + interface gap).
"""
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x7 as X  # noqa: E402

TASK_NAMES = {'math': 'MATH', 'gsm': 'GSM8K', 'code': 'Code (LiveCodeBench)', 'chat': 'Chat (UltraFeedback)'}
KEYS = ('out', 'native', 'iface', 'total')


def pool(records, config, js):
    s = dict(n=0, out=0, native=0, iface=0, total=0)
    for r in records:
        g = r['configs'][config]['gaps']
        for j in js:
            for k in s:
                s[k] += g[str(j)][k] if str(j) in g else g[j][k]
    return s


def rates(records, config, js=(1,)):
    """Mean over block positions in js of the position-pooled rates (each j pooled over its anchors)."""
    per = []
    for j in js:
        s = pool(records, config, (j,))
        per.append({k: s[k] / s['n'] for k in KEYS} | dict(n=s['n']))
    out = {k: sum(p[k] for p in per) / len(per) for k in KEYS}
    out['n'] = per[0]['n']
    b = out['out'] + out['native'] + out['iface']
    out['bound'] = b
    out.update({f'share_{k}': out[k] / b if b else float('nan') for k in ('out', 'native', 'iface')})
    return out


def tau_tf(records, config=None):
    num = sum((r['configs'][config]['tau_tf_vs_p'] if config else r['native']['tau_tf_vs_p0']) for r in records)
    return num / sum(r['anchors'] for r in records)


def replay(records, config):
    keys = ('steps', 'exact', 'rec_accepted', 'tf_accepted')
    s = {k: sum(r['configs'][config]['replay'][k] for r in records if 'replay' in r['configs'][config]) for k in keys}
    return dict(s, exact_rate=s['exact'] / s['steps'], tau_recorded=1 + s['rec_accepted'] / s['steps'],
                tau_replayed=1 + s['tf_accepted'] / s['steps'])


def f3(x):
    return f'{x:.3f}'


def pct(x):
    return f'{100 * x:.1f}%'


def main():
    src = Path(sys.argv[1])
    out = dict(part_a={}, part_b={})
    md = ['# X7 results: direct measurement of the three gaps (1TGT W1)', '',
          'Greedy top-token disagreement rates, teacher-forced on the new target p\'s own greedy outputs (existing evaluator records), '
          'position-pooled. j = 1 is the drafter\'s first proposal (block position 1); "j = 1–4" is the mean over block positions 1–4. '
          'Bound = output gap + native error + interface gap; the triangle inequality total ≤ bound was asserted at every position. '
          'Shares are of the bound. Pre-registration: README.md.', '']
    # ---------------- Part A
    t1 = json.loads((src / 'partA_t1.json').read_text())
    lora = {d: json.loads((src / f'partA_lora_{d}.json').read_text()) for d in X.LORA}
    rows = []   # (label, records, config, extra)
    for t in X.T1_TASKS:
        rows.append((f'Replacement · {TASK_NAMES[t]}', [r for r in t1['records'] if r['set'] == f't1/{t}'], 'mapped_e6_both'))
    rows.append(('**Replacement · pooled (4 tasks)**', t1['records'], 'mapped_e6_both'))
    for d in X.LORA:
        rows.append((f'**Fine-tune · {X.LORA_NAMES[d]} (raw features)**', lora[d]['records'], 'raw'))
    rows.append(('Fine-tune · pooled 3 targets (raw)', sum((lora[d]['records'] for d in X.LORA), []), 'raw'))
    for d in X.LORA:
        rows.append((f'Fine-tune · {X.LORA_NAMES[d]} (tuned maps_full, reference)', lora[d]['records'], 'maps_full'))
    for js, title in (((1,), 'j = 1 (primary)'), ((1, 2, 3, 4), 'mean over j = 1–4')):
        md += [f'## Part A: {title}', '',
               '| Setting | anchors | output gap d(p,p°) | native error d(p°,q_c°) | interface gap d(q_c°,q_ĉ) | bound (sum) | total d(p,q_ĉ) | share output | share native | share interface |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for label, recs, cfg in rows:
            r = rates(recs, cfg, js)
            out['part_a'].setdefault(label.strip('*'), {})[f"j{'-'.join(map(str, js))}"] = r
            md.append(f"| {label} | {r['n']} | {f3(r['out'])} | {f3(r['native'])} | {f3(r['iface'])} | {f3(r['bound'])} | "
                      f"{f3(r['total'])} | {pct(r['share_out'])} | {pct(r['share_native'])} | {pct(r['share_iface'])} |")
        md.append('')
    # verdict
    rep = rates(t1['records'], 'mapped_e6_both')['share_out']
    lo = {d: rates(lora[d]['records'], 'raw')['share_out'] for d in X.LORA}
    held = all(v > rep for v in lo.values())
    out['verdict'] = dict(replacement_share_out=rep, lora_share_out=lo, held=held)
    md += ['## Pre-registered decision', '',
           'Rule: HELD if the output gap\'s share of the bound (j = 1, raw features for LoRA) is larger for every LoRA target than for '
           'the replacement pair pooled over the four tasks.', '',
           '| | Replacement (pooled) | ' + ' | '.join(X.LORA_NAMES[d] for d in X.LORA) + ' |', '|---|---:|' + '---:|' * len(X.LORA),
           f"| output-gap share of the bound | {pct(rep)} | " + ' | '.join(pct(lo[d]) for d in X.LORA) + ' |', '',
           f"**Verdict: {'HELD' if held else 'NOT HELD'}.**", '']
    # informational
    md += ['## Fidelity and acceptance proxies (informational)', '',
           '| Set | drafter config | replay steps | replay exact-match | τ recorded (excl. last step) | τ replayed (teacher-forced) | τ_tf all anchors | native τ_tf vs p° | p text ≠ argmax p (positions) |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for label, recs, cfg in [(f't1/{t}', [r for r in t1['records'] if r['set'] == f't1/{t}'], 'mapped_e6_both') for t in X.T1_TASKS] + \
            [(f'lora/{d}', lora[d]['records'], 'raw') for d in X.LORA]:
        rp = replay(recs, cfg)
        out.setdefault('fidelity', {})[label] = dict(replay=rp, tau_tf=tau_tf(recs, cfg), native_tau_tf_vs_p0=tau_tf(recs),
                                                     text_vs_argmax=sum(r['text_vs_argmax_p'] for r in recs),
                                                     positions=sum(r['L'] - r['n'] - 1 for r in recs))
        fo = out['fidelity'][label]
        md.append(f"| {label} | {cfg} | {rp['steps']} | {pct(rp['exact_rate'])} | {rp['tau_recorded']:.3f} | {rp['tau_replayed']:.3f} | "
                  f"{fo['tau_tf']:.3f} | {fo['native_tau_tf_vs_p0']:.3f} | {fo['text_vs_argmax']} / {fo['positions']} |")
    md.append('')
    for d in X.LORA:
        out.setdefault('fidelity', {})[f'lora/{d}/maps_full'] = dict(tau_tf=tau_tf(lora[d]['records'], 'maps_full'))
    # supplementary token diagnostics (analyze_tokens.py)
    tdf = src / 'token_diagnostics.json'
    if tdf.exists():
        td = {}
        for sets in json.loads(tdf.read_text()).values():
            td.update(sets)
        groups = [('Replacement pooled', [f't1/{t}' for t in X.T1_TASKS], 'mapped_e6_both')] + \
                 [(f'Fine-tune {X.LORA_NAMES[d]}', [f'lora/{d}'], 'raw') for d in X.LORA] + \
                 [(f'Fine-tune {X.LORA_NAMES[d]} (maps_full)', [f'lora/{d}'], 'maps_full') for d in X.LORA]
        md += ['## Supplementary: where p and p° disagree, whom does the drafter follow? (j = 1)', '',
               'd(p, q_c°) = the drafter reading the ORIGINAL target\'s features, scored against the new target (no adaptation, no '
               'feature change). On output-gap positions (argmax p ≠ argmax p°): share of drafter proposals equal to argmax p / argmax p°.', '',
               '| Setting | d(p, q_c°) | total d(p, q_ĉ) | output-gap positions | q_c° follows p / p° | q_ĉ follows p / p° |',
               '|---|---:|---:|---:|---:|---:|']
        for label, sets, cfg in groups:
            agg = {}
            for c in ('native_on_p0', cfg):
                z = dict(n=0, vs_p=0, gap_n=0, gap_follow_p=0, gap_follow_p0=0)
                for nm in sets:
                    for k in z:
                        z[k] += td[nm][c]['1'][k]
                agg[c] = z
            a0, a1 = agg['native_on_p0'], agg[cfg]
            row = dict(d_p_qc0=a0['vs_p'] / a0['n'], total=a1['vs_p'] / a1['n'], gap_positions=a0['gap_n'],
                       qc0_follow=(a0['gap_follow_p'] / a0['gap_n'], a0['gap_follow_p0'] / a0['gap_n']),
                       qhat_follow=(a1['gap_follow_p'] / a1['gap_n'], a1['gap_follow_p0'] / a1['gap_n']))
            out.setdefault('supplementary_follow', {})[label] = row
            md.append(f"| {label} | {f3(row['d_p_qc0'])} | {f3(row['total'])} | {row['gap_positions']} | "
                      f"{pct(row['qc0_follow'][0])} / {pct(row['qc0_follow'][1])} | {pct(row['qhat_follow'][0])} / {pct(row['qhat_follow'][1])} |")
        md.append('')
    # ---------------- Part B
    bfiles = sorted(src.glob('partB_t1_*.json'))
    bfiles = [f for f in bfiles if 'preflight' not in f.name]
    if bfiles:
        md += ['## Part B: gaps during training (16 T1 dev prompts per task, j = 1 and j = 1–4)', '']
        first = json.loads(bfiles[0].read_text())
        base = rates(first['records'], 'mapped_e6_both')
        md += [f"Map-independent terms on this subset (j = 1): output gap {f3(base['out'])}, native error {f3(base['native'])} "
               f"({base['n']} anchors). Canonical e6_both maps on the same subset: interface gap {f3(base['iface'])}, total "
               f"{f3(base['total'])}, τ_tf {tau_tf(first['records'], 'mapped_e6_both'):.3f}.", '']
        out['part_b']['map_independent_j1'] = dict(out=base['out'], native=base['native'], n=base['n'])
        seen = set()
        for f in bfiles:
            v = json.loads(f.read_text())
            arms = [a for a in v['arms'].split(',') if a and a not in seen]
            for arm in arms:
                seen.add(arm)
                logs = load_train_logs(src, arm)
                md += [f'### {arm}', '',
                       '| checkpoint (update) | interface gap j=1 | total j=1 | interface gap j=1–4 | total j=1–4 | τ_tf | per-stream error (train log) | fused error (train log) | AUF term (train log) |',
                       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
                cfgs = [c for c in v['configs'] if c.startswith(arm + '/')]
                order = sorted([c for c in cfgs if '/u' in c]) + [c for c in cfgs if '/u' not in c]
                for c in order:
                    r1, r4 = rates(v['records'], c), rates(v['records'], c, (1, 2, 3, 4))
                    u = v['configs'][c].get('update')
                    tl = logs.get(u, {}) if u is not None else {}
                    row = dict(update=u, iface_j1=r1['iface'], total_j1=r1['total'], iface_j14=r4['iface'], total_j14=r4['total'],
                               tau_tf=tau_tf(v['records'], c), **tl)
                    out['part_b'].setdefault(arm, {})[c.split('/', 1)[1]] = row
                    lab = str(u) if u is not None else c.split('/', 1)[1]
                    md.append(f"| {lab} | {f3(r1['iface'])} | {f3(r1['total'])} | {f3(r4['iface'])} | {f3(r4['total'])} | "
                              f"{row['tau_tf']:.3f} | {fmt(tl.get('per_stream'))} | {fmt(tl.get('fused_context'))} | {fmt(tl.get('auf'))} |")
                md.append('')
    # ---------------- Part B non-interference: rerun vs original T1o run
    rows = []
    for arm in X.B_ARMS:
        d = src / 'fits' / arm
        if not (d / 'summary.json').exists():
            continue
        a, b = json.loads((d / 'summary.json').read_text()), json.loads((d / 't1o_original_summary.json').read_text())
        ha, hb = {h['step']: h['loss'] for h in a['history']}, {h['step']: h['loss'] for h in b['history']}
        common = sorted(set(ha) & set(hb))
        rel = [abs(ha[k] - hb[k]) / abs(hb[k]) for k in common]
        last = common[-1]
        late = [k for k in common if k > last - 300]
        ma = sum(ha[k] for k in late) / len(late)
        mb = sum(hb[k] for k in late) / len(late)
        sha_lines = (d / 'sha256.txt').read_text().split('\n')
        ex = next(l.split()[0] for l in sha_lines if 'export/overrides' in l)
        u_last = next(l.split()[0] for l in sha_lines if f'update_{X.CKPTS[-1]:04d}_fc' in l)
        r = dict(updates=a['updates'], first_loss=(ha[1], hb[1]), final_loss=(ha[last], hb[last]), mean_last300=(ma, mb),
                 median_rel_diff=sorted(rel)[len(rel) // 2], max_rel_diff=max(rel), export_sha=ex, original_export_sha=X.B_ARMS[arm][1],
                 export_identical=ex == X.B_ARMS[arm][1], last_checkpoint_equals_export=u_last == ex,
                 training_seconds=(a['training_seconds'], b['training_seconds']))
        out.setdefault('part_b_noninterference', {})[arm] = r
        rows.append(f"| {arm} | {ha[1]:.6f} / {hb[1]:.6f} | {ha[last]:.4f} / {hb[last]:.4f} | {ma:.4f} / {mb:.4f} | "
                    f"{r['median_rel_diff']:.2e} / {r['max_rel_diff']:.2e} | {'yes' if r['export_identical'] else 'no'} | "
                    f"{'yes' if r['last_checkpoint_equals_export'] else 'no'} |")
    if rows:
        md += ['### Part B rerun vs the original T1o run (non-interference of checkpoint saving)', '',
               '| arm | loss update 1 (rerun / original) | final logged loss | mean logged loss, last 300 updates | median / max relative loss diff (every 10 updates) | export bit-identical | update-3072 checkpoint = rerun export |',
               '|---|---:|---:|---:|---:|---:|---:|'] + rows + ['']
    (PKG / 'results').mkdir(exist_ok=True)
    (PKG / 'results/X7_RESULTS.json').write_text(json.dumps(out, indent=1) + '\n')
    (PKG / 'results/X7_RESULTS.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


def fmt(x):
    return '–' if x is None else f'{x:.4f}'


def load_train_logs(src, arm):
    """Mean of the rank-0 logged terms over the 32 updates ending at each checkpoint (2 micro-steps per update);
    update 0 = the first update's (pre-step) records."""
    f = src / 'fits' / arm / 'instrumentation.json'
    if not f.exists():
        return {}
    v = json.loads(f.read_text())
    eq5, hyb = v['eq5_terms']['values'], v['hybrid_terms']['values']
    out = {}
    for u in X.CKPTS:
        lo, hi = (0, 2) if u == 0 else (2 * max(0, u - 32), 2 * u)
        d = {}
        if eq5:
            seg = eq5[lo:hi]
            d['per_stream'] = sum(x[0] for x in seg) / len(seg)
            d['fused_context'] = sum(x[1] for x in seg) / len(seg)
        if hyb:
            seg = hyb[lo:hi]
            d['auf'] = sum(x[1] for x in seg) / len(seg)
        out[u] = d
    return out


if __name__ == '__main__':
    main()
