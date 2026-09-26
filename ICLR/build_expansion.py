"""Render the expansion-study tables (repeated fits, sampling, placement repeats,
in-domain fitting, closed-form baseline) from saved measurements.

Never launches experiments. Every number shown in the main-text Tables 1, 3 and
the in-domain table comes from the JSON sources listed in SOURCES; their hashes
are written to audit/expansion_hashes.json and the computed values to
audit/expansion_data.json for verify_evidence.py.
"""
from pathlib import Path
import hashlib, json, re, statistics as st

P = Path(__file__).resolve().parent
R = P.parent
G = P / 'generated'
G.mkdir(exist_ok=True)
X = 'experiments/paper_expansion_20260919/results/'
M1 = 'experiments/dflash_matched_domain_20260922/'
M24 = 'experiments/dflash_matched_domain_t2_t4_20260923/results/summary.json'
M24R = 'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json'
CF = 'experiments/dflash_matched_domain_closed_form_20260924/results/partial_summary.json'
hashes = {}
data = {}


def js(rel):
    p = R / rel
    hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def f(v, n=2):
    return '--' if v is None else f'{v:.{n}f}'


def esc(s):
    s = str(s)
    mp = {'%': r'\%', '&': r'\&', '_': r'\_', '#': r'\#', '×': r'$\times$', '±': r'$\pm$', '—': '--', '−': '-'}
    return ''.join(mp.get(c, c) for c in s)


def longtab(name, heads, rows, caption, raw=False):
    """Appendix longtable in the style of build_evidence.tab()."""
    assert rows and all(len(r) == len(heads) for r in rows), name
    n = len(heads)
    w = [max(5, min(18, max(len(re.sub(r'\\[a-z]+|[{}$]', '', str(r[i]))) for r in [heads] + rows))) for i in range(n)]
    avail = 13.9 - .14 * (n - 1)
    fmt = '@{}' + ''.join(r'>{\raggedright\arraybackslash}p{%.3fcm}' % (avail * x / sum(w)) for x in w) + '@{}'
    cell = (lambda c: str(c)) if raw else esc
    head = ' & '.join(cell(h) for h in heads) + r'\\'
    t = r'\begingroup\scriptsize\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.12}' + '\n'
    t += r'\begin{longtable}{' + fmt + '}\n' + r'\caption{' + caption + r'}\label{tab:x-' + name + r'}\\\toprule' + '\n'
    t += head + r'\midrule\endfirsthead' + '\n' + r'\multicolumn{' + str(n) + r'}{l}{\textit{Continued}}\\\toprule ' + head + r'\midrule\endhead\bottomrule\endfoot' + '\n'
    t += '\n'.join(' & '.join(cell(c) for c in r) + r'\\' for r in rows) + '\n' + r'\end{longtable}\endgroup' + '\n'
    (G / f'x_{name}.tex').write_text(t)


# ---------------------------------------------------------------- sources
greedy = js(X + 'completed_three_checkpoint_means.json')['rows']
sampled = js(X + 'sampled_three_checkpoint_means.json')['complete_cases']
cross = js(X + 'cross_checkpoint_progress.json')['complete_cases']
kicad_ar = js(X + 'kicad_ar2048_reference.json')
native_ref = {k: js(X + v) for k, v in {
    ('4b', 'math'): 'math_greedy_three_pass_reference.json',
    ('4b', 'nanocoder'): 'nanocoder_greedy_three_pass_reference.json',
    ('4b', 'kicad'): 'kicad_greedy_three_pass_reference.json',
    ('8b', 'math'): 'math_8b_greedy_three_pass_reference.json',
    ('8b', 'codealpaca'): 'codealpaca_8b_greedy_three_pass_reference.json'}.items()}
arch = {d: js(X + f'{d}_architecture_greedy.json') for d in ['math', 'kicad', 'nanocoder']}
rr = js('experiments/dflash_transformers_20260912/results/rerun_table.json')
E = js('paper/data/sweep/evidence.json')
robust = js(M1 + 'results/robustness_summary.json')['checkpoints']
m24 = js(M24)
robust24 = js(M24R)['checkpoints']
cf = js(CF)['results']
transfer_src = 'paper/phase2/generated/transfer_main.tex'
hashes[transfer_src] = hashlib.sha256((R / transfer_src).read_bytes()).hexdigest()
transfer_ar = {}
for line in (R / transfer_src).read_text().splitlines():
    c = [x.strip() for x in line.split('&')]
    if len(c) == 9 and c[0] in ('T1', 'T2', 'T4'):
        transfer_ar[(c[0], c[1])] = float(c[2])

# ---------------------------------------------------------------- Table 1
LORA = [  # label in greedy json, size, domain, table label, workload, AR
    ('4B + GSM8K LoRA', '4b', 'math', r'Qwen3-4B + GSM8K LoRA', 'GSM8K'),
    ('4B + KiCad LoRA', '4b', 'kicad', r'Qwen3-4B + KiCad LoRA', 'KiCad'),
    ('4B + NanoCoder LoRA', '4b', 'nanocoder', r'Qwen3-4B + NanoCoder LoRA', 'NanoCoder'),
    ('8B + math LoRA', '8b', 'math', r'Qwen3-8B + GSM8K LoRA', 'GSM8K'),
    ('8B + CodeAlpaca LoRA', '8b', 'codealpaca', r'Qwen3-8B + CodeAlpaca LoRA', 'CodeAlpaca'),
]
ar4 = {z['domain']: z['tokens_per_second'] for z in rr if z['method'] == 'ar'}
ar8 = {z['domain']: z['mean_rollout_tps'] for z in E['eight_standalone'] if z['method'] == 'ar'}
AR = {('4b', 'math'): ar4['math'], ('4b', 'nanocoder'): ar4['nanocoder'],
      ('4b', 'kicad'): kicad_ar['ar']['mean_request_tps'],
      ('8b', 'math'): ar8['math'], ('8b', 'codealpaca'): ar8['codealpaca']}
t1rows = []
for label, size, dom, tlabel, work in LORA:
    g = next(r for r in greedy if r['label'] == label)
    s = next(c for c in sampled if c['size'] == size and c['domain'] == dom)
    nat = native_ref[(size, dom)]['native']
    nacc = st.mean(p['average_acceptance'] for p in nat['passes'])
    assert abs(nat['mean_request_tps'] - g['native_mean_tps']) < 1e-6
    a = AR[(size, dom)]
    t1rows.append(dict(kind='lora', target=tlabel, workload=work, ar=a,
                       mapped_tps=g['mean_tps'], mapped_ar=g['mean_tps'] / a, mapped_tau=g['mean_acceptance'],
                       ref_tps=g['native_mean_tps'], ref_ar=g['native_mean_tps'] / a, ref_tau=nacc,
                       ratio=g['mean_speedup'], ratio_sd=sd(g['per_checkpoint_speedup']),
                       per_checkpoint=g['per_checkpoint_speedup'],
                       t1_ratio=s['mean_speedup_vs_native'], t1_sd=s['training_subset_sd_speedup'],
                       t1_tau=s['mean_acceptance'], t1_ref_tps=s['native']['mean_request_tps']))
PAIRS = [('T1', r'Qwen3-8B $\leftarrow$ Qwen3-4B'), ('T2', r'Qwen3-4B $\leftarrow$ Qwen3-8B'), ('T4', r'Llama3.1-8B $\leftarrow$ Qwen3-4B')]
TASKS = [('math', 'MATH'), ('gsm', 'GSM8K'), ('code', 'Code'), ('chat', 'Chat')]
for pair, plabel in PAIRS:
    for task, work in TASKS:
        g = next(c for c in cross if c['pair'] == pair and c['task'] == task and c['temperature'] == 0)
        s = next(c for c in cross if c['pair'] == pair and c['task'] == task and c['temperature'] == 1)
        a = transfer_ar[(pair, task)]
        t1rows.append(dict(kind='cross', pair=pair, target=plabel, workload=work, task=task, ar=a,
                           mapped_tps=g['mean_request_tps'], mapped_ar=g['mean_request_tps'] / a, mapped_tau=g['mean_acceptance'],
                           ref_tps=g['native']['mean_request_tps'], ref_ar=g['native']['mean_request_tps'] / a,
                           ref_tau=g['native']['average_acceptance'],
                           ratio=g['mean_speedup_vs_native'], ratio_sd=g['training_subset_sd_speedup'],
                           t1_ratio=s['mean_speedup_vs_native'], t1_sd=s['training_subset_sd_speedup'],
                           t1_tau=s['mean_acceptance'], t1_ref_tps=s['native']['mean_request_tps'],
                           qualified=bool(g['native'].get('timing_qualification'))))
data['table1'] = t1rows


def pm(v, s):
    return f'{v:.2f}{{\\scriptsize$\\pm$.{round(s * 100):02d}}}'


lines = []
for i, r in enumerate(t1rows):
    if r['kind'] == 'cross' and r['workload'] == 'MATH':
        lines.append(r'\midrule' if r['pair'] == 'T1' else r'\addlinespace[1pt]')
        if r['pair'] == 'T1':
            lines.append(r'\multicolumn{9}{l}{\emph{Replaced target. Reference is a drafter trained for the target being accelerated.}} \\')
    name = r['target'] if (r['kind'] == 'lora' or r['workload'] == 'MATH') else ''
    dag = r'$^\dagger$' if r['kind'] == 'cross' and r['pair'] == 'T4' else ''
    lines.append(f"{name} & {r['workload']} & {r['ar']:.2f} & {r['mapped_ar']:.2f}$\\times$ & {r['mapped_tau']:.2f} & "
                 f"{r['ref_ar']:.2f}$\\times$ & {r['ref_tau']:.2f} & {pm(r['ratio'], r['ratio_sd'])} & {pm(r['t1_ratio'], r['t1_sd'])}{dag} \\\\")
(G / 'table1_rows.tex').write_text('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table 3 (placement, two fresh subsets)
VAR = [('maps_full', 'Five per-stream maps'), ('fusion_delta', 'Fused projection update'),
       ('body_r128', 'Drafter-transformer LoRA'), ('joint_auf', 'Joint map over all streams'),
       ('maps_r128', 'Rank-128 whole maps')]
place = {}
for v, _ in VAR:
    place[v] = {}
    for d in ['math', 'kicad', 'nanocoder']:
        rows = [z for z in arch[d]['rows'] if z['run_id'] in (f'4b_{d}_subset43_{v}', f'4b_{d}_subset44_{v}')]
        assert len(rows) == 2, (v, d)
        place[v][d] = dict(ratios=[z['speedup_vs_native'] for z in sorted(rows, key=lambda z: z['run_id'])],
                           params=rows[0]['trainable_parameters'],
                           acc=[z['average_acceptance'] for z in rows], fit_h=[z['fit_gpu_hours'] for z in rows])
    means = [st.mean(place[v][d]['ratios']) for d in ['math', 'kicad', 'nanocoder']]
    place[v]['mean'] = means
    place[v]['hm'] = st.harmonic_mean(means)
    place[v]['hm_by_subset'] = [st.harmonic_mean([place[v][d]['ratios'][k] for d in ['math', 'kicad', 'nanocoder']]) for k in range(2)]
data['placement'] = place
cols = {d: sorted((st.mean(place[v][d]['ratios']) for v, _ in VAR), reverse=True) for d in ['math', 'kicad', 'nanocoder']}
hms = sorted((place[v]['hm'] for v, _ in VAR), reverse=True)


def mark(x, ranked, text):
    return r'\textbf{' + text + '}' if x == ranked[0] else (r'\underline{' + text + '}' if x == ranked[1] else text)


lines = []
for v, label in VAR:
    cells = []
    for d in ['math', 'kicad', 'nanocoder']:
        m = st.mean(place[v][d]['ratios'])
        lo, hi = sorted(place[v][d]['ratios'])
        g = 100 * (m - 1)
        txt = f'{g:+.1f}'.replace('-', '$-$') + r'{\scriptsize\,[' + f'{100*(lo-1):+.0f},{100*(hi-1):+.0f}'.replace('-', '$-$') + ']}'
        cells.append(mark(m, cols[d], txt))
    hm = place[v]['hm']
    lines.append(f"{label} & {place[v]['math']['params']/1e6:.1f}M & " + ' & '.join(cells) + ' & ' + mark(hm, hms, f'{hm:.3f}') + r' \\')
(G / 'placement_rows.tex').write_text('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- in-domain fitting + closed form
t1nat = {}
for key, dom in [('1b103b6b172223515869ffe50deba9ef4fa0fd923c3743e1744828cf44190044', 'codealpaca'),
                 ('dd3bed774012452827822aa702e2f5e02e28e3afdad9d4cee0fdef16be198964', 'codealpaca_ar')]:
    j = js(M1 + f'evaluations/{key}/part0.json')
    assert j['complete'] and not j['preflight'] and len(j['rows']) == 128
    rows = j['rows']
    acc = [a for r in rows for a in r['acceptance_lengths']]
    t1nat[dom] = dict(tps=st.mean(len(r['output_ids']) / r['seconds'] for r in rows), acc=st.mean(acc))
t1chat = next(c for c in cross if c['pair'] == 'T1' and c['task'] == 'chat' and c['temperature'] == 0)
t1nat['chat'] = dict(tps=t1chat['native']['mean_request_tps'], acc=t1chat['native']['average_acceptance'])
dom = {}
for d in ['codealpaca', 'chat']:
    ck = [c for c in robust if c['domain'] == d]
    assert len(ck) == 3 and all(c['complete'] for c in ck)
    ratios = [c['mean_request_tps_mean'] / t1nat[d]['tps'] for c in ck]
    dom[('T1', d)] = dict(fit_ratio=st.mean(ratios), fit_sd=sd(ratios), n_fits=3, per_seed=ratios,
                          fit_tps=st.mean(c['mean_request_tps_mean'] for c in ck), fit_tau=st.mean(c['acceptance_mean'] for c in ck),
                          native_tps=t1nat[d]['tps'], native_tau=t1nat[d]['acc'],
                          seeds=[c['checkpoint_seed'] for c in ck], native_source='compatible saved control')
# T2/T4: native references. T2 Chat evaluates the identical cohort/token IDs as the E2 T2 Chat
# workload; its historical one-pass native used the older timer, so we use the two E2-timer native
# passes (same boundary as the mapped passes) and report the historical ratio separately.
e2pass = {}
for line in (R / (X + 'completed_pass_metrics.csv')).read_text().splitlines()[1:]:
    c = line.split(',')
    if c[0] and c[1] == 'native' and c[2] == '0.0':
        e2pass.setdefault(c[0], []).append((int(c[3]), float(c[5]), int(c[10])))
hashes[X + 'completed_pass_metrics.csv'] = hashlib.sha256((R / (X + 'completed_pass_metrics.csv')).read_bytes()).hexdigest()
for r in m24['results']:
    pair, d = r['pair'], r['domain']
    native, src = r['native_request_tps'], 'one-pass control'
    hist_ratio = None
    if (pair, d) == ('T2', 'chat'):
        passes = e2pass['T2/chat']
        assert all(tok == r['mapped_output_tokens'] if 'mapped_output_tokens' in r else True for _, _, tok in passes)
        e2n = st.mean(t for _, t, _ in passes)
        hist_ratio = r['mapped_over_historical_native_request_tps']
        native, src = e2n, 'two E2-timer passes on the identical cohort'
    ck = [z for z in robust24 if z['pair'] == pair and z['domain'] == d]
    assert len(ck) == 3 and all(z['complete'] for z in ck)
    ratios = [z['mean_request_tps_mean'] / native for z in ck]
    dom[(pair, d)] = dict(fit_ratio=st.mean(ratios), fit_sd=sd(ratios), n_fits=3,
                          per_seed=ratios,
                          fit_tps=st.mean(z['mean_request_tps_mean'] for z in ck),
                          fit_tau=st.mean(z['acceptance_mean'] for z in ck),
                          native_tps=native, native_tau=r['native_average_acceptance'], native_source=src,
                          historical_native_ratio=hist_ratio, ar_tps=r['ar_request_tps'],
                          timing_sd=r['mapped_request_tps_sample_sd'],
                          seeds=[z['checkpoint_seed'] for z in ck])
for c in cf:
    k = (c['pair'], c['domain'])
    dom[k]['cf_tps'] = c['request_tps_mean']
    dom[k]['cf_ratio'] = c['request_tps_mean'] / dom[k]['native_tps']
    dom[k]['cf_retained'] = c['request_tps_mean'] / c['iterative_reference']['request_tps']
    dom[k]['cf_tau'] = c['acceptance']
    dom[k]['cf_tps_sd'] = c['request_tps_sd']
    it = c['iterative_reference']['request_tps']
    reference = (next(z['mean_request_tps_mean'] for z in robust if z['domain'] == k[1] and z['checkpoint_seed'] == 20260922)
                 if k[0] == 'T1' else
                 next(z['mean_request_tps_mean'] for z in robust24 if z['pair'] == k[0] and z['domain'] == k[1] and z['checkpoint_seed'] == 20260922))
    assert abs(it - reference) < 1e-6, k
# math-fit (NuminaMath) ratio on the same Chat prompts, E2 three-checkpoint mean
for pair in ['T1', 'T2', 'T4']:
    g = next(c for c in cross if c['pair'] == pair and c['task'] == 'chat' and c['temperature'] == 0)
    dom[(pair, 'chat')]['math_fit_ratio'] = g['mean_speedup_vs_native']
    dom[(pair, 'chat')]['math_fit_sd'] = g['training_subset_sd_speedup']
    dom[(pair, 'chat')]['math_fit_tau'] = g['mean_acceptance']
    gc = next(c for c in cross if c['pair'] == pair and c['task'] == 'code' and c['temperature'] == 0)
    dom[(pair, 'codealpaca')]['lcb_math_fit_ratio'] = gc['mean_speedup_vs_native']
# E3 solve cost and objective diagnostics (copied from the Turing fit directories into audit/sources/e3)
for pair in ['T1', 'T2', 'T4']:
    for d in ['codealpaca', 'chat']:
        s = js(f'ICLR/audit/sources/e3/{pair}_matched_{d}_summary.json')
        o = js(f'ICLR/audit/sources/e3/{pair}_matched_{d}_objective_diagnostics.json')
        assert s['complete'] and not s['preflight'] and s['records'] == 16384
        dom[(pair, d)].update(cf_solve_s=s['timing']['total_seconds'], cf_eig_s=s['timing']['solve_seconds'],
                              cf_stats_s=s['timing']['statistic_formation_seconds'], cf_read_s=s['timing']['cache_read_seconds'],
                              cf_feature_loss=o['feature_loss'], cf_context_loss=o['fused_context_loss'],
                              cf_positions=s['selected_positions'], cf_rank=min(x['rank'] for x in s['diagnostics']),
                              cf_cond=max(x['condition_retained'] for x in s['diagnostics']))
fitsec = {('T2', 'codealpaca'): None}
for fz in m24['fits']:
    dom[(fz['pair'], fz['domain'])]['fit_gpu_h'] = fz['training_gpu_hours']
data['domain'] = {f'{k[0]}/{k[1]}': v for k, v in dom.items()}

lines = []
for pair, plabel in PAIRS:
    c, a = dom[(pair, 'chat')], dom[(pair, 'codealpaca')]
    fitc = f"{c['fit_ratio']:.3f}" + (r'{\scriptsize$\pm$.' + f"{round(c['fit_sd']*1000):03d}" + '}' if c['fit_sd'] is not None else '')
    fita = f"{a['fit_ratio']:.3f}" + (r'{\scriptsize$\pm$.' + f"{round(a['fit_sd']*1000):03d}" + '}' if a['fit_sd'] is not None else '')
    lines.append(f"{plabel} & {c['math_fit_ratio']:.3f} & {fitc} & {c['cf_ratio']:.3f} & {a['lcb_math_fit_ratio']:.3f} & {fita} & {a['cf_ratio']:.3f} \\\\")
(G / 'domain_rows.tex').write_text('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- appendix tables
rows = []
for label, size, dom_, tlabel, work in LORA:
    g = next(r for r in greedy if r['label'] == label)
    for name, tps, sp, acc in zip(['original', 'subset 43', 'subset 44'], g['per_checkpoint_tps'], g['per_checkpoint_speedup'], g['per_checkpoint_acceptance']):
        rows.append([tlabel.replace(' LoRA', ''), '0', name, '1' if name == 'original' else '3', f(tps), f(sp, 3), f(acc, 3)])
    s = next(c for c in sampled if c['size'] == size and c['domain'] == dom_)
    nat = s['native']['mean_request_tps']
    for ck in s['checkpoints']:
        rows.append([tlabel.replace(' LoRA', ''), '1', ck['label'].replace('subset', 'subset '), str(ck['n_timing_passes']), f(ck['mean_request_tps']), f(ck['mean_request_tps'] / nat, 3), f(ck['average_acceptance'], 3)])
longtab('lora', ['Target', 'T', 'Checkpoint', 'Passes', 'TPS', r'$\times$unadapted', r'$\tau$'], rows,
        r'Every LoRA-target checkpoint behind Table~\ref{tab:main}. Each ratio uses the shared three-pass unadapted reference for its target and temperature. 128 prompts, 2,048-token cap.', raw=True)
rows = []
for pair, _ in PAIRS:
    for task, work in TASKS:
        for temp in (0, 1):
            c = next(z for z in cross if z['pair'] == pair and z['task'] == task and z['temperature'] == temp)
            n = c['native']['mean_request_tps']
            rows.append([pair, work, str(temp), 'native', str(c['native']['n_timing_passes']), f(n), '1.000', f(c['native']['average_acceptance'], 3)])
            for name, ck in zip(['original', 'subset 43', 'subset 44'], c['checkpoints']):
                rows.append([pair, work, str(temp), name, str(len(ck['passes'])), f(ck['mean_request_tps']), f(ck['mean_request_tps'] / n, 3),
                             f(st.mean(p['average_acceptance'] for p in ck['passes']), 3)])
longtab('cross', ['Pair', 'Workload', 'T', 'Checkpoint', 'Passes', 'TPS', r'$\times$native', r'$\tau$'], rows,
        r'Every cross-transfer checkpoint behind Table~\ref{tab:main}. One fit per pair is shared across its four workloads. 128 prompts, 2,048-token cap.', raw=True)
rows = []
for v, label in VAR:
    for d, work in [('math', 'GSM8K'), ('kicad', 'KiCad'), ('nanocoder', 'NanoCoder')]:
        z = place[v][d]
        rows.append([label, work] + [f(x, 3) for x in z['ratios']] + [f(x, 3) for x in z['acc']] + [f(sum(z['fit_h']) / 2, 3)])
longtab('placement', ['Trained object', 'Workload', r'$\times$ref, subset 43', r'$\times$ref, subset 44', r'$\tau$, 43', r'$\tau$, 44', 'Fit GPU-h'], rows,
        r'Per-subset placement results behind Table~\ref{tab:placement-main}. Same 4,096-example AUF recipe and 512 updates for every object; 2,048-token cap; shared three-pass unadapted reference.', raw=True)
rows = []
for pair, _ in PAIRS:
    for d, work in [('codealpaca', 'CodeAlpaca'), ('chat', 'Chat')]:
        z = dom[(pair, d)]
        rows.append([pair, work, str(z['n_fits']), f(z['native_tps']), f(z['fit_tps']), f(z['fit_ratio'], 3), f(z['fit_tau'], 3), f(z['native_tau'], 3),
                     f(z['cf_tps']), f(z['cf_ratio'], 3), f(100 * z['cf_retained'], 1), f(z['cf_tau'], 3)])
longtab('domain', ['Pair', 'Workload', 'Fits', 'Native TPS', 'In-domain TPS', r'$\times$native', r'$\tau$', r'Native $\tau$', 'Closed-form TPS', r'$\times$native', r'\% of iterative', r'$\tau$'], rows,
        r'In-domain fitting and the closed-form feature-only baseline (Table~\ref{tab:domain-main}). Iterative values average three 16,384-example fitting subsets. Closed form uses subset 20260922; its retained percentage is relative to the iterative fit on that same subset. 128 held-out prompts, greedy, 2,048-token cap.', raw=True)
rows = []
for pair, _ in PAIRS:
    for d, work in [('codealpaca', 'CodeAlpaca'), ('chat', 'Chat')]:
        z = dom[(pair, d)]
        rows.append([pair, work, f"{z['cf_positions']:,}", str(z['cf_rank']), f(z['cf_feature_loss'], 3), f(z['cf_context_loss'], 3),
                     f(z['cf_read_s'], 0), f(z['cf_stats_s'], 0), f(z['cf_eig_s'], 1), f(z['cf_solve_s'] / 3600, 3)])
longtab('cfcost', ['Pair', 'Workload', 'Positions', 'Min rank', 'Feature loss', 'Context loss', 'Read s', 'Statistics s', 'Eigensolve s', 'Total GPU-h'], rows,
        r'Closed-form solve diagnostics on one L40S (FP64 statistics). Feature and fused-context losses are the two terms of Eq.~\ref{eq:mse} evaluated at the closed-form maps on the full training cohort; only the first is minimized.', raw=True)


# T2 greedy timing check: E2-timer passes only (native passes 1-2, the two fresh fits) vs the mixed mean
rows = []
chk = {}
for task, work in TASKS:
    c = next(z for z in cross if z['pair'] == 'T2' and z['task'] == task and z['temperature'] == 0)
    n_new = st.mean(p['mean_request_tps'] for p in c['native']['passes'][1:])
    fresh = [st.mean(p['mean_request_tps'] for p in ck['passes']) for ck in c['checkpoints'][1:]]
    chk[task] = dict(mixed=c['mean_speedup_vs_native'], e2_only=st.mean(fresh) / n_new,
                     hist_native=c['native']['passes'][0]['mean_request_tps'], e2_native=n_new)
    rows.append([work, f(chk[task]['hist_native']), f(n_new), f(c['mean_speedup_vs_native'], 3), f(chk[task]['e2_only'], 3)])
data['t2_timer_check'] = chk
longtab('t2timer', ['Workload', 'Historical native TPS', 'E2-timer native TPS', r'Table~\ref{tab:main} ratio', 'E2-timer-only ratio'], rows,
        r'T2 greedy timing check. The historical T2 pass (original fit and native pass 0) was recorded under an older timer boundary and runs slower than the E2 passes. Restricting both numerator and denominator to E2-timer passes (two fresh fits, two native passes) changes the ratio by at most 0.006.', raw=True)
# E2 fit costs, parsed from the results report table
fits = []
src = 'expansion_results.md'
hashes[src] = hashlib.sha256((R / src).read_bytes()).hexdigest()
lines_md = (R / src).read_text().splitlines()
i = lines_md.index('## Completed fit measurements')
for line in lines_md[i:]:
    if line.startswith('| ') and re.match(r'\| (4b|8b|T[124])_', line):
        c = [x.strip() for x in line.strip('|').split('|')]
        if c[0].endswith(('maps_full', 'fivew')):
            fits.append([c[0].replace('_', r'\_'), c[1], c[2], c[3]])
    if line.startswith('## ') and 'Completed fit' not in line:
        break
data['e2_fits'] = fits
longtab('fits', ['Fit', 'Updates', 'Minutes', 'GPU-h'], fits,
        r'Fitting time of the fresh-subset main-table fits on two L40S GPUs (placement variants: Table~\ref{tab:x-placement}). Excludes rollout generation, feature capture and evaluation.', raw=True)

(P / 'audit/expansion_data.json').write_text(json.dumps(data, indent=1, default=float) + '\n')
(P / 'audit/expansion_hashes.json').write_text(json.dumps(hashes, indent=1, sort_keys=True) + '\n')
print('expansion tables written:', sorted(p.name for p in G.glob('x_*.tex')) + ['table1_rows.tex', 'placement_rows.tex', 'domain_rows.tex'])
