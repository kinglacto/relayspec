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
    w = [max(7, min(18, max(len(re.sub(r'\\[a-z]+|[{}$]', '', str(r[i]))) for r in [heads] + rows))) for i in range(n)]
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
            lines.append(r'\multicolumn{9}{l}{\emph{Replaced target; reference is a native drafter trained for the new target.}} \\')
    name = (r['target'].replace(' LoRA', '') if r['kind'] == 'lora' else r['target']) if (r['kind'] == 'lora' or r['workload'] == 'MATH') else ''
    dag = r'$^\dagger$' if r['kind'] == 'cross' and r['pair'] == 'T4' else ''
    lines.append(f"{name} & {r['workload']} & {r['ar']:.2f} & {r['mapped_ar']:.2f} & {r['mapped_tau']:.2f} & "
                 f"{r['ref_ar']:.2f} & {r['ref_tau']:.2f} & {pm(r['ratio'], r['ratio_sd'])} & {pm(r['t1_ratio'], r['t1_sd'])}{dag} \\\\")
(G / 'table1_rows.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')

# ---------------------------------------------------------------- Table 3 (placement, two fresh subsets)
VAR = [('maps_full', 'Five per-stream maps'), ('fusion_delta', 'Fused projection update'),
       ('body_r128', 'Drafter-transformer LoRA'), ('joint_auf', 'Joint map over all streams'),
       ('maps_r128', 'Rank-128 whole maps')]
place = {}
for v, _ in VAR:
    place[v] = {}
    for d in ['math', 'kicad', 'nanocoder']:
        rows = sorted([z for z in arch[d]['rows'] if z['run_id'] in (f'4b_{d}_subset43_{v}', f'4b_{d}_subset44_{v}')],
                      key=lambda z: z['run_id'])  # subset 43 first for every column (ratios, tau, fit time)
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
    lines.append(f"{label} & {place[v]['math']['params']/1e6:.1f} & " + ' & '.join(cells) + ' & ' + mark(hm, hms, f'{hm:.3f}') + r' \\')
(G / 'placement_rows.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')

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
        hist_ratio = r['mapped_request_tps_mean'] / native
        native, src = e2n, 'two E2-timer passes on the identical cohort'
    ck = [z for z in robust24 if z['pair'] == pair and z['domain'] == d]
    assert len(ck) == 3 and all(z['complete'] for z in ck), (pair, d)
    ratios = [z['mean_request_tps_mean'] / native for z in ck]
    dom[(pair, d)] = dict(fit_ratio=st.mean(ratios), fit_sd=sd(ratios), n_fits=3, per_seed=ratios,
                          fit_tps=st.mean(z['mean_request_tps_mean'] for z in ck),
                          fit_tau=st.mean(z['acceptance_mean'] for z in ck),
                          native_tps=native, native_tau=r['native_average_acceptance'], native_source=src,
                          historical_native_ratio=hist_ratio, ar_tps=r['ar_request_tps'],
                          timing_sd=r['mapped_request_tps_sample_sd'], seeds=[z['checkpoint_seed'] for z in ck])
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
        s = js(f'{P.name}/audit/sources/e3/{pair}_matched_{d}_summary.json')
        o = js(f'{P.name}/audit/sources/e3/{pair}_matched_{d}_objective_diagnostics.json')
        assert s['complete'] and not s['preflight'] and s['records'] == 16384
        dom[(pair, d)].update(cf_solve_s=s['timing']['total_seconds'], cf_eig_s=s['timing']['solve_seconds'],
                              cf_stats_s=s['timing']['statistic_formation_seconds'], cf_read_s=s['timing']['cache_read_seconds'],
                              cf_feature_loss=o['feature_loss'], cf_context_loss=o['fused_context_loss'],
                              cf_positions=s['selected_positions'], cf_rank=min(x['rank'] for x in s['diagnostics']),
                              cf_cond=max(x['condition_retained'] for x in s['diagnostics']))
fitsec = {('T2', 'codealpaca'): None}
for fz in m24['fits']:
    dom[(fz['pair'], fz['domain'])]['fit_gpu_h'] = fz['training_gpu_hours']
# P1: CodeAlpaca ratios against a fresh native reference; NuminaMath fits on CodeAlpaca;
# CodeAlpaca fits on the Table 1 LiveCodeBench cohort (experiments/p1_code_pairing_20260925).
P1 = js(f'{P.name}/audit/sources/p1_summary.json')
for pair in ['T1', 'T2', 'T4']:
    c, l, k = P1[pair]['codealpaca'], P1[pair]['lcb_indomain'], (pair, 'codealpaca')
    dom[k].update(native_tps_single_pass=dom[k]['native_tps'], native_tps=c['native_tps'], native_source='three fresh passes',
                  fit_ratio=c['indomain_ratio'], fit_sd=c['indomain_sd'], per_seed=c['indomain_per_fit'],
                  numina_ca_ratio=c['numina_ratio'], numina_ca_sd=c['numina_sd'],
                  lcb_codefit_ratio=l['ratio'], lcb_codefit_sd=l['ratio_sd'], lcb_math_fit_sd=l['numina_sd'])
    dom[k]['cf_ratio'] = dom[k]['cf_tps'] / c['native_tps']
data['domain'] = {f'{k[0]}/{k[1]}': v for k, v in dom.items()}

lines = []


def pmx(v, sdv):
    return f"{v:.3f}" + (r'{\scriptsize$\pm$.' + f"{round(sdv*1000):03d}" + '}' if sdv is not None else '')


for pair, plabel in PAIRS:
    c, a = dom[(pair, 'chat')], dom[(pair, 'codealpaca')]
    lines.append(f"{plabel} & {c['math_fit_ratio']:.3f} & {pmx(c['fit_ratio'], c['fit_sd'])} & {c['cf_ratio']:.3f} & "
                 f"{pmx(a['numina_ca_ratio'], a['numina_ca_sd'])} & {pmx(a['fit_ratio'], a['fit_sd'])} & {a['cf_ratio']:.3f} & "
                 f"{a['lcb_math_fit_ratio']:.3f} & {pmx(a['lcb_codefit_ratio'], a['lcb_codefit_sd'])} \\\\")
(G / 'domain_rows.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n')

# ---------------------------------------------------------------- main-text tables in the DFlash layout
# LoRA targets (tab:main): speedup relative to the unadapted released drafter, T=0 and T=1 stacks,
# an AR row at T=0 only (no sampled AR run exists). Cross-transfer: three compact tables by fitting-data
# class, x native and RelaySpec tau per pair. Same data as table1_rows/domain_rows (verified there).
from table_style import ranked
X2 = lambda v: f'{v:.2f}$\\times$'
F2 = lambda v: f'{v:.2f}'
F3 = lambda v: f'{v:.3f}'
lora = [r for r in t1rows if r['kind'] == 'lora']
for r in lora:  # sampled unadapted-drafter acceptance, pooled per pass as in the greedy reference
    size, dom_ = {'Qwen3-4B + GSM8K LoRA': ('4b', 'math'), 'Qwen3-4B + KiCad LoRA': ('4b', 'kicad'),
                  'Qwen3-4B + NanoCoder LoRA': ('4b', 'nanocoder'), 'Qwen3-8B + GSM8K LoRA': ('8b', 'math'),
                  'Qwen3-8B + CodeAlpaca LoRA': ('8b', 'codealpaca')}[r['target']]
    s = next(c for c in sampled if c['size'] == size and c['domain'] == dom_)
    r['t1_ref_tau'] = st.mean(p['average_acceptance'] for p in s['native']['passes'])
# Temperature-1 AR (experiments/ar_t1_lora_20260926), used only once all five cells are complete.
ART1 = R / 'experiments/ar_t1_lora_20260926/summary.json'
ar_t1 = {}
if ART1.exists():
    cells = js('experiments/ar_t1_lora_20260926/summary.json')
    ar_t1 = {c['label']: c for c in cells if c['status'] == 'complete'}  # audited complete cells; others shown as --
    for r in lora:
        c = ar_t1.get(r['target'])
        if c: assert abs(c['unadapted_t1_tps'] - r['t1_ref_tps']) < 1e-9, r['target']
        r['t1_ar'] = c['ar_mean_request_tps'] if c else None
# Rows per stack: DFlash and RelaySpec speedup over AR (bold: faster), then an italic RelaySpec row with its
# speedup over the unadapted DFlash drafter. tau: bold best, underline second.
X2e = lambda v: '' if v is None else r'{\scriptsize\emph{' + f'{v:.2f}$\\times$' + '}}'
stack = {0: dict(dflash=lambda r: r['ref_tps'] / r['ar'], relay=lambda r: r['mapped_tps'] / r['ar'], rel=lambda r: r['ratio'],
                 dtau=lambda r: r['ref_tau'], rtau=lambda r: r['mapped_tau']),
         1: dict(dflash=lambda r: r['t1_ref_tps'] / r['t1_ar'] if r.get('t1_ar') else None,
                 relay=lambda r: r['t1_ratio'] * r['t1_ref_tps'] / r['t1_ar'] if r.get('t1_ar') else None, rel=lambda r: r['t1_ratio'],
                 dtau=lambda r: r['t1_ref_tau'], rtau=lambda r: r['t1_tau'])}
avg = lambda f: None if any(f(x) is None for x in lora) else st.mean(f(x) for x in lora)
lines = []
for temp in (0, 1):
    m = stack[temp]
    lines += [r'\midrule', f'\\multicolumn{{1}}{{c}}{{Temperature = {temp}}} & ' + ' & '.join([r'Speedup & $\tau$'] * 6) + r' \\', r'\midrule']
    cols = []
    for r in lora + [None]:  # None: arithmetic average over the five targets (Avg. column)
        get = (lambda f: avg(f)) if r is None else (lambda f, r=r: f(r))
        cols.append((ranked([get(m['dflash']), get(m['relay'])], X2, underline_min=99), ranked([get(m['dtau']), get(m['rtau'])], F2), X2e(get(m['rel']))))
    lines.append('DFlash & ' + ' & '.join(f'{a[0]} & {t[0]}' for a, t, _ in cols) + r' \\')
    lines.append('RelaySpec & ' + ' & '.join(f'{a[1]} & {t[1]}' for a, t, _ in cols) + r' \\')
    lines.append(r'\quad{\scriptsize\emph{vs.\ DFlash}} & ' + ' & '.join(f'{e} & ' for _, _, e in cols) + r' \\')
(G / 'lora_rows.tex').write_text('\n'.join(lines[1:]) + '\n\\bottomrule\n')  # wrapper supplies the first rule
data['lora_table'] = dict(sd_t0=max(r['ratio_sd'] for r in lora), sd_t1=max(r['t1_sd'] for r in lora),
                          avg_t0=st.mean(r['ratio'] for r in lora), avg_t1=st.mean(r['t1_ratio'] for r in lora),
                          ar_slowdown=[r['ar'] / r['ref_tps'] for r in lora],
                          t1_ar_slowdown=[r['t1_ar'] / r['t1_ref_tps'] if r['t1_ar'] else None for r in lora] if ar_t1 else None)

# Temperature-1 in-domain / paired-code groups (experiments/temp1_domain_pairing_20260925), when released.
T1D = R / 'experiments/temp1_domain_pairing_20260925/summary.json'
t1d = {}
if T1D.exists():
    for g_ in js('experiments/temp1_domain_pairing_20260925/summary.json')['groups']:
        # 2026-09-26: new T=1 fits and new native references are single timing passes (pass 0); reused natives keep 3.
        if g_['n_fits_used'] == 3 and g_['native_passes'] >= 1 and g_['native_audit_passed']:
            t1d[(g_['pair'], g_['cohort'], g_['family'])] = (g_['ratio_mean'], g_['ratio_sd'], g_['acceptance_mean'])
xc = {(r['pair'], r['task']): r for r in t1rows if r['kind'] == 'cross'}
DAG = r'$^\dagger$'


def cell(v, digits=F3):
    return '--' if v is None else digits(v)


SHORT = {'T1': r'Q3-8B $\leftarrow$ Q3-4B', 'T2': r'Q3-4B $\leftarrow$ Q3-8B', 'T4': r'L3.1-8B $\leftarrow$ Q3-4B'}


def cross_table(name, columns, cf=False):
    """columns: per workload (T=0 getter, T=1 getter[, closed-form getter]); getter(pair) -> (ratio, sd, tau) or None.
    Each displayed column is ranked over the three pairs: best bold, second underlined."""
    lines, sds = [], []
    for temp in (0, 1):
        if temp == 1 and all(get[1](pair) is None for get in columns for pair, _ in PAIRS):
            continue  # no released temperature-1 measurement for this table yet
        head = ' & '.join([r'$\times$native & $\tau$' + (r' & Closed form' if cf else '')] * len(columns))
        lines += [r'\midrule', f'\\multicolumn{{1}}{{c}}{{Temperature = {temp}}} & {head} \\\\', r'\midrule']
        # Row-wise ranking: within each pair's row, the best x-native cell is bold and the second underlined; tau likewise.
        vals = [[get[temp](pair) for get in columns] for pair, _ in PAIRS]
        sds.extend(v[1] for row in vals for v in row if v is not None and v[1] is not None)
        for i, (pair, plabel) in enumerate(PAIRS):
            ratio = ranked([v[0] if v else None for v in vals[i]], F3)
            tau = ranked([v[2] if v else None for v in vals[i]], F2)
            lines.append(plabel + ' & ' + ' & '.join(f'{r} & {t}' for r, t in zip(ratio, tau)) + r' \\')
    (G / f'{name}_rows.tex').write_text('\n'.join(lines[1:]) + '\n\\bottomrule\n')  # wrapper supplies the first rule
    return max(sds)


def tab1(task):
    return (lambda p: (xc[(p, task)]['ratio'], xc[(p, task)]['ratio_sd'], xc[(p, task)]['mapped_tau']),
            lambda p: (xc[(p, task)]['t1_ratio'], xc[(p, task)]['t1_sd'], xc[(p, task)]['t1_tau']))


def t1get(cohort, family):
    return lambda p: t1d.get((p, cohort, family))


P1tau = lambda p, part, fits: st.mean(x['acceptance'] for x in P1[p][part][fits])
cross_domain = [tab1('code'), tab1('chat'),
                (lambda p: (dom[(p, 'codealpaca')]['numina_ca_ratio'], dom[(p, 'codealpaca')]['numina_ca_sd'], P1tau(p, 'codealpaca', 'numina_fits')),
                 t1get('codealpaca', 'numina'))]
same_cross = [tab1('math'), tab1('gsm'),
              (lambda p: (dom[(p, 'codealpaca')]['lcb_codefit_ratio'], dom[(p, 'codealpaca')]['lcb_codefit_sd'], P1tau(p, 'lcb_indomain', 'fits')),
               t1get('lcb', 'codefit'))]
same_same = [(lambda p: (dom[(p, 'chat')]['fit_ratio'], dom[(p, 'chat')]['fit_sd'], dom[(p, 'chat')]['fit_tau']),
              t1get('chat', 'indomain'), lambda p: dom[(p, 'chat')]['cf_ratio']),
             (lambda p: (dom[(p, 'codealpaca')]['fit_ratio'], dom[(p, 'codealpaca')]['fit_sd'], dom[(p, 'codealpaca')]['fit_tau']),
              t1get('codealpaca', 'indomain'), lambda p: dom[(p, 'codealpaca')]['cf_ratio'])]
# Same-domain table (same dataset | cross dataset) and a separate cross-domain table.
data['cross_tables'] = dict(same_domain_sd=cross_table('samedomain', same_same + same_cross),
                            cross_domain_sd=cross_table('crossdomain', cross_domain),
                            t1_domain_groups=sorted('/'.join(k) for k in t1d))

# Per-fit temperature-1 values behind the T=1 stacks of Tables 3 and 4 (in-domain, paired-code and CodeAlpaca math-fit cells).
if T1D.exists():
    rows = []
    fam = {('chat', 'indomain'): 'Chat fit', ('codealpaca', 'indomain'): 'CodeAlpaca fit', ('lcb', 'codefit'): 'CodeAlpaca fit', ('codealpaca', 'numina'): 'NuminaMath fit'}
    coh = {'chat': 'Chat', 'codealpaca': 'CodeAlpaca', 'lcb': 'LiveCodeBench'}
    for g_ in js('experiments/temp1_domain_pairing_20260925/summary.json')['groups']:
        for x in g_['fits']:
            rows.append([g_['pair'], coh[g_['cohort']], fam[(g_['cohort'], g_['family'])], x['fit'].replace('_', r'\_'),
                         f(x['tps']), f(x['ratio'], 3), f(x['acceptance'], 3), f(g_['native_tps'])])
    longtab('t1domain', ['Pair', 'Evaluation', 'Fitting data', 'Fit', 'TPS', r'$\times$native', r'$\tau$', 'Native TPS'], rows,
            r'Per-fit temperature-1 values behind the temperature-1 rows of Tables~\ref{tab:same-domain} and~\ref{tab:cross-domain} (same-domain fits and NuminaMath fits on CodeAlpaca); the other temperature-1 cells are in Table~\ref{tab:x-cross}. Native references are the unadapted native drafter on the same prompts and sampler.', raw=True)

# ---------------------------------------------------------------- appendix tables
rows = []
for label, size, dom_, tlabel, work in LORA:
    g = next(r for r in greedy if r['label'] == label)
    for name, tps, sp, acc in zip(['original', 'subset 43', 'subset 44'], g['per_checkpoint_tps'], g['per_checkpoint_speedup'], g['per_checkpoint_acceptance']):
        rows.append([tlabel.replace(' LoRA', ''), '0', name, f(tps), f(sp, 3), f(acc, 3)])
    s = next(c for c in sampled if c['size'] == size and c['domain'] == dom_)
    nat = s['native']['mean_request_tps']
    for ck in s['checkpoints']:
        rows.append([tlabel.replace(' LoRA', ''), '1', ck['label'].replace('subset', 'subset '), f(ck['mean_request_tps']), f(ck['mean_request_tps'] / nat, 3), f(ck['average_acceptance'], 3)])
longtab('lora', ['Target', 'T', 'Checkpoint', 'TPS', r'$\times$unadapted', r'$\tau$'], rows,
        r'Every LoRA-target checkpoint behind Table~\ref{tab:main}. Each ratio uses the shared unadapted reference for its target and temperature. 128 prompts, 2,048-token cap.', raw=True)
rows = []
for pair, _ in PAIRS:
    for task, work in TASKS:
        for temp in (0, 1):
            c = next(z for z in cross if z['pair'] == pair and z['task'] == task and z['temperature'] == temp)
            n = c['native']['mean_request_tps']
            rows.append([pair, work, str(temp), 'native', f(n), '1.000', f(c['native']['average_acceptance'], 3)])
            for name, ck in zip(['original', 'subset 43', 'subset 44'], c['checkpoints']):
                rows.append([pair, work, str(temp), name, f(ck['mean_request_tps']), f(ck['mean_request_tps'] / n, 3),
                             f(st.mean(p['average_acceptance'] for p in ck['passes']), 3)])
longtab('cross', ['Pair', 'Workload', 'T', 'Checkpoint', 'TPS', r'$\times$native', r'$\tau$'], rows,
        r'Every cross-transfer checkpoint behind Tables~\ref{tab:same-domain} and~\ref{tab:cross-domain}. One fit per pair is shared across its four workloads. 128 prompts, 2,048-token cap.', raw=True)
rows = []
for v, label in VAR:
    for d, work in [('math', 'GSM8K'), ('kicad', 'KiCad'), ('nanocoder', 'NanoCoder')]:
        z = place[v][d]
        rows.append([label, work] + [f(x, 3) for x in z['ratios']] + [f(x, 3) for x in z['acc']] + [f(sum(z['fit_h']) / 2, 3)])
longtab('placement', ['Trained object', 'Workload', r'$\times$ref, subset 43', r'$\times$ref, subset 44', r'$\tau$, 43', r'$\tau$, 44', 'Fit GPU-h'], rows,
        r'Per-subset placement results behind Table~\ref{tab:placement-main}. Same 4,096-example AUF recipe and 512 updates for every object; 2,048-token cap; shared unadapted reference.', raw=True)
rows = []
for pair, _ in PAIRS:
    for d, work in [('codealpaca', 'CodeAlpaca'), ('chat', 'Chat')]:
        z = dom[(pair, d)]
        rows.append([pair, work, str(z['n_fits']), f(z['native_tps']), f(z['fit_tps']), f(z['fit_ratio'], 3), f(z['fit_tau'], 3), f(z['native_tau'], 3),
                     f(z['cf_tps']), f(z['cf_ratio'], 3), f(100 * z['cf_retained'], 1), f(z['cf_tau'], 3)])
longtab('domain', ['Pair', 'Workload', 'Fits', 'Native TPS', 'In-domain TPS', r'$\times$native', r'$\tau$', r'Native $\tau$', 'Closed-form TPS', r'$\times$native', r'\% of iterative', r'$\tau$'], rows,
        r'In-domain fitting and the closed-form feature-only baseline (Table~\ref{tab:same-domain}). Iterative and closed-form maps are fitted on the same 16,384-example cohort. In-domain values average three fitting subsets. 128 held-out prompts, greedy, 2,048-token cap.', raw=True)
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
longtab('t2timer', ['Workload', 'Historical native TPS', 'New-timer native TPS', r'Table~\ref{tab:main} ratio', 'New-timer-only ratio'], rows,
        r'T2 greedy timing check. The historical T2 pass was recorded under an older timer boundary and runs slower than the passes recorded with the current timer. Restricting both numerator and denominator to current-timer passes changes the ratio by at most 0.006.', raw=True)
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
def fit_label(r):
    import re as _re
    r = r.replace(r'\_', '_'); m = _re.match(r'(4b|8b)_(\w+?)_subset(\d+)_maps_full$', r)
    if m:
        return 'Qwen3-%s + %s LoRA, subset %s' % (m.group(1)[0] + 'B', {'kicad': 'KiCad', 'math': 'GSM8K', 'nanocoder': 'NanoCoder', 'codealpaca': 'CodeAlpaca'}[m.group(2)], m.group(3))
    m = _re.match(r'(T\d)_subset(\d+)_fivew$', r)
    return '%s cross-transfer, subset %s' % (m.group(1), m.group(2)) if m else r.replace('_', r'\_')
longtab('fits', ['Fit', 'Updates', 'Minutes', 'GPU-h'], [[fit_label(f[0])] + f[1:] for f in fits],
        r'Fitting time of the fresh-subset main-table fits on two L40S GPUs (placement variants: Table~\ref{tab:x-placement}). Excludes rollout generation, feature capture and evaluation.', raw=True)


# Throughput ratio versus acceptance-length ratio for every greedy cross-transfer cell
rows = []; ta = {}
for pair, _ in PAIRS:
    for task, work in TASKS:
        c = next(z for z in cross if z['pair'] == pair and z['task'] == task and z['temperature'] == 0)
        acc = c['mean_acceptance'] / c['native']['average_acceptance']
        ta[f'{pair}/{task}'] = dict(throughput=c['mean_speedup_vs_native'], acceptance=acc, quotient=c['mean_speedup_vs_native'] / acc)
        rows.append([pair, work, f(c['mean_speedup_vs_native'], 3), f(acc, 3), f(c['mean_speedup_vs_native'] / acc, 3)])
data['throughput_vs_acceptance'] = ta
longtab('tputacc', ['Pair', 'Workload', r'Throughput $\times$native', r'$\tau$ $\times$native', 'Quotient'], rows,
        r'Throughput and acceptance-length ratios to the native drafter (three-fit means, greedy). Their quotient stays within 0.97--1.05 for every pair, including the tokenizer-bridged T4, so throughput differences follow drafting quality.', raw=True)


rows = []
for pair, _ in PAIRS:
    Q = P1[pair]
    for x in Q['lcb_indomain']['fits']:
        rows.append([pair, 'LiveCodeBench', 'CodeAlpaca fit ' + x['checkpoint_sha'][:8], f(Q['lcb_indomain']['native_tps']), f(x['request_tps']), f(x['ratio'], 3), f(x['acceptance'], 3), f(x['timing_sd'], 2), f"{x['outputs_equal_native']}/128"])
    for x in Q['codealpaca']['numina_fits']:
        rows.append([pair, 'CodeAlpaca', 'NuminaMath ' + x['fit'].replace('subset', 'subset '), f(Q['codealpaca']['native_tps']), f(x['request_tps']), f(x['ratio'], 3), f(x['acceptance'], 3), f(x['timing_sd'], 2), f"{x['outputs_equal_native']}/128"])
longtab('p1', ['Pair', 'Cohort', 'Fit', 'Native TPS', 'Fit TPS', r'$\times$native', r'$\tau$', 'Timing std. dev', 'Same outputs'], rows,
        r'Code fits on the LiveCodeBench cohort (Table~\ref{tab:same-domain}) and NuminaMath fits on the CodeAlpaca cohort (Table~\ref{tab:cross-domain}); LiveCodeBench uses the native reference of Table~\ref{tab:cross-domain}; CodeAlpaca a fresh native reference with the same evaluator. Same outputs: prompts whose greedy output equals the native drafter output.', raw=True)

(P / 'audit/expansion_data.json').write_text(json.dumps(data, indent=1, default=float) + '\n')
(P / 'audit/expansion_hashes.json').write_text(json.dumps(hashes, indent=1, sort_keys=True) + '\n')
print('expansion tables written:', sorted(p.name for p in G.glob('x_*.tex')) + ['table1_rows.tex', 'placement_rows.tex', 'domain_rows.tex'])
