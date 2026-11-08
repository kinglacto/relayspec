"""Adaptation cost versus training a native DFlash drafter.

RelaySpec rows use measured GPU time from the saved logs. The native row is an
extrapolation: DFlash's reported recipe (about 800K target-generated samples,
6 epochs, 512 anchors per sequence; Chen et al., 2026, Sec. 5 and App. A.1)
priced at our own measured L40S rates. Every assumption biases the estimate
toward the native drafter: target-feature computation is omitted, and drafter
training is priced at our 4B drafter's rate even for the larger 8B drafter.
Writes generated/cost_rows.tex and audit/cost_data.json. Launches nothing.
"""
from pathlib import Path
import hashlib, json, re, statistics as st

P = Path(__file__).resolve().parent
R = P.parent
G = P / 'generated'
hashes, data = {}, {}


def text(rel):
    p = R / rel
    hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p.read_text()


# --- T1 cohort: Qwen3-8B generation and paired Qwen3-8B/4B feature capture (16,384 NuminaMath prompts)
cs = text('experiment_logs/dflash_cross_size.md')
tokens = int(re.search(r'produced \*\*([\d,]+) response tokens\*\*', cs).group(1).replace(',', ''))
w = re.search(r'generation workers took (\d+)m(\d+)s and (\d+)m(\d+)s', cs).groups()
gen_s = (int(w[0]) * 60 + int(w[1])) + (int(w[2]) * 60 + int(w[3]))
cap = re.search(r'capture took ([\d.]+) summed capture seconds plus ([\d.]+) write/hash seconds', cs).groups()
cap_s = float(cap[0]) + float(cap[1])
assert tokens == 19_779_373 and gen_s == 12_111, (tokens, gen_s)
# --- Selected T1 fits (three training subsets, two L40S GPUs)
m24 = text('expansion_results.md')
t1_fit_h = [float(x) for x in re.findall(r'\| T1_subset4[34]_fivew \| 6144 \| [\d.]+ \| ([\d.]+) \|', m24)]
assert len(t1_fit_h) == 2
# --- KiCad LoRA cohort: 4,096 prompts, historical collection
kl = text('experiment_logs/2026-09-08_dflash_kicad_mapping.md')
k_tokens = int(re.search(r'Collection: 4096 examples, ([\d,]+) response tokens', kl).group(1).replace(',', ''))
k_gen_h = float(re.search(r'\| generation \| ([\d.]+) \|', kl).group(1))
k_cap_h = float(re.search(r'\| feature capture \| ([\d.]+) \|', kl).group(1))
arch = json.loads(text('experiments/paper_expansion_20260919/results/kicad_architecture_greedy.json'))
k_fit_h = st.mean(z['fit_gpu_hours'] for z in arch['rows'] if z['run_id'].endswith('maps_full'))
# --- Drafter-backprop training rate versus anchors (4,096 presentations, 4B DFlash drafter, two GPUs)
E = json.loads(text('paper/data/sweep/evidence.json'))
rate = {}
for d in ['math', 'kicad']:
    pts = sorted((z['anchors'], z['training_gpu_hours']) for z in E['scaling']
                 if z['domain'] == d and z['architecture'] == 'body' and z['loss'] == 'AUF' and z['examples'] == 4096)
    xs, ys = zip(*pts)
    slope = st.linear_regression(xs, ys).slope
    icpt = st.linear_regression(xs, ys).intercept
    rate[d] = dict(points=pts, at32=dict(pts)[32] / 4096, slope=slope, intercept=icpt,
                   at512=(icpt + 512 * slope) / 4096)
# --- Native DFlash recipe (reported) priced at our rates
N, EPOCHS = 800_000, 6
t1_per_sample = gen_s / 16384
native_gen_h = N * t1_per_sample / 3600
native_train_lo = N * EPOCHS * rate['math']['at32']
native_train_hi = N * EPOCHS * rate['math']['at512']
relay_t1 = dict(generation=gen_s / 3600, features=cap_s / 3600, fit=st.mean(t1_fit_h))
relay_t1['total'] = sum(relay_t1.values())
relay_k = dict(generation=k_gen_h, features=k_cap_h, fit=k_fit_h)
relay_k['total'] = sum(relay_k.values())
native = dict(generation=native_gen_h, train_lo=native_train_lo, train_hi=native_train_hi,
              total_lo=native_gen_h + native_train_lo, total_hi=native_gen_h + native_train_hi)
data.update(t1=relay_t1, kicad=relay_k, native=native, rate=rate, t1_tokens=tokens, kicad_tokens=k_tokens,
            t1_tokens_per_gpu_s=tokens / gen_s, ratio_lo=native['total_lo'] / relay_t1['total'])


def h(x):
    return f'{x:.2f}' if x < 10 else f'{x:,.0f}'


# Appendix table: measured RelaySpec rows only (no ranking styles).
rows = [rf"RelaySpec, Qwen3-8B $\leftarrow$ Qwen3-4B & 16,384 & 3 & {h(relay_t1['generation'])} & {h(relay_t1['features'])} & {h(relay_t1['fit'])} & {h(relay_t1['total'])} \\",
        rf"RelaySpec, Qwen3-4B + KiCad LoRA & 4,096 & 1 & {h(relay_k['generation'])} & {h(relay_k['features'])} & {h(relay_k['fit'])} & {h(relay_k['total'])} \\"]
(G / 'cost_rows.tex').write_text('\n'.join(rows) + '\n\\bottomrule\n')
(P / 'audit/cost_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/cost_hashes.json').write_text(json.dumps(hashes, indent=1, sort_keys=True) + '\n')
print(json.dumps({k: data[k] for k in ['t1', 'kicad', 'native', 'ratio_lo']}, indent=1))
print({d: (round(r['at32'] * 4096, 4), round(r['at512'] * 4096, 3)) for d, r in rate.items()})


# --- Fit times of the main-table configurations (Appendix F), same fits as the Section 4.5 averages
XF = json.loads((P / 'audit/expansion_data.json').read_text())['e2_fits']
def fits(prefix):
    rs = [r for r in XF if r[0].replace('\\_', '_').startswith(prefix)]
    assert len(rs) == 2, (prefix, rs)
    return int(rs[0][1]), st.mean(float(r[2]) for r in rs), st.mean(float(r[3]) for r in rs)
LORA = [('4b_math', 'GSM8K'), ('4b_kicad', 'KiCad'), ('4b_nanocoder', 'NanoCoder'), ('8b_math', 'GSM8K'), ('8b_codealpaca', 'CodeAlpaca')]
CROSS = [('T1', r'\hd{Qwen3-8B $\leftarrow$\\Qwen3-4B}'), ('T2', r'\hd{Qwen3-4B $\leftarrow$\\Qwen3-8B}'), ('T4', r'\hd{Llama3.1-8B $\leftarrow$\\Qwen3-4B}')]
lf = [fits(k + '_') for k, _ in LORA]; cf = [fits(k + '_') for k, _ in CROSS]
row = lambda name, vals, fmt: name + ' & ' + ' & '.join(fmt(v) for v in vals) + r' \\'
lm, lg = st.mean(v[1] for v in lf), st.mean(v[2] for v in lf)
cm, cg = st.mean(v[1] for v in cf), st.mean(v[2] for v in cf)
t = r'\begin{table}[!htbp]\centering' + '\n'
t += r'\caption{Map fitting time on two L40S GPUs for every configuration of Tables~\ref{tab:main}--\ref{tab:cross-domain}, averaged over the fits on the second and third training subsets of Appendix~\ref{app:expansion-repeats}. Times exclude rollout generation and feature extraction.}\label{tab:fit-times}' + '\n'
t += r'\footnotesize\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lrrrrrr@{}}\toprule' + '\n'
t += r'& \multicolumn{3}{c}{Qwen3-4B + LoRA} & \multicolumn{2}{c}{Qwen3-8B + LoRA} & \\\cmidrule(lr){2-4}\cmidrule(lr){5-6}' + '\n'
t += 'LoRA targets & ' + ' & '.join(n for _, n in LORA) + r' & \emph{Avg.} \\\midrule' + '\n'
t += row('Updates', [f'{v[0]:,}' for v in lf] + [''], str) + '\n'
t += row('Minutes', [v[1] for v in lf] + [lm], lambda x: f'{x:.2f}') + '\n'
t += row('GPU-hours', [v[2] for v in lf] + [lg], lambda x: f'{x:.3f}') + '\n' + r'\bottomrule\end{tabular}' + '\n\n' + r'\vspace{6pt}' + '\n'
t += r'\begin{tabular}{@{}lrrrr@{}}\toprule' + '\n'
t += 'Cross-model transfer & ' + ' & '.join(n for _, n in CROSS) + r' & \emph{Avg.} \\\midrule' + '\n'
t += row('Updates', [f'{v[0]:,}' for v in cf] + [''], str) + '\n'
t += row('Minutes', [v[1] for v in cf] + [cm], lambda x: f'{x:.2f}') + '\n'
t += row('GPU-hours', [v[2] for v in cf] + [cg], lambda x: f'{x:.3f}') + '\n' + r'\bottomrule\end{tabular}\end{table}' + '\n'
(G / 'fit_times.tex').write_text(t)
fd = dict(lora_minutes=lm, lora_gpu_h=lg, cross_minutes=cm, cross_gpu_h=cg)
(P / 'audit/fit_times.json').write_text(json.dumps(fd, indent=1) + '\n'); print(fd)
