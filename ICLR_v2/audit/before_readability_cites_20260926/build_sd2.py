"""SD^2 comparison (frozen-drafter steering and SD^2 with drafter fine-tuning), parsed from sd2_comparison2.md (partner runs).

Writes generated/sd2_rows.tex (main table), generated/x_sd2seeds.tex,
generated/x_sd2cost.tex and audit/sd2_data.json.
Launches nothing.
"""
from pathlib import Path
import hashlib, json, re, statistics as st

P = Path(__file__).resolve().parent
R = P.parent
G = P / 'generated'
SRC = 'sd2_comparison2.md'
raw = (R / SRC).read_text()
hashes = {SRC: hashlib.sha256(raw.encode()).hexdigest()}
lines = raw.splitlines()
ARMS = {'SD²+AUF': 'sd2_auf', 'SD²+KL (frozen)': 'sd2_kl', 'SD²+KL (full)': 'sd2_full', 'RelaySpec+AUF': 'relayspec'}
MAIN_ARMS = {'SD²+AUF (frozen drafter)': 'sd2_auf', 'SD²+KL (frozen drafter)': 'sd2_kl', 'SD²+KL (drafter fine-tuned)': 'sd2_full', 'RelaySpec+AUF': 'relayspec'}
DOMS = {'GSM8K': 'gsm8k', 'KiCad': 'kicad', 'NanoCoder': 'nanocoder'}

# Seed-wise tables (Section 1.4)
seed = {d: {a: [] for a in ARMS.values()} for d in DOMS.values()}
tau = {d: {a: [] for a in ARMS.values()} for d in DOMS.values()}
cur = None
start = lines.index('### 1.4 Seed-wise data')
for line in lines[start:]:
    if line.startswith('### 1.5'):
        break
    m = re.match(r'\*\*(GSM8K|KiCad|NanoCoder)\*\*', line)
    if m:
        cur = DOMS[m.group(1)]
        continue
    c = [x.strip().strip('*') for x in line.strip('|').split('|')] if line.startswith('|') else []
    if cur and len(c) == 6 and c[1] in ARMS:
        seed[cur][ARMS[c[1]]].append(float(c[4].rstrip('×')))
        tau[cur][ARMS[c[1]]].append(float(c[2]))
for d in seed:
    for a in seed[d]:
        assert len(seed[d][a]) == 3, (d, a)

# 3-seed means reported in Section 1.2 must agree with the seed-wise data
main = {}
cur = None
for line in lines[lines.index('### 1.2 Main results — 3-seed mean'):lines.index('### 1.3 Harmonic mean across the 3 workloads (vs. unadapted)')]:
    c = [x.strip().strip('*') for x in line.strip('|').split('|')] if line.startswith('|') else []
    if len(c) == 6 and c[0] in DOMS:
        cur = DOMS[c[0]]
    if len(c) == 6 and c[1] in MAIN_ARMS:
        main[(cur, MAIN_ARMS[c[1]])] = float(c[4].rstrip('×'))
assert len(main) == 12, len(main)
for (d, a), v in main.items():
    assert abs(v - st.mean(seed[d][a])) < 0.0015, (d, a, v, st.mean(seed[d][a]))

# Fit cost (Section 1.5)
cost = {}
i5 = lines.index('### 1.5 Fitting cost')
for line in lines[i5:next(i for i in range(i5 + 1, len(lines)) if lines[i].startswith('### '))]:
    c = [x.strip() for x in line.strip('|').split('|')] if line.startswith('|') else []
    if len(c) == 8 and c[0] in ('SD²', 'RelaySpec', 'SD² (drafter fine-tuned)'):
        params = '626.57M' if c[0] == 'SD² (drafter fine-tuned)' else c[3]  # body 581.99M + steering 44.57M (footnote in source)
        cost[(c[0], c[1], c[2])] = dict(params=params, seconds=float(c[5].rstrip('s')))

# The source also has an SD^2 arm trained with RelaySpec's AUF loss; SD^2 itself trains with KL, so it is dropped here.
for d in DOMS.values():
    del seed[d]['sd2_auf'], tau[d]['sd2_auf']
ARMS = {k: v for k, v in ARMS.items() if v != 'sd2_auf'}
# OmniDraft (Ramakrishnan et al., 2025) ported to the same DFlash drafter, data, updates and seeds (partner runs,
# omnidraft_results.md). Same per-seed unadapted references as the SD^2 rows (checked below).
OSRC = 'omnidraft_results.md'
oraw = (R / OSRC).read_text(); hashes[OSRC] = hashlib.sha256(oraw.encode()).hexdigest(); olines = oraw.splitlines()
i6 = olines.index('## Table 6: per seed')
for line in olines[i6:olines.index('## Table 7: fitting cost')]:
    c = [x.strip() for x in line.strip('|').split('|')] if line.startswith('|') else []
    if len(c) == 8 and c[0] in DOMS:
        seed[DOMS[c[0]]]['omnidraft'] = [float(x) for x in c[2:5]]; tau[DOMS[c[0]]]['omnidraft'] = [float(x) for x in c[5:8]]
assert all(len(seed[d]['omnidraft']) == 3 for d in DOMS.values())
iall = olines.index('## All measurements per seed')
for line in olines[iall:]:
    c = [x.strip() for x in line.strip('|').split('|')] if line.startswith('|') else []
    if len(c) == 13 and c[0] in DOMS:
        d, k = DOMS[c[0]], ['42', '43', '44'].index(c[1])
        assert abs(float(c[2]) / float(c[4]) - seed[d]['omnidraft'][k]) < 0.0015, (d, k)  # ratio = OmniDraft TPS / unadapted TPS
for line in olines[olines.index('## Table 7: fitting cost'):iall]:
    c = [x.strip() for x in line.strip('|').split('|')] if line.startswith('|') else []
    if len(c) == 5 and c[0] == 'OmniDraft':
        cost[('OmniDraft', c[1], c[2])] = dict(params=c[3], seconds=float(c[4]))
ARMS['OmniDraft'] = 'omnidraft'
data = dict(seed=seed, tau=tau, means={f'{d}/{a}': st.mean(v) for d in seed for a, v in seed[d].items()},
            hm={a: st.harmonic_mean([st.mean(seed[d][a]) for d in DOMS.values()]) for a in ARMS.values()})
for a in ARMS.values():
    data[f'hm_by_seed_{a}'] = [st.harmonic_mean([seed[d][a][k] for d in DOMS.values()]) for k in range(3)]

# Main-text table rows
NAMES = [('relayspec', 'RelaySpec (five maps)', '32.8M'), ('sd2_full', 'SD$^2$ (steering + drafter fine-tuning)', '626.6M'), ('sd2_kl', 'SD$^2$, frozen drafter (steering only)', '44.6M'), ('omnidraft', 'OmniDraft (drafter LoRA)', '9.2M')]
from table_style import ranked
wrap = lambda styled, extra: styled[:-1] + extra + '}' if styled.startswith('\\') else styled + extra  # style covers the SD
cols = [ranked([st.mean(seed[d][a]) for a, _, _ in NAMES], lambda v: f'{v:.3f}') for d in DOMS.values()]
hmcol = ranked([data['hm'][a] for a, _, _ in NAMES], lambda v: f'{v:.3f}')
rows = []
for i, (a, label, params) in enumerate(NAMES):
    cells = [wrap(cols[j][i], r'{\scriptsize$\pm$.' + f'{round(st.stdev(seed[d][a]) * 1000):03d}' + '}') for j, d in enumerate(DOMS.values())]
    rows.append(f'{label} & {params.rstrip("M")} & ' + ' & '.join(cells) + ' & ' + hmcol[i] + r' \\')
(G / 'sd2_rows.tex').write_text('\n'.join(rows) + '\n\\bottomrule\n')


def longtab(name, heads, body, caption):
    n = len(heads)
    t = r'\begingroup\scriptsize\setlength{\tabcolsep}{3pt}' + '\n' + r'\begin{longtable}{@{}' + 'l' * 2 + 'r' * (n - 2) + '@{}}\n'
    t += r'\caption{' + caption + r'}\label{tab:x-' + name + r'}\\\toprule' + '\n' + ' & '.join(heads) + r'\\\midrule\endfirsthead' + '\n'
    t += r'\toprule ' + ' & '.join(heads) + r'\\\midrule\endhead\bottomrule\endfoot' + '\n'
    t += '\n'.join(' & '.join(r) + r'\\' for r in body) + '\n' + r'\end{longtable}\endgroup' + '\n'
    (G / f'x_{name}.tex').write_text(t)


body = []
for dn, d in DOMS.items():
    for a, label, _ in NAMES:
        body.append([dn, label] + [f'{x:.3f}' for x in seed[d][a]] + [f'{x:.3f}' for x in tau[d][a]])
longtab('sd2seeds', ['Workload', 'Method', r'$\times$ref, seed 42', '43', '44', r'$\tau$, 42', '43', '44'], body,
        r'Per-seed SD$^2$ and OmniDraft comparison behind Table~\ref{tab:sd2-main}. Ratios are to the unadapted drafter on the same 128 fresh prompts.')
body = []
for (m, obj, dom), v in sorted(cost.items()):
    if m == 'SD²' and obj == 'AUF':
        continue
    body.append([(r'SD$^2$ + drafter FT' if 'fine-tuned' in m else r'SD$^2$, frozen drafter' if m == 'SD²' else m), obj, dom, v['params'], f"{v['seconds']:.0f}"])
longtab('sd2cost', ['Method', 'Objective', 'Workload', 'Parameters', 'Fit seconds (2 GPUs)'], body,
        r'Fitting cost in the SD$^2$ and OmniDraft comparison: 512 updates at global batch 8 on two GPUs, mean over seeds.')
data['cost'] = {'/'.join(k): v for k, v in cost.items() if not (k[0] == 'SD²' and k[1] == 'AUF')}

# 32B relay results are withheld pending the partner's corrected rerun.

(P / 'audit/sd2_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/sd2_hashes.json').write_text(json.dumps(hashes, indent=1) + '\n')
print(json.dumps({k: data[k] for k in ['hm', 'means']}, indent=1))
