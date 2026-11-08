"""E4 tokenizer-bridge attribution table from audit/sources/e4_bridge_summary.json
(experiments/e4_bridge_20260925/summary.json). Launches nothing."""
from pathlib import Path
import json, hashlib
P = Path(__file__).resolve().parent
src = P / 'audit/sources/e4_bridge_summary.json'
S = json.loads(src.read_text())
rows = []
NAME = {'math': 'MATH', 'gsm': 'GSM8K', 'code': 'Code', 'chat': 'Chat'}
FIT = {'subset42': 'original', 'subset43': 'subset 43', 'subset44': 'subset 44'}
for w in ['math', 'gsm', 'code', 'chat']:
    cs = [S['cells'][f'{f}_{w}'] for f in ['subset42', 'subset43', 'subset44']]
    fr = [100 * c['tokenizer_fraction'] for c in cs]
    rows.append([NAME[w], f"{sum(c['mean_output_tokens'] for c in cs)/3:.0f}", f"{sum(c['tokenizer_ms_per_output_token'] for c in cs)/3:.3f}",
                 f"{min(fr):.2f}--{max(fr):.2f}", f"{max(c['ideal_speedup_without_tokenizer'] for c in cs):.3f}"])
heads = ['Workload', 'Mean output tokens', 'Tokenizer ms/token', r'Share of request time (\%)', r'Bound $1/(1-f)$']
t = r'\begin{table}[!htbp]\centering' + '\n'
t += r'\caption{Tokenizer-bridge cost for Llama3.1-8B $\leftarrow$ Qwen3-4B over the three fits. $f$ is the bridge share of request time, and $1/(1-f)$ bounds the speedup from removing it.}\label{tab:x-e4bridge}' + '\n'
t += r'\footnotesize\begin{tabular}{@{}lrrrr@{}}\toprule' + '\n' + ' & '.join(heads) + r'\\\midrule' + '\n'
t += '\n'.join(' & '.join(r) + r'\\' for r in rows) + '\n' + r'\bottomrule\end{tabular}\end{table}' + '\n'
(P / 'generated/x_e4bridge.tex').write_text(t)
W = S['by_workload']
data = dict(fraction_range=[min(v['tokenizer_fraction_range'][0] for v in W.values()), max(v['tokenizer_fraction_range'][1] for v in W.values())],
            bound_max=max(c['ideal_speedup_without_tokenizer'] for c in S['cells'].values()),
            all_outputs_equal=all(c['outputs_equal_uninstrumented'] == 128 for c in S['cells'].values()),
            tps_ratio_range=[min(c['instrumentation_tps_ratio'] for c in S['cells'].values()), max(c['instrumentation_tps_ratio'] for c in S['cells'].values())])
(P / 'audit/e4_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/e4_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(data)
