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
    for f in ['subset42', 'subset43', 'subset44']:
        c = S['cells'][f'{f}_{w}']
        rows.append([NAME[w], FIT[f], f"{c['mean_output_tokens']:.0f}", f"{c['request_tps']:.2f}", f"{c['uninstrumented_request_tps']:.2f}",
                     f"{c['tokenizer_ms_per_output_token']:.3f}", f"{100*c['tokenizer_fraction']:.2f}", f"{c['ideal_speedup_without_tokenizer']:.3f}", f"{c['outputs_equal_uninstrumented']}/128"])
heads = ['Workload', 'Fit', r'\hd{Mean\\output}', r'\hd{Profiled\\TPS}', r'\hd{Unprofiled\\TPS}', r'\hd{Tokenizer\\ms/token}', r'\hd{Tokenizer\\\%}', r'\hd{Bound\\$1/(1-f)$}', r'\hd{Same\\outputs}']
t = r'\begingroup\scriptsize\setlength{\tabcolsep}{3pt}' + '\n' + r'\begin{longtable}{@{}ll' + 'r' * 7 + '@{}}\n'
t += r'\caption{Tokenizer-bridge cost for Llama3.1-8B $\leftarrow$ Qwen3-4B, all 128 prompts per workload. Tokenizer time is wall-clock CPU time in the encode and decode calls of the bridge, which follow a device synchronization and therefore lie on the critical path; $f$ is its share of synchronized request time, and $1/(1-f)$ bounds the speedup from removing it. Profiled runs reproduce the unprofiled trajectories and throughput.}\label{tab:x-e4bridge}\\\toprule' + '\n'
t += ' & '.join(heads) + r'\\\midrule\endfirsthead' + '\n' + r'\toprule ' + ' & '.join(heads) + r'\\\midrule\endhead\bottomrule\endfoot' + '\n'
t += '\n'.join(' & '.join(r) + r'\\' for r in rows) + '\n' + r'\end{longtable}\endgroup' + '\n'
(P / 'generated/x_e4bridge.tex').write_text(t)
W = S['by_workload']
data = dict(fraction_range=[min(v['tokenizer_fraction_range'][0] for v in W.values()), max(v['tokenizer_fraction_range'][1] for v in W.values())],
            bound_max=max(c['ideal_speedup_without_tokenizer'] for c in S['cells'].values()),
            all_outputs_equal=all(c['outputs_equal_uninstrumented'] == 128 for c in S['cells'].values()),
            tps_ratio_range=[min(c['instrumentation_tps_ratio'] for c in S['cells'].values()), max(c['instrumentation_tps_ratio'] for c in S['cells'].values())])
(P / 'audit/e4_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/e4_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(data)
