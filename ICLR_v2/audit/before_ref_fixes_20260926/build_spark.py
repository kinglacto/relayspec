"""Hardware generalization: the Qwen3-4B LoRA rows of Table 1 on a DGX Spark (GB10), from
audit/sources/spark_summary.json (experiments/dgx_spark_20260924/summary.json). Launches nothing."""
from pathlib import Path
import json, hashlib
P = Path(__file__).resolve().parent
src = P / 'audit/sources/spark_summary.json'
S = json.loads(src.read_text())
T1 = {r['workload']: r for r in json.loads((P / 'audit/expansion_data.json').read_text())['table1'] if r['kind'] == 'lora' and r['target'].startswith('Qwen3-4B')}
NAME = [('math', 'GSM8K'), ('kicad', 'KiCad'), ('nanocoder', 'NanoCoder')]
rows, data = [], {}
for d, w in NAME:
    D, L = S[d], T1[w]
    r = D['relayspec']; ar = D.get('ar', {}).get('request_tps')
    data[d] = dict(ratio=r['ratio'], ratio_sd=r['ratio_sd'], l40s_ratio=L['ratio'], l40s_sd=L['ratio_sd'],
                   x_ar=r.get('x_ar'), native_x_ar=D['native'].get('x_ar'), passes=D['native']['passes'])
    xar = f"{r['x_ar']:.2f}" if ar else '--'
    nxar = f"{D['native']['x_ar']:.2f}" if ar else '--'
    rows.append(f"{w} & {f'{ar:.2f}' if ar else '--'} & {nxar} & {xar} & {L['mapped_ar']:.2f} & "
                f"{r['ratio']:.3f}{{\\scriptsize$\\pm$.{round(r['ratio_sd']*1000):03d}}} & {L['ratio']:.2f}{{\\scriptsize$\\pm$.{round(L['ratio_sd']*100):02d}}} \\\\")
t = r'''\begin{table}[!htbp]\centering\small
\caption{Qwen3-4B LoRA targets on a DGX Spark (NVIDIA GB10, Blackwell, 128\,GB unified memory) with the same checkpoints, prompts, 2,048-token cap and evaluator as Table~\ref{tab:main}. RelaySpec averages the three fits ($\pm$ std. dev). RelaySpec and the unadapted drafter produce identical outputs on every prompt.}
\label{tab:spark}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrr@{}}\toprule
&&\multicolumn{4}{c}{Speedup over AR}&\multicolumn{2}{c}{RelaySpec $\times$unadapted}\\\cmidrule(lr){3-6}\cmidrule(lr){7-8}
Workload&AR tok/s&Unadapted&RelaySpec&L40S RelaySpec&GB10&L40S\\\midrule
''' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\end{table}\n'
(P / 'generated/spark_table.tex').write_text(t)
(P / 'audit/spark_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/spark_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(json.dumps(data, indent=1))
