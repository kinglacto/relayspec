"""LongBench input-length check table from audit/sources/longbench_summary.json
(experiments/longbench_check_20260925/summary.json). Launches nothing."""
from pathlib import Path
import json, hashlib
P = Path(__file__).resolve().parent
src = P / 'audit/sources/longbench_summary.json'
S = json.loads(src.read_text())
B = {'b2k_4k': '2--4K', 'b4k_8k': '4--8K', 'b8k_16k': '8--16K'}
DS = ['gov_report', 'hotpotqa', 'multifieldqa_en', 'qasper']
rows = []
for b, name in B.items():
    v = S['by_bucket'][b]
    rows.append([name, f"{v['prompt_tokens_mean']:,.0f}"] + [f"{S['by_bucket_dataset'][b + '/' + d]['native_pooled_acceptance']:.2f}" for d in DS] +
                [f"{v['native_pooled_acceptance']:.2f}", f"{v['native_over_ar_tps']:.2f}", f"{v['native_over_ar_decode_tps']:.2f}", f"{v['native_equals_ar']}/32"])
heads = ['Input', r'\hd{Mean\\prompt}', r'\hd{GovReport\\$\tau$}', r'\hd{HotpotQA\\$\tau$}', r'\hd{MultiFieldQA\\$\tau$}', r'\hd{Qasper\\$\tau$}', r'\hd{All\\$\tau$}', r'\hd{Request\\$\times$AR}', r'\hd{Decode\\$\times$AR}', r'\hd{Same\\as AR}']
t = r'\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{3pt}' + '\n'
t += r'\caption{Native Qwen3-4B DFlash drafter on LongBench inputs of increasing length (no mapping; 8 prompts per dataset and bucket, 512-token cap, greedy). Request throughput includes prefill; decode throughput excludes time to first token. Differing outputs are BF16 near-ties in long GovReport summaries.}\label{tab:x-longbench}' + '\n'
t += r'\begin{tabular}{@{}l' + 'r' * 9 + '@{}}\\toprule\n' + ' & '.join(heads) + r'\\\midrule' + '\n'
t += '\n'.join(' & '.join(r) + r'\\' for r in rows) + '\n' + r'\bottomrule\end{tabular}\end{table}' + '\n'
(P / 'generated/x_longbench.tex').write_text(t)
data = {B[b]: dict(tau=S['by_bucket'][b]['native_pooled_acceptance'], request_x_ar=S['by_bucket'][b]['native_over_ar_tps'],
                   decode_x_ar=S['by_bucket'][b]['native_over_ar_decode_tps']) for b in B}
(P / 'audit/longbench_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/longbench_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(data)
