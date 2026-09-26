"""EAGLE-3 LoRA-target table: RelaySpec throughput averages three timing passes of the original fit
(audit/sources/eagle_seed42_summary.json = experiments/eagle_seed42_passes_20260925/summary.json);
the unadapted-drafter reference is the saved control (audit/table_data.json, eagle1). Launches nothing."""
from pathlib import Path
import json, hashlib
P = Path(__file__).resolve().parent
src = P / 'audit/sources/eagle_seed42_summary.json'
S = json.loads(src.read_text())
ref = {r[0]: r for r in json.loads((P / 'audit/table_data.json').read_text())['eagle1']['rows']}
DOM = [('GSM8K', 'math'), ('NanoCoder', 'nanocoder'), ('KiCad', 'kicad')]
rows, data = [], {}
for i, (name, d) in enumerate(DOM):
    r, s = ref[name], S[d]
    ref_tps, ref_tau = float(r[2]), float(r[4])
    ratio = s['request_tps_mean'] / ref_tps
    data[name] = dict(ref_tps=ref_tps, tps=s['request_tps_mean'], ratio=ratio, ref_tau=ref_tau, tau=s['tau_mean'], sd=s['request_tps_sd'])
    rows.append(('LoRA Qwen3-4B ' if i == 0 else '') + f"&{name}&{ref_tps:.2f}&{s['request_tps_mean']:.2f}&{ratio:.2f}&{ref_tau:.3f}&{s['tau_mean']:.3f}" + r'\\')
(P / 'generated/eagle_rows.tex').write_text('\n'.join(rows) + r'\bottomrule' + '\n')
body = []
for name, d in DOM:
    for x in S[d]['passes']:
        body.append(f"{name}&{x['timing_pass']}&{x['request_tps']:.2f}&{x['tau']:.3f}&{x['outputs_equal_pass0']}/128" + r'\\')
t = r'\begin{table}[htbp]\centering\small' + '\n'
t += r'\caption{Timing passes of the EAGLE-3 input maps behind Table~\ref{tab:eagle-main}. Pass 0 is the original measurement; passes 1 and 2 rerun the same checkpoint with the unchanged evaluator (for GSM8K and NanoCoder on a different L40S node of the same cluster).}\label{tab:x-eaglepasses}' + '\n'
t += r'\begin{tabular}{@{}lrrrr@{}}\toprule' + '\nWorkload&Pass&Throughput (tokens/s)&$\\tau$&Outputs equal to pass 0\\\\\\midrule\n' + '\n'.join(body) + '\n' + r'\bottomrule\end{tabular}\end{table}' + '\n'
(P / 'generated/x_eaglepasses.tex').write_text(t)
(P / 'audit/eagle_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/eagle_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(data)
