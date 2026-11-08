"""Held-out MATH and Chat cohort table (T1) from audit/sources/fresh_cohort_summary.json
(experiments/fresh_cohort_20260925/summary.json). Only complete cells (all planned passes) are shown. Launches nothing."""
from pathlib import Path
import json, hashlib, statistics as st
P = Path(__file__).resolve().parent
src = P / 'audit/sources/fresh_cohort_summary.json'
S = {c['tag']: c for c in json.loads(src.read_text())}
arms = [('native', 'Native Qwen3-8B drafter'), ('mapped_original', 'RelaySpec, original fit'),
        ('mapped_subset43', 'RelaySpec, subset 43'), ('mapped_subset44', 'RelaySpec, subset 44'), ('ar', 'Autoregressive')]
rows = []
for w, wn in (('math', 'MATH'), ('chat', 'Chat')):
  cs = {tag: S[f'{w}_{tag}'] for tag, _ in arms}
  assert all(c['passes'] == c['expected_passes'] for c in cs.values())
  fit = [cs[k] for k in ('mapped_original', 'mapped_subset43', 'mapped_subset44')]
  mean = lambda k: st.mean(c[k] for c in fit)
  rows.append(f"{wn}&Native Qwen3-8B drafter&{cs['native']['mean_tps']:.2f}&{cs['native']['acceptance']:.3f}&1.000&{cs['native']['x_ar']:.2f}" + r'\\')
  rows.append(f"&RelaySpec (three fits)&{mean('mean_tps'):.2f}{{\\scriptsize$\\pm${st.stdev(c['mean_tps'] for c in fit):.2f}}}&{mean('acceptance'):.3f}&{mean('x_native'):.3f}&{mean('x_ar'):.2f}" + r'\\')
  rows.append(f"&Autoregressive&{cs['ar']['mean_tps']:.2f}&1.000&{cs['ar']['x_native']:.3f}&1.00" + r'\\' + (r'\midrule' if w == 'math' else ''))
fits = [S[t]['x_native'] for t in ('chat_mapped_original', 'chat_mapped_subset43', 'chat_mapped_subset44')]
t = r'\begin{table}[!htbp]\centering\small' + '\n'
t += r'\caption{Qwen3-8B $\leftarrow$ Qwen3-4B on 128 new MATH and 128 new Chat prompts never used during development, with the same three math fits. $\pm$: std. dev across fits.}\label{tab:x-fresh}' + '\n'
t += r'\begin{tabular}{@{}llrrrr@{}}\toprule' + '\nWorkload&Method&Throughput (tokens/s)&$\\tau$&$\\times$native&$\\times$AR\\\\\\midrule\n' + '\n'.join(rows) + '\n' + r'\bottomrule\end{tabular}\end{table}' + '\n'
(P / 'generated/x_fresh.tex').write_text(t)
mfits = [S[t]['x_native'] for t in ('math_mapped_original', 'math_mapped_subset43', 'math_mapped_subset44')]
data = dict(fit_ratios=fits, mean=st.mean(fits), lo=min(fits), hi=max(fits), math_fit_ratios=mfits, math_lo=min(mfits), math_hi=max(mfits))
(P / 'audit/fresh_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/fresh_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(data)
