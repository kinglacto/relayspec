"""Spec-Bench T1 tables from audit/sources/specbench_summary.json
(experiments/specbench_t1_20260925/summary.json). Launches nothing."""
from pathlib import Path
import json, hashlib
P = Path(__file__).resolve().parent
src = P / 'audit/sources/specbench_summary.json'
S = json.loads(src.read_text())
A, F, EQ = S['arms'], S['families'], S['output_equality_pass0']
CATS = [('mt_bench', 'MT-Bench'), ('translation', 'Translation'), ('summarization', 'Summarization'), ('qa', 'QA'), ('math_reasoning', 'Math'), ('rag', 'RAG')]
def eq_all(members):
    return all(EQ[m]['overall']['exact'] == EQ[m]['overall']['n'] == 480 for m in members)
rows = []
o = A['ar']['scopes']['overall']; rows.append(f"Autoregressive & -- & {o['mean_tps']:.2f} & {o['tau']:.2f} & {o['x_native']:.3f} & 1.00 & --" + r'\\')
o = A['native']['scopes']['overall']; rows.append(f"Native Qwen3-8B drafter & -- & {o['mean_tps']:.2f} & {o['tau']:.2f} & 1.000 & {o['x_ar']:.2f} & --" + r'\\')
for fam, name in [('math_fits', 'RelaySpec, math fits'), ('chat_fits', 'RelaySpec, chat fits')]:
    o = F[fam]['scopes']['overall']; ms = F[fam]['members']
    rows.append(f"{name} & 3 & {o['mean_tps']:.2f}{{\\scriptsize$\\pm${o['mean_tps_sd_fits']:.2f}}} & {o['tau']:.2f} & {o['x_native']:.3f}{{\\scriptsize$\\pm${o['x_native_sd_fits']:.3f}}} & {o['x_ar']:.2f} & {'480/480' if eq_all(ms) else 'no'}" + r'\\')
o = A['mapped_mixed']['scopes']['overall']
rows.append(f"\\textbf{{RelaySpec, mixed fit}} & 1 & \\textbf{{{o['mean_tps']:.2f}}} & \\textbf{{{o['tau']:.2f}}} & \\textbf{{{o['x_native']:.3f}}} & \\textbf{{{o['x_ar']:.2f}}} & {'480/480' if eq_all(['mapped_mixed']) else 'no'}" + r'\\')
t = r'\begin{table}[htbp]\centering\small' + '\n'
t += r'\caption{Spec-Bench, all 480 prompts, for Qwen3-8B $\leftarrow$ Qwen3-4B under the Table~\ref{tab:main} protocol. $\pm$ is the std. dev across fits. ``Same outputs'' counts prompts on which every fit reproduces the native drafter exactly.}\label{tab:x-specbench}' + '\n'
t += r'\begin{tabular}{@{}lrrrrrr@{}}\toprule' + '\nMethod & Fits & Throughput (tokens/s) & $\\tau$ & $\\times$native & $\\times$AR & Same outputs\\\\\\midrule\n' + '\n'.join(rows) + '\n' + r'\bottomrule\end{tabular}' + '\n\n'
t += r'\vspace{6pt}' + '\n' + r'\begin{tabular}{@{}l' + 'r' * len(CATS) + r'@{}}\toprule' + '\nThroughput / native & ' + ' & '.join(c for _, c in CATS) + r'\\\midrule' + '\n'
for key, name, getter in [('math_fits', 'Math fits', lambda c: F['math_fits']['scopes'][c]['x_native']), ('chat_fits', 'Chat fits', lambda c: F['chat_fits']['scopes'][c]['x_native']), ('mapped_mixed', 'Mixed fit', lambda c: A['mapped_mixed']['scopes'][c]['x_native'])]:
    t += name + ' & ' + ' & '.join(f'{getter(c):.3f}' for c, _ in CATS) + r'\\' + '\n'
t += r'\bottomrule\end{tabular}\end{table}' + '\n'
(P / 'generated/x_specbench.tex').write_text(t)
# Main-text table (Section 4.3): speedup relative to the native drafter per task type, plus overall speedup and tau.
import sys; sys.path.insert(0, str(P)); from table_style import ranked
# Main table: the mixed fit only (math-only and chat fits stay in the appendix table). Rows: native drafter and
# RelaySpec speedup over AR (bold: faster), then an italic RelaySpec row relative to the native drafter. No tau.
CAT = [('overall', 'Overall')]  # main text: overall only (per-task values stay in the appendix table)
nat, mix = A['native']['scopes'], A['mapped_mixed']['scopes']
cols = [ranked([nat[c]['x_ar'], mix[c]['x_ar']], lambda v: f'{v:.2f}$\\times$', underline_min=99) for c, _ in CAT]
rows_main = ['Native drafter & ' + ' & '.join(c[0] for c in cols) + r' \\',
             'RelaySpec & ' + ' & '.join(c[1] for c in cols) + r' \\',
             r'\quad{\scriptsize\emph{vs.\ native DFlash}} & ' + ' & '.join(r'{\scriptsize\emph{' + f"{mix[c]['x_native']:.3f}" + r'$\times$}}' for c, _ in CAT) + r' \\']
(P / 'generated/specbench_rows.tex').write_text('\n'.join(rows_main) + '\n\\bottomrule\n')
data = dict(mixed=A['mapped_mixed']['scopes']['overall']['x_native'], math=F['math_fits']['scopes']['overall']['x_native'],
            chat=F['chat_fits']['scopes']['overall']['x_native'], all_equal=all(eq_all([m]) for m in EQ if m.startswith('mapped_')))
(P / 'audit/specbench_data.json').write_text(json.dumps(data, indent=1) + '\n')
(P / 'audit/specbench_hashes.json').write_text(json.dumps({str(src.relative_to(P.parent)): hashlib.sha256(src.read_bytes()).hexdigest()}, indent=1) + '\n')
print(data)
