"""CPU-only plots/tables from audited snapshots; no new model evaluations."""
import json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
rows=json.loads((R/'evidence_audit_20260914/primary_metrics.json').read_text())
fig,ax=plt.subplots(figsize=(7,2.7));labels=[]
for i,run in enumerate(dict.fromkeys(r['run'] for r in rows)):
 rs={r['method']:r for r in rows if r['run']==run};ar=rs['native_ar']['pooled_request_tps'];m=rs.get('relay_p',rs.get('relay_eagle3'));n=rs.get('native_target_dflash',rs.get('native_target_eagle3'));ax.bar(i-.16,m['pooled_request_tps']/ar,.3,color='#236a94',label='Mapped / AR' if i==0 else None)
 if n:ax.bar(i+.16,n['pooled_request_tps']/ar,.3,color='#c8b17b',label='Native / AR' if i==0 else None)
 labels.append(('DFlash' if 'dflash' in run else 'EAGLE')+' '+('14B' if '14b' in run else '8B'))
ax.set_xticks(range(len(labels)),labels);ax.set_ylabel('Pooled request TPS ratio');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(R/'figures/joint_transfer.pdf');plt.close(fig)
d=json.loads((R.parent/'experiments/dflash_joint_completion_20260914/results/diagnostic_summary.json').read_text());fig,axes=plt.subplots(1,2,figsize=(7,2.6));domains=['math','gsm','code','chat'];methods=['mse','auf','decay'];colors=['#236a94','#d98732','#7e608c']
for j,m in enumerate(methods):
 rr=[next(r for r in d if r['task']==t and r['variant']==m) for t in domains]
 for ax,k in zip(axes,['response_context_error','mean_correct_prefix']):ax.bar([i+(j-1)*.24 for i in range(4)],[r[k] for r in rr],.24,label=m.upper(),color=colors[j])
for ax in axes:ax.set_xticks(range(4),['Math','GSM','Code','Chat']);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Response relative context error');axes[1].set_ylabel('Correct draft-prefix tokens');axes[1].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(R/'figures/joint_mechanism.pdf')
lines=[r'\begin{longtable}{llrrrr}',r'\toprule Domain & Recipe & Context error & CE & AUF support & Prefix \\ \midrule']
for t in domains:
 for r in sorted([r for r in d if r['task']==t],key=lambda r:-r['mean_correct_prefix']):
  name=r['variant'].replace('_',r'\_');lines.append(f"{t} & {name} & {r['response_context_error']:.3f} & {r['ordinary_CE']:.3f} & {100*r['AUF_support_fraction']:.1f}\\% & {r['mean_correct_prefix']:.3f} \\\\")
lines += [r'\bottomrule\end{longtable}'];(R/'generated/joint_diagnostics.tex').write_text('\n'.join(lines)+'\n')
