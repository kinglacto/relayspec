"""Core-method diagram and final-AUF intervention table, from frozen evidence."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.6,2.1));ax.set_xlim(0,10);ax.set_ylim(0,3.1);ax.axis('off')
def box(x,y,w,h,label,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=.07',facecolor=color,edgecolor='#344054',lw=.7))
 ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=8)
def arrow(a,b,color='#344054',style='-'):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=.9,color=color,linestyle=style))
box(.05,1.5,1.75,.85,'Selected target\nbase + LoRA','#edf2f7')
box(2.3,1.5,2.1,.85,'Native fusion + BAh\nthen frozen RMSNorm','#e6f2ff')
box(5.0,1.5,1.85,.85,'Frozen draft\ntransformer','#edf2f7')
box(7.75,1.5,2.05,.85,'Selected target\nverifies proposals','#edf2f7')
arrow((1.85,1.925),(2.25,1.925));arrow((4.45,1.925),(4.95,1.925));arrow((6.9,1.925),(7.7,1.925))
ax.text(2.04,2.52,'5 layer states',ha='center',fontsize=7)
ax.text(7.28,2.52,'draft block',ha='center',fontsize=7)
ax.text(3.35,1.05,'Train A, B only',ha='center',color='#155da1',weight='bold')
ax.text(8.8,1.05,'Keep target outputs',ha='center',fontsize=8)
arrow((6.0,1.43),(4.0,1.12),color='#155da1',style='--')
ax.text(6.15,.58,'AUF gradient through frozen body',ha='center',fontsize=7,color='#155da1')
ax.text(.08,.15,'Serving: select a mapper per target, or share one pooled mapper across all targets.',fontsize=8)
fig.tight_layout(pad=.2);fig.savefig(P/'figures/interface_overview.pdf',bbox_inches='tight');fig.savefig(P/'figures/interface_overview.png',dpi=180,bbox_inches='tight');plt.close(fig)
x=json.loads((P/'data/auf_probe_summary.json').read_text());assert x['complete']
rows=[]
for key,label in [('native','Native'),('individual_full','Individual: full'),('individual_mean','Individual: training mean'),('individual_centered','Individual: centered'),('individual_svd2','Individual: top two'),('individual_without_svd2','Individual: remove top two'),('pooled_full','Pooled: full'),('pooled_mean','Pooled: training mean'),('pooled_centered','Pooled: centered'),('pooled_svd2','Pooled: top two'),('pooled_without_svd2','Pooled: remove top two')]:
 values=[x['domains'][d]['metrics'][key]['fixed_prefix_draft_length'] for d in ['math','kicad','nanocoder']]
 fit='---' if key=='native' else ('27.12 shared' if key.startswith('pooled') else '3.83 / 10.51 / 4.54')
 rows.append([label]+[f'{v:.3f}' for v in values]+[fit])
out=[r'\begin{table}[t]\centering\small',r'\caption{Final-AUF causal interventions: mean consecutive matching draft slots on the same fixed prefixes (no verifier token). These are not live acceptance lengths or speedups. Constants use training features only. All interventions inherit the listed two-GPU fitting minutes; none is retrained.}',r'\begin{tabular}{lrrrr}\toprule',r'Correction & GSM8K & KiCad & NanoCoder & Parent fit min\\\midrule']
out+=[' & '.join(r)+r'\\' for r in rows]
out += [r'\bottomrule\end{tabular}\label{tab:aufprobe}\end{table}']
(P/'generated/auf_probe_main.tex').write_text('\n'.join(out)+'\n')
# Frozen numerical claims used to verify the new prose independently of its table.
(P/'data/narrative_claims.json').write_text(json.dumps({'mean_gain_retained':[x['domains'][d]['geometry']['individual']['mean_retained_incremental_length_gain'] for d in x['domains']],'pooled_cross_domain_mean_cosines':x['pooled_cross_domain_mean_cosines'],'probe_source':'data/auf_probe_summary.json'},indent=2)+'\n')
print('Built method diagram and final-AUF table')
