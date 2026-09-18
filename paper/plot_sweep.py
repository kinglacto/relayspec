from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent
x=json.loads((P/'data/sweep/evidence.json').read_text())
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(10.5,3.1),sharey=True)
arch=['maps_full','fusion_delta','body_r128','joint','maps_r28','maps_r56','maps_r128'];labels=['Five W','Fusion ΔF','Body r128','Joint W','BA-28','BA-56','BA-128']
for ax,d,title in zip(axs,['math','kicad','nanocoder'],['GSM8K','KiCad','NanoCoder']):
 for j,l in enumerate(['AUF','Decay']):
  ys=[next(z['gain'] for z in x['ablation'] if z['domain']==d and z['arch']==a and z['loss']==l) for a in arch]
  ax.bar(np.arange(7)+(j-.5)*.37,ys,width=.37,label=l,color=['#2171b5','#f28e2b'][j])
 ax.set_xticks(range(7),labels,rotation=42,ha='right');ax.axhline(0,color='black',lw=.6);ax.set_title(title);ax.grid(axis='y',alpha=.18)
axs[0].set_ylabel('Mean TPS gain over native (%)');axs[-1].legend(frameon=False)
fig.tight_layout();fig.savefig(P/'figures/sweep_architecture.pdf');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(10.5,3.1))
for ax,d,title in zip(axs,['math','kicad','nanocoder'],['GSM8K','KiCad','NanoCoder']):
 for ar in ['maps','body']:
  for loss in ['AUF','decay']:
   ss=[z for z in x['scaling'] if z['domain']==d and (z['architecture'].startswith('maps') if ar=='maps' else z['architecture'].startswith('body')) and (z['loss'].lower().startswith('auf') if loss=='AUF' else not z['loss'].lower().startswith('auf'))]
   ax.scatter([z['training_seconds']/60 for z in ss],[z['speedup_pct_vs_native'] for z in ss],marker='o' if ar=='maps' else '^',facecolors='#2171b5' if loss=='AUF' else 'none',edgecolors='#2171b5' if loss=='AUF' else '#e07b18',s=32,label=f'{"W" if ar=="maps" else "Body"}/{loss}')
 ax.set_title(title);ax.set_xlabel('Fitting wall time (min; two GPUs)');ax.grid(alpha=.2)
axs[0].set_ylabel('Mean TPS gain over native (%)');axs[-1].legend(fontsize=7,frameon=False)
fig.tight_layout();fig.savefig(P/'figures/sweep_pareto.pdf')
