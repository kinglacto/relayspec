from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
rows=json.loads((R/'results/summary.json').read_text());domains=[r['domain'] for r in rows]
fig,axes=plt.subplots(1,2,figsize=(11,3.8))
keys=['own','constant','parallel','perpendicular','undo_target_shift','negative'];data=np.array([[r['conditions'][k]['ce']-r['conditions']['native']['ce'] for k in keys] for r in rows]);im=axes[0].imshow(data,cmap='RdBu_r',vmin=-4.5,vmax=4.5)
axes[0].set(xticks=range(len(keys)),xticklabels=['Own','Mean','Parallel','Perp.','Undo shift','Reverse'],yticks=range(4),yticklabels=domains,title='Intervention CE change vs native (lower better)');axes[0].tick_params(axis='x',rotation=35)
for i in range(4):
 for j in range(len(keys)):axes[0].text(j,i,f'{data[i,j]:+.2f}',ha='center',va='center',fontsize=8)
data=np.array([[r['conditions']['own' if d==r['domain'] else 'cross_'+d]['ce']-r['conditions']['native']['ce'] for d in domains] for r in rows]);axes[1].imshow(data,cmap='RdBu_r',vmin=-1.3,vmax=1.3);axes[1].set(xticks=range(4),xticklabels=domains,yticks=range(4),yticklabels=domains,xlabel='Fusion expert',ylabel='Target workload',title='Cross-domain expert CE change')
for i in range(4):
 for j in range(4):axes[1].text(j,i,f'{data[i,j]:+.2f}',ha='center',va='center',fontsize=9)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(R/f'results/interventions.{ext}',dpi=180)
