"""Standalone acceptance-survival and paired-latency figures."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
x=json.loads((R/'results/summary.json').read_text())['variants']
fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
for v,label in [('native','Original drafter'),('fusion_r56','Fusion rank 56'),('fusion_svd2','Compressed rank 2')]:
 ax[0].plot(range(1,16),x[v]['survival'],marker='.',label=label)
ax[0].set(xlabel='Draft position',ylabel='Accepted at position / verification iterations',ylim=(0,1),xticks=[1,4,8,12,15]);ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
def rows(v):return {r['group_id']:r for p in (R/'measurements'/('full_'+v)).glob('*_part*.json') for r in json.loads(p.read_text())['rows']}
a,b=rows('native'),rows('fusion_r56');ids=sorted(a);u=np.array([a[i]['seconds'] for i in ids]);v=np.array([b[i]['seconds'] for i in ids]);m=max(u.max(),v.max());ax[1].scatter(u,v,s=12,alpha=.65);ax[1].plot([0,m],[0,m],'k--',lw=.8);ax[1].set(xlabel='Original drafter request seconds',ylabel='Fusion-r56 request seconds');ax[1].grid(alpha=.2)
fig.savefig(R/'results/acceptance_latency.pdf');fig.savefig(R/'results/acceptance_latency.png',dpi=180);plt.close(fig)
