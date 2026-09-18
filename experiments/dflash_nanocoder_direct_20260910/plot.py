"""Standalone publication-exportable figure from the completed, audited table."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
s=json.loads((R/'results/summary.json').read_text())['conditions']
fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
arches=['linear56','full','mlp56'];colors=['#2866aa','#df8a25','#39845a'];offsets=[-.23,0,.23]
for loss,color,offset in zip(['ce','mse','ce_mse'],colors,offsets):
 vals=[s[a+'_'+loss]['speedup_vs_native'] for a in arches];cis=[s[a+'_'+loss]['ci95_vs_native'] for a in arches]
 x=np.arange(3)+offset
 ax.errorbar(x,vals,yerr=np.array([[v-ci[0] for v,ci in zip(vals,cis)],[ci[1]-v for v,ci in zip(vals,cis)]]),fmt='o',capsize=4,color=color,label={'ce':'Direct next-token CE','mse':'Final-hidden MSE','ce_mse':'CE + MSE'}[loss])
 for xx,v in zip(x,vals):ax.annotate(f'{v:.3f}×',(xx,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
ax.axhline(1,color='#666666',lw=1,label='Native DFlash')
ax.axhline(1.10,color='#aa4444',lw=1,ls='--',label='10% gain threshold')
ax.axhline(s['auf']['speedup_vs_native'],color='#777777',lw=1,ls=':',label='Prior AUF interface')
ax.set_xticks(range(3),['Linear residual\n0.86M trainable','Full fusion\n32.77M trainable','Nonlinear residual\n0.86M trainable']);ax.set_ylabel('Request-time speedup vs native DFlash');ax.set_title('NanoCoder: dense direct-objective training');ax.grid(axis='y',alpha=.16);ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,ncol=2,loc='best')
for ext in ['png','pdf']:fig.savefig(R/'results'/('direct_objectives.'+ext),dpi=180)
