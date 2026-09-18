"""Export fixed-prefix causal effects; intervals resample complete prefixes."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;s=json.loads((R/'results/summary.json').read_text())['domains']
keys=['fusion','fusion_mean','bias','combo','constant_reader','random_rowspace_reader','reader_residual','tangent_bias','radial_bias']
labels=['Fusion','Training mean','Learned bias','Bias + fusion','Learned reader','Random reader','Reader residual','Tangent bias','Radial bias']
fig,axes=plt.subplots(1,2,figsize=(11,5.2),sharey=True)
for ax,(domain,x) in zip(axes,s.items()):
 vals=[x['paired_prefix_comparisons'][k]['ce_reduction_vs_native'] for k in keys];limits=np.array([x['paired_prefix_comparisons'][k]['ce_reduction_ci95'] for k in keys]);y=np.arange(len(keys))
 ax.barh(y,vals,color=['#2563eb' if k in ['fusion','combo'] else '#64748b' for k in keys],alpha=.85)
 ax.errorbar(vals,y,xerr=np.maximum(0,np.array([vals-limits[:,0],limits[:,1]-vals])),fmt='none',ecolor='#111827',capsize=2,lw=1)
 ax.axvline(0,color='black',lw=.7);ax.set_yticks(y,labels);ax.set_title({'math':'Math','kicad':'KiCad'}[domain]);ax.set_xlabel('Token CE reduction versus native');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
axes[0].invert_yaxis();fig.suptitle('Causal interventions on fixed adapted-target prefixes');fig.tight_layout()
for ext in ['png','svg']:fig.savefig(R/'results'/('causal_effects.'+ext),dpi=180,bbox_inches='tight')
