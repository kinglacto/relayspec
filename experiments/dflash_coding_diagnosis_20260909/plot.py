from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
rows=json.loads((R/'results/fixed_prefix_summary.json').read_text());fig,axs=plt.subplots(1,4,figsize=(13,3),sharey=True)
for ax,d in zip(axs,['math','kicad','rust','cs']):
 for gamma,label in [('0.0','Native'),('1.0','Fusion r56')]:
  r=next(x for x in rows if x['domain']==d and x['split']=='heldout' and x['gamma']==gamma)
  ax.plot(range(1,16),r['survival'],label=label)
 ax.set(title=d.upper(),xlabel='Proposal position',xticks=[1,4,8,12,15]);ax.grid(alpha=.2)
axs[0].set_ylabel('Fixed-prefix survival');axs[-1].legend();fig.suptitle('Identical held-out prefixes: 32 prompts/domain, up to8 anchors/prompt');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(R/f'results/fixed_prefix_survival.{ext}',dpi=180)
