"""Descriptive all-cell frontiers; no claim of statistically distinct optima."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'experiments/dflash_scaling_decay_20260913/results';rows=[]
for loss,fam in [('AUF','dflash_scaling_transformers_20260912'),('Decaying CE','dflash_scaling_decay_20260913')]:
 for x in json.loads((ROOT/'experiments'/fam/'results/table.json').read_text()):
  rows.append(dict(x,loss=loss,arch='Five W' if x['architecture'] in ['maps','maps_full'] else 'Body r128'))
colors={('AUF','Five W'):'#146b8c',('AUF','Body r128'):'#f18f01',('Decaying CE','Five W'):'#8a4588',('Decaying CE','Body r128'):'#5c8f2b'}
analysis_path=out/'paired_analysis.json'
if analysis_path.exists():
 analysis=json.loads(analysis_path.read_text())['rows']
 for x in rows:
  y=next(y for y in analysis if y['domain']==x['domain'] and y['loss']==x['loss'] and y['examples']==x['examples'] and y['anchors']==x['anchors'] and (y['architecture'] in ['maps','maps_full'])==(x['arch']=='Five W'))
  x['summed_latency_reduction_pct']=y['summed_latency_reduction_pct']
frontiers=[]
for cost,label in [('training_seconds','Fit wall time (minutes)'),('training_gpu_hours','Fit GPU-hours')]:
 fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
 for ax,d,title in zip(axes,['math','kicad','nanocoder'],['GSM8K','KiCad','NanoCoder']):
  cohort=[x for x in rows if x['domain']==d]
  for key,color in colors.items():
   cells=[x for x in cohort if (x['loss'],x['arch'])==key]
   for j,x in enumerate(cells):
    val=x[cost]/60 if cost=='training_seconds' else x[cost]
    ax.scatter(val,x['speedup_pct_vs_native'],color=color,marker='o' if key[1]=='Five W' else '^',s=40,facecolors='none' if x['reused'] else color,label=' / '.join(key) if j==0 else None)
    ax.annotate(f"{x['examples']//1024}k/{x['anchors']}",(val,x['speedup_pct_vs_native']),xytext=(3,3),textcoords='offset points',fontsize=6,alpha=.8)
  pareto=[x for x in cohort if not any(y[cost]<=x[cost] and y['speedup_pct_vs_native']>=x['speedup_pct_vs_native'] and (y[cost]<x[cost] or y['speedup_pct_vs_native']>x['speedup_pct_vs_native']) for y in cohort)]
  pareto.sort(key=lambda x:x[cost]);ax.plot([x[cost]/60 if cost=='training_seconds' else x[cost] for x in pareto],[x['speedup_pct_vs_native'] for x in pareto],color='grey',linestyle=':',linewidth=1)
  frontiers.extend(dict(domain=d,cost=cost,loss=x['loss'],arch=x['arch'],examples=x['examples'],anchors=x['anchors']) for x in pareto)
  ax.axhline(0,color='black',linewidth=.5);ax.set(title=title,xlabel=label,ylabel='Mean-rollout TPS gain vs native (%)');ax.grid(alpha=.15);ax.legend(fontsize=7)
 fig.suptitle(f'Observed training/inference trade-offs ({len(rows)}/96 cells; annotations: examples/anchors)\nDotted frontier is descriptive; hollow markers reuse original fits. Feature preparation costs excluded.',fontsize=10)
 fig.savefig(out/f'combined_{cost}.pdf');fig.savefig(out/f'combined_{cost}.png',dpi=160);plt.close(fig)
(out/'observed_frontiers.json').write_text(json.dumps(frontiers,indent=2))

if analysis_path.exists():
 for cost,label in [('training_seconds','Fit / marginal preparation minutes'),('training_gpu_hours','Fit / marginal preparation GPU-hours')]:
  fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
  for ax,d,title in zip(axes,['math','kicad','nanocoder'],['GSM8K','KiCad','NanoCoder']):
   cohort=[x for x in rows if x['domain']==d]
   for key,color in colors.items():
    cells=[x for x in cohort if (x['loss'],x['arch'])==key]
    for j,x in enumerate(cells):
     val=x[cost]/60 if cost=='training_seconds' else x[cost]
     ax.scatter(val,x['summed_latency_reduction_pct'],color=color,marker='o' if key[1]=='Five W' else '^',facecolors='none' if x['reused'] else color,label=' / '.join(key) if j==0 else None)
     ax.annotate(f"{x['examples']//1024}k/{x['anchors']}",(val,x['summed_latency_reduction_pct']),xytext=(3,3),textcoords='offset points',fontsize=6)
   ax.set(title=title,xlabel=label,ylabel='Summed request latency reduction vs native (%)');ax.grid(alpha=.15);ax.legend(fontsize=7)
  fig.suptitle('Marginal preparation with reused caches: no incremental generation or feature extraction.\nHistorical cold-start cache construction is excluded, not assumed free.',fontsize=10)
  fig.savefig(out/f'latency_{cost}.pdf');fig.savefig(out/f'latency_{cost}.png',dpi=160);plt.close(fig)
