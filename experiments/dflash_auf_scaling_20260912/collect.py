"""Audit every completed cell and collect cost/latency Pareto data."""
from pathlib import Path
import json,csv
R=Path(__file__).resolve().parent
native={'math':156.01197854615748,'kicad':4020.7339797518216,'nanocoder':203.52489619376138}
rows=[]
for d in native:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())}
 for n in [4096,8192,12288,16384]:
  manifest=json.loads((R/'setup'/f'{d}_{n}.json').read_text())
  for a in [8,24,32,64,128]:
   if n != 4096 and a != 32: continue
   reused=(n,a)==(4096,32);base=R.parent/'dflash_auf32_20260912' if reused else R;tag=d+'_maps_full' if reused else f'{d}_n{n}_a{a}'
   parts=sorted((base/'measurements'/(tag+'_adapted')).glob('mapped_part*.json'));assert len(parts)==2,(d,n,a)
   ds=[json.loads(p.read_text()) for p in parts];assert all(x['complete'] for x in ds)
   rr=sum([x['rows'] for x in ds],[]);assert len(rr)==len({x['group_id'] for x in rr})==128
   assert all((x['output_ids'],x['finish_reason'])==(refs[x['group_id']]['output_ids'],refs[x['group_id']]['finish_reason']) for x in rr)
   tr=json.loads((base/'modules'/tag/'maps_full/summary.json').read_text());assert tr['optimizer_steps']==n//8 and tr['anchors_per_example']==a
   seconds=sum(x['seconds'] for x in rr);fit=tr['training_seconds']
   rows.append(dict(domain=d,presentations=n,unique_examples=manifest['unique_examples'],anchors=a,updates=n//8,training_seconds=fit,training_gpu_hours=tr['training_gpu_hours'],speedup_vs_native=native[d]/seconds,latency_reduction=1-seconds/native[d],seconds=seconds,acceptance=1+sum(x['accepted_draft_tokens'] for x in rr)/sum(x['verification_iterations'] for x in rr),params=tr['trainable_parameters'],exact=128,reused=reused,checkpoint=str(base/'modules'/tag/'maps_full/final.pt')))
for x in rows:
 x['pareto']=not any(y['domain']==x['domain'] and y['training_seconds']<=x['training_seconds'] and y['seconds']<=x['seconds'] and (y['training_seconds']<x['training_seconds'] or y['seconds']<x['seconds']) for y in rows)
out=R/'results';out.mkdir(exist_ok=True);(out/'summary.json').write_text(json.dumps(rows,indent=2))
with (out/'table.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
try:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for cost in ['training_seconds','training_gpu_hours']:
  fig,axes=plt.subplots(1,3,figsize=(15,4))
  for ax,d in zip(axes,native):
   rr=[x for x in rows if x['domain']==d]
   for a in [8,24,32,64,128]:
    cc=[x for x in rr if x['anchors']==a];ax.scatter([x[cost] for x in cc],[x['speedup_vs_native'] for x in cc],label=f'{a} anchors')
    for x in cc:ax.annotate(str(x['presentations']), (x[cost],x['speedup_vs_native']),fontsize=6)
   front=sorted([x for x in rr if x['pareto']],key=lambda x:x[cost]);ax.plot([x[cost] for x in front],[x['speedup_vs_native'] for x in front],color='black',alpha=.4)
   ax.set(title=d,xlabel=cost,ylabel='Speedup vs native');ax.legend(fontsize=7)
  fig.tight_layout();fig.savefig(out/f'pareto_{cost}.pdf');plt.close(fig)
except ImportError:
 (out/'plot_pending.txt').write_text('CSV complete; matplotlib unavailable. Plot locally.')
(out/'COMPLETE.json').write_text(json.dumps({'cells':24,'exact_requests':3072,'uncertainty':'Frontier is descriptive; repeated timing of close candidates remains required.','native_timings':'inherited'}))
