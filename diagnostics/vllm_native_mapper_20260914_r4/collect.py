import subprocess,json,fcntl,math
from pathlib import Path
r=Path(__file__).resolve().parent;root=r.parents[1];u=(root/'username').read_text().strip();remote='/scratch/node09/yashas.kotre/spec_decode/diagnostics/'+r.name
subprocess.run(['scp','-r',u+'@turing.iiit.ac.in:'+remote+'/measurements',str(r)+'/'],capture_output=True)
rows=[]
for d in ['math','kicad','nanocoder']:
 for profile in ['optimized','fixed_graph','invariant_compiled']:
  p=r/'measurements'/f'{d}_{profile}';data={s:json.loads((p/f'{s}.json').read_text()) for s in ['native','mapped'] if (p/f'{s}.json').exists()}
  if len(data)!=2:continue
  a={x['group_id']:x for x in data['native']['rows']};b={x['group_id']:x for x in data['mapped']['rows']};ids=sorted(a.keys()&b.keys());diffs=[]
  for k in ids:
   x=a[k]['output_ids'];y=b[k]['output_ids'];exact=x==y and a[k]['finish_reason']==b[k]['finish_reason']
   if not exact:
    first=next((i for i,(v,w) in enumerate(zip(x,y)) if v!=w),min(len(x),len(y)) if len(x)!=len(y) else None)
    diffs.append(dict(group_id=k,first_difference_zero_based=first,native_tokens=len(x),mapped_tokens=len(y),native_token=x[first] if first is not None and first<len(x) else None,mapped_token=y[first] if first is not None and first<len(y) else None))
  row=dict(domain=d,profile=profile,complete=all(v['complete'] for v in data.values()),prompts=len(ids),exact=len(ids)-len(diffs),differences=diffs)
  for side,values in [('native',a),('mapped',b)]:
   rr=[values[k] for k in ids];row[side+'_mean_tps']=sum(len(x['output_ids'])/x['seconds'] for x in rr)/len(rr);row[side+'_seconds']=sum(x['seconds'] for x in rr)
  rows.append(row)
for row in rows:
 baseline=next((x for x in rows if x['domain']==row['domain'] and x['profile']=='optimized'),None)
 if baseline:
  for side in ['native','mapped']:row[side+'_throughput_retention']=row[side+'_mean_tps']/baseline[side+'_mean_tps']
(r/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
