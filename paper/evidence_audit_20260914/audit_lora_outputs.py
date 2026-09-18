"""Read-only full-output/cap audit of selected LoRA serving and EAGLE tables."""
from pathlib import Path
import json,hashlib,statistics,collections
R=Path(__file__).resolve().parents[2];O=Path(__file__).parent;out=[];events=[];source=[]
summary=json.loads((R/'experiments/dflash_portable_deployment_20260913/results/comparison.json').read_text())
keys=['size','device','policy','concurrency','capacity','cohort_sha256']
def key(x):return tuple(x[k] for k in keys)
for x in summary:
 p=R/x['file'];d=json.loads(p.read_text());rows=d['rows'];refs={}
 for method in ['ar','native']:
  found=[z for z in summary if key(z)==key(x) and z['method']==method]
  if found:refs[method]={r['group_id']:r for r in json.loads((R/found[0]['file']).read_text())['rows']}
 counts={};over=[]
 for r in rows:
  cap=8192 if x['size']=='qwen4b' and r['selected_domain']==1 else 2048
  if len(r['output_ids'])>cap:over.append(r['group_id'])
  for method,rr in refs.items():
   ref=rr[r['group_id']];assert ref['selected_domain']==r['selected_domain'];same=r['output_ids']==ref['output_ids'];counts[method]=counts.get(method,0)+int(same)
   if not same:
    a,b=r['output_ids'],ref['output_ids'];i=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
    events.append(dict(source=x['file'],id=r['group_id'],reference=method,first_mismatch=i,output_length=len(a),reference_length=len(b),token=a[i] if i<len(a) else None,reference_token=b[i] if i<len(b) else None))
 out.append(dict(family='serving',source=x['file'],size=x['size'],policy=x['policy'],clients=x['concurrency'],capacity=x['capacity'],method=x['method'],requests=len(rows),exact=counts,over_cap=over,aggregate_tps=sum(len(r['output_ids']) for r in rows)/d['elapsed_seconds']))
 source.append(dict(path=x['file'],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
for size,domains in [('qwen4b',['math','kicad','nanocoder']),('qwen8b',['math','codealpaca'])]:
 for domain in domains:
  paths=[R/f'experiments/dflash_ready_20260913/measurements/{size}_{domain}_{m}_full_part0.json' for m in ['eagle_ar','eagle3']]
  a,b=[json.loads(p.read_text()) for p in paths];ar={r['group_id']:r for r in a['rows']};rr=b['rows'];cap=8192 if domain=='kicad' else 2048
  exact=sum(r['output_ids']==ar[r['group_id']]['output_ids'] for r in rr);over=[r['group_id'] for r in rr if len(r['output_ids'])>cap]
  out.append(dict(family='eagle_standalone',size=size,domain=domain,requests=len(rr),exact_ar=exact,over_cap=over,pooled_tps=sum(len(r['output_ids']) for r in rr)/sum(r['seconds'] for r in rr),mean_tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rr)))
  source.extend(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths)
(O/'lora_output_audit.json').write_text(json.dumps(dict(rows=out,disagreements=events,sources=source,interpretation='Output disagreements are observations, not diagnosed defects or accuracy labels. Cap overshoots must remain explicit; do not certify losslessness.'),indent=2)+'\n')
for x in out:print({k:v if k!='over_cap' else len(v) for k,v in x.items() if k!='source'})
