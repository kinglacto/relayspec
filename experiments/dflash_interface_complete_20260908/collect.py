"""CPU aggregation; incomplete configurations stay explicitly partial."""
from pathlib import Path
import json,numpy as np,csv
R=Path(__file__).resolve().parent

def metric(rr,refs):
 baseline={x['group_id']:x for x in refs['native']};ar={x['group_id']:x for x in refs['ar']}
 assert len({x['group_id'] for x in rr})==len(rr)
 assert all(x['output_ids']==ar[x['group_id']]['output_ids'] and x['finish_reason']==ar[x['group_id']]['finish_reason'] for x in rr)
 t=sum(x['seconds'] for x in rr);n=sum(len(x['output_ids']) for x in rr);A=sum(x['accepted_draft_tokens'] for x in rr);P=sum(x['proposed_draft_tokens'] for x in rr);V=sum(x['verification_iterations'] for x in rr);C=np.sum([x['accepted_by_position'] for x in rr],axis=0);assert C.sum()==A
 times=np.array([x['seconds'] for x in rr]);bt=np.array([baseline[x['group_id']]['seconds'] for x in rr]);ix=np.random.default_rng(20260908).integers(0,len(rr),(10000,len(rr)))
 return {'count':len(rr),'seconds':t,'tokens':n,'tokens_per_second':n/t,'speedup_native':bt.sum()/t,'speedup_ar':sum(ar[x['group_id']]['seconds'] for x in rr)/t,'speedup_native_ci95':np.quantile(bt[ix].sum(1)/times[ix].sum(1),[.025,.975]).tolist(),'accepted':A,'proposed':P,'iterations':V,'acceptance_rate':A/P,'tau':1+A/V,'draft_only_tau':A/V,'survival':(C/V).tolist(),'accepted_by_position':C.tolist(),'caps':sum(x['finish_reason']=='length' for x in rr),'exact':len(rr),'max_observed_allocated_bytes':max(y['allocated'] for x in rr for y in x['device']),'cold_seconds':sum(x.get('cold_seconds') or 0 for x in rr)}

def main():
 refs=json.loads((R/'setup/references.json').read_text());graph=json.loads((R/'setup/graph.json').read_text());groups={}
 for node in graph:
  if 'full' not in node:continue
  x=node['full'];key=(x['domain'],x['label']);groups[key]=x
 result={}
 for (d,label),x in groups.items():
  folder=R/'measurements'/f"{d}_{x['tag']}_{x['variant']}";rows=[]
  for path in sorted(folder.glob('mapped_part*.json')):
   data=json.loads(path.read_text());assert data['complete'];rows+=data['rows']
  if not rows:continue
  result[d+'/'+label]=metric(rows,refs[d]);result[d+'/'+label]['complete']=len(rows)==128
 (R/'results/primary_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
 for k,v in result.items():print(k,v['count'],round(v['speedup_native'],4),round(v['tau'],4))
if __name__=='__main__':main()
