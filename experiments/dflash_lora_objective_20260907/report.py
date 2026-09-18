"""Four-way comparison; reject missing prompts or any token disagreement."""
from common import *
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
def main():
 ref=json.loads((OLD/'measurements/full/ar.json').read_text())['rows'];ids=[x['group_id'] for x in ref];reference={x['group_id']:x['output_ids'] for x in ref}
 variants={}
 for kind,label in [('native','original'),('mapped','mse')]:
  paths=[OLD/f'measurements/acceptance128_20260907/{kind}_part{i}.json' for i in range(2)]
  variants[label]=paths
 for kind in ['mapper','lora']:variants['token_'+kind]=[R/f'measurements/full_{kind}/mapped_part{i}.json' for i in range(2)]
 result={}
 for label,paths in variants.items():
  parts=[json.loads(p.read_text()) for p in paths];assert all(p['complete'] and len(p['rows'])==64 for p in parts)
  rows=[r for p in parts for r in p['rows']];by={r['group_id']:r for r in rows}
  assert len(rows)==len(by)==128 and set(by)==set(ids)
  mismatches=[i for i in ids if by[i]['output_ids']!=reference[i]]
  sec=sum(r['seconds'] for r in rows);tokens=sum(len(r['output_ids']) for r in rows)
  result[label]={'prompts':128,'exact_vs_saved_ar':128-len(mismatches),'mismatches':mismatches,'seconds':sec,'tokens':tokens,'tokens_per_second':tokens/sec,'acceptance':aggregate(rows),'raw_sources':[{'path':str(p),'sha256':sha(p)} for p in paths]}
 put(R/'results/token_audit.json',result)
 assert all(x['exact_vs_saved_ar']==128 for x in result.values()),'Quarantine timing comparison: token mismatch'
 for label,x in result.items():x['speedup_vs_original']=result['original']['seconds']/x['seconds']
 training={k:json.loads((R/f'modules/full/{k}/summary.json').read_text()) for k in ['mapper','lora']}
 put(R/'results/final.json',{'variants':result,'training':training,'note':'Original and MSE controls reused from earlier acceptance run. No new AR timing. One measurement per prompt; not repeated-run/GPU-variance inference. All exact comparisons use the same saved adapted-target AR tokens.'})
 print(json.dumps({k:{a:v for a,v in x.items() if a!='raw_sources'} for k,x in result.items()},indent=2))
if __name__=='__main__':main()
