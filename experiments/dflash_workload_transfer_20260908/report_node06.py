from common import *
from run_node06 import CONDITIONS,ref_rows
from format_metrics import measure,check
check()
def main():
 results={}
 for w,t,variants in CONDITIONS:
  refs=ref_rows(w,t);ar=sum(x['seconds'] for x in refs.values());orig=json.loads((R/f'measurements/node06full_{w}_{t}_original/native.json').read_text())['rows'];t0=sum(x['seconds'] for x in orig);out={}
  for v in variants:
   side='native' if v=='original' else 'mapped';rows=json.loads((R/f'measurements/node06full_{w}_{t}_{v}/{side}.json').read_text())['rows'];seconds=sum(x['seconds'] for x in rows);steps=sum(x['verification_iterations'] for x in rows);counts=[sum(x['accepted_by_position'][k] for x in rows) for k in range(15)];accepted=sum(x['accepted_draft_tokens'] for x in rows)
   assert sum(counts)==accepted and all(a>=b for a,b in zip(counts,counts[1:]))
   out[v]={'seconds':seconds,'acceptance':1+accepted/steps,'speedup_original':t0/seconds,'speedup_AR':ar/seconds,'verification_iterations':steps,'accepted_by_position':counts,'survival_probabilities':[x/steps for x in counts],'tokens':sum(len(x['output_ids']) for x in rows)}
  results[w+'_'+t]=out
 formats={};data={x['group_id']:x for x in json.loads((R/'setup/subtitle/eval.json').read_text())}
 for t in ['base','subtitle']:
  rr=ref_rows('subtitle',t);details={k:measure(data[k]['messages'][1]['content'],x['text']) for k,x in rr.items()};formats[t]={'format_pass':sum(x['format_pass'] for x in details.values()),'count':128,'details':details}
 put(R/'results/transfer.json',{'results':results,'subtitle_format_only':formats,'limitations':['Format is not translation fidelity','Independent8line OPUS batches differ from author scenes','Training counts differ1536subtitle/4096math; one seed','All AR and native draft timing controls measured on node06']})
 print(json.dumps({k:{v:{m:x[m] for m in ['acceptance','speedup_original']} for v,x in y.items()} for k,y in results.items()},indent=2))
if __name__=='__main__':main()
