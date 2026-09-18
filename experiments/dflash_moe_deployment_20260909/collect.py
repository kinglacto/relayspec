"""Aggregate only complete, exact-output shared-serving results."""
from common import *
import numpy as np,csv

def read(bank,mode):
 rr=[];meta=[]
 for i in range(4):
  p=R/'measurements'/f'shared_{bank}_{mode}_full'/f'part{i}.json';x=json.loads(p.read_text());assert x['complete'];rr+=x['rows'];meta.append({k:v for k,v in x.items() if k!='rows'})
 assert len(rr)==128*len(domains(bank)) and len({(x['domain'],x['group_id']) for x in rr})==len(rr)
 return rr,meta

def metrics(rr,baseline,ar,selected):
 key=lambda x:(x['domain'],x['group_id']);nlookup={key(x):x for x in baseline};alookup={key(x):x for x in ar};slookup={key(x):x for x in selected}
 assert all(x['output_ids']==alookup[key(x)]['output_ids'] and x['finish_reason']==alookup[key(x)]['finish_reason'] for x in rr)
 t=sum(x['seconds'] for x in rr);N=sum(len(x['output_ids']) for x in rr);A=sum(x['accepted_draft_tokens'] for x in rr);P=sum(x['proposed_draft_tokens'] for x in rr);V=sum(x['verification_iterations'] for x in rr);C=np.sum([x['accepted_by_position'] for x in rr],axis=0);assert C.sum()==A
 # Equal-domain paired-index resampling, preserving each full traffic cycle.
 times={};nt={};st={}
 ids={d:[x['group_id'] for x in rr if x['domain']==d] for d in sorted(set(x['domain'] for x in rr))}
 lookup={key(x):x for x in rr}
 for i in range(128):
  times[i]=sum(lookup[d,ids[d][i]]['seconds'] for d in ids);nt[i]=sum(nlookup[d,ids[d][i]]['seconds'] for d in ids);st[i]=sum(slookup[d,ids[d][i]]['seconds'] for d in ids)
 tv=np.array(list(times.values()));nv=np.array(list(nt.values()));sv=np.array(list(st.values()));ix=np.random.default_rng(20260909).integers(0,128,(10000,128));route=np.array([x['route_wall_seconds'] for x in rr])
 return {'count':len(rr),'exact':len(rr),'seconds':t,'tokens':N,'tokens_per_second':N/t,'speedup_native':nv.sum()/t,'speedup_select':sv.sum()/t,'speedup_ar_inherited':sum(alookup[key(x)]['seconds'] for x in rr)/t,'speedup_native_ci95':np.quantile(nv[ix].sum(1)/tv[ix].sum(1),[.025,.975]).tolist(),'speedup_select_ci95':np.quantile(sv[ix].sum(1)/tv[ix].sum(1),[.025,.975]).tolist(),'accepted':A,'proposed':P,'iterations':V,'tau':1+A/V,'draft_only_tau':A/V,'acceptance_rate':A/P,'accepted_by_position':C.tolist(),'survival':(C/V).tolist(),'caps':sum(x['finish_reason']=='length' for x in rr),'route_seconds':route.sum(),'route_mean_ms':route.mean()*1000,'route_p95_ms':float(np.quantile(route,.95)*1000),'route_fraction':route.sum()/t,'cold_seconds':sum(x.get('cold_seconds') or 0 for x in rr),'max_observed_allocated_bytes':max(y['allocated'] for x in rr for y in x['device'])}

def main():
 refs=json.loads((R/'setup/references.json').read_text());results={};csvrows=[];survival=[]
 for bank in ['pair','triple']:
  raw={};metadata={}
  for mode in ['native','select','router','scratch']:raw[mode],metadata[mode]=read(bank,mode)
  ar=[dict(x,domain=d) for d,name in enumerate(domains(bank)) for x in refs[name]['ar']]
  for mode,rr in raw.items():
   groups={'traffic':rr,**{name:[x for x in rr if x['domain']==d] for d,name in enumerate(domains(bank))}}
   result={'metadata':metadata[mode],'metrics':{}}
   if mode in ['router','scratch']:
    result['training']=json.loads((R/'modules'/bank/mode/'summary.json').read_text());result['routing']=json.loads((R/'modules'/bank/mode/'routing.json').read_text())
   for name,rs in groups.items():
    m=metrics(rs,raw['native'],ar,raw['select']);result['metrics'][name]=m
    csvrows.append({'bank':bank,'mode':mode,'domain':name,**{k:v for k,v in m.items() if not isinstance(v,list)}})
    for k,v in enumerate(m['survival'],1):survival.append({'bank':bank,'mode':mode,'domain':name,'position':k,'survival':v})
   results[bank+'/'+mode]=result
 b=json.loads((BASE/'turing_budget.json').read_text());jobs=json.loads((R/'setup/jobs.json').read_text());ids={x['slurm_job_id'] for x in jobs};usage=[x for x in b['usage_records'] if x['slurm_job_id'] in ids];assert len(usage)==len(ids) and all(x['status']=='COMPLETED' for x in usage)
 costs={'actual_gpu_hours':sum(x['elapsed_seconds']*x['gpu_count']/3600 for x in usage),'charged_gpu_hours':sum(x['charged_gpu_hours'] for x in usage),'jobs':usage,'inherited_expert_fit_gpu_hours':{'math':.09988821773091332,'kicad':.35384270347344376,'rust':.1274941781005408}}
 put(R/'results/summary.json',{'results':results,'costs':costs,'storage_note':'Module-reachable CUDA storage may include attention KV tensors; not a weights-only footprint or a model-memory savings measurement.','ar_timing_note':'Inherited single-target timing only; not a fresh shared-engine AR deployment speedup. Main comparisons use matched fresh native/select controls.'})
 for name,rows in [('metrics.csv',csvrows),('acceptance_survival.csv',survival)]:
  with (R/'results'/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({k:v['metrics']['traffic'] for k,v in results.items()},indent=2))
if __name__=='__main__':main()
