"""Audit every arm/request; no parser or answer-accuracy substitution for token checks."""
from contract import *
import argparse,statistics as st

def audit(pair,small):
 folder=run(pair)/('preflight_serving' if small else 'serving');issues=[];rows=[]
 for t in TASKS:
  for n in clients(pair):
   files={m:folder/f'{m}_{t}_c{n}.json' for m in methods(pair)}
   if not all(p.exists() for p in files.values()):issues.append(dict(task=t,clients=n,missing=[m for m,p in files.items() if not p.exists()]));continue
   ds={m:read(p) for m,p in files.items()};ref={r['id']:r for r in ds['ar']['rows']}
   for m,d in ds.items():
    rr=d['rows'];same=set(ref)=={r['id'] for r in rr} and len(rr)==len(ref)==(max(8,n) if small else 128)
    bad=[r['id'] for r in rr if r['id'] not in ref or any(r[k]!=ref[r['id']][k] for k in ['input_ids','cap','output_ids','finish_reason'])]
    environment=d['before'].get('versions')==ds['ar']['before'].get('versions') and [w['device'] for w in d['before']['workers']]==[w['device'] for w in ds['ar']['before']['workers']]
    export_ok=m!='mapped' or d['export_sha']==sha(run(pair)/'serving_export/provenance.json')
    valid=environment and export_ok and same and not bad and d['complete'] and d['timing_valid'] and d['fingerprint']==fingerprint(pair)
    # Repeat slots/request IDs across task/concurrency cells also expose state leakage.
    if not valid:issues.append(dict(task=t,clients=n,method=m,disagreements=bad,contract_valid=valid))
    tok=sum(len(r['output_ids']) for r in rr);sec=sum(r['seconds'] for r in rr);ct=d['counters']
    accepted=ct.get('num_accepted_tokens');steps=ct.get('num_drafts')
    rows.append(dict(task=t,clients=n,method=m,valid=valid,aggregate_tps=tok/d['elapsed_seconds'],mean_request_tps=st.mean(len(r['output_ids'])/r['seconds'] for r in rr),pooled_request_tps=tok/sec,latency_p50=st.median(r['seconds'] for r in rr),latency_p95=sorted(r['seconds'] for r in rr)[min(len(rr)-1,int(.95*len(rr)))],ttft_p50=st.median(r['ttft'] for r in rr),tpot_p50=st.median([r['tpot'] for r in rr if r['tpot'] is not None]) if any(r['tpot'] is not None for r in rr) else None,acceptance_proxy=1+accepted/steps if steps else None,counters=ct,exact=len(rr)-len(bad)))
 if small:record(pair,'serving',not issues,issues=issues,rows=rows)
 else:
  for r in rows:
   for baseline in ['ar','native']:
    ref=next((x for x in rows if x['task']==r['task'] and x['clients']==r['clients'] and x['method']==baseline and x['valid']),None)
    r['vs_'+baseline]=r['aggregate_tps']/ref['aggregate_tps'] if r['valid'] and ref else None
  put(run(pair)/'results.json',dict(complete=not issues,issues=issues,rows=rows))
 print(pair,'passed' if not issues else 'INCOMPLETE / DISAGREEMENTS',len(rows),'cells');return not issues
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();raise SystemExit(0 if audit(a.pair,a.preflight) else 1)
