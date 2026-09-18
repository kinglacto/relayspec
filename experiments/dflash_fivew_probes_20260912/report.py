"""Paired prompt latency/acceptance report. Manifest names all raw files explicitly."""
import argparse,json,numpy as np
from pathlib import Path
from probes import put
p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args()
m=json.loads(Path(a.manifest).read_text())
def read(paths):
 out={}
 for path in paths:
  data=json.loads(Path(path).read_text());assert data['complete']
  for r in data['rows']:assert r['group_id'] not in out;out[r['group_id']]=r
 assert len(out)==128;return out
native=read(m['native']);full=read(m['full']);keys=sorted(native)
assert set(keys)==set(full)
def times(rows):return np.array([rows[k]['seconds'] for k in keys])
t0=times(native);tf=times(full);result=[];rng=np.random.default_rng(42);idx=rng.integers(0,128,(2000,128))
for v in m['variants']:
 rows=read(v['files']);assert set(rows)==set(keys)
 exact=sum((rows[k]['output_ids'],rows[k]['finish_reason'])==(native[k]['output_ids'],native[k]['finish_reason'])==(full[k]['output_ids'],full[k]['finish_reason']) for k in keys)
 tv=times(rows);den=t0.sum()-tf.sum();r=None if den<=0 else float((t0.sum()-tv.sum())/den)
 bd=(t0[idx]-tf[idx]).sum(1);br=(t0[idx]-tv[idx]).sum(1)/np.where(bd>0,bd,np.nan)
 iterations=sum(x['verification_iterations'] for x in rows.values())
 provenance=json.loads(Path(v['provenance']).read_text())
 result.append({'name':v['name'],'seconds':float(tv.sum()),'speedup_vs_native':float(t0.sum()/tv.sum()),
 'speedup_percent':float((t0.sum()/tv.sum()-1)*100),'retained_latency_reduction':r if exact==128 else None,'observed_workload_latency_retention':r,'tokens_per_second':sum(len(x['output_ids']) for x in rows.values())/float(tv.sum()),'throughput_vs_native':(sum(len(x['output_ids']) for x in rows.values())/float(tv.sum()))/(sum(len(x['output_ids']) for x in native.values())/float(t0.sum())),
 'retention_ci95':np.nanquantile(br,[.025,.975]).tolist() if np.isfinite(br).any() else None,
 'tau_including_bonus':1+sum(x['accepted_draft_tokens'] for x in rows.values())/iterations,
 'accepted_proposed_fraction':sum(x['accepted_draft_tokens'] for x in rows.values())/sum(x['proposed_draft_tokens'] for x in rows.values()),
 'exact_agreement':f'{exact}/128','latency_caveat':'Only identical outputs support the fixed-output 98% latency-reduction criterion; otherwise report throughput and observed workload latency separately.','training_seconds':provenance['training_seconds'],'mapper_parameters':provenance['mapper_parameters'],
 'preparation_seconds':provenance['preparation_seconds'],'provenance':provenance})
put(a.output,{'controls':'Fresh matching optimized controls required;  matched prompt bootstrap does not capture run-to-run timing noise','results':result})
