"""Matched shared-engine AR/native denominators; full128 per active target LoRA."""
from collect import *
def rows(bank,mode):
 rr=[];meta=[]
 for i in range(4):
  p=R/'measurements'/f'shared_{bank}_{mode}_full'/f'part{i}.json';x=json.loads(p.read_text());assert x['complete'];rr+=x['rows'];meta.append({k:v for k,v in x.items() if k!='rows'})
 assert len(rr)==256 and len({(r['domain'],r['group_id']) for r in rr})==256
 return rr,meta

def main():
 banks=json.loads((R/'results/selection.json').read_text())['deployment_architectures'];base=banks[0];ar,ar_meta=rows(base,'ar');native,_=rows(base,'native');result={};raw={}
 ar_result={'metadata':ar_meta,'domains':{}}
 for d,name in enumerate(['math','kicad']):
  rr=[r for r in ar if r['domain']==d];elapsed=sum(r['seconds'] for r in rr);N=sum(len(r['output_ids']) for r in rr);ar_result['domains'][name]={'count':len(rr),'seconds':elapsed,'tokens':N,'tokens_per_second':N/elapsed,'caps':sum(r['finish_reason']=='length' for r in rr)}
 (R/'results/shared_ar_metrics.json').write_text(json.dumps(ar_result,indent=2)+'\n')
 for bank in banks:
  for mode in (['native','select','router','joint'] if bank==base else ['select','router','joint']):
   rr,meta=rows(bank,mode);key=bank+'/'+mode;raw[key]=rr;result[key]={'metadata':meta,'domains':{}}
   for d,name in enumerate(['math','kicad']):
    ours=[r for r in rr if r['domain']==d];gold={'ar':[r for r in ar if r['domain']==d],'native':[r for r in native if r['domain']==d]};m=metric(ours,gold);assert m['count']==128
    route=np.array([r['route_wall_seconds'] for r in ours]);m.update(route_seconds=float(route.sum()),route_mean_ms=float(route.mean()*1000),route_p95_ms=float(np.quantile(route,.95)*1000));result[key]['domains'][name]=m
   elapsed=sum(r['seconds'] for r in rr);N=sum(len(r['output_ids']) for r in rr);A=sum(r['accepted_draft_tokens'] for r in rr);V=sum(r['verification_iterations'] for r in rr);route=sum(r['route_wall_seconds'] for r in rr)
   # Resample paired math/KiCad request positions to preserve the 1:1 traffic mix.
   ids={d:[r['group_id'] for r in ar if r['domain']==d] for d in [0,1]};lookup={(r['domain'],r['group_id']):r for r in rr};nl={(r['domain'],r['group_id']):r for r in native};t=np.array([sum(lookup[d,ids[d][i]]['seconds'] for d in [0,1]) for i in range(128)]);nt=np.array([sum(nl[d,ids[d][i]]['seconds'] for d in [0,1]) for i in range(128)]);ix=np.random.default_rng(20260908).integers(0,128,(10000,128))
   result[key]['traffic']={'requests':256,'mix':'128 math + 128 KiCad, alternating, one outstanding request per engine','seconds':elapsed,'tokens':N,'tokens_per_second':N/elapsed,'speedup_native':sum(r['seconds'] for r in native)/elapsed,'speedup_ar':sum(r['seconds'] for r in ar)/elapsed,'speedup_native_ci95':np.quantile(nt[ix].sum(1)/t[ix].sum(1),[.025,.975]).tolist(),'tau':1+A/V,'route_seconds':route,'route_time_fraction':route/elapsed,'exact':256}
 (R/'results/shared_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v['traffic'] for k,v in result.items()},indent=2))
if __name__=='__main__':main()
