#!/usr/bin/env python3
"""Audit exact cached alignment at preflight or full-coverage stage."""
import argparse,json,math,os,sys,time
from t4_alignment_cache import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['codealpaca','chat']);p.add_argument('--stage',required=True,choices=['preflight','full']);a=p.parse_args()
 pin=digest(descriptor(a.domain));files=sorted(folder(a.domain).glob('rollouts/*.json'));assert len(files)==16384
 missing=[]
 for f in files:
  r=json.loads(f.read_text())
  if not path_for(a.domain,r['full_ids'],pin).is_file():missing.append(r['id'])
 if a.stage=='preflight':
  reports=[]
  for f in (HERE/'validation').glob(f'T4_{a.domain}_alignment_*.json'):
   x=json.loads(f.read_text())
   if x.get('preflight') and x.get('pin')==pin:reports.append(x)
  assert len(reports)==1 and reports[0]['complete'] and reports[0]['snapshot_records']==4
  checked=reports[0]['rows'];assert all(math.isfinite(r.get('seconds',0)) for r in checked)
  result=dict(passed=True,stage='preflight',domain=a.domain,pin=pin,records=4,rows=checked,missing_preflight=0,manual_audit=False)
 else:
  if missing:raise RuntimeError(f'Missing {len(missing)} caches')
  # Recompute four length-stratified records and require exact equality.
  from transformers import AutoTokenizer
  sys.path.insert(0,str(ROOT/'experiments/dflash_phase2_20260913/t4/upstream'))
  from experiments.handoff_transfer.cross.alignment import aligned_blocks
  cfg=json.loads((ROOT/'experiments/dflash_phase2_20260913/configs/T4.json').read_text())
  source=AutoTokenizer.from_pretrained(ROOT/cfg['source_model'],local_files_only=True);target=AutoTokenizer.from_pretrained(ROOT/cfg['target_model'],local_files_only=True)
  ranked=sorted(files,key=lambda f:len(json.loads(f.read_text())['full_ids']));checks=[]
  for f in [ranked[i] for i in [0,5461,10922,16383]]:
   r=json.loads(f.read_text());ids=r['full_ids'];fresh=aligned_blocks(ids,1,source,target,candidate_positions=range(1,len(ids)-1));cached=read_cache(a.domain,ids,pin)
   assert fresh==cached;checks.append(dict(id=r['id'],tokens=len(ids),alignment_sha=digest(fresh)))
  result=dict(passed=True,stage='full',domain=a.domain,pin=pin,records=16384,missing=0,exact_recomputations=checks,manual_audit=False)
 out=HERE/'validation'/f'T4_{a.domain}_alignment_{a.stage}_audit.json';out.write_text(json.dumps(result,indent=2)+'\n');print(out)
if __name__=='__main__':main()
