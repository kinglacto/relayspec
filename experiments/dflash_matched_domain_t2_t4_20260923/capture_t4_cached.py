#!/usr/bin/env python3
"""Run unchanged feature capture while reading audited exact alignment cache."""
import argparse,json,sys
from t4_alignment_cache import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['codealpaca','chat']);a=p.parse_args()
 release=json.loads((HERE/f'validation/T4_{a.domain}_alignment_full_release.json').read_text());pin=digest(descriptor(a.domain))
 assert release['passed'] and release['manual_audit'] and release['pin']==pin and release['records']==16384
 sys.path.insert(0,str(ROOT/'experiments/dflash_phase2_20260913/t4/upstream'))
 from experiments.handoff_transfer.cross import alignment
 def cached(ids,prompt_length,source_tokenizer,target_tokenizer,block_size=16,candidate_positions=None):
  assert prompt_length==1 and list(candidate_positions)==list(range(1,len(ids)-1));return read_cache(a.domain,ids,pin)
 alignment.aligned_blocks=cached
 import run_pair_collection as collection
 quarantine=[]
 if a.domain=='chat':
  repair=json.loads((HERE/'validation/T4_chat_repair_release.json').read_text())
  assert repair['passed'] and repair['manual_audit'] and repair['unresolved_disagreements']==0
  quarantine=repair['quarantined_ids'];assert len(quarantine)==1
  original_prepare=collection.prepare
  def repaired_prepare(pair,domain,preflight):
   case,tokenizer,prepared,contract,key,output=original_prepare(pair,domain,preflight)
   kept=[row for row in prepared if row['id'] not in set(quarantine)]
   assert len(prepared)==16384 and len(kept)==16383
   return case,tokenizer,kept,contract,key,output
  collection.prepare=repaired_prepare
 collection.run_capture('T4',a.domain,False)
 if quarantine:
  output=folder(a.domain)/'capture_summary.json';summary=json.loads(output.read_text())
  assert summary['complete'] and summary['records']==16383 and not summary['skipped']
  summary['skipped']=[dict(id=quarantine[0],reason='Audited quarantine: two-token target response has no cross-tokenizer-aligned response endpoint')]
  summary['repair_release']=str(HERE/'validation/T4_chat_repair_release.json')
  output.write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
