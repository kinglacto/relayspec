"""CPU inventory and provenance checks. A readiness report never grants GPU release."""
import argparse
from common import *
def inspect(c):
 missing=[];warnings=[]
 for key in ['source_model','target_model','source_draft','native_draft','source_revision','target_revision','source_draft_revision','native_draft_revision','source_layers','target_layers','native_layers','mask_token_id','cohort_manifest','warmup','generation_provenance','execution_node']:
  if c.get(key) is None:missing.append(key)
 for key in ['source_model','target_model','source_draft','native_draft','cohort_manifest','warmup']:
  if c.get(key) and not path(c[key]).exists():missing.append(key+': path absent')
 for task,v in c['eval'].items():
  if not v or not path(v).exists():missing.append('eval:'+task)
 if c.get('tokenizer_contract')!='identical_ids':missing.append('tokenizer ID/bridge validation')
 pins=c.get('required_pin_files',{})
 if not pins:missing.append('required_pin_files: source/model hashes not recorded')
 for file,digest_value in pins.items():
  if not path(file).exists() or sha(path(file))!=digest_value:missing.append('pin mismatch:'+file)
 if c.get('cohort_manifest') and path(c['cohort_manifest']).exists():
  m=read(path(c['cohort_manifest']));rows=m.get('rows',[])
  if len(rows)<c['max_examples']:missing.append(f'cohort {len(rows)}/{c["max_examples"]} unique rows')
  if len({r['id'] for r in rows})!=len(rows) or len({r['token_hash'] for r in rows})!=len(rows):missing.append('duplicate cohort IDs or token sequences')
  if m.get('target_revision')!=c['target_revision']:missing.append('cohort target revision mismatch')
  train_ids={r['id'] for r in rows}
  for task,file in c['eval'].items():
   if file and path(file).exists():
    ev=read(path(file));ids={r['id'] for r in ev}
    if len(ev)!=128 or len(ids)!=128 or train_ids&ids:missing.append('eval size/overlap:'+task)
 if c.get('native_draft') is None:warnings.append('Body-only comparator requires compatible native draft; do not add a mapper')
 if c['pair']=='T4':warnings.append('Cross-tokenizer implementation intentionally blocked; co-author bridge import still required')
 return {'pair':c['pair'],'assets_ready':not missing,'missing':missing,'warnings':warnings,'contract_sha256':revision(c),'gpu_validation':'not established by CPU inventory','code_sha256':code_hashes()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--config');a=p.parse_args()
 files=[Path(a.config)] if a.config else sorted((R/'configs').glob('T*.json'))
 for f in files:
  c=config(f);x=inspect(c);put(R/'setup'/f'{c["pair"]}_readiness.json',x);print(c['pair'],':',', '.join(x['missing']) or 'assets located; GPU gate required')
if __name__=='__main__':main()
