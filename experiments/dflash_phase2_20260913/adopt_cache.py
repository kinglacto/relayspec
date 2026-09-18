"""Adopt complete, audited Transformers tensors through an explicit field manifest.
No inferred layer names, sparse interpolation, or backend mixing. Sources are read-only.
"""
import argparse
import torch
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--manifest',required=True);a=p.parse_args();c=config(a.config);manifest=read(a.manifest)
 assert manifest['backend']=='transformers_sdpa' and manifest['target_revision']==c['target_revision'] and manifest['source_revision']==c['source_revision']
 assert manifest['target_layers']==c['target_layers'] and manifest['source_layers']==c['source_layers'] and manifest['native_layers']==c['native_layers']
 cohort={r['id']:r for r in read(path(c['cohort_manifest']))['rows']}
 for item in manifest['rows']:
  fields={};loaded={}
  for key,ref in item['fields'].items():
   file=path(ref['file'])
   if str(file) not in loaded:
    assert sha(file)==ref['sha256'];loaded[str(file)]=torch.load(file,weights_only=True,mmap=True)
   value=loaded[str(file)]
   for component in ref['path']:value=value[component]
   fields[key]=value
  row=cohort[item['id']];ids=fields['full_ids'];ids=ids.tolist() if isinstance(ids,torch.Tensor) else ids
  assert digest(ids)==row['token_hash'];fields['full_ids']=ids
  for key in ['target_context','native_context']:assert fields[key].ndim==2 and fields[key].shape[0]==len(ids),'Dense context required'
  assert len(fields['positions'])==len(fields['paired_target'])==len(fields['paired_source'])
  for key in ['target_context','native_context','paired_target','paired_source']:assert torch.isfinite(fields[key]).all()
  fields.update(id=item['id'],token_hash=row['token_hash'],contract_sha256=revision(c),backend='transformers_sdpa',adopted_provenance=item)
  dest=path(c['cache_root'])/(digest(item['id'])+'.pt');dest.parent.mkdir(exist_ok=True,parents=True)
  if dest.exists():
   existing=torch.load(dest,weights_only=True,mmap=True);assert existing['contract_sha256']==revision(c) and existing['token_hash']==row['token_hash'];continue
  tmp=dest.with_suffix('.tmp');torch.save(fields,tmp);tmp.replace(dest)
 print('Adopted',len(manifest['rows']),'explicitly mapped complete records; no source modification')
if __name__=='__main__':main()
