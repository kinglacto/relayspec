"""Normalize an explicitly mapped rollout schema and inventory only required assets.
Raw records are preserved; no inference, text retokenization, copying caches or downloads.
"""
import argparse,json
from common import *
def import_records(c,files,schema,out):
 rows=[];seen=set();target_revision=schema['target_revision']
 assert target_revision==c['target_revision'];assert schema['response_cap']==4096
 for file in files:
  source=path(file)
  with source.open() as f:
   for lineno,line in enumerate(f,1):
    raw=json.loads(line);ident=str(raw[schema['id_key']]);ids=raw[schema['full_ids_key']]
    prompt=raw[schema['prompt_length_key']] if schema.get('prompt_length_key') else len(raw[schema['prompt_ids_key']])
    assert isinstance(ids,list) and all(type(x)==int and x>=0 for x in ids)
    assert 0<prompt<len(ids) and len(ids)-prompt<=4096
    token_hash=digest(ids)
    if token_hash in seen:raise ValueError(f'Duplicate sequence at {file}:{lineno}; audit cohort explicitly')
    seen.add(token_hash);dest=out/'tokens'/(digest(ident)+'.json')
    if dest.exists():assert read(dest)['full_ids']==ids,'ID collision'
    put(dest,{'id':ident,'full_ids':ids,'prompt_length':prompt,'raw_file':str(source),'raw_line':lineno})
    rows.append({'id':ident,'token_hash':token_hash,'tokens_file':str(dest),'raw_file':str(source),'raw_line':lineno})
 assert len({r['id'] for r in rows})==len(rows)
 put(out/'cohort.json',{'target_revision':target_revision,'response_cap':4096,'rows':rows,'source_sha256':{str(path(f)):sha(path(f)) for f in files},'schema':schema,'selection':'preserve supplied audited file/row order; no hidden filtering'})
 return len(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--schema',required=True);p.add_argument('--files',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 c=config(a.config);n=import_records(c,a.files,read(a.schema),Path(a.output).resolve());print('Imported',n,'saved sequences; config remains unchanged for review')
if __name__=='__main__':main()
