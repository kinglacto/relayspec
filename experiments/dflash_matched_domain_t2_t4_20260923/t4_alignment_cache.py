"""Exact memoization of canonical T4 tokenizer alignment for this collection."""
from pathlib import Path
import gzip,hashlib,importlib.metadata,json,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def folder(domain):
 releases=list((HERE/'validation').glob(f'pair_collection_T4_{domain}_*_release.json'));assert len(releases)==1
 r=json.loads(releases[0].read_text());assert r['passed'] and r['manual_audit']
 return HERE/'pair_collection/T4'/domain/r['contract']
def descriptor(domain):
 cfg=json.loads((ROOT/'experiments/dflash_phase2_20260913/configs/T4.json').read_text());files={}
 for role in ['target_model','source_model']:
  base=ROOT/cfg[role]
  for pattern in ['*.json','*.model','*.txt','*.jinja']:
   for f in base.glob(pattern):
    if f.is_file():files[str(f.relative_to(ROOT))]=file_sha(f)
 return dict(domain=domain,collection_contract=folder(domain).name,tokenizer_files=files,
  alignment_sha=file_sha(ROOT/'experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py'),
  versions={k:importlib.metadata.version(k) for k in ['transformers','tokenizers']},prompt_length=1,block_size=16,
  candidate_positions='range(1,len(target_ids)-1)')
def cache_dir(domain):return folder(domain)/'alignment_cache'
def path_for(domain,ids,pin):return cache_dir(domain)/(digest(dict(ids=ids,pin=pin))+'.json.gz')
def read_cache(domain,ids,pin):
 f=path_for(domain,ids,pin)
 with gzip.open(f,'rt') as stream:d=json.load(stream)
 assert d['pin']==pin and d['ids_sha']==digest(ids) and d['alignment_sha']==digest(d['alignment'])
 return d['alignment']
def write_cache(domain,ids,pin,alignment):
 cache_dir(domain).mkdir(parents=True,exist_ok=True);f=path_for(domain,ids,pin)
 payload=dict(pin=pin,ids_sha=digest(ids),alignment_sha=digest(alignment),alignment=alignment)
 tmp=f.with_name(f.name+'.'+str(os.getpid())+'.tmp')
 with gzip.open(tmp,'wt') as stream:json.dump(payload,stream,separators=(',',':'))
 os.replace(tmp,f);assert read_cache(domain,ids,pin)==alignment;return f
