"""Copy only pinned 8B model/tokenizer assets; verify each destination by SHA256."""
from pathlib import Path
import hashlib,json,os,time
src=Path('/scratch/node12/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b')
root=Path(os.environ.get('SD_STAGE_ROOT','/tmp/yashas.kotre/spec_decode'))
dst=root/'model_staging/dflash_qwen3_8b'
record=root/'experiments/dflash_ready_20260913/setup/stage_8b.json'
record.parent.mkdir(parents=True,exist_ok=True)
state=json.loads(record.read_text()) if record.exists() else {'files':{},'complete':False}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
for folder in ['target','draft']:
 for p in sorted((src/folder).iterdir()):
  if not p.is_file() or p.suffix not in ['.json','.safetensors','.txt','.model','.jinja']:continue
  rel=str(p.relative_to(src));q=dst/rel;q.parent.mkdir(parents=True,exist_ok=True)
  old=state['files'].get(rel)
  if old and q.exists() and digest(q)==old['sha256']:continue
  start=time.perf_counter();tmp=q.with_suffix(q.suffix+'.partial');h=hashlib.sha256()
  with p.open('rb') as a,tmp.open('wb') as b:
   for chunk in iter(lambda:a.read(8<<20),b''):h.update(chunk);b.write(chunk)
   b.flush();os.fsync(b.fileno())
  assert digest(tmp)==h.hexdigest(),rel
  tmp.replace(q);state['files'][rel]={'sha256':h.hexdigest(),'bytes':q.stat().st_size,'seconds':time.perf_counter()-start,'source':str(p)}
  record.write_text(json.dumps(state,indent=2));print('VERIFIED',rel,q.stat().st_size,flush=True)
assert any(k.startswith('target/') and k.endswith('.safetensors') for k in state['files'])
assert 'draft/model.safetensors' in state['files']
state['complete']=True;record.write_text(json.dumps(state,indent=2))
