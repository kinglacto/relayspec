from pathlib import Path
import subprocess,shlex,json,hashlib,time,os
SRC=Path('/scratch/node09/yashas.kotre/spec_decode');DST='/tmp/yashas.kotre/spec_decode';BASE=Path('/home/yashas.kotre/spec_decode/tf_rerun_stage_20260912');BASE.mkdir(exist_ok=True)
def resolve(p):
 for _ in range(10):
  for i in range(1,len(p.parts)+1):
   x=Path(*p.parts[:i])
   if x.is_symlink():
    t=x.readlink();t=t if t.is_absolute() else x.parent/t;p=Path(str(t).replace(DST,str(SRC),1)).joinpath(*p.parts[i:]);break
  else:return p
 raise RuntimeError(str(p))
rels=[]
for rel in ['model_staging/dflash_qwen3_4b/target','model_staging/dflash_qwen3_4b/draft','model_staging/qwen3_4b_math_lora_20260906/math_grpo','experiments/dflash_kicad_mechanism_20260908/adapter','experiments/dflash_nanocoder_20260909/adapter','experiments/dflash_transformers_20260912/assets']:
 root=resolve(SRC/rel)
 for x in root.rglob('*'):
  if x.is_file() and not any(z in x.parts for z in ['.git','__pycache__']):rels.append((str(Path(rel)/x.relative_to(root)),resolve(x)))
for d in ['math','kicad','nanocoder']:
 for s in ['train','eval','gate_ids']:
  rel=f'experiments/dflash_auf32_20260912/setup/{d}_{s}.json';rels.append((rel,resolve(SRC/rel)))
records=[];t=time.monotonic()
for rel,src in rels:
 h=hashlib.sha256()
 with src.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 digest=h.hexdigest();size=src.stat().st_size;target=DST+'/'+rel
 script="""from pathlib import Path
import hashlib
p=Path(PATH);h=hashlib.sha256()
try:
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 print(h.hexdigest())
except OSError:print('MISSING')
""".replace('PATH',repr(target))
 old=subprocess.check_output(['ssh','node08','python3 -c '+shlex.quote(script)],text=True).strip()
 state='reused'
 if old!=digest:
  script="""from pathlib import Path
import hashlib,sys,os
p=Path(PATH);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.transfer');h=hashlib.sha256()
with tmp.open('wb') as f:
 while True:
  b=sys.stdin.buffer.read(8<<20)
  if not b:break
  f.write(b);h.update(b)
 f.flush();os.fsync(f.fileno())
assert h.hexdigest()==DIGEST
h=hashlib.sha256()
with tmp.open('rb') as f:
 for b in iter(lambda:f.read(8<<20),b''):h.update(b)
assert h.hexdigest()==DIGEST
tmp.replace(p)
""".replace('PATH',repr(target)).replace('DIGEST',repr(digest))
  with src.open('rb') as f:subprocess.run(['ssh','node08','python3 -c '+shlex.quote(script)],stdin=f,check=True)
  state='copied_verified'
 records.append(dict(path=rel,bytes=size,sha256=digest,state=state));(BASE/'transfer_status.json').write_text(json.dumps(dict(complete=False,seconds=time.monotonic()-t,files=records),indent=2))
 if state!='reused':print(state,rel,size,flush=True)
(BASE/'transfer_status.json').write_text(json.dumps(dict(complete=True,seconds=time.monotonic()-t,files=records),indent=2));print('COMPLETE',flush=True)
