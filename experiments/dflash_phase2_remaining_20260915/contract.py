"""CPU-only manifest, provenance and stage gates for the approved campaign."""
from pathlib import Path
import hashlib,json,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'experiments/dflash_phase2_20260913'
UP=OLD/'t4/upstream'
sys.path.insert(0,str(OLD))
TASKS=('math','gsm','code','chat')
RECIPE=dict(examples=16384,coverage=.25,epochs=3,lr=.001,seed=42,global_batch=8,world_size=2,accumulation=2,warmup=.05,clip=1.,weight_decay=0.,response_cap=4096)
def read(p):return json.loads(Path(p).read_text())
def put(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def resolve(p):
 p=str(p)
 for prefix in ['/tmp/yashas.kotre/spec_decode/','/home/yashas.kotre/spec_decode/']:
  if p.startswith(prefix):return ROOT/p[len(prefix):]
 return Path(p) if Path(p).is_absolute() else ROOT/p
def config(pair):
 c=read(OLD/f'configs/{pair}.json');assert pair in ('T1','T2','T3','T4');return c
def methods(pair):return ('ar','mapped') if pair=='T3' else ('ar','native','mapped')
def clients(pair):return (1,8,16,32) if pair=='T1' else (16,)
def run(pair):return HERE/'artifacts'/pair
def checkpoint(pair):return OLD/'runs/T1_mse25_n16384_e3_lr0.001' if pair=='T1' else run(pair)/'fit'
def matrix():return [dict(pair=p,task=t,method=m,clients=n) for p in ('T1','T2','T3','T4') for t in TASKS for m in methods(p) for n in clients(p)]
def sources():
 files=list(HERE.glob('*.py'))+list((HERE/'bootstrap').glob('*.py'))+[OLD/f for f in ['interfaces.py','runtime.py','vllm_runtime.py','counters.py']]
 files+=list((UP/'experiments/handoff_transfer/cross').glob('*.py'))
 files+=[ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py',ROOT/'experiments/dflash_mse25_20260914/sampling.py',ROOT/'experiments/dflash_mse50_20260914/sampling.py']
 return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
def fingerprint(pair):return digest(dict(config=config(pair),recipe=RECIPE,sources=sources(),prompts_sha=sha(HERE/'prompts.json')))
def gate(pair,stage):
 deferred=run(pair)/'validation'/f'{stage}_deferred_by_user.json'
 if deferred.exists():
  approval=read(deferred)
  if approval.get('authorized') and approval.get('fingerprint')==fingerprint(pair) and approval.get('checkpoint_sha')==sha(checkpoint(pair)/'export/overrides.safetensors'):
   return  # Explicit user instruction defers validation; not a passed gate.
 d=read(run(pair)/'validation'/f'{stage}_release.json')
 if not (d.get('passed') and d.get('manual_audit') and d.get('fingerprint')==fingerprint(pair)):
  raise RuntimeError(f'{pair}/{stage}: run and manually audit the current small gate first')
 if stage in ('serving','standalone') and d.get('checkpoint_sha')!=sha(checkpoint(pair)/'export/overrides.safetensors'):
  raise RuntimeError('Checkpoint changed after the inference gate')
def record(pair,stage,passed,**kw):
 if stage in ('serving','standalone'):kw['checkpoint_sha']=sha(checkpoint(pair)/'export/overrides.safetensors')
 put(run(pair)/'validation'/f'{stage}_checks.json',dict(passed=passed,fingerprint=fingerprint(pair),**kw))
if __name__=='__main__':
 cells=matrix();assert len(cells)==80
 put(HERE/'manifest.json',dict(recipe=RECIPE,serving=cells,requests=128*len(cells),status='prepared_not_launched'))
 print('80 serving cells; 10,240 requests; no jobs submitted')
