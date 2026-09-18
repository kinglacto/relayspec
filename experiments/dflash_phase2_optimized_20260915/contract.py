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
def checkpoint(pair):return OLD/'runs/T1_mse25_n16384_e3_lr0.001' if pair=='T1' else ROOT/'experiments/dflash_phase2_remaining_20260915/artifacts'/pair/'fit'
def matrix():return [dict(pair=p,task=t,method=m,clients=n) for p in ('T1','T2','T3','T4') for t in TASKS for m in methods(p) for n in clients(p)]
PROFILE=dict(compilation_mode=3,batch_invariant=False,async_scheduling='auto',max_num_batched_tokens=32768,max_num_seqs=32,gpu_memory_utilization=.8,target_dtype='bfloat16',prefix_cache=True,t4_runner='V2_bridge',other_runner='V1')
def sources():
 files=list(HERE.glob('*.py'))+list((HERE/'bootstrap').glob('*.py'))+list((HERE/'inference/t4_bootstrap').glob('*.py'))+[OLD/'vllm_runtime.py',OLD/'counters.py']
 files+=list((UP/'experiments/handoff_transfer/cross').glob('*.py'))
 return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
def fingerprint(pair):return digest(dict(config=config(pair),profile=PROFILE,sources=sources(),checkpoint=sha(checkpoint(pair)/'export/overrides.safetensors')))
def gate(pair,stage):
 d=read(run(pair)/'validation/release.json')
 assert d['passed'] and d['manual_audit'] and d['fingerprint']==fingerprint(pair),'Manual optimized gate not released'
def record(pair,stage,passed,**kw):
 if stage in ('serving','standalone'):kw['checkpoint_sha']=sha(checkpoint(pair)/'export/overrides.safetensors')
 put(run(pair)/'validation'/f'{stage}_checks.json',dict(passed=passed,fingerprint=fingerprint(pair),**kw))
if __name__=='__main__':
 cells=matrix();assert len(cells)==80
 put(HERE/'manifest.json',dict(recipe=RECIPE,serving=cells,requests=128*len(cells),status='prepared_not_launched'))
 print('80 serving cells; 10,240 requests; no jobs submitted')
