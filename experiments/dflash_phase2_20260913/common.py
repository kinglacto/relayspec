"""Paths, immutable contracts and explicit release gates. No remote side effects."""
from pathlib import Path
import hashlib,json,os
R=Path(__file__).resolve().parent
ROOT=R.parents[1]
def read(p):return json.loads(Path(p).read_text())
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def path(x):
 if not x:raise ValueError('Unresolved asset path; populate pair config after the cache audit')
 p=Path(x);return p if p.is_absolute() else ROOT/p
def config(p):
 c=read(p);assert c['pair'] in ['T1','T2','T3','T4'];return c
def revision(c):return digest(c)
def release(c,stage):
 receipt=R/'validation'/c['pair']/(stage+'.json')
 if not receipt.exists():raise RuntimeError(f'Missing audited release receipt: {receipt}')
 x=read(receipt)
 if not(x.get('passed') and x.get('manual_audit') and x.get('contract_sha256')==revision(c)):
  raise RuntimeError(f'Stale or unapproved {stage} validation receipt')
 if x.get('code_sha256')!=code_hashes():raise RuntimeError('Code changed after validation; repeat relevant preflight')
def code_hashes():
 files=list(R.glob('*.py'))+[R/'worker_bootstrap/sitecustomize.py',ROOT/'experiments/dflash_auf32_20260912/objectives.py',ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py',ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py',ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py']
 return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
def require_same_tokens(c):
 if c.get('tokenizer_contract')!='identical_ids':
  raise RuntimeError('Cross-tokenizer execution is blocked until the co-author bridge is imported and audited; no ID remapping fallback')
def upstream():
 import sys,types
 up=ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge'
 sys.path.insert(0,str(up))
 import specforge.modeling
 if 'specforge.modeling.draft' not in sys.modules:
  m=types.ModuleType('specforge.modeling.draft');m.__path__=[str(up/'specforge/modeling/draft')];sys.modules[m.__name__]=m
 from specforge.modeling.draft.dflash import DFlashDraftModel
 from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
 return DFlashDraftModel,OnlineDFlashModel
RECIPE={'examples':4096,'anchors':32,'epochs':1,'global_batch':8,'batch_per_gpu':2,'world_size':2,'accumulation':2,'lr':1e-4,'warmup_fraction':.05,'weight_decay':0.,'clip_norm':1.,'seed':42,'response_cap':4096,'block_size':16,'gamma':7.,'checkpoint':'final'}
