from pathlib import Path
import sys,os,json,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[2];U=R/'upstream';H=U/'experiments/handoff_transfer'
sys.path[:0]=[str(U),str(H/'matrix'),str(H/'vendor/code')]
os.environ.update(AUF_DOMAIN='math',AUF_MODELS=str(ROOT/'model_staging/dflash_qwen3_4b'),SPECFORGE_ROOT=str(ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge'),MATRIX_NUM_ANCHORS='32')
def put(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
SOURCE=ROOT/'model_staging/dflash_qwen3_4b/target';TARGET=ROOT/'model_staging/phase2_llama/llama8-source';DRAFT=ROOT/'model_staging/dflash_qwen3_4b/draft'

class Alignment:
 def __init__(self):self.index=json.loads((R/'data/alignment.json').read_text());self.chunk=None;self.rows=None
 def __getitem__(self,i):
  x=self.index[i]
  if x['chunk']!=self.chunk:self.rows=json.loads((R/'data/chunks'/x['chunk']/'source-label-alignment.json').read_text());self.chunk=x['chunk']
  return self.rows[x['row_index']]


def mse_blocks(alignment, index):
 import torch
 blocks=alignment[index]['blocks']
 g=torch.Generator().manual_seed(42+index)
 return [blocks[j] for j in torch.randperm(len(blocks),generator=g)[:32].tolist()]
