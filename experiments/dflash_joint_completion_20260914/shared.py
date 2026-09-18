from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];P=ROOT/'experiments/dflash_phase2_20260913'
sys.path.insert(0,str(P))
from common import read,put,sha,path,config,revision
C=config(P/'configs/T1.json')
CELLS={'mse':'T1_mse50_n8192_e3_lr0.001','auf':'T1_sweep_auf_n8192_a32_e3','decay':'T1_sweep_decay7_n8192_a32_e3'}
def checkpoints():
 out={k:P/'runs'/v/'interface.pt' for k,v in CELLS.items()}
 for scope in ['seen','unseen']:
  for n in [4096,8192]:out[f'warm_{scope}_{n}']=ROOT/f'experiments/dflash_mse_auf_20260914/runs/{CELLS["mse"]}_auf_{scope}_n{n}/epoch3/interface.pt'
 return out

def gate(stage):
 x=read(HERE/'validation'/f'{stage}_release.json');assert x['passed'] and x['manual_audit']
 assert x['source_hashes']==source_hashes(),'Sources changed after gate'

def source_hashes():
 paths=list(HERE.glob('*.py'))+[P/'runtime.py',P/'assets.py',P/'interfaces.py',P/'serve_server.py',P/'vllm_runtime.py',ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py',ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py']
 return {str(p.relative_to(ROOT)):sha(p) for p in paths}
