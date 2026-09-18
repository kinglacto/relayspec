"""Only initializer changes; delegate optimization/cache/export to existing loops."""
import sys,os,argparse,importlib.util,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'dflash_phase2_20260913';QUARTER=HERE.parent/'dflash_mse25_20260914'
sys.path.insert(0,str(OLD))
import torch,interfaces

def identity_maps(ds,dt,seed=42,device='cpu'):
 out=torch.eye(ds,dt,device=device,dtype=torch.float32).unsqueeze(0).repeat(5,1,1)
 assert out.shape==(5,ds,dt) and torch.count_nonzero(out).item()==5*min(ds,dt)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--loss',choices=['mse','auf','decay7'],required=True);p.add_argument('--examples',type=int,required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
 assert a.examples%8==0
 interfaces.initial_maps=identity_maps
 source=QUARTER/'train.py' if a.loss=='mse' else OLD/'t1_sweep/train.py'
 spec=importlib.util.spec_from_file_location('original_training_loop',source);train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)
 cell=f'T1_identity_{a.loss}_n{a.examples}_e3';lr=.001
 original_read=train.read
 def patched_read(path):
  d=original_read(path)
  if Path(path)==QUARTER/'manifest.json':
   d=copy.deepcopy(d);f=copy.deepcopy(next(x for x in d['fits'] if x['pair']=='T1' and x['recipe']['examples']==8192));f['id']=cell;f['recipe'].update(examples=a.examples,epochs=3,lr=lr,initialization='rectangular_identity');d['fits'].append(f)
  elif Path(path)==OLD/'setup/manifest.json':
   d=copy.deepcopy(d)
   for f in d['fits']:
    if f['id']==f'T1_fivew_{a.loss}_n4096_a32':f['recipe']['initialization']='rectangular_identity'
  return d
 train.read=patched_read
 if not a.preflight:
  gate=HERE/'validation'/f'{a.loss}_train_release.json';assert gate.exists() and original_read(gate)['passed'],'Identity training gate not released'
 sys.argv=[str(source),'--config',str(OLD/'configs/T1.json'),'--cell',cell,'--loss',a.loss,'--examples',str(a.examples),'--epochs','3','--lr',str(lr)]
 if a.loss=='mse':sys.argv+=['--segment','prompt_response']
 if a.preflight:sys.argv+=['--preflight']
 train.main()
 if int(os.environ.get('LOCAL_RANK',0))==0:
  out=OLD/('validation_fits' if a.preflight else 'runs')/cell
  initial=torch.load(out/'interface.pt',weights_only=True)['initial'];expected=identity_maps(initial.shape[1],initial.shape[2]);assert torch.equal(initial,expected)
  d=original_read(out/'summary.json');d['initialization']='rectangular_identity';d['initializer_source_sha']=train.sha(HERE/'train.py');train.put(out/'summary.json',d)
if __name__=='__main__':main()
