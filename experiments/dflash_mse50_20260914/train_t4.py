"""Source-token CE/AUF/decay via archived cross wrapper; isolated preflight steps."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913/t4'))
from paths import *
OLD=R;R=HERE/'t4'
import argparse,time,torch
p=argparse.ArgumentParser();p.add_argument('--loss',choices=['mse','auf','ce','decay'],required=True);p.add_argument('--full',action='store_true');a=p.parse_args()
assert a.loss=='mse'
if a.full:assert (HERE/'validation/T4_training_approved.json').exists()
run=R/('fits' if a.full else 'preflight_fits')/a.loss;run.mkdir(parents=True,exist_ok=True)
transfer=json.loads((OLD/'initializer/transfer.json').read_text());transfer.update(draft=str(DRAFT),base_export=str(OLD/'initializer/epoch-1/export'),map_checkpoint=str(OLD/'initializer/resume.pt'))
put(run/'transfer.json',transfer);os.environ.update(AUF_WORKDIR=str(run),MATRIX_OBJECTIVE='auf' if a.loss=='mse' else a.loss)
from model import build,export
from experiments.handoff_transfer.cross.online import cross_online_class
from experiments.handoff_transfer.cross.batch import collate
from experiments.auf_vllm.interfaces import LayerContextMapper
torch.manual_seed(42)
raw,cfg=build('five_maps');raw.__class__=cross_online_class(type(raw));raw.train()
# Canonical phase2 loss comparison: identical fresh rectangular maps, no MSE warm start.
g=torch.Generator(device='cuda').manual_seed(42)
for layer in raw.draft_model.fc.maps:
 torch.nn.init.xavier_uniform_(layer.weight,generator=g)
# Preserve the old unfitted export; only the new fit is written here.
put(run/'initialization.json',{'kind':'fresh_xavier_uniform','seed':42,'mse_warm_start':False})
cache=R/('cache' if a.full else 'preflight_cache');indices=json.loads((cache/'manifest.json').read_text())['indices'];rows=json.loads((OLD/'data/rollouts.json').read_text());alignment=Alignment()
params=[p for p in raw.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==52428800;
opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0);t0=time.time();losses=[];steps=512 if a.full else 1
from experiments.handoff_transfer.cross.order import epoch_order
if a.full:indices=[indices[i] for i in epoch_order(len(indices),0)]
for step in range(steps):
 torch.manual_seed(42000+step*100)
 batchidx=indices[step*8:step*8+8] if a.full else indices;opt.zero_grad(set_to_none=True)
 if a.loss=='mse':
  # Exact layer+context objective on response shared-boundary sample; no body backprop.
  loss=0
  from experiments.auf_vllm.interfaces import relative_error
  for i in batchidx:
   bs=json.loads((R/('alignment' if a.full else 'alignment_gate')/f'{i}.json').read_text())['pairs'];x=torch.load(OLD/'cache'/f'{i}_target.pt',weights_only=True,mmap=True)[[b['target_anchor'] for b in bs]].cuda();y=torch.load(cache/f'{i}_source.pt',weights_only=True);y=y.cuda();assert len(y)==len(bs)
   fc=raw.draft_model.fc
   z=torch.cat([torch.nn.functional.linear(v,w.weight) for v,w in zip(x.float().split(4096,-1),fc.maps)],-1)
   with torch.autocast('cuda',dtype=torch.bfloat16):mapped=raw.draft_model.hidden_norm(fc(x));reference=raw.draft_model.hidden_norm(torch.nn.functional.linear(y,fc.fusion))
   loss=loss+(relative_error(mapped,reference)+relative_error(z.reshape(-1,5,2560),y.reshape(-1,5,2560)).mean(-1)).mean()/len(batchidx)
 else:
  records=[{'target_ids':rows[i]['full_ids'],'features':torch.load(cache/f'{i}_target.pt',weights_only=True),'alignment':alignment[i]} for i in batchidx];batch=[x.cuda() for x in collate(records)]
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,metrics=raw(*batch)
 assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);
 import math
 rate=1e-4*min(1,(step+1)/max(1,.05*512))*.5*(1+math.cos(math.pi*max(0,(step+1-.05*512)/(.95*512))))
 for group in opt.param_groups:group['lr']=rate
 opt.step();losses.append(float(loss.detach()));print(a.loss,step,float(loss.detach()),flush=True)
torch.cuda.synchronize();fit_seconds=time.time()-t0
torch.save({'maps':raw.draft_model.fc.state_dict(),'optimizer':opt.state_dict(),'steps':steps,'seed':42},run/'checkpoint.pt')
export(raw,cfg,'five_maps',run/'export');put(run/'summary.json',{'loss':a.loss,'steps':steps,'examples':len(indices),'parameters':sum(x.numel() for x in params),'losses':losses,'seconds':fit_seconds,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'preflight':not a.full,'initialization':'fresh_xavier_seed42','label_units':'Qwen tokens','context_units':'Llama positions'})
