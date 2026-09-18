"""Explicit warm-start, data-selection and checkpoint provenance contracts."""
from pathlib import Path
import sys
STUDY=Path(__file__).resolve().parent
sys.path.insert(0,str(STUDY.parent/'dflash_phase2_20260913'))
from common import R, read, put, sha, digest, revision, path, code_hashes

def study_hashes():
 return {p.name:sha(p) for p in sorted(STUDY.glob('*.py'))}

def selection(c,a):
 from data import cohort
 import re
 match=re.fullmatch(r'T1_mse(50|100)_n(4096|8192)_e3_lr0\.001',a.initialize_from)
 assert match, 'Only completed four epoch-3 MSE parents are allowed'
 parent_n=int(match[2]); rows=cohort(c,16384); parent=rows[:parent_n]
 if a.scope=='unseen': selected=rows[parent_n:parent_n+a.examples]
 elif a.examples<=parent_n:selected=rows[:a.examples]
 elif a.seen_policy=='repeat':selected=(parent*((a.examples+parent_n-1)//parent_n))[:a.examples]
 elif a.seen_policy=='mixed':selected=rows[:a.examples]
 else:raise ValueError('4k-parent/8k-seen arm requires explicit repeat/mixed policy')
 assert len(selected)==a.examples
 parent_ids={x['id'] for x in parent}; ids=[x['id'] for x in selected]
 overlap=parent_ids & set(ids)
 if a.scope=='unseen':assert not overlap
 if a.scope=='seen' and a.seen_policy!='mixed':assert set(ids)<=parent_ids
 missing=[x['id'] for x in selected if not (path(c['cache_root'])/(digest(x['id'])+'.pt')).is_file()]
 assert not missing, f'Missing feature records: {missing[:8]}'
 return selected,dict(parent_examples=parent_n,examples_per_epoch=a.examples,unique_examples=len(set(ids)),overlap_unique=len(overlap),scope=a.scope,seen_policy=a.seen_policy,ids=ids,token_hashes=[x['token_hash'] for x in selected],cohort_sha256=sha(path(c['cohort_manifest'])),config_sha256=revision(c))

def load_parent(c,a,draft):
 import torch
 from safetensors.torch import load_file
 parent=R/'runs'/a.initialize_from
 summary=read(parent/'summary.json')
 assert summary['complete'] and not summary.get('preflight_only')
 assert summary['contract_sha256']==revision(c)
 assert summary['cell']['recipe']['epochs']==3
 state=torch.load(parent/'interface.pt',weights_only=True,map_location='cpu')
 assert state['maps'].dtype==torch.float32 and state['maps'].shape==draft.fc.W.shape
 assert torch.isfinite(state['maps']).all()
 assert torch.equal(state['fusion'],draft.fc.fusion.detach().cpu()),'Frozen fusion differs from parent'
 with torch.no_grad():
  draft.fc.W.copy_(state['maps'])
  draft.fc.initial.copy_(state['initial'])
 assert torch.equal(draft.fc.W.detach().cpu(),state['maps'])
 expected=load_file(str(parent/'export/overrides.safetensors'))['fc.weight']
 actual=draft.fc.folded().detach().to(device='cpu',dtype=torch.bfloat16)
 assert torch.equal(actual,expected), 'Parent export does not exactly reconstruct from the loaded maps'
 trainables=[(name,p.numel()) for name,p in draft.named_parameters() if p.requires_grad]
 assert trainables==[('fc.W',5*2560*4096)],trainables
 return dict(parent=a.initialize_from,parent_epoch=3,parent_fit_seconds=summary['training_seconds'],parent_gpu_hours=summary['training_gpu_hours'],interface_sha256=sha(parent/'interface.pt'),export_sha256=sha(parent/'export/overrides.safetensors'),summary_sha256=sha(parent/'summary.json'),maps_exact=True,folded_export_exact=True,trainables=trainables)

def save_epoch(out,epoch,draft,raw,c,a,seconds,updates,parent,selected,history):
 import torch
 from safetensors.torch import save_file
 dest=out/f'epoch{epoch}'; export=dest/'export';export.mkdir(parents=True,exist_ok=True)
 state={k:v.detach().cpu().clone() for k,v in raw.named_parameters() if v.requires_grad}
 torch.save(state,dest/'parameters.pt')
 torch.save({'initial':draft.fc.initial.cpu(),'fusion':draft.fc.fusion.cpu(),'maps':draft.fc.maps().detach().cpu()},dest/'interface.pt')
 save_file({'fc.weight':draft.fc.folded().detach().to(device='cpu',dtype=torch.bfloat16).contiguous()},str(export/'overrides.safetensors'))
 put(export/'export.json',dict(cell=a.cell,epoch=epoch,pair=c['pair'],base_draft=c['source_draft'],embedding_head_model=c['source_model'],layers=c['target_layers'],kind='fivew',contract_sha256=revision(c)))
 put(dest/'summary.json',dict(complete=True,cell=a.cell,auf_epoch=epoch,mse_parent=parent,selection=selected,updates=updates,training_seconds=seconds,training_gpu_hours=2*seconds/3600,cumulative_mse_auf_gpu_hours=parent['parent_gpu_hours']+2*seconds/3600,trainable_parameters=sum(v.numel() for v in state.values()),history=history,contract_sha256=revision(c),code_sha256=code_hashes(),study_sha256=study_hashes(),preflight_only=a.preflight,export_sha256=sha(export/'overrides.safetensors')))

def check_release(c,a):
 receipt=read(STUDY/'validation/train_release.json')
 assert receipt['passed'] and receipt['manual_audit']
 assert receipt['contract_sha256']==revision(c) and receipt['study_sha256']==study_hashes()
 assert a.initialize_from in receipt['audited_parents']
 assert receipt['code_sha256']==code_hashes()
