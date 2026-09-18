"""CPU-only fixed held-out selection and causal-map export; no dataset generation."""
from shared import *
import torch,random
from safetensors.torch import save_file
from assets import tensor
paths=checkpoints();states={k:torch.load(p,map_location='cpu',weights_only=True) for k,p in paths.items()}
base=states['mse'];assert base['maps'].shape==(5,2560,4096)
for k,z in states.items():
 assert torch.equal(z['fusion'],base['fusion']),k
 assert torch.equal(z['initial'],base['initial']),k
variants={k:z['maps'] for k,z in states.items()};variants['initial']=base['initial']
for loss in ['auf','decay']:variants[loss+'_half_mse']=(states[loss]['maps']+base['maps'])/2
for k,w in variants.items():
 dest=HERE/'exports'/k;dest.mkdir(parents=True,exist_ok=True)
 f=base['fusion'];folded=torch.cat([fi@wi for fi,wi in zip(f.chunk(5,1),w)],1)
 assert torch.isfinite(folded).all()
 save_file({'fc.weight':folded.bfloat16().contiguous()},str(dest/'overrides.safetensors'))
 ec=read(P/'runs'/CELLS['mse']/'export/export.json');ec.update(joint_variant=k);put(dest/'export.json',ec)
 torch.save({'maps':w,'fusion':f,'initial':base['initial']},dest/'interface.pt')
selected=[]
for task,file in C['eval'].items():
 rows=read(path(file));refs=read(P/'measurements'/f'T1_native_{task}_part0.json');assert refs['complete']
 refs={r['id']:r for r in refs['rows']};assert len(refs)==128
 ranked=sorted(rows,key=lambda r:(len(r['prompt_token_ids']),r['id']))
 # Fixed quantiles selected from prompt lengths only, before looking at outcomes.
 for i in [0,18,36,54,72,90,108,127]:
  r=ranked[i];selected.append(dict(task=task,id=r['id'],prompt_token_ids=r['prompt_token_ids'],output_ids=refs[r['id']]['output_ids']))
train=read(path(C['cohort_manifest']))['rows'];assert not {r['id'] for r in train}&{r['id'] for r in selected}
put(HERE/'selection.json',{'selection':'8 fixed prompt-length quantiles per domain; no checkpoint-performance selection','rows':selected,'train_manifest_sha':sha(path(C['cohort_manifest'])),'checkpoints':{k:sha(p) for k,p in paths.items()},'sources':source_hashes()})
# Reuse immutable source embedding/head/body shards from prior validated exporter.
source=P/'validation_serving_exports/T1';dest=HERE/'serving_export';dest.mkdir(exist_ok=True)
index=read(source/'model.safetensors.index.json');fcfile=index['weight_map']['fc.weight']
for name in set(index['weight_map'].values()):
 p=dest/name
 if name==fcfile:save_file({'fc.weight':torch.cat([fi@wi for fi,wi in zip(base['fusion'].chunk(5,1),base['maps'])],1).bfloat16().contiguous()},str(p))
 elif not p.exists():p.symlink_to((source/name).resolve())
for name in ['config.json','model.safetensors.index.json']:put(dest/name,read(source/name))
put(HERE/'prepared.json',{'complete':True,'variants':list(variants),'checkpoints':{k:sha(p) for k,p in paths.items()},'serving_fc_sha':sha(dest/fcfile),'source_hashes':source_hashes()})
print('Prepared',len(variants),'variants and',len(selected),'held-out sequences',flush=True)
