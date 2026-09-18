import json,os,hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from math_pipeline_r2 import R,PAIR,put
index=json.loads((PAIR/'target/model.safetensors.index.json').read_text())['weight_map'];key='model.embed_tokens.weight'
with safe_open(PAIR/'target'/index[key],framework='pt') as f:e=f.get_tensor(key)
shared=R/'exports/frozen_tables';shared.mkdir(parents=True,exist_ok=True);tables=shared/'tables.safetensors'
if not tables.exists():save_file({'embed_tokens.weight':e.contiguous(),'lm_head.weight':e.clone().contiguous()},str(tables))
for kind,src in [('native',PAIR/'draft'),('mapped',R/'exports/full')]:
 out=R/'exports'/('explicit_'+kind);out.mkdir(parents=True,exist_ok=True)
 cfg=json.loads((src/'config.json').read_text());cfg['tie_word_embeddings']=False
 mapping={};size=0
 for p in [src/'model.safetensors',tables]:
  dest=out/('draft.safetensors' if p.name=='model.safetensors' else p.name)
  if not dest.exists():os.link(p,dest)
  with safe_open(p,framework='pt') as f:
   for k in f.keys():
    assert k not in mapping;mapping[k]=dest.name;t=f.get_tensor(k);size+=t.numel()*t.element_size()
 put(out/'model.safetensors.index.json',{'metadata':{'total_size':size},'weight_map':mapping});put(out/'config.json',cfg)
 put(out/'export_provenance.json',{'source_draft':str(src),'tables_source':str(PAIR/'target'),'embedding_head':'unchanged frozen base4 tables; LoRA does not modify these','reason':'avoid sharing target LoRA-wrapped embeddings/head with draft token metadata'})
 print('EXPORTED',kind,flush=True)
