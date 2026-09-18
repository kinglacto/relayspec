"""Load only frozen embedding/head tensors, not a second source transformer at inference."""
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open
from common import *
def tensor(model,key):
 model=Path(model);index=model/'model.safetensors.index.json'
 files=[model/read(index)['weight_map'][key]] if index.exists() else sorted(model.glob('*.safetensors'))
 for p in files:
  with safe_open(p,framework='pt',device='cpu') as f:
   if key in f.keys():return f.get_tensor(key)
 raise KeyError(f'{key} absent from {model}')
def embeddings_head(model,device='cuda'):
 cfg=read(Path(model)/'config.json');e=tensor(model,'model.embed_tokens.weight')
 h=e if cfg.get('tie_word_embeddings',False) else tensor(model,'lm_head.weight')
 embed=nn.Embedding.from_pretrained(e,freeze=True).to(device=device,dtype=torch.bfloat16)
 head=nn.Linear(h.shape[1],h.shape[0],bias=False);head.weight=nn.Parameter(h,requires_grad=False);head=head.to(device=device,dtype=torch.bfloat16)
 if cfg.get('tie_word_embeddings',False):head.weight=embed.weight
 return embed,head

def body_only(draft):
 from peft import LoraConfig,inject_adapter_in_model
 assert isinstance(draft.fc,nn.Linear), 'Body-only must retain native fusion, no mapper'
 draft.requires_grad_(False)
 draft=inject_adapter_in_model(LoraConfig(r=128,lora_alpha=256,lora_dropout=0,bias='none',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']),draft)
 assert not any(p.requires_grad for p in draft.fc.parameters())
 return draft

def load_training(c,kind,loss,anchors):
 from transformers import Qwen3Config
 from interfaces import Interface,Reconstruction
 Draft,Online=upstream()
 native=kind=='body128';draft_path=path(c['native_draft'] if native else c['source_draft'])
 cfg=Qwen3Config.from_pretrained(draft_path,local_files_only=True);cfg._attn_implementation='sdpa'
 draft=Draft.from_pretrained(draft_path,config=cfg,torch_dtype=torch.bfloat16,local_files_only=True).cuda()
 draft.requires_grad_(False)
 layers=c['native_layers'] if native else c['target_layers'];assert len(layers)==5
 draft.target_layer_ids=layers
 target_width=read(path(c['target_model'])/'config.json')['hidden_size']
 if native:
  assert draft.fc.in_features==5*target_width
  draft=body_only(draft)
 else:draft.fc=Interface(draft.fc.weight,target_width,kind).cuda()
 for p in draft.parameters():
  if p.requires_grad:p.data=p.data.float()
 if loss=='mse':
  return Reconstruction(draft.fc,draft.hidden_norm.weight,cfg.rms_norm_eps).cuda(),draft,cfg
 model_path=path(c['target_model'] if native else c['source_model'])
 embed,head=embeddings_head(model_path)
 wrapper=Online(draft,head,embed,mask_token_id=c['mask_token_id'],block_size=16,attention_backend='sdpa',num_anchors=anchors,loss_decay_gamma=7. if loss=='decay7' else None,objective_chunk_blocks=2,loss_type='dflash')
 import importlib.util
 p=ROOT/'experiments/dflash_auf32_20260912/objectives.py'
 spec=importlib.util.spec_from_file_location('phase2_pinned_objectives',p);objectives=importlib.util.module_from_spec(spec);spec.loader.exec_module(objectives)
 objectives.configure(wrapper,loss)
 return wrapper,draft,cfg
