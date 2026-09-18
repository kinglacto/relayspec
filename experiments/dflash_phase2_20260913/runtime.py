"""Keep upstream verification untouched; explicitly supply the draft's source E/H.
This facade is a custom transfer integration, not an official upstream feature.
"""
import sys
import torch
from torch import nn
from safetensors.torch import load_file
from common import *
from assets import embeddings_head
from interfaces import Interface,rms_intervention
sys.path.insert(0,str(ROOT/'experiments/dflash_transformers_20260912/upstream'))
from dflash.model import DFlashDraftModel,dflash_generate

class TargetFacade(nn.Module):
 def __init__(self,target,embed,head):
  super().__init__();self.target=target;self.draft_embed=embed;self.lm_head=head
 @property
 def device(self):return self.target.device
 @property
 def config(self):return self.target.config
 def get_input_embeddings(self):return self.draft_embed
 def get_output_embeddings(self):return self.lm_head
 def forward(self,*args,**kwargs):return self.target(*args,**kwargs)

def setup(c,method='mapped',export=None):
 from transformers import AutoModelForCausalLM,AutoTokenizer
 from dflash.benchmark import stop_token_ids
 require_same_tokens(c)
 target=AutoModelForCausalLM.from_pretrained(path(c['target_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 tokenizer=AutoTokenizer.from_pretrained(path(c['target_model']),local_files_only=True)
 contract=read(Path(export)/'export.json') if export else None
 if contract:assert contract['contract_sha256']==revision(c)
 base=path(contract['base_draft']) if contract else path(c['native_draft'] if method=='native' else c['source_draft'])
 draft=DFlashDraftModel.from_pretrained(base,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 draft.target_layer_ids=contract['layers'] if contract else c['native_layers'] if method=='native' else c['target_layers']
 if export:
  state=load_file(str(Path(export)/'overrides.safetensors'))
  if 'fc.weight' in state:
   w=state['fc.weight'];draft.fc=nn.Linear(w.shape[1],w.shape[0],bias=False,device='cuda',dtype=torch.bfloat16)
  missing,unexpected=draft.load_state_dict(state,strict=False);assert not unexpected
  hookfile=Path(export)/'hook.pt'
  if hookfile.exists():
   hook=torch.load(hookfile,weights_only=True);full=draft.fc.weight.detach();initial=hook['initial'].to(device='cuda',dtype=full.dtype)
   draft.fc.register_forward_hook(lambda module,args,output:rms_intervention(args[0],full,initial,hook['mode']))
 elif method=='initial':
  w=Interface(draft.fc.weight,target.config.hidden_size,'fivew').initial_fused().to(torch.bfloat16)
  draft.fc=nn.Linear(w.shape[1],w.shape[0],bias=False,device='cuda',dtype=torch.bfloat16);draft.fc.weight.data.copy_(w)
 if method in ['ar','native'] and not export:wrapped=target
 else:
  embed,head=embeddings_head(path(contract['embedding_head_model'] if contract else c['source_model']))
  wrapped=TargetFacade(target,embed,head)
 return target,wrapped,draft,tokenizer,stop_token_ids(target,tokenizer)
