"""Compatible native Llama8B body-only r128 control; no mapper/fusion adaptation."""
from paths import *
import argparse,torch,time
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from transformers import Qwen3Config
p=argparse.ArgumentParser();p.add_argument('--loss',choices=['auf','decay'],required=True);p.add_argument('--full',action='store_true');a=p.parse_args()
if a.full:assert (R/'full_authorization.json').exists()
run=R/('body_fits' if a.full else 'preflight_body')/a.loss;os.environ['AUF_WORKDIR']=str(run)
from common import load_upstream
from objectives import configure
from peft import LoraConfig,inject_adapter_in_model
DFlash,Online,_=load_upstream();native=ROOT/'model_staging/phase2_llama/llama8-draft';cfg=Qwen3Config.from_pretrained(native);cfg._attn_implementation='sdpa';torch.manual_seed(42)
draft=DFlash(cfg).to(dtype=torch.bfloat16);state=load_file(str(native/'model.safetensors'));draft.load_state_dict(state);draft.requires_grad_(False);inject_adapter_in_model(LoraConfig(r=128,lora_alpha=256,lora_dropout=0,bias='none',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']),draft)
for p in draft.parameters():
 if p.requires_grad:p.data=p.data.float()
index=json.loads((TARGET/'model.safetensors.index.json').read_text())['weight_map']
def get(k):
 with safe_open(str(TARGET/index[k]),framework='pt',device='cpu') as f:return f.get_tensor(k)
e=get('model.embed_tokens.weight');h=get('lm_head.weight');embed=torch.nn.Embedding.from_pretrained(e,freeze=True);head=torch.nn.Linear(h.shape[1],h.shape[0],bias=False,dtype=h.dtype);head.weight=torch.nn.Parameter(h,requires_grad=False)
raw=Online(draft,head,embed,mask_token_id=draft.mask_token_id,block_size=16,attention_backend='sdpa',num_anchors=32,loss_decay_gamma=None,objective_chunk_blocks=32,loss_type='dflash').cuda();configure(raw,a.loss);raw.train();params=[p for p in raw.parameters() if p.requires_grad];assert all('fc' not in k for k,p in raw.named_parameters() if p.requires_grad)
cache=R/('cache' if a.full else 'preflight_cache');ids=json.loads((cache/'manifest.json').read_text())['indices'];rows=json.loads((R/'data/rollouts.json').read_text());opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0);t0=time.time();losses=[]
from experiments.handoff_transfer.cross.order import epoch_order
if a.full:ids=[ids[i] for i in epoch_order(len(ids),0)]
for step in range(512 if a.full else 1):
 torch.manual_seed(42000+step*100)
 selected=ids[step*8:step*8+8] if a.full else ids;length=max(len(rows[i]['full_ids']) for i in selected);tokens=torch.zeros(len(selected),length,dtype=torch.long);hidden=torch.zeros(len(selected),length,20480,dtype=torch.bfloat16);mask=torch.zeros(len(selected),length)
 for j,i in enumerate(selected):
  n=len(rows[i]['full_ids']);tokens[j,:n]=torch.tensor(rows[i]['full_ids']);hidden[j,:n]=torch.load(cache/f'{i}_target.pt',weights_only=True);mask[j,len(rows[i]['prompt_token_ids']):n]=1
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=raw(tokens.cuda(),hidden.cuda(),mask.cuda())
 assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);
 import math
 rate=1e-4*min(1,(step+1)/25.6)*.5*(1+math.cos(math.pi*max(0,(step+1-25.6)/486.4)))
 for group in opt.param_groups:group['lr']=rate
 opt.step();losses.append(float(loss.detach()));print(a.loss,losses[-1],flush=True)
put(run/'summary.json',{'loss':a.loss,'preflight':not a.full,'updates':len(losses),'examples':len(ids),'parameters':sum(p.numel() for p in params),'seconds':time.time()-t0,'losses':losses,'fusion_adapted':False})
from peft.tuners.lora.layer import LoraLayer
for module in draft.modules():
 if isinstance(module,LoraLayer):module.merge(safe_merge=True)
weights={k.replace('.base_layer',''):v.detach().cpu().to(torch.bfloat16).contiguous() for k,v in draft.state_dict().items() if '.lora_' not in k};run.mkdir(parents=True,exist_ok=True);save_file(weights,str(run/'model.safetensors'));cfg.save_pretrained(run)
