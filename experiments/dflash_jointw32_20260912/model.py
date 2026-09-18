"""Exactly budget-matched PEFT at fusion only or across drafter blocks."""
import argparse, time, math, random
from common import *
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LEGACY_VARIANTS = ['fusion_r2', 'fusion_r56', 'draft_r3', 'fusion_r112', 'draft_r6',
            'fusion_r224', 'draft_r12', 'fusion_full']

VARIANTS=['joint_auf','joint_decay7']

class JointProjection(nn.Module):
    def __init__(self,weight):
        super().__init__()
        self.register_buffer('base',weight.detach().clone())
        self.W=nn.Parameter(torch.eye(weight.shape[1],device=weight.device,dtype=torch.float32))
    def forward(self,x):
        # Exact algebraic composition avoids a full-width per-token intermediate.
        return F.linear(x,self.base.to(self.W.dtype)@self.W)
    def merged(self):return self.base.float()@self.W.float()

class MapProjection(nn.Module):
    def __init__(self,weight,rank,random_init=False):
        super().__init__();self.register_buffer('base',weight.detach().clone());self.rank=rank
        self.A=nn.ParameterList();self.B=nn.ParameterList()
        bases=torch.load(R/'setup'/f'{DOMAIN}_pca.pt',weights_only=True,map_location=weight.device) if rank and not random_init else None
        for i in range(5):
            if rank:
                q=torch.linalg.qr(torch.randn(2560,rank,device=weight.device))[0] if random_init else bases['basis'][i][:,:rank]
                self.A.append(nn.Parameter(q.T.clone().float()));self.B.append(nn.Parameter(q.clone().float()))
            else:self.A.append(nn.Parameter(torch.eye(2560,device=weight.device)))
    def forward(self,x):
        out=None
        for i in range(5):
            xx=x[...,i*2560:(i+1)*2560];f=self.base[:,i*2560:(i+1)*2560]
            y=F.linear(F.linear(xx,self.A[i]),f@self.B[i]) if self.rank else F.linear(F.linear(xx,self.A[i]),f)
            out=y if out is None else out+y
        return out
    def merged(self):
        return torch.cat([self.base[:,i*2560:(i+1)*2560].float()@(self.B[i]@self.A[i] if self.rank else self.A[i]) for i in range(5)],dim=1)

class FullDelta(nn.Module):
    def __init__(self,weight):
        super().__init__();self.register_buffer('base',weight.detach().clone());self.delta=nn.Parameter(torch.zeros_like(weight,dtype=torch.float32))
    def forward(self,x):return F.linear(x,self.base.float()+self.delta)
    def merged(self):return self.base.float()+self.delta

class BiasProjection(nn.Module):
    def __init__(self,weight):
        super().__init__();self.register_buffer('base',weight.detach().clone());self.bias=nn.Parameter(torch.zeros(weight.shape[0],device=weight.device))
    def forward(self,x):return F.linear(x,self.base)+self.bias.to(x.dtype)

def build(kind):
    DFlash, Online, _ = load_upstream()
    from transformers import Qwen3Config
    from peft import LoraConfig, inject_adapter_in_model
    cfg = Qwen3Config.from_pretrained(PAIR/'draft')
    cfg._attn_implementation = 'sdpa'
    draft = DFlash(cfg).to(dtype=torch.bfloat16)
    draft.load_state_dict(load_file(PAIR/'draft/model.safetensors'), strict=True)
    draft.requires_grad_(False)
    if kind.startswith('joint_'):draft.fc=JointProjection(draft.fc.weight)
    elif kind.startswith('maps_'):
        rank=0 if kind=='maps_full' else int(kind.split('_r')[1].split('_')[0])
        draft.fc=MapProjection(draft.fc.weight,rank,kind.endswith('_random'))
    elif kind=='fusion_delta':draft.fc=FullDelta(draft.fc.weight)
    elif kind=='bias':draft.fc=BiasProjection(draft.fc.weight)
    elif kind == 'fusion_full':
        draft.fc.weight = nn.Parameter(draft.fc.weight.detach().float())
    else:
        assert kind in VARIANTS
        rank = int(kind.split('_r')[1])
        targets = ['fc'] if kind.startswith('fusion_') else [
            'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
        inject_adapter_in_model(LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=0,
                                          bias='none',target_modules=targets), draft)
        for p in draft.parameters():
            if p.requires_grad: p.data = p.data.float()
    idx = json.loads((TARGET/'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(TARGET/idx['model.embed_tokens.weight'],framework='pt') as f:
        weight = f.get_tensor('model.embed_tokens.weight')
    embed = nn.Embedding.from_pretrained(weight,freeze=True)
    head = nn.Linear(weight.shape[1],weight.shape[0],bias=False,dtype=weight.dtype)
    head.weight = embed.weight
    wrapper = Online(draft,head,embed,mask_token_id=151669,block_size=16,
                     attention_backend='sdpa',num_anchors=32,loss_decay_gamma=7.,
                     objective_chunk_blocks=2,loss_type='dflash')
    if kind=='joint_auf':
        from objectives import configure
        configure(wrapper,'auf')
    assert wrapper.num_anchors == 32
    return wrapper.cuda(), cfg

def export(model,cfg,kind,dst):
    from peft.tuners.lora.layer import LoraLayer
    draft = model.draft_model
    state = {k.replace('.base_layer',''):v.detach().to(dtype=torch.bfloat16,device='cpu').contiguous()
             for k,v in draft.state_dict().items() if '.lora_' not in k}
    for name,mod in draft.named_modules():
        if isinstance(mod,LoraLayer):
            state[name+'.weight'] = (mod.base_layer.weight.float()+mod.get_delta_weight('default').float()).to(
                dtype=torch.bfloat16,device='cpu').contiguous()
    if isinstance(draft.fc,(MapProjection,BiasProjection,FullDelta,JointProjection)):
        state={k:v for k,v in state.items() if not k.startswith('fc.')}
        state['fc.weight']=(draft.fc.merged() if isinstance(draft.fc,(MapProjection,FullDelta,JointProjection)) else draft.fc.base).detach().to(dtype=torch.bfloat16,device='cpu').contiguous()
    dst.mkdir(parents=True,exist_ok=True)
    if isinstance(draft.fc,BiasProjection):torch.save(draft.fc.bias.detach().cpu(),dst/'context_bias.pt')
    save_file(state,str(dst/'model.safetensors'))
    (dst/'config.json').write_text((PAIR/'draft/config.json').read_text())

def shard_batches(tag,epoch):
    paths = sorted((PREV/'features'/tag).glob('*.pt'))
    rng=random.Random(42+epoch);rng.shuffle(paths)
    for path in paths:
        s=torch.load(path,weights_only=True,mmap=True)
        ii=list(range(len(s['rows'])));rng.shuffle(ii)
        ii.sort(key=lambda i:len(s['rows'][i]['full_ids'])//64)
        for start in range(0,len(ii),2):
            indices=ii[start:start+2];rows=[s['rows'][i] for i in indices]
            S=max(len(x['full_ids']) for x in rows)
            ids=torch.zeros((len(rows),S),dtype=torch.long)
            h=torch.zeros((len(rows),S,12800),dtype=torch.bfloat16)
            mask=torch.zeros((len(rows),S))
            for j,(i,x) in enumerate(zip(indices,rows)):
                n=len(x['full_ids']);ids[j,:n]=torch.tensor(x['full_ids'])
                h[j,:n]=s['features'][i];mask[j,len(x['prompt_token_ids']):n]=1
            yield ids.cuda(),h.cuda(),mask.cuda()
