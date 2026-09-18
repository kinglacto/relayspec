import sys,types,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,pytest
from interfaces import Interface,Reconstruction,rms_intervention
from plan import build
from common import ROOT

def test_manifest_scope_and_dependencies():
 m=build();fits=m['fits'];assert len(fits)==42
 assert {r['pair'] for r in fits if r['section']=='P2'}=={'T1','T3'}
 assert sum(r['section']=='P1' for r in fits)==15
 assert sum(r['section']=='P2' for r in fits)==20
 assert sum(r['section']=='P3' for r in fits)==7
 assert not any(r['pair']=='T4' for r in fits)
 assert all(r['recipe']['epochs']==1 for r in fits)
 assert all(r['kind']!='hybrid' for r in fits)
 jobs={j['id']:j for j in m['jobs']};assert len(jobs)==len(m['jobs'])
 def visit(key,trail):
  assert key not in trail
  for d in jobs[key]['dependencies']:assert jobs[d]['pair']==jobs[key]['pair'];visit(d,trail+[key])
 for k in jobs:visit(k,[])
 assert len(build(True)['fits'])==47

@pytest.mark.parametrize('kind',['fivew','ba2','fusion','joint'])
@pytest.mark.parametrize('ds,dt',[(4,6),(6,4),(4,4)])
def test_rectangular_forward_export_gradient(kind,ds,dt):
 torch.manual_seed(7);f=torch.randn(ds,5*ds);model=Interface(f,dt,kind);x=torch.randn(2,3,5*dt)
 expected=torch.nn.functional.linear(x,model.folded())
 torch.testing.assert_close(model(x),expected,atol=2e-5,rtol=2e-5)
 model(x).square().mean().backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 assert not model.fusion.requires_grad
 if kind in ['fivew','fusion','joint']:torch.testing.assert_close(model.folded(),model.initial_fused())

def test_mse_reference_padding():
 f=torch.randn(4,20);i=Interface(f,6,'fivew');m=Reconstruction(i,torch.ones(4),1e-6)
 x=torch.randn(2,3,30);y=i.map_features(x).detach();mask=torch.tensor([[1.,1,1],[1,0,0]])
 assert m(x,y,mask).item()<1e-9
 y=y+.1;expected=m(x,y,mask);x2=x.clone();y2=y.clone();x2[1,1:]=123;y2[1,1:]=-456
 torch.testing.assert_close(m(x2,y2,mask),expected)

def test_norm_components():
 x=torch.randn(5,12);a=torch.randn(4,12);b=torch.randn(4,12)
 r=rms_intervention(x,a,b,'radial');p=rms_intervention(x,a,b,'perpendicular');base=x@b.T
 torch.testing.assert_close(r+p-base,x@a.T)
 tangent=p-base;assert ((tangent*base).sum(-1).abs()<1e-4).all()

def test_actual_auf_support_first_failure_and_padding():
 source=ROOT/'experiments/dflash_auf32_20260912/objectives.py';spec=importlib.util.spec_from_file_location('tested_auf',source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 mod.DFlashObjectiveTerms=lambda **kw:types.SimpleNamespace(**kw)
 mod.SelectorTerms=types.SimpleNamespace(zeros=lambda x:types.SimpleNamespace(**{k:x.new_zeros(()) for k in ['ce_num','probability_num','correct_num','weight_den','covered_num']}))
 # Inspect function's real returned kwargs; fake term containers only, no loss reimplementation.
 model=types.SimpleNamespace(lm_head=torch.nn.Identity(),draft_model=types.SimpleNamespace(),lk_loss_type='ce',_selector_objective_enabled=False)
 z=torch.tensor([[[[5.,0],[5.,0],[0.,5],[5.,0],[0.,5]]]],requires_grad=True);y=torch.zeros(1,1,5,dtype=torch.long);mask=torch.tensor([[[0.,1,1,1,0]]])
 out=mod._dflash_objective_chunk_terms(model,z,y,mask,y)
 assert out.loss_den.item()==2
 grad=torch.autograd.grad(out.ce_loss_num,z)[0]
 assert grad[0,0,2].abs().sum()>0 and grad[0,0,3].abs().sum()==0

def test_target_facade_verification_keeps_real_target_head():
 from runtime import TargetFacade
 class Target(torch.nn.Module):
  def __init__(self):
   super().__init__();self.embed=torch.nn.Embedding(7,6);self.lm_head=torch.nn.Linear(6,7,bias=False);self.config=types.SimpleNamespace(hidden_size=6)
  @property
  def device(self):return self.embed.weight.device
  def forward(self,ids):return self.lm_head(self.embed(ids))
 target=Target();draft_e=torch.nn.Embedding(7,4);draft_h=torch.nn.Linear(4,7,bias=False)
 facade=TargetFacade(target,draft_e,draft_h);ids=torch.tensor([[1,3]])
 assert facade.get_input_embeddings() is draft_e and facade.lm_head is draft_h
 torch.testing.assert_close(facade(ids),target(ids))
 assert facade.config.hidden_size==6

def test_canonical_training_forward_rectangular_and_folded():
 from common import upstream
 from transformers import Qwen3Config
 D,Online=upstream()
 cfg=Qwen3Config(hidden_size=8,intermediate_size=16,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=4,vocab_size=19,num_target_layers=8,block_size=4,dflash_config={'target_layer_ids':[0,1,2,3,4],'mask_token_id':18},max_position_embeddings=128)
 cfg._attn_implementation='sdpa';draft=D(cfg);draft.requires_grad_(False);draft.fc=Interface(draft.fc.weight,12,'fivew')
 embed=torch.nn.Embedding(19,8);head=torch.nn.Linear(8,19,bias=False);embed.requires_grad_(False);head.requires_grad_(False)
 wrapper=Online(draft,head,embed,mask_token_id=18,block_size=4,attention_backend='sdpa',num_anchors=2,loss_decay_gamma=7.,objective_chunk_blocks=2,loss_type='dflash')
 ids=torch.randint(0,17,(2,12));h=torch.randn(2,12,60);mask=torch.ones(2,12);mask[:,:3]=0
 torch.manual_seed(17);loss,_,_=wrapper(ids,h,mask,collect_detailed_metrics=False)
 assert torch.isfinite(loss);loss.backward();assert draft.fc.W.grad is not None
 original=draft.fc;folded=torch.nn.Linear(60,8,bias=False);folded.weight.data.copy_(original.folded().detach());draft.fc=folded
 torch.manual_seed(17);second,_,_=wrapper(ids,h,mask,collect_detailed_metrics=False)
 torch.testing.assert_close(loss.detach(),second.detach(),atol=1e-5,rtol=1e-5)

def test_body_only_does_not_adapt_fusion(monkeypatch):
 # Local optional torchao is older than PEFT requires. This is a dense Linear
 # test: disable only that unused quantized dispatcher, never PEFT itself.
 import peft.tuners.lora.torchao as optional_quantization
 monkeypatch.setattr(optional_quantization,'is_torchao_available',lambda:False)
 from assets import body_only
 class Body(torch.nn.Module):
  def __init__(self):
   super().__init__();self.fc=torch.nn.Linear(20,4,bias=False)
   for name in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:setattr(self,name,torch.nn.Linear(4,4,bias=False))
 body=Body();original=body.fc;before=body.fc.weight.detach().clone();body=body_only(body)
 assert body.fc is original and not body.fc.weight.requires_grad
 names=[n for n,p in body.named_parameters() if p.requires_grad]
 assert names and all('lora_' in n and not n.startswith('fc.') for n in names)
 torch.testing.assert_close(body.fc.weight,before)
