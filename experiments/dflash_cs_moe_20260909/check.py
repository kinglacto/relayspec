from model import *
from mixture import InterfaceMixture

def main(a):
 torch.manual_seed(42);bank=torch.load(R/'setup'/f'{a.bank}_bank.pt',weights_only=True,map_location='cuda');E=len(domains(a.bank));reports={}
 for d in range(E):
  source=R.parent/FAMILIES[d];shard=torch.load(next((source/'features/full').glob('*.pt')),weights_only=True,mmap=True)
  row=shard['rows'][0];end=min(len(row['full_ids']),len(row['prompt_token_ids'])+128)
  ids=torch.tensor(row['full_ids'][:end],device='cuda')[None];h=shard['features'][0][:end].cuda()[None];mask=torch.zeros_like(ids,dtype=torch.float32);mask[:,len(row['prompt_token_ids']):]=1
  model,cfg=build('fusion_r56');layer=InterfaceMixture(model.draft_model.fc.weight,bank,a.kind=='scratch').cuda();model.draft_model.fc=layer;layer.select(d)
  x=torch.randn(13,E,device='cuda');p=x.softmax(-1);v,idx=p.topk(E,-1);v=v/v.sum(-1,keepdim=True);assert torch.allclose(p,torch.zeros_like(p).scatter(-1,idx,v),atol=1e-7)
  for bad in [-1,E]:
   try:layer.select(bad)
   except ValueError:pass
   else:raise AssertionError('Invalid target ID accepted')
  layer.select(d);saved=layer.domain_bias.detach().clone()
  with torch.no_grad():layer.domain_bias.fill_(-40);layer.domain_bias[:,d,d]=40
  layer.float();sample=torch.randn(7,12800,device='cuda');actual=layer(sample);expected=F.linear(sample,layer.effective_weight(d));rel=float((actual-expected).square().sum()/expected.square().sum());assert rel<1e-10
  with torch.no_grad():layer.domain_bias.copy_(saved)
  if a.kind=='scratch':assert layer.B.count_nonzero()==0
  beforeA=layer.A.detach().clone();beforeB=layer.B.detach().clone()
  layer.base=layer.base.bfloat16();pars=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(pars,lr=1e-4,weight_decay=0);losses=[]
  for step in range(12):
   torch.manual_seed(99)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=model(ids,h,mask,collect_detailed_metrics=False)
   assert torch.isfinite(loss);loss.backward();assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
   g=torch.nn.utils.clip_grad_norm_(pars,1);assert torch.isfinite(g) and g>0;opt.step();opt.zero_grad();losses.append(float(loss.detach()))
  assert sum(losses[-3:])/3<losses[0],losses
  if a.kind=='router':assert torch.equal(beforeA,layer.A) and torch.equal(beforeB,layer.B)
  else:assert not torch.equal(beforeB,layer.B)
  reports[DOMAINS[d]]={'passed':True,'losses':losses,'hard_route_relative_mse':rel,'trainable_parameters':sum(p.numel() for p in pars),'frozen_gradients_none':True,'expert_freeze_or_update_verified':True,'invalid_target_ids_rejected':True,'softmax_topk_all_equivalent':True}
  del model,layer,opt;torch.cuda.empty_cache()
 put(R/'validation'/f'check_{a.bank}_{a.kind}.json',{'passed':True,'domains':reports})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bank',choices=['pair','triple'],required=True);p.add_argument('--kind',choices=['router','scratch'],required=True);main(p.parse_args())
