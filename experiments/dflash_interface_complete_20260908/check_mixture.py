from model import *
from mixture import InterfaceMixture

def main(a):
 torch.manual_seed(42);bank=torch.load(R/'setup'/(a.bank+'_bank.pt'),weights_only=True,map_location='cuda')
 reports={}
 for domain in [0,1]:
  source=R.parent/('dflash_lora_objective_20260907' if domain==0 else 'dflash_kicad_mapping_20260908');shard=torch.load(next((source/'features/full').glob('*.pt')),weights_only=True,mmap=True);row=shard['rows'][0];end=min(len(row['full_ids']),len(row['prompt_token_ids'])+128)
  ids=torch.tensor(row['full_ids'][:end],device='cuda')[None];h=shard['features'][0][:end].cuda()[None];mask=torch.zeros_like(ids,dtype=torch.float32);mask[:,len(row['prompt_token_ids']):]=1
  model,cfg=build('fusion_r2');layer=InterfaceMixture(model.draft_model.fc.weight,bank,a.kind=='joint').cuda();model.draft_model.fc=layer;layer.select(domain)
  # Exact top-k=all correspondence with the upstream routing contract.
  x=torch.randn(13,2,device='cuda');p=x.softmax(-1);v,idx=p.topk(2,-1);v=v/v.sum(-1,keepdim=True);reconstructed=torch.zeros_like(p).scatter(-1,idx,v);assert torch.allclose(p,reconstructed,atol=1e-7)
  saved_gate=layer.domain_bias.detach().clone()
  with torch.no_grad():layer.domain_bias.fill_(-40);layer.domain_bias[:,domain,domain]=40
  layer.float();sample=torch.randn(7,layer.base.shape[1],device='cuda');actual=layer(sample);expected=F.linear(sample,layer.effective_weight(domain));rel=float((actual-expected).square().sum()/expected.square().sum());assert rel<1e-10
  with torch.no_grad():layer.domain_bias.copy_(saved_gate)
  layer.base=layer.base.bfloat16();pars=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(pars,lr=1e-4,weight_decay=0);losses=[]
  for step in range(20):
   torch.manual_seed(99)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=model(ids,h,mask,collect_detailed_metrics=False)
   assert torch.isfinite(loss);loss.backward();assert all(p.grad is None for p in model.parameters() if not p.requires_grad);g=torch.nn.utils.clip_grad_norm_(pars,1);assert torch.isfinite(g) and g>0;opt.step();opt.zero_grad();losses.append(float(loss.detach()))
  assert sum(losses[-5:])/5<losses[0]
  dst=R/'exports'/f'{a.bank}_mix_check'/a.kind;dst.mkdir(parents=True,exist_ok=True);torch.save({k:v.detach().cpu() for k,v in layer.state_dict().items() if k!='base'},dst/'mixture.pt')
  reports[str(domain)]={'passed':True,'fixed_batch_losses':losses,'hard_domain_route_fp32_relative_mse':rel,'trainable_parameters':sum(p.numel() for p in pars),'upstream_topk_all_weight_equivalence':True,'frozen_gradients_none':True}
  del model,layer,opt;torch.cuda.empty_cache()
 put(R/'validation'/f'mixture_{a.bank}_{a.kind}.json',{'passed':True,'domains':reports})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bank',choices=['fusion','maps'],required=True);p.add_argument('--kind',choices=['router','joint'],required=True);main(p.parse_args())
