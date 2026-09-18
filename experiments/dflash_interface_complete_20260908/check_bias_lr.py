from model import *
def main(kind):
 torch.manual_seed(42);m,cfg=build(kind);m.train();batch=next(shard_batches('full',0));ids,h,mask=batch
 # Bound validation context while preserving actual prompt/response boundaries.
 end=min(ids.shape[1],int(mask[0].nonzero()[0])+128);ids=ids[:1,:end];h=h[:1,:end];mask=mask[:1,:end]
 _,_,mask_fn=load_upstream();anchors=torch.tensor([[2,4]],device='cuda');valid=torch.ones_like(anchors,dtype=torch.bool)
 actual=mask_fn(anchors,valid,6,4,'cuda')[0,0];expected=torch.zeros_like(actual)
 for q in range(8):expected[q,:[2,4][q//4]]=True;expected[q,6+q//4*4:6+q//4*4+4]=True
 assert torch.equal(actual,expected)
 trainable=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(trainable,lr=1e-2,weight_decay=0,fused=True);losses=[]
 for step in range(20):
  torch.manual_seed(99)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,_,_=m(ids,h,mask,collect_detailed_metrics=False)
  assert torch.isfinite(loss);loss.backward();assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
  g=torch.nn.utils.clip_grad_norm_(trainable,1);assert torch.isfinite(g) and g>0
  opt.step();opt.zero_grad();losses.append(float(loss))
 assert sum(losses[-5:])/5<losses[0],losses
 dst=R/'exports'/f'{DOMAIN}_check_lr02'/kind;export(m,cfg,kind,dst)
 fc=m.draft_model.fc
 if isinstance(fc,(MapProjection,BiasProjection)):
  fc.float();x=torch.randn(8,12800,device='cuda');folded=fc.merged() if isinstance(fc,MapProjection) else fc.base
  y=F.linear(x,folded,fc.bias if isinstance(fc,BiasProjection) else None);z=fc(x);rel=float((y-z).square().sum()/z.square().sum());assert rel<1e-10,rel
  disk=load_file(dst/'model.safetensors');assert torch.equal(folded.cpu().bfloat16(),disk['fc.weight'])
 else:rel=None
 put(R/'validation'/f'{DOMAIN}_{kind}_lr02_check.json',{'passed':True,'kind':kind,'losses':losses,'trainable_parameters':sum(p.numel() for p in trainable),'fp32_fold_relative_mse':rel,'frozen_gradients_none':True,'manual_mask_exact':True})
 print('CHECK_PASS',DOMAIN,kind,losses[0],losses[-1],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',required=True,choices=VARIANTS);main(p.parse_args().kind)
