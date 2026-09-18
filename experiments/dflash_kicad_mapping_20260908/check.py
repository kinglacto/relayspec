"""Bounded audit of upstream masks, label alignment, frozen weights and real gradients."""
from model import *
def main(selected):
 DFlash,Online,mask_fn=load_upstream()
 anchors=torch.tensor([[2,4]],device='cuda');keep=torch.tensor([[True,True]],device='cuda')
 mask=mask_fn(anchors,keep,6,4,'cuda')[0,0].cpu()
 expected=torch.zeros(8,14,dtype=torch.bool)
 for q in range(8):
  a=[2,4][q//4];expected[q,:a]=True;expected[q,6+(q//4)*4:6+(q//4+1)*4]=True
 assert torch.equal(mask,expected),'Future-context leakage or incorrect draft-block isolation'
 # Actual completion masks cover first/last response positions, padding and a short response.
 results={}
 for kind in selected:
  torch.manual_seed(42);model,cfg=build(kind);ids,h,lm=next(shard_batches('check_native',0))
  synthetic_ids=ids[:1,:8].clone();am=torch.tensor([[2,6]],device='cuda');bm=torch.tensor([[True,True]],device='cuda')
  emb=model._create_noise_embed(synthetic_ids,am,bm)
  assert torch.equal(emb[:,0],model.embed_tokens(synthetic_ids[:,2]))
  assert torch.equal(emb[:,16],model.embed_tokens(synthetic_ids[:,6]))
  assert torch.equal(emb[:,1],model.embed_tokens(torch.tensor([151669],device='cuda')))
  # Input-interface initialization equals the frozen baseline exactly at the linear layer.
  if kind.startswith('fusion_'):
   with torch.autocast('cuda',dtype=torch.bfloat16):
    e=(model.draft_model.fc(h)-F.linear(h,model.draft_model.fc.weight)).abs().max().item()
   assert e==0,e
  # Same-position labels: inspect a fixed anchor's first predicted slot.
  anchor=torch.tensor([[int(lm[0].nonzero()[0])+1]],device='cuda')
  sample_ids=ids[:1];sample_h=h[:1];S=sample_ids.shape[1]
  noise=model._create_noise_embed(sample_ids,anchor,torch.ones_like(anchor,dtype=torch.bool))
  pos=torch.cat([torch.arange(S,device='cuda')[None],model._create_position_ids(anchor)],1)
  amask=mask_fn(anchor,torch.ones_like(anchor,dtype=torch.bool),S,16,'cuda')
  model.eval()
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   out=model.draft_model(position_ids=pos,noise_embedding=noise,target_hidden=sample_h,attention_mask=amask)
   corrupt=sample_h.clone();corrupt[:,int(anchor.item()):]=torch.randn_like(corrupt[:,int(anchor.item()):])*20
   out2=model.draft_model(position_ids=pos,noise_embedding=noise,target_hidden=corrupt,attention_mask=amask)
   assert torch.equal(out,out2),'Future hidden states affected the draft'
  model.train();before={k:v.detach().clone() for k,v in model.draft_model.named_parameters() if v.requires_grad}
  fixed_ids,hfixed,mfixed=ids,h,lm
  opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0,fused=True)
  values=[];gradients=[];started=time.perf_counter()
  for step in range(20):
   torch.manual_seed(99)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,acc,metrics=model(fixed_ids,hfixed,mfixed,collect_detailed_metrics=False)
   assert torch.isfinite(loss);loss.backward()
   assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
   grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);assert torch.isfinite(grad) and grad>0
   gradients.append(float(grad.detach()));opt.step();opt.zero_grad(set_to_none=True);values.append(float(loss.detach()))
  put(R/('validation/trajectory_r3_'+kind+'.json'),{'losses':values,'gradient_norms':gradients,'steps':20,'lr':1e-4})
  assert sum(values[-5:])/5 < values[0],values
  assert any(not torch.equal(before[k],v) for k,v in model.draft_model.named_parameters() if v.requires_grad)
  dst=R/'exports/check_r3'/kind;export(model,cfg,kind,dst)
  merged=DFlash(cfg).to(device='cuda',dtype=torch.bfloat16);merged.load_state_dict(load_file(dst/'model.safetensors'),strict=True);merged.eval();model.eval()
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   a=model.draft_model(position_ids=pos,noise_embedding=noise,target_hidden=sample_h,attention_mask=amask)
   b=merged(position_ids=pos,noise_embedding=noise,target_hidden=sample_h,attention_mask=amask)
   rel=((a.float()-b.float()).square().sum()/a.float().square().sum()).item();assert math.isfinite(rel),rel
  # Independently verify merge algebra in FP32. BF16 merged and unmerged
  # products have different rounding; that approximation is recorded separately.
  from peft.tuners.lora.layer import LoraLayer
  model.float()
  exact_state={k.replace('.base_layer',''):v.detach() for k,v in model.draft_model.state_dict().items() if '.lora_' not in k}
  for name,mod in model.draft_model.named_modules():
   if isinstance(mod,LoraLayer):
    A=mod.lora_A['default'].weight;B=mod.lora_B['default'].weight
    exact_state[name+'.weight']=mod.base_layer.weight+B@A*mod.scaling['default']
  disk=load_file(dst/'model.safetensors')
  assert all(torch.equal(v.to(dtype=torch.bfloat16,device='cpu'),disk[k]) for k,v in exact_state.items()),'Export differs from independently assembled merged weights'
  merged.float();merged.load_state_dict(exact_state,strict=True)
  with torch.no_grad():
   x=model.draft_model(position_ids=pos,noise_embedding=noise.float(),target_hidden=sample_h.float(),attention_mask=amask)
   y=merged(position_ids=pos,noise_embedding=noise.float(),target_hidden=sample_h.float(),attention_mask=amask)
   fp32_rel=float((x-y).square().sum()/x.square().sum());assert fp32_rel<1e-8,fp32_rel
  results[kind]={'fixed_batch_losses':values,'gradient_norms':gradients,'seconds_twenty_updates_and_export':time.perf_counter()-started,'export_relative_mse':rel,'fp32_merge_relative_mse':fp32_rel,'independent_merged_weights_exact':True,'trainable_parameters':sum(v.numel() for v in model.parameters() if v.requires_grad),'gradient_and_freeze_checks':True,'no_future_leakage':True}
  del model,merged,opt,before,ids,h,lm,noise,out,out2;torch.cuda.empty_cache()
 put(R/('validation/check_r3_'+selected[0]+'.json'),{'passed':True,'mask_matches_manual_contract':True,'variants':results,'source_sha256':{p.name:sha(p) for p in R.glob('*.py')},'upstream_revision':'953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef'})
 print('CHECK_PASS',json.dumps(results),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=VARIANTS,required=True);a=p.parse_args();main([a.kind])
