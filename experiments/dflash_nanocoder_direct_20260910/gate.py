"""Bounded objective, causality, export, coverage, and maximum-length audit."""
from model import *
from train import Cache,load_catalog,schedule
import argparse,time,gc
p=argparse.ArgumentParser();p.add_argument('--arch',choices=ARCHES,required=True);a=p.parse_args()
torch.manual_seed(42);model=Direct(a.arch).cuda().train();params=[p for p in model.parameters() if p.requires_grad]
catalog=load_catalog();assert catalog
short=min(catalog,key=lambda x:x['length']);long=max(catalog,key=lambda x:x['length']);cache=Cache()
ids,h,teacher,prompt=cache.row(short)
# Independently check dense shift, first response and final label contracts.
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
 z=model.hidden(ids[:,:-1],h[:,:-1]);start=prompt-1
 expected_ce=F.cross_entropy(model.head(z[:,start:]).float().flatten(0,1),ids[:,prompt:].flatten())
 expected_mse=(z[:,start:].float()-teacher[:,start:-1].float()).square().mean()
 for objective in LOSSES:
  loss,m=model.loss(ids,h,teacher,prompt,objective)
  ref=expected_ce if objective=='ce' else expected_mse if objective=='mse' else expected_ce+expected_mse
  assert torch.allclose(loss,ref,atol=2e-5,rtol=2e-5),(objective,loss,ref)
  assert m['labels']==len(ids[0])-prompt
 # Future x and future target context must not influence earlier predictions.
 pivot=max(1,ids.shape[1]//2);ids2=ids.clone();h2=h.clone();ids2[:,pivot+1:]=777;h2[:,pivot:]=torch.randn_like(h2[:,pivot:])*5
 z2=model.hidden(ids2[:,:-1],h2[:,:-1]);assert torch.equal(z[:,:pivot+1],z2[:,:pivot+1]),'future leakage'
 # Initial residuals are precisely zero; all architectures share the same map.
 original=load_file(INITIAL/'model.safetensors')['fc.weight'].cuda()
 assert torch.equal(model.draft.fc(h),F.linear(h,original))
 del original,z,z2,ids2,h2
# Actual final teacher state has to reproduce greedy rollout labels under its head.
head_audit=[]
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
 for item in [short,long]:
  ii,hh,tt,pp=cache.row(item);positions=sorted(set([pp-1,pp,min(pp+8,len(ii[0])-2),len(ii[0])-2]))
  positions=[x for x in positions if pp-1<=x<len(ii[0])-1]
  logits=model.head(tt[:,positions]).float();pred=logits.argmax(-1);ref=ii[:,[x+1 for x in positions]]
  record={'id':item['group_id'],'positions':positions,'pred':pred.tolist(),'reference':ref.tolist(),'exact':torch.equal(pred,ref)};head_audit.append(record)
  assert record['exact'],record
  del ii,hh,tt,logits
# Each materially different loss gets an independent backward check.
gradients={}
for objective in LOSSES:
 model.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model.loss(ids,h,teacher,prompt,objective)
 loss.backward();g=torch.nn.utils.clip_grad_norm_(params,1)
 assert torch.isfinite(g) and g>0
 assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
 gradients[objective]=float(g)
# One update exports a nonzero interface for the separate deployment check.
opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0);opt.step();opt.zero_grad(set_to_none=True)
model.export(R/'exports'/('gate_'+a.arch))
# Audit maximum actual sequence without truncation, including backward.
del ids,h,teacher,opt;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
ids,h,teacher,prompt=cache.row(long);t=time.perf_counter()
with torch.autocast('cuda',dtype=torch.bfloat16):loss,m=model.loss(ids,h,teacher,prompt,'ce_mse')
loss.backward();torch.cuda.synchronize();seconds=time.perf_counter()-t
assert torch.isfinite(loss) and m['labels']==long['labels']
# Scheduler never drops final examples, even with a partial batch.
ordered=[x['group_id'] for b in schedule(catalog,0) for x in b]
assert len(ordered)==len(set(ordered))==len(catalog)
put(R/'validation'/('objective_'+a.arch+'.json'),{'passed':True,'arch':a.arch,'gradients':gradients,'head_audit':head_audit,'maximum_length':long['length'],'maximum_labels':long['labels'],'maximum_forward_backward_seconds':seconds,'maximum_allocated_bytes':torch.cuda.max_memory_allocated(),'dense_label_shift':True,'no_future_leakage':True,'schedule_no_duplicates_or_drops':True,'custom_contract':'strict earlier target context and causal clean token stream, predicting next token; not upstream diffusion training','source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
print('OBJECTIVE_GATE_PASS',a.arch,seconds,flush=True)
