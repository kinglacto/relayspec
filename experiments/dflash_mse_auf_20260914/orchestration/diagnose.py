"""Trace each validation disagreement using the pinned common-prefix hook."""
import argparse,sys,gc
from pathlib import Path
S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S.parent/'dflash_phase2_20260913'))
from common import *
from runtime import setup,dflash_generate
import torch
p=argparse.ArgumentParser();p.add_argument('--cell',required=True);p.add_argument('--epoch',type=int,required=True);a=p.parse_args()
c=read(R/'configs/T1.json');export=S/'runs'/a.cell/f'epoch{a.epoch}'/'export'
target,wrapped,draft,tok,stops=setup(c,'mapped',export);report=[]
for task in ['math','gsm','code','chat']:
 result=read(S/'validation_eval'/f'{a.cell}_epoch{a.epoch}_{task}_part0.json');assert result['complete']
 for r in result['rows']:
  if r['agreement']:continue
  ref=r['ar_reference_ids'];out=r['output_ids'];mismatch=next((i for i,(x,y) in enumerate(zip(ref,out)) if x!=y),None)
  assert mismatch is not None,'Length-only disagreement requires separate review'
  row=next(x for x in read(path(c['eval'][task])) if x['id']==r['id'])
  if 'prompt_token_ids' in row:prompt=row['prompt_token_ids']
  else:prompt=tok(tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False).input_ids
  full=prompt+ref;prediction=len(prompt)+mismatch;traces={};current='ar'
  def hook(module,args,kwargs,output):
   pos=kwargs['position_ids'][0];ids=args[0][0] if args else kwargs['input_ids'][0]
   indices=(pos==prediction-1).nonzero()
   if not len(indices):return
   j=int(indices[0]);before=pos<=prediction-1
   if ids[before].tolist()!=[full[int(i)] for i in pos[before]]:return
   offset=0 if output.logits.shape[1]==1 else j
   traces[current]=output.logits[0,offset].detach().float().cpu()
  handle=target.register_forward_hook(hook,with_kwargs=True);ids=torch.tensor([prompt],device='cuda')
  for current,wrapped_target,bs in [('ar',target,1),('spec',wrapped,16)]:dflash_generate(draft,wrapped_target,ids,64,stops,0,1,0,block_size=bs)
  handle.remove();entry=dict(cell=a.cell,epoch=a.epoch,id=r['id'],task=task,first_mismatch=mismatch,tokens=[ref[mismatch],out[mismatch]],common_prefix_checked=True,export_sha256=sha(export/'overrides.safetensors'))
  if set(traces)=={'ar','spec'}:
   ar,sp=traces['ar'],traces['spec'];ta=ar.topk(5);ts=sp.topk(5)
   entry.update(ar_top_ids=ta.indices.tolist(),ar_top_values=ta.values.tolist(),spec_top_ids=ts.indices.tolist(),spec_top_values=ts.values.tolist(),ar_margin=float(ta.values[0]-ta.values[1]),spec_margin=float(ts.values[0]-ts.values[1]),max_abs_logit_delta=float((ar-sp).abs().max()),argmax_flip_explained=int(ar.argmax())==ref[mismatch] and int(sp.argmax())==out[mismatch])
  else:entry.update(argmax_flip_explained=False,trace_keys=list(traces))
  report.append(entry)
put(S/'validation'/f'{a.cell}_epoch{a.epoch}_disagreements.json',{'complete':True,'rows':report,'trace_source_sha256':sha(__file__)})
print(report,flush=True)
