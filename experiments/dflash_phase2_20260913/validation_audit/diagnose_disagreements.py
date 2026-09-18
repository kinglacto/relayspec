"""Inspect every first divergence at the same accepted prefix, including native controls."""
import sys,gc,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from runtime import setup,dflash_generate
import torch
pair=sys.argv[1];c=read(R/'validation_audit'/f'{pair}.json');matrix=read(R/'validation_audit'/f'{pair}_inference_matrix.json');report=[]
for case in matrix['cases']:
 bad=[x for x in case['checks'] if not x['agreement']]
 if not bad:continue
 ident=case['case'];method=ident[len(pair)+1:] if ident in [pair+'_initial',pair+'_native',pair+'_ar'] else 'mapped';export=R/'validation_fits'/ident/'export' if method=='mapped' else None
 target,wrapped,draft,tok,stops=setup(c,method,export)
 for x in bad:
  row=next(r for r in read(path(c['eval'][x['task']])) if r['id']==x['id']);prompt=row['prompt_token_ids'];full=prompt+x['reference'];prediction=len(prompt)+x['first_mismatch'];traces={};current='ar'
  def hook(module,args,kwargs,output):
   pos=kwargs['position_ids'][0];ids=args[0][0] if args else kwargs['input_ids'][0]
   indices=(pos==prediction-1).nonzero()
   if not len(indices):return
   j=int(indices[0]);before=pos<=prediction-1
   if ids[before].tolist()!=[full[int(i)] for i in pos[before]]:return
   offset=0 if output.logits.shape[1]==1 else j;v=output.logits[0,offset].detach().float().cpu();traces[current]=v
  handle=target.register_forward_hook(hook,with_kwargs=True)
  ids=torch.tensor([prompt],device='cuda')
  for current,wrapped_target,bs in [('ar',target,1),('spec',wrapped,16)]:dflash_generate(draft,wrapped_target,ids,64,stops,0,1,0,block_size=bs)
  handle.remove();entry={'case':ident,'id':x['id'],'task':x['task'],'first_mismatch':x['first_mismatch'],'tokens':[x['reference'][x['first_mismatch']],x['output'][x['first_mismatch']]],'common_prefix_checked':True}
  if set(traces)=={'ar','spec'}:
   a,b=traces['ar'],traces['spec'];topa=a.topk(5);topb=b.topk(5);entry.update(ar_top_ids=topa.indices.tolist(),ar_top_values=topa.values.tolist(),spec_top_ids=topb.indices.tolist(),spec_top_values=topb.values.tolist(),ar_margin=float(topa.values[0]-topa.values[1]),spec_margin=float(topb.values[0]-topb.values[1]),max_abs_logit_delta=float((a-b).abs().max()),competing_tokens_delta=[float((a-b)[i]) for i in entry['tokens']])
   entry['argmax_flip_explained']=int(a.argmax())==entry['tokens'][0] and int(b.argmax())==entry['tokens'][1]
  else:entry['argmax_flip_explained']=False;entry['trace_keys']=list(traces)
  report.append(entry);put(R/'validation_audit'/f'{pair}_disagreements.json',report);print(entry,flush=True)
 del target,wrapped,draft;gc.collect();torch.cuda.empty_cache()
