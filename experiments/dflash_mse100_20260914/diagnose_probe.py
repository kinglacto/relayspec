"""Reuse the Phase 2 target-logit hook to explain each first gate divergence."""
import sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from runtime import setup,dflash_generate
import torch
p=argparse.ArgumentParser();p.add_argument('--cell',required=True);p.add_argument('--probe',required=True);p.add_argument('--tasks',nargs='+',choices=['math','gsm','code','chat'],required=True);a=p.parse_args()
c=config(R/'configs/T1.json');target,wrapped,draft,tok,stops=setup(c,'mapped',R/'probes'/'T1'/a.probe);report=[]
for task in a.tasks:
 gate=read(R/'validation_eval'/f'{a.cell}_{a.probe}_{task}_part0.json');assert gate['complete']
 for x in gate['rows']:
  if x['agreement']:continue
  reference=x['ar_reference_ids'];output=x['output_ids'];first=next((j for j,(u,v) in enumerate(zip(reference,output)) if u!=v),min(len(reference),len(output)))
  assert first<min(len(reference),len(output)), 'Length-only mismatch requires separate diagnosis'
  row=next(r for r in read(path(c['eval'][task])) if r['id']==x['id'])
  if 'prompt_token_ids' in row:prompt=row['prompt_token_ids']
  else:prompt=tok(tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False)['input_ids']
  full=prompt+reference;prediction=len(prompt)+first;traces={};current='ar'
  def hook(module,args,kwargs,result):
   pos=kwargs['position_ids'][0];ids=args[0][0] if args else kwargs['input_ids'][0];indices=(pos==prediction-1).nonzero()
   if not len(indices):return
   j=int(indices[0]);before=pos<=prediction-1
   if ids[before].tolist()!=[full[int(i)] for i in pos[before]]:return
   offset=0 if result.logits.shape[1]==1 else j
   traces[current]=result.logits[0,offset].detach().float().cpu()
  h=target.register_forward_hook(hook,with_kwargs=True);ids=torch.tensor([prompt],device='cuda');replayed={}
  for current,t,bs in [('ar',target,1),('spec',wrapped,16)]:replayed[current]=dflash_generate(draft,t,ids,64,stops,0,1,0,block_size=bs,return_stats=True).output_ids[0,len(prompt):].tolist()
  h.remove();entry={'id':x['id'],'task':task,'first_mismatch':first,'tokens':[reference[first],output[first]],'token_text':[tok.decode([reference[first]]),tok.decode([output[first]])],'reproduced':replayed['ar']==reference and replayed['spec']==output,'trace_keys':list(traces)}
  if set(traces)=={'ar','spec'}:
   u,v=traces['ar'],traces['spec'];ua=u.topk(5);va=v.topk(5)
   entry.update(ar_top_ids=ua.indices.tolist(),ar_top_values=ua.values.tolist(),spec_top_ids=va.indices.tolist(),spec_top_values=va.values.tolist(),ar_margin=float(ua.values[0]-ua.values[1]),spec_margin=float(va.values[0]-va.values[1]),max_abs_logit_delta=float((u-v).abs().max()),argmax_flip_explained=int(u.argmax())==reference[first] and int(v.argmax())==output[first])
  report.append(entry);put(HERE/'validation'/f'{a.cell}_{a.probe}_disagreements.json',report);print(entry,flush=True)
if not report:put(HERE/'validation'/f'{a.cell}_{a.probe}_disagreements.json',[])
