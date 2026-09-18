"""Trace every rejected Transformers gate case at its first differing token."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
from runtime import setup,dflash_generate
import torch
parser=argparse.ArgumentParser();parser.add_argument('--full',action='store_true');args=parser.parse_args()
c=config('T3');target,wrapped,draft,tok,stops=setup(c,'mapped',checkpoint('T3')/'export')
issues=read(run('T3')/'full_agreement_issues.json') if args.full else read(run('T3')/'validation/non_ar_checks.json')['issues']
root=run('T3')/'validation'/('logit_traces_full' if args.full else 'logit_traces');root.mkdir(exist_ok=True)
report=read(root/'summary.json') if (root/'summary.json').exists() else [];done={r['id'] for r in report}
class StopTrace(Exception):pass
for case in issues:
 if case['engine']!='standalone' or case['id'] in done:continue
 task=case['task'];rid=case['id'];k=case['first_difference'];prompt=next(r['prompt_token_ids'] for r in read(resolve(c['eval'][task])) if r['id']==rid)
 saved=next(r for r in read(run('T3')/('standalone' if args.full else 'preflight_standalone')/f'mapped_{task}.json')['rows'] if r['id']==rid)
 ref=next(r for r in read(OLD/f'measurements/T3_ar_{task}_part0.json')['rows'] if r['id']==rid)
 full=prompt+ref['output_ids'];prediction=len(prompt)+k;traces={}
 for mode,model,bs,cap in [('ar',target,1,2048),('mapped',wrapped,16,saved['cap'])]:
  seen={}
  def hook(module,args,kwargs,out):
   pos=kwargs['position_ids'][0];ids=args[0][0] if args else kwargs['input_ids'][0]
   for p,v in zip(pos.tolist(),ids.tolist()):seen[p]=v
   at=(pos==prediction-1).nonzero()
   if not len(at):return
   j=int(at[0]);index=0 if out.logits.shape[1]==1 else j
   common=all(seen.get(p)==full[p] for p in range(prediction))
   if mode=='mapped' and not common:return  # Skip speculative prefixes that will be rejected.
   traces[mode]=dict(logits=out.logits[0,index].detach().float().cpu(),common_prefix=common)
   raise StopTrace()
  handle=target.register_forward_hook(hook,with_kwargs=True)
  try:
   dflash_generate(draft,model,torch.tensor([prompt],device='cuda'),cap,stops,0,1,0,block_size=bs)
  except StopTrace:pass
  finally:handle.remove()
  assert mode in traces
 a,b=traces['ar']['logits'],traces['mapped']['logits'];old=ref['output_ids'][k];new=saved['output_ids'][k]
 entry=dict(task=task,id=rid,first_difference=k,cached_token=old,saved_mapped_token=new,ar_common_prefix=traces['ar']['common_prefix'],mapped_common_prefix=traces['mapped']['common_prefix'],current_ar_argmax=int(a.argmax()),current_mapped_argmax=int(b.argmax()),max_abs_logit_delta=float((a-b).abs().max()),ar_top_ids=a.topk(5).indices.tolist(),ar_top_values=a.topk(5).values.tolist(),mapped_top_ids=b.topk(5).indices.tolist(),mapped_top_values=b.topk(5).values.tolist(),ar_margin=float(a.topk(2).values.diff().abs()[0]),mapped_margin=float(b.topk(2).values.diff().abs()[0]),tokens=tok.convert_ids_to_tokens([old,new]))
 entry['same_prefix_argmax_flip']=entry['ar_common_prefix'] and entry['mapped_common_prefix'] and entry['current_ar_argmax']==old and entry['current_mapped_argmax']==new
 torch.save(traces,root/f'{rid}.pt');report.append(entry);put(root/'summary.json',report);print(entry,flush=True)
