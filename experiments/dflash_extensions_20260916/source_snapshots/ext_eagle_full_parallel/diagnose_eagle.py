"""Untimed short target-only checks for preflight disagreements, not AR benchmarks."""
import sys,torch
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
sys.path.insert(0,str(HERE))
from runtime import setup_eagle
c=read(HERE.parent/'dflash_phase2_20260913/configs/T1.json');model=setup_eagle(c,HERE/'validation_fits/eagle_n16384/export');checks=[]
import eagle.model.ea_model as upstream_ea
original_posterior=upstream_ea.evaluate_posterior
with torch.inference_mode():
 for f in (HERE/'validation_eval').glob('eagle_*.json'):
  data=read(f);rows={r['id']:r for r in read(path(c['eval'][data['task']]))}
  for r in data['rows']:
   if r['agreement']:continue
   prompt=rows[r['id']]['prompt_token_ids'];ours=r['output_ids'];ref=r['saved_reference_ids'];k=next(i for i,(u,v) in enumerate(zip(ours,ref)) if u!=v)
   ids=torch.tensor([prompt+ours[:k]],device='cuda');model.base_model.model.tree_mask=None
   logits=model.base_model(ids).logits[0,-1].float();v,ix=logits.topk(5)
   # Fresh sequential generation only on discrepant short examples.
   naive=model.naivegenerate(torch.tensor([prompt],device='cuda'),temperature=0,top_p=1,top_k=0,max_new_tokens=64,max_length=len(prompt)+2150,log=True)[0][0,len(prompt):].tolist()
   trace={'offset':0,'previous':None,'decision':None,'steps':0}
   def audited(logits,candidates,processor):
    best,accepted,sample=original_posterior(logits,candidates,processor);bi=int(best);n=int(accepted)
    assert torch.equal(candidates[bi,1:n+1],logits[bi,:n].argmax(-1))
    j=k-trace['offset']
    decision=trace['previous'] if j==0 else logits[bi,j-1] if 0<j<=n else None
    if decision is not None:
     trace['decision']={'argmax':int(decision.argmax()),'ours':float(decision[ours[k]]),'reference':float(decision[ref[k]])}
    trace['previous']=sample;trace['offset']+=n+1;trace['steps']+=1
    return best,accepted,sample
   upstream_ea.evaluate_posterior=audited
   model.eagenerate(torch.tensor([prompt],device='cuda'),temperature=0,top_p=1,top_k=0,max_new_tokens=64,max_length=len(prompt)+2150,log=True)
   upstream_ea.evaluate_posterior=original_posterior
   assert trace['decision'] is not None and trace['decision']['argmax']==ours[k]
   checks.append(dict(tree_decision=trace['decision'],verified_steps=trace['steps'],task=data['task'],id=r['id'],first_difference=k,ours_id=ours[k],reference_id=ref[k],ours_logit=float(logits[ours[k]]),reference_logit=float(logits[ref[k]]),top_ids=ix.tolist(),top_logits=v.tolist(),naive_ids=naive,ours_ids=ours,reference_ids=ref,ours_text=model.tokenizer.decode(ours),reference_text=model.tokenizer.decode(ref)))
put(HERE/'validation/eagle_disagreements.json',dict(checks=checks,target_revision=c['target_revision'],description='Fresh prefix logits and short sequential diagnosis; no AR timing or baseline result'))
