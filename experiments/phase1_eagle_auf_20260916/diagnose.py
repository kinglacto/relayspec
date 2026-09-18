"""Untimed verification of every short disagreement, using saved native outputs."""
import runpy
from pathlib import Path
ns=runpy.run_path(str(Path(__file__).with_name('evaluate.py')))['evaluation_globals']
globals().update(ns)
import eagle.model.ea_model as upstream
refs={r['group_id']:r for f in (ROOT/'experiments/dflash_ready_20260913/measurements').glob(f'qwen4b_{d}_eagle3_full_part*.json') for r in read(f)['rows']}
checks=[]
for row,out in zip(rows,result['rows']):
 ours=out['output_ids'];ref=refs[row['group_id']]['output_ids'];k=next((i for i,(u,v) in enumerate(zip(ours,ref)) if u!=v),None)
 if k is None:
  checks.append(dict(group_id=row['group_id'],prefix_match=True,ours_text=out['text']));continue
 trace={'offset':0,'previous':None,'decision':None};orig=original_posterior
 def audited(logits,candidates,processor):
  best,n,sample=orig(logits,candidates,processor);bi=int(best);n=int(n)
  assert torch.equal(candidates[bi,1:n+1],logits[bi,:n].argmax(-1))
  j=k-trace['offset'];decision=trace['previous'] if j==0 else logits[bi,j-1] if 0<j<=n else None
  if decision is not None:trace['decision']=dict(argmax=int(decision.argmax()),ours=float(decision[ours[k]]),reference=float(decision[ref[k]]))
  trace['previous']=sample;trace['offset']+=n+1
  return best,n,sample
 upstream.evaluate_posterior=audited
 generate(row,64)
 assert trace['decision'] and trace['decision']['argmax']==ours[k],trace
 upstream.evaluate_posterior=orig
 with torch.inference_mode():
  model.base_model.model.tree_mask=None
  ids=torch.cat([inputs(row),torch.tensor([ours[:k]],device='cuda',dtype=torch.long)],1)
  z=model.base_model(ids).logits[0,-1].float()
 checks.append(dict(group_id=row['group_id'],first_difference=k,tree_decision=trace['decision'],fresh_argmax=int(z.argmax()),fresh_ours=float(z[ours[k]]),fresh_reference=float(z[ref[k]]),ours_text=out['text'],reference_text=tok.decode(ref[:len(ours)])))
(NEW_E/'validation_eval'/f'{d}_disagreements.json').write_text(json.dumps(checks,indent=2))
