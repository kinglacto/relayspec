import json,os,torch
from pathlib import Path
def install():
 from vllm.v1.sample.rejection_sampler import RejectionSampler
 old=RejectionSampler.forward
 def checked(self,metadata,draft_probs,logits,sampling_metadata):
  if not sampling_metadata.all_greedy:return old(self,metadata,draft_probs,logits,sampling_metadata)
  assert sampling_metadata.no_penalties
  assert not sampling_metadata.bad_words_token_ids and sampling_metadata.allowed_token_ids_mask is None
  # Pilot contract: greedy, no processors/penalties. Independent CPU verifier.
  values,choices=logits[metadata.target_logits_indices].float().topk(2,dim=-1)
  target=logits[metadata.target_logits_indices].float().argmax(-1).cpu().tolist()
  top2_margins=(values[:,0]-values[:,1]).cpu().tolist()
  bonus=logits[metadata.bonus_logits_indices].float().argmax(-1).cpu().tolist()
  draft=metadata.draft_token_ids.cpu().tolist()
  result=old(self,metadata,draft_probs,logits,sampling_metadata)
  actual=result.sampled_token_ids.cpu().tolist()
  offset=0;accepted=0;rejected=0
  for i,n in enumerate(metadata.num_draft_tokens):
   expected=[]
   for j in range(n):
    expected.append(target[offset+j])
    if draft[offset+j]!=target[offset+j]:
     rejected+=1;break
    accepted+=1
   else:expected.append(bonus[i])
   observed=[x for x in actual[i] if x!=-1]
   assert observed==expected,(observed,expected)
   offset+=n
  path=Path(os.environ["SD_VERIFIER_AUDIT"])
  with path.open("a") as f:f.write(json.dumps(dict(requests=len(actual),accepted=accepted,rejections=rejected,checked_tokens=sum(x!=-1 for row in actual for x in row),passed=True,returned_ids=actual,target_top2_margins=top2_margins,target_top2_ids=choices.cpu().tolist(),target_top2_values=values.cpu().tolist()))+"\n")
  return result
 RejectionSampler.forward=checked
