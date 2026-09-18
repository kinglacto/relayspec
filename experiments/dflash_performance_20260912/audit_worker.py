from safe_benchmark_worker import SafeWorker
class AuditWorker(SafeWorker):
 def enable_verifier_audit(self,path,side):
  import os,json,torch
  from pathlib import Path
  if side=='native':
   os.environ['SD_VERIFIER_AUDIT']=path
   import verifier_audit
   verifier_audit.install()
  else:
   from vllm.v1.sample.sampler import Sampler
   original=Sampler.forward
   def checked(self,logits,sampling_metadata,*a,**kw):
    metadata=sampling_metadata
    values,ids=logits.float().topk(2,dim=-1)
    result=original(self,logits,metadata,*a,**kw)
    actual=result.sampled_token_ids.cpu().tolist()
    assert metadata.all_greedy
    assert torch.equal(result.sampled_token_ids.flatten(),logits.argmax(-1).flatten())
    with Path(path).open('a') as f:f.write(json.dumps(dict(passed=True,returned_ids=actual,target_top2_ids=ids.cpu().tolist(),target_top2_values=values.cpu().tolist(),target_top2_margins=(values[:,0]-values[:,1]).cpu().tolist()))+'\n')
    return result
   Sampler.forward=checked
  return {'enabled':True,'path':path,'side':side}
