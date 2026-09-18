"""Staged submissions; later stages are explicitly released after their checks."""
import sys,json
import control as s
from common import R,OLD,UP,put,sha
EXTRA=f'''export PYTHONPATH={s.REMOTE}:{s.BASE}/experiments/dflash_lora_pilot_20260906
export VLLM_BATCH_INVARIANT=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1'''
def main(stage):
 if stage=='check':
  put(R/'setup/contract.json',{'upstream':'sgl-project/SpecForge','revision':'953d43a0c1c0f5e32989dc43f91ce5fc2d9ddfef','data_source':str(OLD),'train_count':4096,'epochs':3,'final_checkpoint':True,'train_response_cap':4096,'eval_count':128,'eval_cap':2048,'thinking':False,'anchors':8,'block_size':16,'loss':'unchanged upstream DFlash hard-token CE; no position decay','variants':['original (reuse)','MSE mapper (reuse)','token mapper from identity','drafter LoRA rank112 from zero update'],'deviations':['8 anchors instead of upstream default512','Existing GSM8K LoRA rollouts, original4B frozen head/embedding (adapter does not modify them)','Project-specific trainable parameter selection and export; not an official DFlash paper replication','Dense feature capture uses vLLM pooling; training uses unmodified SpecForge model/mask/CE with SDPA','Only import concrete upstream draft modules; bypass unrelated strategy registration imports'],'source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
  s.tasks([s.shell('objective_check','python capture.py --tag check --shards 1\npython check.py',EXTRA)])
  print(s.fetch('validation/training_check.json'))
 else:raise ValueError(stage)
if __name__=='__main__':main(sys.argv[1])
