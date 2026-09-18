"""Stage immutable four-way bounded mechanistic comparison on node06."""
import control as c
from pathlib import Path
R=Path(__file__).resolve().parent
B=c.BASE;P=B+'/experiments/dflash_lora_pilot_20260906';W=B+'/experiments/dflash_workload_transfer_20260908'
EXTRA=f'''export PYTHONPATH={c.REMOTE}/setup/runtime_r2:{c.REMOTE}:{P}:{W}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT={P}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={P}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={P}/setup/cache_safe_v1/triton
export SD_CONTEXT_MEAN={c.REMOTE}/mechanism/all_mean.pt'''
def main():
 stages=[]
 for variant,scale in [('original',0),('constant',1),('centered',-1),('full',0)]:
  stages.append(c.shell('math_probe_r2_'+variant,f'python math_eval.py --variant {variant} --count 8 --tag probe_r2',EXTRA+'\nexport SD_CONTEXT_SCALE='+str(scale)))
 c.sync()
 for stage in stages:c.c.submit(stage,gpus=1,minutes=12)
 c.c.state('math_eight_prompt_checks_submitted')
if __name__=='__main__':main()
