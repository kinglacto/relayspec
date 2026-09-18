import control as c
from pathlib import Path
R=Path(__file__).resolve().parent;P=c.BASE+'/experiments/dflash_lora_pilot_20260906'
EXTRA=f'''export PYTHONPATH={c.REMOTE}:{P}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export OMP_NUM_THREADS=1
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK'''
if __name__=='__main__':
 stages=[]
 for d in ['math','kicad','rust','cs']:
  stage='gate_'+d;c.shell(stage,f'python capture.py --domain {d} --count 2\npython probe.py --domain {d} --gate',EXTRA);stages.append(stage)
 c.sync()
 for stage in stages:c.c.submit(stage,minutes=15)
