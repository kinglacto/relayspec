"""Bounded stage-two checks, followed by explicit validated full launch."""
import control as c
from pathlib import Path
R=Path(__file__).resolve().parent
D=c.BASE+'/experiments/dflash_coding_diagnosis_20260909';OLD=c.BASE+'/experiments/dflash_lora_pilot_20260906'
EXTRA=f'''export PYTHONPATH={D}:{OLD}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export OMP_NUM_THREADS=1
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK'''
if __name__=='__main__':
 import sys,json
 full='--full' in sys.argv
 if full:assert json.loads((R/'validation/scale_gate.json').read_text())['passed']
 stages=[]
 for d in ['math','kicad','rust','cs']:
  s=('full_' if full else 'gate_')+d
  commands=f'python {D}/capture.py --domain {d} --base-counterfactual --destination {c.REMOTE} --count {32 if full else 2}\npython interpret.py --domain {d}'+('' if full else ' --gate')
  if d=='math':commands+='\npython geometry.py'
  c.shell(s,commands,EXTRA);stages.append(s)
 c.sync();c.c.reconcile()
 for s in stages:c.c.submit(s,minutes=25 if full else 10)
