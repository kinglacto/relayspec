"""Only the bounded KiCad screen; no automatic large-scale evaluation."""
from launch_math_r2 import c,R,EXTRA
import json

def main():
 gate=json.loads((R/'validation/kicad_prompt_audit.json').read_text());assert gate['passed'] and gate['manual_audit_complete']
 assert json.loads((R/'validation/adapter.json').read_text())['passed']
 extra=EXTRA+'\nunset SD_CONTEXT_SCALE\nunset SD_CONTEXT_MEAN'
 stages=[]
 for target in ['base','kicad']:
  for side in ['ar','native']:
   stages.append(c.shell('kicad_probe_'+target+'_'+side,f'python kicad_eval.py --target {target} --side {side} --count 4 --tag probe --cap 8192',extra))
 c.c.reconcile();assert not __import__('json').loads((R.parents[1]/'turing_budget.json').read_text())['active_reservations']
 c.sync()
 for stage in stages:c.c.submit(stage,gpus=1,minutes=25)
 c.c.state('kicad_four_prompt_screen_submitted')
if __name__=='__main__':main()
