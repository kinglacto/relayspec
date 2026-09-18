"""Prepare staged correctness gates and counterbalanced four-worker evaluation."""
from pathlib import Path
import control as c
from launch import EXTRA
variants=['native','training_mean','bias','fusion_r56','bias_fusion']
def prepare(workers=4):
 for dom in ['math','kicad']:
  gate_workers=range(workers) if dom=='kicad' else [None]
  for gw in gate_workers:
   cmds=[]
   suffix=f'_part{gw}' if gw is not None else ''
   extra=f' --worker {gw} --workers {workers}' if gw is not None else ''
   for v in variants:
    side='native' if v=='native' else 'mapped'
    cmds+=[f'python evaluate.py --model-tag {dom} --variant {v} --tag probe --count 8'+extra,f'python agreement.py --measurement measurements/{dom}_probe_{v}/{side}{suffix}.json --reference setup/ar_{dom}.json --output validation/exact_{dom}_{v}{suffix}.json']
   name='eval_gate_'+dom+(f'_n{workers}_{gw}' if gw is not None else '')
   c.shell(name,'\n'.join(cmds),EXTRA+'\nexport SD_DOMAIN='+dom)
  for worker in range(workers):
   order=variants[worker:]+variants[:worker];cmds=[f'python evaluate.py --model-tag {dom} --variant {v} --tag full --count 128 --worker {worker} --workers {workers}' for v in order]
   c.shell(f'eval_{dom}_n{workers}_{worker}','\n'.join(cmds),EXTRA+'\nexport SD_DOMAIN='+dom)
if __name__=='__main__':prepare();c.sync()
