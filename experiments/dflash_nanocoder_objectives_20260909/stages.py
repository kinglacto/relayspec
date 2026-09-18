from pathlib import Path
import control as c
from launch import EXTRA
variants=['native','uniform','decay7','auf']
def command(v,tag,extra):
 kind='native' if v=='native' else 'fusion_r56'
 return f'python evaluate_variants.py --variant {kind} --model-tag {v} --tag {tag} {extra}'
def prepare(workers=4):
 cmds=[]
 for v in variants:
  kind='native' if v=='native' else 'fusion_r56';side='native' if v=='native' else 'mapped'
  cmds+=[command(v,'gate_'+v,'--count 8'),f'python agreement.py --measurement measurements/gate_{v}_{kind}/{side}.json --reference setup/ar_reference.json --output validation/exact_{v}.json']
 c.shell('eval_gate_v2','\n'.join(cmds),EXTRA)
 for worker in range(workers):
  order=variants[worker:]+variants[:worker]
  cmds=[command(v,'matched' if v=='native' else v,f'--count 128 --worker {worker} --workers {workers}') for v in order]
  c.shell('eval_n'+str(workers)+'_'+str(worker),'\n'.join(cmds),EXTRA)
 for v in ['decay7','auf']:c.shell('probe_'+v,'python probe.py --checkpoint '+v,EXTRA)
if __name__=='__main__':prepare();c.sync()
