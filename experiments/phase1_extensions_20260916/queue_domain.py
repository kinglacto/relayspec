"""A domain uses at most two GPUs: fit -> (capture + MLP eval) -> fit -> EAGLE eval."""
import json,sys,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent;domain,node=sys.argv[1:];out=E/f'{domain}_chain.json';assert not out.exists()
chain={}
def submit(stage,gpus,minutes,args,dependency=None):
 cmd=['python3',str(E/'submit.py'),'--node',node,'--name',f'p1_{domain}_{stage}','--gpus',str(gpus),'--minutes',str(minutes)]
 if dependency:cmd+=['--dependency',dependency]
 subprocess.run(cmd+args,check=True)
 job=json.loads((E/'launches.json').read_text())[-1]['job_id'];chain[stage]=job;out.write_text(json.dumps(chain,indent=2)+'\n');return job
fit=submit('mlp_fit',2,15,['train_mlp',domain])
cap=submit('eagle_capture',1,60 if domain=='kicad' else 30,['capture_eagle',domain],fit)
me=submit('mlp_eval',1,90 if domain=='kicad' else 20,['eval_mlp',domain],fit)
ef=submit('eagle_fit',2,15,['train_eagle',domain],cap+':'+me)
submit('eagle_eval',1,180 if domain=='kicad' else 30,['eval_eagle',domain],ef)
