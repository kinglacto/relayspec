from pathlib import Path
import subprocess,sys,json,time,os
R=Path(__file__).resolve().parent
p=R/'validation/mirror_node07.json'
while not p.exists():time.sleep(60)
assert json.loads(p.read_text())['passed']
code="""import control as c
from launch import EXTRA
cmd='python gate.py\\ntorchrun --standalone --nproc_per_node=2 train.py --objective auf --tag expanded --output-tag node07_check_auf --count 32 --kind fusion_r56 --epochs 1 --max-steps 2\\ntorchrun --standalone --nproc_per_node=2 train.py --objective auf --tag expanded --output-tag auf --count 18016 --kind fusion_r56 --epochs 3'
c.shell('train_auf_node07',cmd,EXTRA)
c.sync()
j=c.access()
try:print(c.c.remote(\"from pathlib import Path\\np=Path('features');p.mkdir(exist_ok=True)\\nfor n in ['expanded','probe_all']:\\n t=p/n\\n if not t.exists():t.symlink_to('../../dflash_nanocoder_scale_20260909/features/'+n,target_is_directory=True)\\nassert Path('features/expanded/00000.pt').is_file()\"))
finally:c.c.ssh('scancel '+j)
c.c.submit('train_auf_node07',gpus=2,minutes=120)
"""
records=json.loads((R/'setup/jobs.json').read_text())
if not any(j['stage']=='train_auf_node07' for j in records):subprocess.run(['python3','-c',code],cwd=R,env={**os.environ,'SD_NODE':'node07'},check=True)
# Local controllers stay finite; the four-GPU ledger spans both nodes.
q=subprocess.Popen(['python3',str(R/'queue_training.py')],stdout=open(R/'setup/training_queue.log','a'),stderr=subprocess.STDOUT)
p=subprocess.Popen(['python3',str(R/'finish_standalone.py')],stdout=open(R/'setup/standalone_controller.log','a'),stderr=subprocess.STDOUT)
(R/'setup/local_controllers.json').write_text(json.dumps({'queue_pid':q.pid,'standalone_pid':p.pid},indent=2)+'\n')
print('CONTROLLERS_STARTED',q.pid,p.pid,flush=True)
