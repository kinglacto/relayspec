import control as c,json
from launch import EXTRA
from queue_remaining import submit
for d in ['math','kicad','nanocoder']:
 command=f'export SD_DOMAIN={d}\npython -c "import json;assert json.load(open(\'validation/loss.json\'))[\'passed\'];assert json.load(open(\'validation/body_check_{d}.json\'))[\'passed\']"\ntorchrun --standalone --nproc_per_node=2 train.py --kind fusion_r56 --tag {d} --epochs 4 --max-steps 2000 --snapshot-every 500\npython validate_export.py --tag {d}\npython evaluate.py --gate --final --variant hybrid\npython eval_pair.py'
 c.shell('run_'+d,command,EXTRA)
c.shell('collect','python collect.py',EXTRA)
c.sync()
gate=next(x['slurm_job_id'] for x in json.loads((c.R/'setup/jobs.json').read_text()) if x['stage']=='bounded_gate')
m=submit('run_math',2,55,[gate],'afterok');k=submit('run_kicad',2,120,[gate],'afterok');n=submit('run_nanocoder',2,65,[m],'afterok');z=submit('collect',0,10,[k,n],'afterok')
c.c.write(c.R/'setup/handoff.json',{'gate':gate,'math':m,'kicad':k,'nanocoder':n,'collect':z,'maximum_gpus':4,'training_and_eval_queued':True})
