import queue_remaining as q
import control as c
import json
R=q.R
jobs=json.loads((R/'setup/jobs.json').read_text());known={x['stage']:x['slurm_job_id'] for x in jobs}
def sub(stage,gpus,minutes,parents):
 return known.get(stage) or q.submit(stage,gpus,minutes,parents,'afterok')
bound=sub('bounded_train',2,20,[])
gates=[];parent=[bound]
for d,o in [('math','auf'),('math','ce'),('kicad','auf'),('nanocoder','auf'),('kicad','ce'),('nanocoder','ce')]:
 jid=sub('gate_'+d+'_'+o,1,20,parent);gates.append(jid);parent=[jid]
# Full-scale jobs are submitted held until manual bounded audit; resource predecessors allow two lanes.
parents=gates+['31466','31467','31468'];lanes=[parents,parents]
for i,(d,o) in enumerate([('kicad','auf'),('kicad','ce'),('math','auf'),('math','ce'),('nanocoder','auf'),('nanocoder','ce')]):
 jid=sub('full_'+d+'_'+o,2,100 if d=='kicad' else 35,lanes[i%2]);c.c.ssh('scontrol hold '+jid);lanes[i%2]=[jid]
print('FULL_JOBS_HELD_FOR_GATE_AUDIT',flush=True)
