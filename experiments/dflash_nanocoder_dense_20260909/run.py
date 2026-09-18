"""Single dense fit and matched evaluation, within four assistant GPUs."""
import json,time
from pathlib import Path
import control as c
from launch import submit
R=Path(__file__).resolve().parent
def launch(name,command,gpus,minutes):
    known={j['stage']:j['slurm_job_id'] for j in json.loads((R/'setup/jobs.json').read_text())}
    return known[name] if name in known else submit(name,command,gpus,minutes)
def wait(ids,seconds):
    while True:
        raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw')
        states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids}
        print(states,flush=True)
        if any(v[0].split()[0] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'} for v in states.values()):
            c.c.reconcile();raise RuntimeError(states)
        if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):
            c.c.reconcile();return
        time.sleep(seconds)
if __name__=='__main__':
    assert json.loads((R/'validation/scale_authorized.json').read_text())['passed']
    ids=[launch('train_dense','torchrun --standalone --nproc_per_node=2 train.py --tag expanded --output-tag dense --count 18016 --kind fusion_r56 --epochs 3',2,180)]
    wait(ids,600)
    ids=[launch('eval_'+tag,command,1,20) for tag,command in [
        ('dense','python evaluate_variants.py --variant fusion_r56 --model-tag dense --tag dense'),
        ('sparse','python evaluate_variants.py --variant fusion_r56 --model-tag sparse --tag sparse'),
        ('native','python evaluate_variants.py --variant native --tag matched')]]
    wait(ids,300)
    wait([launch('probe_dense','python probe.py --checkpoint dense',1,10)],120)
    print('FULL_COMPLETE',flush=True)
