"""Owned evaluation submissions only. No cancellation; STOP prevents submissions."""
import subprocess,json,time,shlex,fcntl,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
HOST=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
STATE=HERE/'dispatch_state.json'
state=json.loads(STATE.read_text()) if STATE.exists() else {}
def save():
 tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(STATE)
def remote(args):return subprocess.check_output(['ssh',HOST,shlex.join(args)],text=True).strip()
for_repeat=True
while for_repeat:
 if (HERE/'STOP').exists():print('Stopped by local flag',flush=True);break
 for loss,gate,node in [('mse','34157','node08'),('auf','34158','node08'),('decay7','34159','node09')]:
  if len(state.get(loss,{}).get('jobs',[]))==4:continue
  status=remote(['sacct','-j',gate,'-X','-n','-P','-o','State']).splitlines()
  if not status or status[0].split('|')[0]!='COMPLETED':continue
  cell=f'T1_identity_{loss}_n8192_e3';peer='node09' if node=='node08' else 'node08'
  source=f'/scratch/{node}/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913/runs/{cell}'
  dest=source.replace('/'+node+'/', '/'+peer+'/')
  if loss not in state:
   remote(['mkdir','-p',dest+'/export'])
   remote(['rsync','-a',source+'/export/',dest+'/export/'])
   state[loss]={'gate':gate,'jobs':[]};save()
  for w in range(len(state[loss]['jobs']),4):
   if (HERE/'STOP').exists():break
   target='node08' if w<2 else 'node09'
   script=f'/scratch/{target}/yashas.kotre/spec_decode/experiments/dflash_identity_20260915/eval_{loss}_{w}.sh'
   job=remote(['sbatch','--parsable',f'--job-name=id-{loss}-w{w}',f'--nodelist={target}','--gres=gpu:1','--cpus-per-task=6','--mem=60G','--time=00:45:00','--chdir=/tmp/yashas.kotre/spec_decode',f'--output=/tmp/yashas.kotre/spec_decode/experiments/dflash_identity_20260915/shard-%j.log',script]).split(';')[0]
   state[loss]['jobs'].append(dict(job=job,worker=w,node=target));save()
   p=ROOT/'turing_budget.json'
   with open(str(p)+'.lock','a') as f:
    fcntl.flock(f,fcntl.LOCK_EX);d=json.loads(p.read_text())
    for r in d['active_reservations']:
     if r['reservation_id']==f'identity-{loss}-shard{w}':r.update(slurm_job_id=job,node=target,status='SUBMITTED')
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,p)
   print(loss,w,job,flush=True)
 if all(len(state.get(l,{}).get('jobs',[]))==4 for l in ['mse','auf','decay7']):break
 time.sleep(30)
