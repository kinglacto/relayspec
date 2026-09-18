from pathlib import Path
import sys,json,subprocess,shlex
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
record=R/'setup/calibration_followup_jobs.json';assert not record.exists();jobs=[]
planp=R/'setup/launch_plan.json';plan=json.loads(planp.read_text())
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 task='probe_gradient_'+d;cmd=['/home/yashas.kotre/opsd/.venv/bin/python','experiments/dflash_ready_20260913/capture_gradient.py','--domain',d,'--out',f'experiments/dflash_ready_20260913/results/{d}_gradient.pt'];plan['tasks'].append(dict(id=task,platform='l40s',size='qwen4b',domain=d,point=5,method='probe',kind='standalone',gate=cmd,full=cmd,unresolved=[]))
planp.write_text(json.dumps(plan,indent=2))
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 remote='/tmp/yashas.kotre/spec_decode'
 for f in [R/'rank_calibration.py',R/'capture_gradient.py',planp]:subprocess.run(['scp',str(f),c.USER+'@turing.iiit.ac.in:/scratch/'+node+'/yashas.kotre/spec_decode/'+str(f.relative_to(root))],check=True)
 cmd='cd '+remote+' && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_ready_20260913/rank_calibration.py --domain '+d
 jid=c.ssh(shlex.join(['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--cpus-per-task=2','--mem=16G','--time=30','--job-name=sd-rank-calibration-'+d,'--output='+remote+f'/experiments/dflash_ready_20260913/setup/rank_calibration_{d}-%j.log','--wrap',cmd])).strip().split(';')[0];assert jid.isdigit();jobs.append(dict(domain=d,node=node,job=jid,kind='cpu_rank_calibration'));record.write_text(json.dumps(jobs,indent=2))
 subprocess.run(['python3',str(R/'launch_gate.py'),'probe_gradient_'+d,'--node',node,'--minutes','15'],check=True)
