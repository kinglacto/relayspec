from pathlib import Path
import sys,json,subprocess,shlex
R=Path(__file__).resolve().parent;root=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
p=R/'setup/gradient_analysis_jobs.json';assert not p.exists();jobs=[];gates=json.loads((R/'setup/gate_jobs.json').read_text())
for d,node in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 parent=next(x['slurm_job_id'] for x in gates if x['task']=='probe_gradient_'+d)
 f=R/'analyze_gradient.py';subprocess.run(['scp',str(f),c.USER+'@turing.iiit.ac.in:/scratch/'+node+'/yashas.kotre/spec_decode/'+str(f.relative_to(root))],check=True)
 remote='/tmp/yashas.kotre/spec_decode';cmd='cd '+remote+' && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_ready_20260913/analyze_gradient.py --domain '+d
 jid=c.ssh(shlex.join(['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--cpus-per-task=2','--mem=16G','--time=15','--dependency=afterok:'+parent,'--kill-on-invalid-dep=yes','--job-name=sd-gradient-analysis-'+d,'--output='+remote+f'/experiments/dflash_ready_20260913/setup/gradient_analysis_{d}-%j.log','--wrap',cmd])).strip().split(';')[0];assert jid.isdigit();jobs.append(dict(slurm_job_id=jid,domain=d,parent=parent,node=node,kind='cpu_gradient_analysis'));p.write_text(json.dumps(jobs,indent=2));print(jid,d)
