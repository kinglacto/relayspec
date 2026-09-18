from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
dtype=sys.argv[1] if len(sys.argv)>1 else 'bfloat16'
assert dtype in ['bfloat16','float32']
suite=sys.argv[2] if len(sys.argv)>2 else 'baseline'
assert suite in ['baseline','architectures','bf16_math']
domains=sys.argv[3:] or ['math','nanocoder','kicad']
c.reconcile();jobs=json.loads((R/'setup/jobs.json').read_text()) if (R/'setup/jobs.json').exists() else []
for d in domains:
 if any(j['domain']==d and j.get('dtype','bfloat16')==dtype and j.get('suite','baseline')==suite for j in jobs):continue
 minutes=90;remote='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=minutes/60
  cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time='+str(minutes),'--job-name=sd-tf-gate-'+d,'--output='+remote+'/setup/'+d+'-%j.log','--wrap','cd /tmp/yashas.kotre/spec_decode && tar xzf /home/yashas.kotre/spec_decode/transformers_20260912_code.tar.gz && bash '+remote+'/run.sh --domain '+d+' --phase gate --dtype '+dtype+' --suite '+suite+(' --attention sdpa_math' if suite=='bf16_math' else '')+(' --variants maps_full fusion_delta body_r128 maps_r28 maps_r56 maps_r128' if suite in ['architectures','bf16_math'] else '')]
  jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=minutes/60,max_runtime_seconds=minutes*60,family=R.name,status='submitted'))
  b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(slurm_job_id=jid,domain=d,phase='gate',node='node09',dtype=dtype,suite=suite));(R/'setup/jobs.json').write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True)
