from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'experiments/dflash_auf_scaling_20260912'));import controller as c
c.reconcile();jobs=[]
for d,gid,pos in [('math','1dd8f2b1009069f3f3a4fc04f91742a3fd89aa1cad6fb5a6625dbc4ece1b41a5',192),('nanocoder','nanocoder/test/1502',131),('kicad','741c1d413ec0ada6a12041a08ab37570c7c5232d698f453dcdba99d0fde28f0a',104)]:
 remote='/tmp/yashas.kotre/spec_decode';script=f'cd {remote}\ntar xzf /home/yashas.kotre/spec_decode/transformers_20260912_code.tar.gz\n'
 for attn in ['sdpa_math']:
  script+=f'bash experiments/{R.name}/run.sh --domain {d} --dtype bfloat16 --suite audit_{attn} --attention {attn} --only-id {gid} --audit-token {pos} --max-tokens {pos+32}\n'
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=.25
  cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=15','--job-name=sd-tf-audit-'+d,'--output='+remote+'/experiments/'+R.name+'/setup/'+d+'_audit-%j.log','--wrap',script]
  jid=c.ssh(shlex.join(cmd)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=.25,max_runtime_seconds=900,family=R.name,status='submitted'));b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(domain=d,slurm_job_id=jid));print(jobs[-1],flush=True)
(R/'setup/audit_math_jobs.json').write_text(json.dumps(jobs,indent=2))
