"""User-approved 24-cell reduction; preserve running/results, rewire pending DAG."""
import json,re,shlex,fcntl
from pathlib import Path
import controller as c
R=Path(__file__).resolve().parent
jobs=json.loads((R/'setup/jobs.json').read_text())
raw=c.ssh('sacct -X -n -P -j '+','.join(x['slurm_job_id'] for x in jobs)+' --format=JobID,State')
states=dict(line.split('|')[:2] for line in raw.splitlines() if line.strip())
def keep(x):
 m=re.fullmatch(r'fit_(math|kicad|nanocoder)_n(\d+)_a(\d+)',x['stage'])
 return not m or int(m[2])==4096 or int(m[3])==32
excluded=[x for x in jobs if not keep(x)]
assert len(excluded)==36 and all(states[x['slurm_job_id']]=='PENDING' for x in excluded)
retained=[x for x in jobs if keep(x)]
running=[x for x in retained if states[x['slurm_job_id']]=='RUNNING'];assert len(running)<=2
pending=[x['slurm_job_id'] for x in jobs if states[x['slurm_job_id']]=='PENDING']
archive=R/'setup/grid_before_reduction.json'
assert not archive.exists(),'Reduction already started; inspect audit before retry'
archive.write_text((R/'setup/grid.json').read_text());(R/'setup/jobs_before_reduction.json').write_text(json.dumps(jobs,indent=2))
print(c.ssh('scontrol hold '+','.join(pending)),flush=True)
print(c.ssh('scancel '+','.join(x['slurm_job_id'] for x in excluded)),flush=True)
# Update remote collector before releasing any dependency.
for name in ['collect.py','queue_grid.py']:
 script='from pathlib import Path;Path('+repr(name)+').write_text('+repr((R/name).read_text())+')'
 print(c.remote(script),flush=True)
tails=[x['slurm_job_id'] for x in running]+[None]*(2-len(running));by_stage={x['stage']:x for x in retained};gated=set();i=0
changes={}
def rewire(x,parents):
 parents=list(dict.fromkeys(p for p in parents if p));jid=x['slurm_job_id']
 dependency='afterany:'+':'.join(parents) if parents else ''
 print(c.ssh('scontrol update JobId='+jid+' Dependency='+shlex.quote(dependency)),flush=True)
 x['depends_on']=parents;x['dependency_condition']='afterany';changes[jid]=parents
for x in retained:
 if not x['stage'].startswith('fit_') or states[x['slurm_job_id']]!='PENDING':continue
 m=re.fullmatch(r'fit_(.+)_n(\d+)_a(\d+)',x['stage']);domain,n,a=m.groups();lane=i%2;i+=1
 gate=by_stage[f'gate_{domain}_a{a}'];gid=gate['slurm_job_id']
 if states[gid]=='PENDING' and gid not in gated:
  rewire(gate,[tails[lane]]);gated.add(gid)
 parents=[tails[lane]]+([gid] if states[gid]!='COMPLETED' else [])
 rewire(x,parents);tails[lane]=x['slurm_job_id']
fits=[x['slurm_job_id'] for x in retained if x['stage'].startswith('fit_')]
collector=by_stage['collect'];rewire(collector,fits)
with (c.ROOT/'turing_budget.json').open('r+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);b=json.load(lock)
 for x in b['active_reservations']:
  if x.get('slurm_job_id') in changes:x['depends_on']=changes[x['slurm_job_id']]
 lock.seek(0);json.dump(b,lock,indent=2);lock.write('\n');lock.truncate()
(R/'setup/jobs.json').write_text(json.dumps(retained,indent=2))
g=json.loads(archive.read_text());g.update(fits=fits,cells=24,cancelled_job_ids=[x['slurm_job_id'] for x in excluded],scope='anchor sweep at 4096 + size sweep at 32 anchors')
g['reservations']=[x for x in g['reservations'] if x['n']==4096 or x['anchors']==32]
(R/'setup/grid.json').write_text(json.dumps(g,indent=2))
(R/'setup/reduction_audit.json').write_text(json.dumps({'cancelled':g['cancelled_job_ids'],'preserved_running':[x['slurm_job_id'] for x in running],'rewired':changes},indent=2))
for name in ['jobs.json','grid.json','reduction_audit.json']:
 c.remote('from pathlib import Path;Path('+repr('setup/'+name)+').write_text('+repr((R/'setup'/name).read_text())+')')
c.reconcile()
release=[x['slurm_job_id'] for x in retained if states[x['slurm_job_id']]=='PENDING']
print(c.ssh('scontrol release '+','.join(release)),flush=True)
print('REDUCED',len(excluded),'cancelled;',len(fits),'new-fit jobs including completed/running; 3 reused')
