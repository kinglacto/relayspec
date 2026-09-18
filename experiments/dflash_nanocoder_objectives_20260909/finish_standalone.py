"""Finite continuation through final standalone measurements; fail closed."""
from pathlib import Path
import subprocess,json,time,sys,re
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R));import controller as c
N=R.name;S='dflash_steering_20260909'
def run(f,code):return subprocess.check_output(['python3','-c',code],cwd=ROOT/'experiments'/f,text=True)
def jobs(f):return json.loads((ROOT/'experiments'/f/'setup/jobs.json').read_text())
def launch(f,stage,gpus,minutes):
 known=[x for x in jobs(f) if x['stage']==stage]
 if known:return known[-1]['slurm_job_id']
 out=run(f,f'import controller as c;c.submit({stage!r},gpus={gpus},minutes={minutes})');print(out,flush=True);return out.strip().split()[-1]
def wait(ids,interval=600):
 while True:
  raw=c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print('STATES',states,flush=True)
  if any(v[0].split()[0] in ['FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED'] for v in states.values()):c.reconcile();raise RuntimeError(states)
  if len(states)==len(ids) and all(v[0]=='COMPLETED' for v in states.values()):c.reconcile();return
  time.sleep(interval)
def main():
 # The sparse admission controller submits remaining fits when slots free.
 while not all(any(j['stage']==stage for j in jobs(f)) for f,stage in [(N,'train_decay7'),(N,'train_auf_node07'),(S,'train_math'),(S,'train_kicad')]):time.sleep(600)
 ids=[next(j['slurm_job_id'] for j in jobs(f) if j['stage']==stage) for f,stage in [(N,'train_decay7'),(N,'train_auf_node07'),(S,'train_math'),(S,'train_kicad')]];wait(ids)
 if not (R/'validation/eval_mirror_node07.json').exists():subprocess.run(['python3','handover_eval.py'],cwd=R,check=True)
 # Match evaluation parallelism to available identical GPUs; each prompt's
 # variants remain in one allocation. Avoid a long fourth shard queued behind
 # three long running shards when another user occupies one GPU.
 node=c.ssh('scontrol show node node07')
 cfg=re.search(r'CfgTRES=.*?gres/gpu=(\d+)',node);alloc=re.search(r'AllocTRES=.*?gres/gpu=(\d+)',node)
 free=int(cfg.group(1))-(int(alloc.group(1)) if alloc else 0);workers=min(4,max(2,free))
 if (R/'setup/eval_execution.json').exists():workers=json.loads((R/'setup/eval_execution.json').read_text())['workers']
 for f in [N,S]:
  (ROOT/'experiments'/f/'setup/eval_execution.json').write_text(json.dumps({'workers':workers,'available_gpus_at_planning':free,'reason':'same physical worker per prompt across variants; avoid stranded fourth long shard; global evaluation size remains128'},indent=2)+'\n')
  print(run(f,f'import stages;stages.prepare({workers})'),flush=True)
 # Copy only source/recipes/small setup, then make immutable reference links.
 for f in [N,S]:print(run(f,'import control as c;c.sync()'),flush=True)
 print(run(N,"import control as c\nj=c.access()\ntry: print(c.c.remote(\"from pathlib import Path\\np=Path('exports/uniform');p.parent.mkdir(exist_ok=True)\\nif not p.exists():p.symlink_to('../../dflash_nanocoder_dense_20260909/exports/dense',target_is_directory=True)\\nassert (p/'fusion_r56/model.safetensors').exists()\"))\nfinally:c.c.ssh('scancel '+j)"),flush=True)
 gate=[launch(N,'eval_gate_v2',1,30),launch(S,'eval_gate_math',1,20)]
 probes=[launch(N,'probe_'+v,1,15) for v in ['decay7','auf']]
 wait(gate+probes,300)
 gate=[launch(S,f'eval_gate_kicad_n{workers}_{i}',1,30) for i in range(workers)]
 wait(gate,300)
 for f in [N,S]:print(run(f,"from fetch import fetch;fetch(['validation'])"),flush=True)
 for name in ['native','uniform','decay7','auf']:assert json.loads((R/'validation'/('exact_'+name+'.json')).read_text())['passed']
 for dom in ['math','kicad']:
  for v in ['native','training_mean','bias','fusion_r56','bias_fusion']:
   suffixes=[f'_part{i}' for i in range(workers)] if dom=='kicad' else ['']
   results=[json.loads((ROOT/'experiments'/S/'validation'/f'exact_{dom}_{v}{suffix}.json').read_text()) for suffix in suffixes]
   assert all(x['passed'] for x in results) and sum(x['requests'] for x in results)==8
 print('STANDALONE_GATES_READY_FOR_MANUAL_AUDIT',flush=True)
 while not (R/'validation/final_eval_release.json').exists():time.sleep(60)
 assert json.loads((R/'validation/final_eval_release.json').read_text())['passed']
 # Every full condition uses all128 prompts, partitioned over four workers.
 # Admit short studies as long KiCad shards finish; retain one allocation for
 # every prompt's complete variant sequence. No additional GPU reservations.
 pending=[(f,prefix+str(i),minutes) for f,prefix,minutes in [(S,f'eval_kicad_n{workers}_',180),(S,f'eval_math_n{workers}_',30),(N,f'eval_n{workers}_',30)] for i in range(workers)];running={}
 while pending or running:
  c.reconcile()
  while pending and len(running)<4:
   f,name,minutes=pending[0];known=any(j['stage']==name for j in jobs(f));budget=json.loads((ROOT/'turing_budget.json').read_text())
   if not known and sum(x['gpu_count'] for x in budget['active_reservations'])>=4:break
   pending.pop(0);running[launch(f,name,1,minutes)]=(f,name)
  released=False
  if running:
   raw=c.ssh('sacct -n -P -j '+','.join(running)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in running};print('FULL_EVAL',states,flush=True)
   for jid,v in states.items():
    if v[0]=='COMPLETED':del running[jid];released=True
    elif v[0].split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:c.reconcile();raise RuntimeError((running[jid],v))
  if pending and released:continue
  if pending or running:
   # Long shards need sparse checks; short follow-on jobs refill sooner.
   time.sleep(1200 if len(running)==4 and all('eval_kicad' in v[1] for v in running.values()) else 300)
 c.reconcile()
 for f in [N,S]:print(run(f,"from fetch import fetch;fetch(['measurements','modules','results','validation','setup'])"),flush=True)
 for f,programs in [(S,['collect.py','report.py']),(N,['merge_parts.py','collect.py','report.py'])]:
  for program in programs:subprocess.run(['python3',program],cwd=ROOT/'experiments'/f,check=True,stdout=open(ROOT/'experiments'/f/'setup'/('final_'+program+'.log'),'w'))
 for tag in ['decay7','auf']:subprocess.run(['python3','analyze_probe.py','--checkpoint',tag],cwd=R,check=True,stdout=open(R/'setup'/('analysis_'+tag+'.log'),'w'))
 subprocess.run(['python3','compare_uniform.py'],cwd=R,check=True,stdout=open(R/'setup/paired_uniform.log','w'))
 subprocess.run(['python3','report.py'],cwd=R,check=True)
 print('STANDALONE_COMPLETE',flush=True)
if __name__=='__main__':main()
