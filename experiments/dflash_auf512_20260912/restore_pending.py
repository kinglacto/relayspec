"""Continue only unfinished work; independent lanes use afterany to avoid cancellation cascades."""
import json,shlex,subprocess
from pathlib import Path
import queue_remaining as q
import controller as c
R=Path(__file__).resolve().parent

def make(d,k,stage):
 s=(R/'setup'/f'node06r2_full_{d}_{k}.sh').read_text();header=s.split('torchrun --standalone')[0]
 check=f"import json;from pathlib import Path;p=Path('modules/{d}_{k}/{k}/summary.json');raise SystemExit(0 if p.exists() and json.loads(p.read_text()).get('optimizer_steps')==2000 else 1)"
 body=s[len(header):];s=header+'if python -c '+shlex.quote(check)+'; then\n echo "Final training checkpoint exists; skipping training"\nelse\n '+body.split('\n')[0]+'\nfi\n'+'\n'.join(body.split('\n')[1:])+'\n'
 p=R/'setup'/f'{stage}.sh';p.write_text(s)
 subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cat > '+q.c.REMOTE+'/setup/'+p.name)],input=p.read_bytes(),check=True)

def change_dependency(j,parent):
 c.ssh('scontrol update JobId='+j+' Dependency=afterany:'+parent)
 # Keep reservation graph consistent with the actual scheduler dependency.
 for path in [R/'setup/jobs.json',c.ROOT/'turing_budget.json']:
  x=json.loads(path.read_text());rows=x if isinstance(x,list) else x['active_reservations']
  for a in rows:
   if a.get('slurm_job_id')==j:a['depends_on']=[parent];a['dependency_condition']='afterany'
  path.write_text(json.dumps(x,indent=2)+'\n')
if __name__=='__main__':
 make('kicad','fusion_delta','continue_kicad_fusion');f=q.submit('continue_kicad_fusion',2,45,['31879'],'afterany')
 change_dependency('31881',f);change_dependency('31883','31881')
 make('kicad','body_r128','continue_kicad_body');b=q.submit('continue_kicad_body',2,300,['32049'],'afterany')
 make('nanocoder','fusion_delta','continue_nanocoder_fusion');n=q.submit('continue_nanocoder_fusion',2,120,[b],'afterany')
 p=R/'setup/continue_collect.sh';p.write_text((R/'setup/node06r2_collect.sh').read_text())
 subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cat > '+q.c.REMOTE+'/setup/'+p.name)],input=p.read_bytes(),check=True)
 q.submit('continue_collect',0,10,['31883',n],'afterany')
 (R/'setup/continuation_tails.json').write_text(json.dumps({'tails':['31883',n]},indent=2))
