"""Restore cancelled DAG using verified relocated target; never refit finished math models."""
import subprocess,shlex,json
from pathlib import Path
import queue_remaining as q
import controller as c
R=Path(__file__).resolve().parent
TARGET='/tmp/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/target'
def make(old,new,eval_only=False):
 s=(R/'setup'/f'{old}.sh').read_text()
 if eval_only:s=s.split('torchrun --standalone')[0]+'python eval_pair.py\n'
 s=s.replace('unset SD_CONTEXT_SCALE',f'export SD_TARGET_PATH={TARGET}\nexport PYTHONFAULTHANDLER=1\nunset SD_CONTEXT_SCALE')
 p=R/'setup'/f'{new}.sh';p.write_text(s)
 subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cat > '+q.c.REMOTE+'/setup/'+p.name)],input=p.read_bytes(),check=True)
if __name__=='__main__':
 assert (R/'validation/node06_migration_gate_audit.json').exists(),'Manual audit required before release'
 gates=json.loads((R/'validation/node06_migration_gate_audit.json').read_text())['jobs'];lanes=[gates,gates];ids=[]
 pairs=[(d,k) for d in ['math','kicad','nanocoder'] for k in ['maps_full','fusion_delta','body_r128']]
 for i,(d,k) in enumerate(pairs):
  done=i<2;stage='node06r2_'+('eval_' if done else 'full_')+d+'_'+k
  make('full_'+d+'_'+k,stage,done)
  j=q.submit(stage,2,40 if done else (240 if d=='kicad' else (75 if d=='math' else 120)),lanes[i%2],'afterok');lanes[i%2]=[j];ids.append(j)
 make('collect','node06r2_collect');q.submit('node06r2_collect',0,10,[x[0] for x in lanes],'afterok')
 (R/'setup/node06_tails.json').write_text(json.dumps(dict(tails=[x[0] for x in lanes],jobs=ids),indent=2))
