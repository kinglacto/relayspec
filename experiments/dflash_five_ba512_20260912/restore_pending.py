"""Restore five-BA dependency jobs; full runs stay held until bounded gates are audited."""
from pathlib import Path
import json,subprocess,shlex
import queue_remaining as q
import controller as c
R=Path(__file__).resolve().parent
q.c.REMOTE='/tmp/yashas.kotre/spec_decode/experiments/dflash_five_ba512_20260912'
c.REMOTE=q.c.REMOTE
TARGET='/tmp/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/target'
def make(old,new):
 s=(R/'setup'/f'{old}.sh').read_text().replace('unset SD_CONTEXT_SCALE',f'export SD_TARGET_PATH={TARGET}\nexport PYTHONFAULTHANDLER=1\nunset SD_CONTEXT_SCALE')
 p=R/'setup'/f'{new}.sh';p.write_text(s)
 subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cat > '+q.c.REMOTE+'/setup/'+p.name)],input=p.read_bytes(),check=True)
if __name__=='__main__':
 tails=json.loads((R.parent/'dflash_auf512_20260912/setup/continuation_tails.json').read_text())['tails']
 make('pca','resume_pca');p=q.submit('resume_pca',1,40,tails,'afterany');lanes=[[p],[p]];gates=[]
 pairs=[(d,k) for d in ['math','kicad','nanocoder'] for k in ['maps_r28','maps_r56','maps_r128']]
 for i,(d,k) in enumerate(pairs):
  name='check_'+d+'_'+k;make(name,'resume_'+name)
  j=q.submit('resume_'+name,2,20,lanes[i%2],'afterany');gates.append(j);lanes[i%2]=[j]
 lanes=[gates,gates]
 for i,(d,k) in enumerate(pairs):
  name='full_'+d+'_'+k;make(name,'resume_'+name)
  j=q.submit('resume_'+name,2,360 if d=='kicad' else 150,lanes[i%2],'afterany');c.ssh('scontrol hold '+j);lanes[i%2]=[j]
 make('collect','resume_collect');q.submit('resume_collect',0,10,[x[0] for x in lanes],'afterany')
