"""Restore five-BA dependency jobs; full runs stay held until bounded gates are audited."""
from pathlib import Path
import json,subprocess,shlex
import queue_remaining as q
import controller as c
R=Path(__file__).resolve().parent
q.c.REMOTE='/tmp/yashas.kotre/spec_decode/experiments/dflash_five_ba512_20260912_recovered'
c.REMOTE=q.c.REMOTE
TARGET='/tmp/yashas.kotre/spec_decode/experiments/dflash_auf512_20260912/setup/recovered_target'
def make(old,new):
 s=(R/'setup'/f'{old}.sh').read_text().replace('dflash_five_ba512_20260912','dflash_five_ba512_20260912_recovered').replace('unset SD_CONTEXT_SCALE',f'export SD_TARGET_PATH={TARGET}\nexport PYTHONFAULTHANDLER=1\nunset SD_CONTEXT_SCALE')
 p=R/'setup'/f'{new}.sh';p.write_text(s)
 subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('cat > '+q.c.REMOTE+'/setup/'+p.name)],input=p.read_bytes(),check=True)
if __name__=='__main__':
 tails=json.loads((R.parent/'dflash_auf512_20260912/setup/recovery_tails.json').read_text())['tails']
 make('pca','recovered_pca');p=q.submit('recovered_pca',1,20,tails,'afterok');lanes=[[p],[p]];gates=[]
 pairs=[(d,k) for d in ['math','kicad','nanocoder'] for k in ['maps_r28','maps_r56','maps_r128']]
 for i,(d,k) in enumerate(pairs):
  name='check_'+d+'_'+k;make(name,'recovered_'+name)
  j=q.submit('recovered_'+name,2,10,lanes[i%2],'afterok');gates.append(j);lanes[i%2]=[j]
 lanes=[gates,gates]
 for i,(d,k) in enumerate(pairs):
  name='full_'+d+'_'+k;make(name,'recovered_'+name)
  j=q.submit('recovered_'+name,2,150 if d=='kicad' else 55,lanes[i%2],'afterok');c.ssh('scontrol hold '+j);lanes[i%2]=[j]
 make('collect','recovered_collect');q.submit('recovered_collect',0,10,[x[0] for x in lanes],'afterok')
