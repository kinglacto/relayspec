"""Copy small scientific results only; accept monotonic append progress, preserve conflicts."""
from pathlib import Path
import subprocess,shlex,json
R=Path(__file__).resolve().parents[1]
patterns=['runs/*/summary.json','runs/*/progress.json','measurements/*.json','geometry/*/summary.json','serving_measurements/*.json','cache/*/summary.json','t4/fits/*/summary.json','t4/body_fits/*/summary.json','t4/measurements/*.json','t1_eagle/measurements/*.json']
conflicts=[];n=0
for node in ['node08','node09']:
 remote='/scratch/'+node+'/yashas.kotre/spec_decode/experiments/'+R.name
 code='from pathlib import Path;import json;r=Path('+repr(remote)+');print(json.dumps({str(p.relative_to(r)):p.read_text() for pattern in '+repr(patterns)+' for p in r.glob(pattern) if p.is_file()}))'
 payload=json.loads(subprocess.check_output(['ssh','yashas.kotre@turing.iiit.ac.in','python3 -c '+shlex.quote(code)],text=True))
 for rel,raw in payload.items():
  try:new=json.loads(raw)
  except json.JSONDecodeError:continue # actively written file, collect next interval
  dst=R/rel;snapshot=R/'results'/node/rel;snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_text(raw)
  if dst.exists():
   old=json.loads(dst.read_text())
   if old!=new:
    a=old if isinstance(old,list) else old.get('rows');b=new if isinstance(new,list) else new.get('rows')
    append=isinstance(a,list) and isinstance(b,list) and len(a)<=len(b) and a==b[:len(a)]
    if not append and dst.name!='progress.json':conflicts.append(rel);continue
  dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text(raw);n+=1
(R/'results/live_collection.json').write_text(json.dumps({'files':n,'conflicts_preserved':conflicts},indent=2)+'\n')
print(n,'files;',len(conflicts),'conflicts',conflicts)
