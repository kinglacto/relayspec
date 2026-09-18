"""Collect and merge retained and resumed rows without rewriting original artifacts."""
from pathlib import Path
import subprocess,json,hashlib
E=Path(__file__).resolve().parent;ROOT=E.parents[2];rel=str(E.relative_to(ROOT));host=(ROOT/'username').read_text().strip()+'@turing.iiit.ac.in'
(E/'measurements').mkdir(exist_ok=True);(E/'merged').mkdir(exist_ok=True)
for node in ['node09','node07']:
 subprocess.run(['rsync','-a',f'{host}:/scratch/{node}/yashas.kotre/spec_decode/{rel}/measurements/',str(E/'measurements')+'/'],check=True)
inv=json.loads((E/'inventory.json').read_text());summary=[]
for name in inv['remaining']:
 byid={};files=[]
 for directory in [E.parent/'measurements',E/'measurements']:
  for p in sorted(directory.glob(f'kicad_bfloat16_full_{name}_part*.json')):
   d=json.loads(p.read_text());files.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
   for row in d['methods']['probe']:
    key=row['group_id'];assert key not in byid,(name,key);byid[key]=row
 rows=list(byid.values());done=len(rows)==128;assert len(rows)<=128
 if done:(E/'merged'/f'{name}.json').write_text(json.dumps(dict(complete=True,rows=rows,sources=files),indent=2))
 summary.append(dict(name=name,completed=len(rows),complete=done))
(E/'progress.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
