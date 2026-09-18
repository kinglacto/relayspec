"""Collect completed/partial artifacts without submitting jobs or altering controls."""
from pathlib import Path
import subprocess,json,statistics
E=Path(__file__).resolve().parent;root=E.parents[1];host=(root/'username').read_text().strip()+'@turing.iiit.ac.in';rel=E.relative_to(root)
for node,part,folder in [('node08','p1','measurements'),('node09','p1','measurements'),('node08','p2','measurements')]:
 dest=E/part/folder;dest.mkdir(parents=True,exist_ok=True)
 subprocess.run(['scp','-q',f'{host}:/scratch/{node}/yashas.kotre/spec_decode/{rel}/{part}/{folder}/*.json',str(dest)])
for p in sorted(E.glob('p*/measurements/*.json')):
 x=json.loads(p.read_text());rows=x.get('rows',[r for rs in x.get('methods',{}).values() for r in rs]);print(p.name,x.get('complete'),len(rows))
