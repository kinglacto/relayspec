"""Fetch only this campaign's measurements and summarize current completeness."""
from pathlib import Path
import subprocess,json,shlex,statistics
H=Path(__file__).resolve().parent;ROOT=H.parents[1];u=(ROOT/'username').read_text().strip()
remote='/scratch/node08/'+u+'/spec_decode/experiments/'+H.name
code='import pathlib,json; p=pathlib.Path('+repr(remote+'/measurements')+'); print(json.dumps({f.name:f.read_text() for f in p.glob("*.json")}))'
x=json.loads(subprocess.check_output(['ssh',u+'@turing.iiit.ac.in','python3 -c '+shlex.quote(code)],text=True))
(H/'measurements').mkdir(exist_ok=True);summary=[]
for name,raw in x.items():
 (H/'measurements'/name).write_text(raw);v=json.loads(raw);rows=v['rows'];summary.append(dict(pair='T2',task=v['task'],complete=v['complete'],prompts=len(rows),mean_tps=statistics.mean(r['mean_tps'] for r in rows),pooled_tps=sum(len(r['output_ids']) for r in rows)/sum(r['seconds'] for r in rows),inherited_rows=v['inherited_rows']))
summary+=json.loads((H/'t4_reuse_audit.json').read_text())['rows'];(H/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
