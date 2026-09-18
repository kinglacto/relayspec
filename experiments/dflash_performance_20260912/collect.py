from pathlib import Path
import json,sys,shlex
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
script='from pathlib import Path;import json;p=Path("/scratch/node09/yashas.kotre/spec_decode/experiments/dflash_performance_20260912");print(json.dumps({str(x.relative_to(p)):x.read_text() for folder in ["measurements","validation"] for x in (p/folder).rglob("*") if x.is_file() and x.suffix in [".json",".jsonl"]}))'
for rel,s in json.loads(c.ssh('python3 -c '+shlex.quote(script))).items():
 p=R/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
for p in sorted((R/'measurements').glob('*/*.json')):
 x=json.loads(p.read_text());print(p.parent.name,p.name,'complete',x['complete'],'tps',round(x['tokens_per_second'],2),'old-exact',sum(z['exact'] for z in x['reference_agreement']),len(x['rows']))
