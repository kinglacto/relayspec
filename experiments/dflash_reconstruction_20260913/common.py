from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
PAIR=ROOT/'model_staging/dflash_qwen3_4b'
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
