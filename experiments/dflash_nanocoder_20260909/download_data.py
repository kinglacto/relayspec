from pathlib import Path
import json,urllib.request,hashlib,concurrent.futures
R=Path(__file__).resolve().parent;api=json.loads((R/'setup/dataset_api.json').read_text());rev=api['sha']
def get(name):
 p=R/'dataset'/name;p.parent.mkdir(parents=True,exist_ok=True)
 with urllib.request.urlopen(f'https://huggingface.co/datasets/HuggingFaceH4/CodeAlpaca_20K/resolve/{rev}/{name}',timeout=90) as r:p.write_bytes(r.read())
 print(name,p.stat().st_size,flush=True);return {'file':name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
files=['README.md','create_dataset.py','dataset_infos.json','data/train-00000-of-00001.parquet','data/test-00000-of-00001.parquet']
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:records=list(p.map(get,files))
(R/'setup/dataset_manifest.json').write_text(json.dumps({'revision':rev,'files':records},indent=2))
