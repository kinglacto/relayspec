"""Pin and download actual BF16 target and one source-data shard locally first."""
from pathlib import Path
import json,urllib.request,concurrent.futures,hashlib,time
from huggingface_hub import hf_hub_download
R=Path(__file__).resolve().parent;MID='prometheus04/qwen3-4b-code-finetuned';REV='d2764efc3d65f80b2e6f4c5dd4e996718fe912dc';DREV='3a7a0a0636ec96e3c1ec42ebe79ade467caa040d'
def main():
 info=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+MID+'/revision/'+REV));files=[x['rfilename'] for x in info['siblings'] if x['rfilename']!='.gitattributes'];(R/'setup/publisher_api.json').write_text(json.dumps(info,indent=2))
 def get(f):
  p=R/'target'/f
  if p.exists():return str(p)
  p=hf_hub_download(MID,f,revision=REV,local_dir=R/'target');print('DOWNLOADED',f,flush=True);return p
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(get,files))
 ds=json.load(urllib.request.urlopen('https://huggingface.co/api/datasets/microsoft/rStar-Coder/revision/'+DREV));names=[x['rfilename'] for x in ds['siblings'] if x['rfilename'].startswith('synthetic_sft/') and x['rfilename'].endswith('.parquet')]
 (R/'setup/dataset_api.json').write_text(json.dumps(ds,indent=2));assert names
 for f in ['README.md',names[0]]:
  if not (R/'data/source'/f).exists():hf_hub_download('microsoft/rStar-Coder',f,repo_type='dataset',revision=DREV,local_dir=R/'data/source')
 (R/'setup/download.json').write_text(json.dumps({'target':MID,'revision':REV,'dataset':'microsoft/rStar-Coder','dataset_revision':DREV,'source_shard':names[0],'files':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((R/'target').rglob('*'))+list((R/'data/source').rglob('*')) if p.is_file() and '.cache' not in p.parts}},indent=2));print('DOWNLOAD_COMPLETE',flush=True)
if __name__=='__main__':main()
