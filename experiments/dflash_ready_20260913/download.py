"""Pinned model downloads only; excludes optimizer/debug/training blobs. No jobs."""
from pathlib import Path
import requests,json,hashlib,concurrent.futures,time
ROOT=Path(__file__).resolve().parents[2];R=Path(__file__).resolve().parent
SPECS=[('AngelSlim/Qwen3-4B_eagle3','eagle3_qwen3_4b'),('AngelSlim/Qwen3-8B_eagle3','eagle3_qwen3_8b'),('manavgoel4/Qwen3-8B-gsm8k','qwen3_8b_loras/gsm8k'),('lovepon/Qwen3-8B-code_alpaca-lora','qwen3_8b_loras/codealpaca')]
def fetch(spec):
 repo,directory=spec;dst=ROOT/'model_staging'/directory;dst.mkdir(parents=True,exist_ok=True)
 meta=requests.get('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=30);meta.raise_for_status();meta=meta.json();rev=meta['sha'];files=[]
 for f in meta['siblings']:
  name=f['rfilename']
  if '/' in name or name.startswith('.') or name in ['optimizer.pt','scheduler.pt','training_args.bin'] or name.startswith('rng_state'):continue
  if not (name.endswith(('.json','.safetensors','.md','.txt','.jinja')) or name=='pytorch_model.bin'):continue
  target=dst/name;expected=f.get('lfs',{}).get('sha256');size=f.get('size')
  def digest(path):
   h=hashlib.sha256()
   with path.open('rb') as inp:
    for b in iter(lambda:inp.read(8*1024*1024),b''):h.update(b)
   return h.hexdigest()
  if target.exists() and (not size or target.stat().st_size==size) and (not expected or digest(target)==expected):pass
  else:
   tmp=target.with_suffix(target.suffix+'.partial')
   for attempt in range(5):
    try:
     offset=tmp.stat().st_size if tmp.exists() else 0
     with requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true',headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,45)) as resp:
      resp.raise_for_status();append=offset and resp.status_code==206
      with tmp.open('ab' if append else 'wb') as out:
       for chunk in resp.iter_content(4*1024*1024):out.write(chunk)
     if size:assert tmp.stat().st_size==size,(name,tmp.stat().st_size,size)
     if expected:assert digest(tmp)==expected,name
     tmp.replace(target);break
    except Exception:
     if attempt==4:raise
     time.sleep(2)
  files.append({'file':name,'bytes':target.stat().st_size,'sha256':digest(target)})
  print('READY',repo,name,target.stat().st_size,flush=True)
 (dst/'download_manifest.json').write_text(json.dumps({'repo':repo,'revision':rev,'files':files},indent=2));return repo
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(fetch,SPECS):print('COMPLETE',result,flush=True)
