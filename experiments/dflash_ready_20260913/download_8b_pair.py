"""Recover unreadable node12 assets from pinned upstream; resumable verified files."""
from pathlib import Path
import requests,json,hashlib,concurrent.futures,time
ROOT=Path(__file__).resolve().parents[2];tasks=[];manifests={}
specs=[('Qwen/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218','target'),('z-lab/Qwen3-8B-DFlash-b16','9b41424b7109f9c5413454f481b09a82b85333f4','draft')]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
for repo,rev,part in specs:
 x=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=30);x.raise_for_status();x=x.json();assert x['sha']==rev
 manifests[part]={'repo':repo,'revision':rev,'files':[]}
 for f in x['siblings']:
  name=f['rfilename']
  if '/' in name or not name.endswith(('.json','.safetensors','.txt','.model','.jinja')):continue
  tasks.append((repo,rev,part,f))
def fetch(task):
 repo,rev,part,f=task;name=f['rfilename'];p=ROOT/'model_staging/dflash_qwen3_8b'/part/name;p.parent.mkdir(parents=True,exist_ok=True);expected=f.get('lfs',{}).get('sha256');size=f.get('size')
 if not (p.exists() and p.stat().st_size==size and (not expected or digest(p)==expected)):
  tmp=p.with_suffix(p.suffix+'.partial')
  for attempt in range(5):
   try:
    offset=tmp.stat().st_size if tmp.exists() else 0
    with requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,60)) as response:
     response.raise_for_status()
     with tmp.open('ab' if offset and response.status_code==206 else 'wb') as out:
      for b in response.iter_content(4<<20):out.write(b)
    assert tmp.stat().st_size==size
    assert not expected or digest(tmp)==expected
    tmp.replace(p);break
   except Exception:
    if attempt==4:raise
    time.sleep(2)
 out={'file':name,'bytes':p.stat().st_size,'sha256':digest(p)};print('VERIFIED',part,name,out['bytes'],flush=True);return part,out
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for part,out in pool.map(fetch,tasks):manifests[part]['files'].append(out)
for part,m in manifests.items():(ROOT/'model_staging/dflash_qwen3_8b'/part/'download_manifest.json').write_text(json.dumps(m,indent=2))
print('COMPLETE',flush=True)
