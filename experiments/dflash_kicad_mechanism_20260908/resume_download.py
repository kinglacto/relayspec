"""Resume the pinned JSONL in parallel HTTP ranges, verify upstream SHA256."""
from pathlib import Path
import urllib.request,json,hashlib,concurrent.futures,shutil,time
R=Path(__file__).resolve().parent
URL='https://huggingface.co/datasets/AbijahKaj/kicad-netlist-sft-dataset/resolve/52ce8608c3c0fd2f1b6b68e93b8784b88bc92373/train.jsonl'
def main():
 meta=next(x for x in json.loads((R/'setup/datasets_tree.json').read_text()) if x['path']=='train.jsonl')
 p=R/'data/train.part';final=R/'data/train.jsonl';total=meta['size'];start=p.stat().st_size if p.exists() else 0
 chunks=R/'data/ranges';chunks.mkdir(exist_ok=True);tasks=[(n,min(n+32*1024*1024,total)-1) for n in range(start,total,32*1024*1024)];t=time.time()
 def fetch(interval):
  a,b=interval;dst=chunks/f'{a}-{b}'
  if dst.exists() and dst.stat().st_size==b-a+1:return dst
  for attempt in range(4):
   try:
    req=urllib.request.Request(URL+f'?range={a}-{b}',headers={'Range':f'bytes={a}-{b}'})
    with urllib.request.urlopen(req,timeout=90) as f,dst.with_suffix('.part').open('wb') as out:
     assert f.status==206 and f.headers['Content-Range']==f'bytes {a}-{b}/{total}'
     shutil.copyfileobj(f,out,1024*1024)
    assert dst.with_suffix('.part').stat().st_size==b-a+1
    dst.with_suffix('.part').replace(dst);print('RANGE_DONE',a,b,flush=True);return dst
   except Exception:
    if attempt==3:raise
    time.sleep(2**attempt)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:parts=list(pool.map(fetch,tasks))
 with p.open('ab') as f:
  for part in parts:
   with part.open('rb') as src:shutil.copyfileobj(src,f,1024*1024)
 assert p.stat().st_size==total
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 assert h.hexdigest()==meta['lfs']['oid'], 'Upstream SHA256 mismatch; preserve partial for diagnosis'
 p.replace(final)
 for part in parts:part.unlink()
 chunks.rmdir()
 (R/'validation/download_resume.json').write_text(json.dumps({'passed':True,'bytes':total,'resumed_bytes':start,'sha256':h.hexdigest(),'seconds':time.time()-t},indent=2)+'\n')
 print('COMPLETE',total,h.hexdigest(),time.time()-t,flush=True)
if __name__=='__main__':main()
