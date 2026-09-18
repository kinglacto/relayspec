"""Parallel pinned-file ranges with exact range and publisher SHA256 checks."""
from pathlib import Path
import concurrent.futures,urllib.request,json,hashlib,os,time
from huggingface_hub import HfApi
R=Path(__file__).resolve().parent;MID='prometheus04/qwen3-4b-code-finetuned';REV='d2764efc3d65f80b2e6f4c5dd4e996718fe912dc'
def main():
 info=HfApi().model_info(MID,revision=REV,files_metadata=True);jobs=[]
 for f in info.siblings:
  if not f.rfilename.endswith('.safetensors'):continue
  dst=R/'target'/f.rfilename;size=f.size;digest=f.lfs.sha256
  if dst.exists() and dst.stat().st_size==size and hashlib.sha256(dst.read_bytes()).hexdigest()==digest:continue
  part=dst.with_suffix('.download');fd=os.open(part,os.O_RDWR|os.O_CREAT,0o600);os.ftruncate(fd,size)
  for start in range(0,size,128*1024*1024):jobs.append((f.rfilename,fd,start,min(size-1,start+128*1024*1024-1),size))
  setattr(main,f.rfilename,(dst,part,fd,digest))
 def chunk(job):
  name,fd,start,end,size=job;marker=R/'setup'/f'{name}.{start}.range_done'
  if marker.exists():return
  for attempt in range(5):
   try:
    url=f'https://huggingface.co/{MID}/resolve/{REV}/{name}?download=true&chunk_start={start}'
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=90) as response:
     assert response.status==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{size}',dict(response.headers)
     offset=start
     while block:=response.read(1024*1024):os.pwrite(fd,block,offset);offset+=len(block)
     assert offset==end+1
    marker.write_text(str(end));print('RANGE',name,start,end,flush=True);return
   except Exception as e:
    print('RETRY',name,start,attempt,str(e)[:160],flush=True)
    if attempt==4:raise
    time.sleep(2)
 with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(chunk,jobs))
 for f in info.siblings:
  if not hasattr(main,f.rfilename):continue
  dst,part,fd,digest=getattr(main,f.rfilename);os.fsync(fd);os.close(fd)
  assert hashlib.sha256(part.read_bytes()).hexdigest()==digest;part.replace(dst);print('VERIFIED',f.rfilename,flush=True)
if __name__=='__main__':main()
