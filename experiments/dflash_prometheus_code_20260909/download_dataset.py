"""Download pinned source shard with validated HTTP ranges and publisher SHA256."""
from pathlib import Path
import urllib.request,hashlib,os,concurrent.futures,time
R=Path(__file__).resolve().parent;dst=R/'data/source/synthetic_sft/data-00000-of-00015.parquet';size=426005831;digest='5e0d0abbd9041cbbfe082da10457a3f2797fee5af17d13d7a3f0e1edbaceeee3'
part=dst.with_suffix('.download');fd=os.open(part,os.O_RDWR|os.O_CREAT,0o600);os.ftruncate(fd,size)
def chunk(start):
 end=min(size-1,start+32*1024*1024-1);marker=R/'setup'/f'dataset.{start}.range_done'
 if marker.exists():return
 for attempt in range(5):
  try:
   u=f'https://huggingface.co/datasets/microsoft/rStar-Coder/resolve/3a7a0a0636ec96e3c1ec42ebe79ade467caa040d/synthetic_sft/data-00000-of-00015.parquet?chunk_start={start}'
   with urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={start}-{end}'}),timeout=90) as r:
    assert r.status==206 and r.headers.get('Content-Range')==f'bytes {start}-{end}/{size}'
    offset=start
    while b:=r.read(1024*1024):os.pwrite(fd,b,offset);offset+=len(b)
    assert offset==end+1
   marker.write_text(str(end));print('DATA_RANGE',start,end,flush=True);return
  except Exception:
   if attempt==4:raise
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(chunk,range(0,size,32*1024*1024)))
os.fsync(fd);os.close(fd);assert hashlib.sha256(part.read_bytes()).hexdigest()==digest;part.replace(dst);print('DATA_VERIFIED',flush=True)
