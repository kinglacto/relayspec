from pathlib import Path
import urllib.request,time,hashlib,json,os
import pyarrow.parquet as pq
r=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905')
d=r/'common/dataset';d.mkdir(exist_ok=True)
rev='9d8d210c9f6a36c8f3cd84045668c9b7800ef517'
u=f'https://huggingface.co/datasets/AI-MO/NuminaMath-CoT/resolve/{rev}/data/train-00000-of-00005.parquet'
p=d/'train-00000.parquet';t=time.perf_counter()
if not p.exists():
 with urllib.request.urlopen(u,timeout=60) as src, open(str(p)+'.part','wb') as dst:
  while chunk:=src.read(8*1024*1024): dst.write(chunk)
 os.replace(str(p)+'.part',p)
sample=pq.ParquetFile(p).read_row_group(0,columns=['problem','source']).slice(0,24).to_pylist()
(r/'validation/dataset_sample.json').write_text(json.dumps({'revision':rev,'scope':'first upstream train shard','rows':sample},indent=2))
(d/'manifest.json').write_text(json.dumps({'revision':rev,'url':u,'sha256':hashlib.file_digest(open(p,'rb'),'sha256').hexdigest(),'bytes':p.stat().st_size,'download_wall_seconds':time.perf_counter()-t},indent=2))
print('DATASET_FETCH_DONE',len(sample),flush=True)
