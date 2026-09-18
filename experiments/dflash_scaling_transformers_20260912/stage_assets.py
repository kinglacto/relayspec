"""Master: reuse existing features, copy only additional unique shards, pack mapper exports."""
from pathlib import Path
import subprocess,shlex,json,hashlib,struct,time
SRC=Path('/scratch/node06/yashas.kotre/spec_decode');DST='/tmp/yashas.kotre/spec_decode';STAGE=Path('/home/yashas.kotre/spec_decode/scaling_tf_stage_20260912');STAGE.mkdir(exist_ok=True)
FAMILY='dflash_scaling_transformers_20260912'
def resolve(p):
 for _ in range(15):
  for i in range(1,len(p.parts)+1):
   x=Path(*p.parts[:i])
   if x.is_symlink():
    t=x.readlink();t=t if t.is_absolute() else x.parent/t;p=Path(str(t).replace(DST,str(SRC),1)).joinpath(*p.parts[i:]);break
  else:return p
 raise RuntimeError(str(p))
def ssh(n,s):return subprocess.check_output(['ssh',n,s],text=True)
def put_remote(n,local,rel):
 dest=DST+'/'+rel
 for attempt in range(5):
  try:
   ssh(n,'mkdir -p '+shlex.quote(str(Path(dest).parent)))
   subprocess.run(['rsync','-a','--partial',str(local),n+':'+dest],check=True);return
  except subprocess.CalledProcessError:
   if attempt==4:raise
   time.sleep(5*(attempt+1))
def release(ids):
 raw=subprocess.check_output(['squeue','-h','-j',','.join(ids),'-o','%i|%r'],text=True)
 held=[line.split('|')[0] for line in raw.splitlines() if line.split('|')[-1]=='JobHeldUser']
 if held:subprocess.run(['scontrol','release',','.join(held)],check=True)
metadata=json.loads((STAGE/'mapper_manifest.json').read_text()) if (STAGE/'mapper_manifest.json').exists() else []
for d,n in [('math','node08'),('nanocoder','node08'),('kicad','node09')]:
 if (STAGE/f'{d}_ready.json').exists():continue
 old=SRC/'experiments/dflash_auf_scaling_20260912';remote='experiments/'+FAMILY
 source_paths={}
 manifests={}
 # Original cohort feature files already staged by the CE study: reuse by resolved path.
 existing=resolve(SRC/'experiments/dflash_auf32_20260912/features'/d)
 for size in [4096,8192,12288,16384]:
  origin=old/'setup'/f'{d}_{size}.json';m=json.loads(origin.read_text());m['original_manifest_sha256']=hashlib.sha256(origin.read_bytes()).hexdigest()
  for e in m['items']:
   src=resolve(Path(e['path'].replace(DST,str(SRC),1)))
   if src.parent==existing:dest=f'{DST}/experiments/dflash_decay32_20260912/features/{d}/{src.name}'
   else:
    key=hashlib.sha256(str(src.relative_to(SRC)).encode()).hexdigest()[:16]+'_'+src.name
    dest=f'{DST}/{remote}/extra_features/{d}/{key}';source_paths[str(src)]=dest
   e['path']=dest
  manifests[size]=m
 # Pack the exact previously fitted mapper fusion weights; no mapper training.
 cells=[(4096,a) for a in [8,24,64,128]]+[(size,32) for size in [8192,12288,16384]]
 for size,a in cells:
  tag=f'{d}_n{size}_a{a}';src=resolve(old/'exports'/tag/'maps_full/model.safetensors')
  with src.open('rb') as f:
   sz=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(sz));v=h['fc.weight'];lo,hi=v['data_offsets'];f.seek(8+sz+lo);data=f.read(hi-lo);assert len(data)==hi-lo
  out=STAGE/f'{d}_scale_maps_n{size}_a{a}.safetensors';header=json.dumps({'fc.weight':{**v,'data_offsets':[0,len(data)]}},separators=(',',':')).encode();header+=b' '*((-len(header))%8);out.write_bytes(struct.pack('<Q',len(header))+header+data)
  put_remote(n,out,'experiments/dflash_transformers_20260912/assets/'+out.name)
  summary=json.loads((old/'modules'/tag/'maps_full/summary.json').read_text());metadata.append(dict(domain=d,examples=size,anchors=a,asset=out.name,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),train=summary))
  out.unlink()
 jobs=json.loads((STAGE/'jobs.json').read_text());mapper=[j['slurm_job_id'] for j in jobs if j['domain']==d and j['stage']=='mapper_eval']
 release(mapper);print('MAPPER_EVAL_READY',d,flush=True)
 # Preserve the original manifests and rewrite only location paths for body training.
 for size,m in manifests.items():
  p=STAGE/f'{d}_{size}.json';p.write_text(json.dumps(m));put_remote(n,p,remote+'/setup/'+p.name)
 for src,dest in source_paths.items():put_remote(n,Path(src),str(Path(dest).relative_to(DST)))
 summary=dict(domain=d,new_feature_files=len(source_paths),new_feature_bytes=sum(Path(s).stat().st_size for s in source_paths),mapper_cells=7)
 (STAGE/f'{d}_ready.json').write_text(json.dumps(summary,indent=2));print('BODY_DATA_READY',summary,flush=True)
 gates=[j['slurm_job_id'] for j in jobs if j['domain']==d and j['stage']=='preflight'];release(gates)
 (STAGE/'mapper_manifest.json').write_text(json.dumps(metadata,indent=2))
print('ALL_READY',flush=True)
