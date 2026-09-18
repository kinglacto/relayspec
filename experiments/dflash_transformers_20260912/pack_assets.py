"""Read existing exact BF16 exports; retain only tensors changed from native."""
from pathlib import Path
import json,hashlib,struct
root=Path('/scratch/node06/yashas.kotre/spec_decode')
out=Path('/home/yashas.kotre/spec_decode/transformers_20260912_assets');out.mkdir(exist_ok=True)
rows=[]
for domain in ['math','kicad','nanocoder']:
 for kind in ['maps_full','fusion_delta','body_r128','maps_r28','maps_r56','maps_r128']:
  family='dflash_five_ba32_20260912' if kind.startswith('maps_r') else 'dflash_auf32_20260912'
  base=root/'experiments'/family;tag=domain+'_'+kind
  src=base/'exports'/tag/kind/'model.safetensors'
  validation=json.loads((base/'validation'/f'{tag}.json').read_text());assert validation['passed']
  summary=json.loads((base/'modules'/tag/kind/'summary.json').read_text())
  with src.open('rb') as f:
   header_size=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(header_size));data_start=8+header_size
   keys=[k for k in header if k.endswith('.weight') and k!='fc.weight' and any('.'+x+'.' in k for x in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])] if kind=='body_r128' else ['fc.weight']
   assert len(keys)==(35 if kind=='body_r128' else 1),(kind,keys)
   new={};offset=0
   for k in keys:
    v=header[k];a,b=v['data_offsets'];new[k]={**v,'data_offsets':[offset,offset+b-a]};offset+=b-a
   h=json.dumps(new,separators=(',',':')).encode();h+=b' '*((-len(h))%8)
   dest=out/(tag+'.safetensors')
   with dest.open('wb') as g:
    g.write(struct.pack('<Q',len(h)));g.write(h)
    for k in keys:
     a,b=header[k]['data_offsets'];f.seek(data_start+a);left=b-a
     while left:
      buf=f.read(min(left,8*1024*1024));assert buf;g.write(buf);left-=len(buf)
  digest=hashlib.sha256()
  with dest.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
  rows.append(dict(domain=domain,variant=kind,source=str(src),asset=dest.name,sha256=digest.hexdigest(),bytes=dest.stat().st_size,train=summary,export_validation=validation))
  print(tag,dest.stat().st_size,flush=True)
(out/'manifest.json').write_text(json.dumps(rows,indent=2))
