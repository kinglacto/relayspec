from pathlib import Path
import hashlib,json,sys
r=Path('/tmp/yashas.kotre/spec_decode');expect={'model_staging/dflash_qwen3_4b/draft': {'model.safetensors': 'a21d0ffe5970c84e9a0710ccb12087d1a4bcbedf979e623476c92c9d005a9cd4'}, 'model_staging/dflash_qwen3_4b/target': {'model-00003-of-00003.safetensors': 'e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1', 'model-00001-of-00003.safetensors': '328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223', 'model-00002-of-00003.safetensors': '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5'}, 'model_staging/dflash_qwen3_8b/draft': {'model.safetensors': 'c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080'}, 'model_staging/dflash_qwen3_8b/target': {'model-00005-of-00005.safetensors': '20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff', 'model-00003-of-00005.safetensors': 'c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836', 'model-00004-of-00005.safetensors': 'b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a', 'model-00001-of-00005.safetensors': '31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f', 'model-00002-of-00005.safetensors': '5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282'}};out={}
paths=list(expect) if 'node09'=='node08' else ['model_staging/phase2_llama/'+x for x in ['llama3-target','llama8-source','llama8-draft']]
for name in paths:
 root=r/name;weights={}
 for p in sorted(root.glob('*.safetensors')):
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(32<<20),b''):h.update(b)
  value=h.hexdigest();pin=expect.get(name,{}).get(p.name);weights[p.name]={'sha256':value,'bytes':p.stat().st_size,'matches_upstream_etag':value==pin if pin else None}
 out[name]=weights
(r/'experiments/dflash_phase2_20260913/validation_audit/model_weight_pins.json').write_text(json.dumps(out,indent=2));print(out)
