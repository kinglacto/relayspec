from pathlib import Path
import requests,json,hashlib
repo='sumitdotml/lora-and-friends';rev='6c91e19043bb9c784b7f982f488a134f043dd944';sub='checkpoints/best-checkpoints/attention_only/seed-0/step-3169';out=Path('model_staging/qwen3_8b_loras/gsm8k_sumit_seed0');out.mkdir(parents=True,exist_ok=True)
meta=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=30).json();files=[]
for name in ['adapter_config.json','adapter_model.safetensors','checkpoint_complete','README.md']:
 remote=name if name=='README.md' else sub+'/'+name
 r=requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{remote}',timeout=120);r.raise_for_status();p=out/name;p.write_bytes(r.content);sha=hashlib.sha256(r.content).hexdigest();info=next(x for x in meta['siblings'] if x['rfilename']==remote)
 if info.get('lfs'):assert sha==info['lfs']['sha256']
 files.append(dict(file=name,remote=remote,sha256=sha,bytes=len(r.content)))
(out/'download_manifest.json').write_text(json.dumps(dict(repo=repo,revision=rev,subfolder=sub,files=files,selection='First seed of attention-only published condition; no selection on our evaluation outputs. Runtime qualification pending.'),indent=2));print(sum(x['bytes'] for x in files))
