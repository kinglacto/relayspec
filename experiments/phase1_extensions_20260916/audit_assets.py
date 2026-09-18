"""Read-only node-local audit; never creates a release receipt."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent
cfg=json.loads((R/'experiments/dflash_ready_20260913/setup/qwen4b.json').read_text());out={'ready':True,'domains':{},'sources':{}}
for d in ['math','kicad','nanocoder']:
 features=sorted((R/f'experiments/dflash_decay32_20260912/features/{d}').glob('*.pt'))
 required=[R/cfg['adapters'][d]/'adapter_config.json',R/cfg['tokenizers'][d]/'tokenizer_config.json',R/cfg['eagle']/'model.safetensors',R/'experiments/dflash_auf32_20260912/setup'/f'{d}_eval.json']
 missing=[str(x) for x in required if not x.exists()];ok=not missing and len(features)==128;out['ready'] &= ok;out['domains'][d]={'feature_shards':len(features),'expected':128,'missing':missing}
manifest=json.loads((E/'manifest.json').read_text())
for f,expected in manifest['source_sha256'].items():
 p=R/f;actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None;out['sources'][f]={'matches':actual==expected,'sha256':actual};out['ready'] &= actual==expected
print(json.dumps(out,indent=2))
raise SystemExit(0 if out['ready'] else 1)
