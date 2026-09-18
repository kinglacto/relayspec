"""Read-only local preparation inventory; records known remote reuse separately."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
assets=[]
for name in ['eagle3_qwen3_4b','eagle3_qwen3_8b','qwen3_8b_loras/gsm8k','qwen3_8b_loras/codealpaca']:
 p=ROOT/'model_staging'/name/'download_manifest.json'
 assets.append({'path':str(p.parent.relative_to(ROOT)),'downloaded':p.exists(),'manifest':json.loads(p.read_text()) if p.exists() else None})
for d in ['math','kicad','nanocoder']:
 p=ROOT/f'experiments/dflash_auf32_20260912/modules/{d}_maps_full/maps_full/final.pt'
 if p.exists():
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
  assets.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':h.hexdigest(),'source':'existing selected AUF32 checkpoint, node09'})
report={'assets':assets,'qwen8_pair':{'source':'/scratch/node12/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b','target_revision':'b968826d9c46dd6066d109eabc6255188de91218','draft_revision':'9b41424b7109f9c5413454f481b09a82b85333f4','status':'present; reuse before new download; verify all files on transfer','provenance_file':'experiments/dflash_transfer_cost_pilot_20260905/setup/model_provenance.json'},'unresolved':['8B domains approved GSM8K and CodeAlpaca; data/router preparation pending','8B mapper fits and associated caches absent','A100/Spark access and exact environments','GPU runtime gates deliberately not run']}
(R/'setup/artifacts.json').write_text(json.dumps(report,indent=2));print('Inventoried',len(assets),'assets; no job submitted')
