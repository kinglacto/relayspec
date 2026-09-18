"""Select the matched canonical 4096/32/one-epoch comparison, not best-of-test fits."""
from pathlib import Path
import json,hashlib,subprocess,sys
R=Path(__file__).resolve().parent;root=R.parents[1];old=R.parent/'dflash_auf32_20260912'
cfg=json.loads((R/'selection.template.json').read_text());cfg['selection_finalized']=True;cfg['native_draft_weights']=str(root/'model_staging/dflash_qwen3_4b/draft/model.safetensors')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
for d in cfg['domains']:
 cohort=old/'setup'/f'{d}_train.json';rows=json.loads(cohort.read_text());assert len(rows)>=4096
 cohort_sha=hashlib.sha256(json.dumps(rows[:4096],sort_keys=True).encode()).hexdigest()
 for mode,kind in [('mapped','maps_full'),('body','body_r128')]:
  folder=old/'modules'/f'{d}_{kind}'/kind;checkpoint=folder/'final.pt';summary=folder/'summary.json';s=json.loads(summary.read_text())
  assert s['optimizer_steps']==512 and s['processed_examples']==4096 and s['anchors_per_example']==32
  x=cfg['domains'][d][mode];x.update(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),summary=str(summary),export_weights=str(old/'exports'/f'{d}_{kind}'/kind/'model.safetensors'))
  x['recipe'].update(cohort_sha256=cohort_sha,fit_seconds=s['training_seconds'],parameter_count=s['trainable_parameters'])
(R/'setup').mkdir(exist_ok=True);p=R/'setup/selected_input.json';p.write_text(json.dumps(cfg,indent=2))
subprocess.run([sys.executable,str(R/'prepare_banks.py'),'--selection',str(p)],check=True)
subprocess.run([sys.executable,str(R/'prepare_inputs.py'),'--source',str(R.parent/'dflash_auf_serving_20260911')],check=True)
