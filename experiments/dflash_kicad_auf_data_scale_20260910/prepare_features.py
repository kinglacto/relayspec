from common import *
import shutil
assert json.loads((R/'results/rollouts_complete.json').read_text())['complete']
old=R.parent/'dflash_kicad_mapping_20260908'
need=0;maxlen=0;selected={};count=0
for p in sorted((R/'rollouts/full').glob('*.json')):
 rows=json.loads(p.read_text())['rows'];count+=len(rows)
 for x in rows:
  maxlen=max(maxlen,len(x['full_ids']))
  selected.setdefault(x['finish_reason'],x)
  if 'longest' not in selected or len(x['full_ids'])>len(selected['longest']['full_ids']):selected['longest']=x
 dst=R/'features/full'/p.with_suffix('.pt').name;src=old/'features/full'/dst.name
 dst.parent.mkdir(parents=True,exist_ok=True)
 if p.is_symlink() and src.exists():
  if not dst.exists():dst.symlink_to(src.resolve())
 elif not dst.exists():need+=sum(len(x['full_ids']) for x in rows)*25600
assert count==15366 and maxlen<=8192
assert shutil.disk_usage(R).free>need*1.1,('Insufficient feature storage',need)
put(R/'setup/feature_plan.json',{'unique_examples':count,'max_sequence_length':maxlen,'new_feature_bytes_estimate':need,'free_bytes':shutil.disk_usage(R).free,'capture':'dense BF16, five target layers; eight sampled training anchors unchanged'})
# Compare a familiar shard and audit stop/cap/longest new examples.
p=old/'rollouts/full/00000.json'
put(R/'rollouts/check/00000.json',json.loads(p.read_text()))
put(R/'rollouts/check_extra/00000.json',{'rows':list({x['group_id']:x for x in selected.values()}.values())})
print('FEATURE_PLAN',json.loads((R/'setup/feature_plan.json').read_text()),flush=True)
