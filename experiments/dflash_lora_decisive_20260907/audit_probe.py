from common import *
parent=R.parent/'dflash_lora_rank_20260907'
checks={}
for target in ['base','adapted']:
 refs=[x for p in sorted((parent/f'measurements/confirmation_{target}_full_ar').glob('ar_part*.json')) for x in json.loads(p.read_text())['rows']]
 assert len(refs)==128
 ref={x['group_id']:x for x in refs}
 for kind in ['fusion_r2','fusion_r56','draft_r3']:
  d=json.loads((R/f'measurements/check_{target}_check_r3_{kind}/mapped.json').read_text());assert d['complete'] and len(d['rows'])==8
  bad=[x['group_id'] for x in d['rows'] if x['output_ids']!=ref[x['group_id']]['output_ids'] or x['finish_reason']!=ref[x['group_id']]['finish_reason']]
  checks[target+'_'+kind]={'exact':8-len(bad),'differences':bad}
put(R/'validation/probe_tokens.json',checks);assert all(not x['differences'] for x in checks.values());print(checks)
