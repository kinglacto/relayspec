from paths import *
from collections import Counter
idx=json.loads((R/'data/original_index.json').read_text());records=json.loads((R/'data/rollouts.json').read_text());report=[]
for chunk in sorted({Path(x['chunk']).name for x in idx['index']}):
 entries=[x for x in idx['index'] if Path(x['chunk']).name==chunk];d=R/'data/chunks'/chunk
 checks={'chunk':chunk,'rows':len(entries),'rollout_sha':sha(d/'train.json')==entries[0]['rollout_sha256'],'alignment_sha':sha(d/'source-label-alignment.json')==entries[0]['alignment_sha256']};assert checks['rollout_sha'] and checks['alignment_sha'];
 aligned=json.loads((d/'source-label-alignment.json').read_text());assert len(aligned)==len(entries);assert all(len(r['blocks'])>0 for r in aligned);checks['min_eligible_anchors']=min(len(r['blocks']) for r in aligned);report.append(checks)
ids={r['group_id'] for r in records};overlaps={}
for task in ['math','gsm','code','chat']:
 rows=json.loads((R.parent/'data/workloads/llama'/f'{task}_confirmation.json').read_text());overlaps[task]=len(ids&{r['id'] for r in rows});assert overlaps[task]==0
put(R/'validation/data.json',{'unique_rollouts':len(ids),'chunks':report,'confirmation_id_overlaps':overlaps,'full_target_features_reconstructed':False,'initializer_sha256':sha(R/'initializer/epoch-1/export/model.safetensors'),'source_tokens_used_for_labels':True})
print('data audit passed4096',flush=True)
