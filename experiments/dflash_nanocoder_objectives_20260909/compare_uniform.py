from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent
base=json.loads((R.parent/'dflash_nanocoder_dense_20260909/results/probe_dense.json').read_text())['rows'];index={x['group_id']:x for x in base};result={}
for objective in ['decay7','auf']:
 new=json.loads((R/'results'/f'probe_{objective}.json').read_text())['rows'];stats={'extended':0,'shortened':0,'same':0,'wrong_to_correct':0,'correct_to_wrong':0,'labels':0,'anchors':0};deltas=[];prefix=[]
 for row in new:
  old=index[row['group_id']]
  for a,b in zip(old['conditions']['1.0']['anchors'],row['conditions']['1.0']['anchors']):
   assert (a['anchor'],a['label_ids'],a['valid'])==(b['anchor'],b['label_ids'],b['valid'])
   v=np.array(a['valid']);x=np.array(a['correct'])[v];y=np.array(b['correct'])[v];la=np.array(a['prefix_match'])[v].sum();lb=np.array(b['prefix_match'])[v].sum();stats['extended' if lb>la else 'shortened' if lb<la else 'same']+=1;stats['anchors']+=1;stats['labels']+=int(v.sum());stats['wrong_to_correct']+=int((~x&y).sum());stats['correct_to_wrong']+=int((x&~y).sum());deltas.extend((np.array(a['ce'])-b['ce'])[v]);prefix.append(int(lb-la))
 stats['mean_ce_reduction']=float(np.mean(deltas));stats['mean_prefix_length_change']=float(np.mean(prefix));result[objective]=stats
(R/'results/paired_uniform.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
