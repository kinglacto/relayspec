"""Per-request adapted-target identity and exact-token checks for shared engine."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent

def audit_shared(task,fetch):
 s=task['shared'];bank,mode,tag=s['bank'],s['mode'],s['tag'];worker=s['worker']
 path=f'measurements/shared_{bank}_{mode}_{tag}/part{worker}.json';x=fetch(path);assert x['complete']
 refs=json.loads((R/'setup/references.json').read_text());domains=['math','kicad'];indices=json.loads((R/'setup/probe_indices.json').read_text())
 if tag=='probe':
  if s['count']==3:indices={d:[v[0],v[-2],v[-1]] for d,v in indices.items()}
  order=[(d,indices[domains[d]][i]) for i in range(s['count']) for d in [0,1]]+[(0,indices['math'][0]),(1,indices['kicad'][0])]
 else:order=[(d,i) for i in range(worker,128,s['workers']) for d in [0,1]]
 assert [(r['domain'],r['group_id']) for r in x['rows']]==[(d,refs[domains[d]]['ar'][i]['group_id']) for d,i in order]
 bad=[]
 for r,(d,i) in zip(x['rows'],order):
  gold=refs[domains[d]]['ar'][i]
  if r['output_ids']!=gold['output_ids'] or r['finish_reason']!=gold['finish_reason']:bad.append([d,r['group_id']])
 proof={'passed':not bad,'disagreements':bad,'requests':len(x['rows']),'reference':'inherited exact active-LoRA AR token IDs; new shared AR timing measured separately','order':'alternating known target-adapter IDs; probe revisits first pair'}
 p=R/'validation'/('tokens_'+task['stage']+'.json');p.write_text(json.dumps(proof,indent=2)+'\n');assert not bad,(task['stage'],bad)
