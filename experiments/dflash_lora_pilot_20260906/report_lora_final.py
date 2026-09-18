"""Audit all128 LoRA pilot outputs before presenting performance results."""
import json,hashlib,collections
from pathlib import Path
R=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate
def report():
 expected=json.loads((R/'setup/math_eval.json').read_text())[:128]
 ids=[x['group_id'] for x in expected];assert len(set(ids))==128
 saved={};sources=[]
 for side in ['ar','native','mapped']:
  p=R/'measurements/full'/f'{side}.json';d=json.loads(p.read_text())
  assert d['complete'] and len(d['rows'])==128
  assert d['cap']==2048 and d['batch_invariant'] and d['compilation_mode']==0 and not d['async_scheduling']
  assert [x['group_id'] for x in d['rows']]==ids
  assert all(0<len(x['output_ids'])<=2048 and x['seconds']>0 for x in d['rows'])
  saved[side]=d['rows'];sources.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
 disagreements=[]
 for i in range(128):
  rows={s:x[i] for s,x in saved.items()}
  if len({tuple(x['output_ids']) for x in rows.values()})!=1:
   disagreements.append({'index':i,'group_id':ids[i],'lengths':{s:len(x['output_ids']) for s,x in rows.items()},'texts':{s:x['text'] for s,x in rows.items()}})
 table={}
 for side,rows in saved.items():
  wall=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
  table[side]={'seconds':wall,'tokens':tokens,'tokens_per_second':tokens/wall,'finish_reasons':dict(collections.Counter(x['finish_reason'] for x in rows)),'acceptance':aggregate(rows)}
 for side in table:table[side]['speedup_vs_ar']=table['ar']['seconds']/table[side]['seconds']
 result={'all_three_exact_match':128-len(disagreements),'count':128,'passed':not disagreements,'table':table,'mapper_vs_original_drafter':table['native']['seconds']/table['mapped']['seconds'],'disagreements':disagreements,'sources':sources,'limitations':['Task-specific GSM8K128 prompts;2048-token cap; selected pretrained LoRA deployed in BF16 vLLM.','One measured generation per prompt, with preserved partial rows resumed under the same inference settings. Independent L40S GPUs and sessions; no repeated-run significance claim.','Original drafter means frozen base-Qwen3-4B DFlash drafter, not a drafter trained specifically for this LoRA.','Full-sequence equality on these prompts is not a global proof or an accuracy benchmark.']}
 (R/'results/lora_final.json').write_text(json.dumps(result,indent=2))
 print(json.dumps({k:v for k,v in result.items() if k not in ['sources','disagreements']},indent=2))
 return result
if __name__=='__main__':report()
