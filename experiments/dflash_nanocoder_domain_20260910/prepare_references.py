from common import *
# AR target references for the original128 CodeAlpaca prompts, already verified.
ps=sorted((R.parent/'dflash_nanocoder_20260909/measurements/full_ar').glob('*.json'))
rows=[x for p in ps for x in json.loads(p.read_text())['rows']];assert len(rows)==128
put(R/'setup/control_references.json',{'rows':rows})
paths=sorted((R/'rollouts/eval_reference').glob('*.json'))
if paths:
 rows=[x for p in paths for x in json.loads(p.read_text())['rows']];assert len(rows)==128
 put(R/'setup/mixture_references.json',{'rows':rows})
ids={}
for suite in ['control','mixture']:
 p=R/'setup'/f'{suite}_references.json'
 if not p.exists():continue
 rows=json.loads(p.read_text())['rows'];chosen=[]
 if suite=='mixture':
  data=json.loads((R/'setup/mixture_eval.json').read_text());domain={x['group_id']:x['domain'] for x in data}
  for d in ['agent','frontend','backend','bug']:chosen.append(min([x for x in rows if domain[x['group_id']]==d],key=lambda x:len(x['output_ids'])))
 else:chosen=sorted(rows,key=lambda x:len(x['output_ids']))[:4]
 for reason in ['length','stop']:
  matches=[x for x in rows if x['finish_reason']==reason]
  if matches:chosen.append(min(matches,key=lambda x:len(x['output_ids'])))
 ids[suite]=list(dict.fromkeys(x['group_id'] for x in chosen))
put(R/'setup/eval_gate_ids.json',ids)
