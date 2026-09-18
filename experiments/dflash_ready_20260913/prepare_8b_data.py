"""Reuse audited prompt cohorts for the approved 8B domains; never reuse 4B outputs."""
from pathlib import Path
import json,copy,hashlib
R=Path(__file__).resolve().parent;src=R/'setup/source_data';out=R/'setup/qwen8b_data';out.mkdir(exist_ok=True)
record={'training_examples':4096,'evaluation_examples':128,'training_response_cap':4096,'evaluation_response_cap':2048,'thinking':False,'rollouts_reused':False,'domains':{}}
for old,d in [('math','math'),('nanocoder','codealpaca')]:
 splits={};provenance={}
 for split in ['train','eval']:
  p=src/f'{old}_{split}.json';rows=json.loads(p.read_text());provenance[split]={'source':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
  rows=copy.deepcopy(rows)
  for row in rows:
   if d=='codealpaca':
    row['group_id']=row['group_id'].replace('nanocoder/','codealpaca/',1)
    row['messages']=[{'role':'system','content':'You are a helpful coding assistant.'}]+[m for m in row['messages'] if m['role']!='system']
    row.pop('prompt_tokens',None)
   assert any(m['role']=='user' and isinstance(m['content'],str) and m['content'].strip() for m in row['messages'])
  assert len(rows)==(4096 if split=='train' else 128)
  splits[split]=rows
 def identity(x):return hashlib.sha256(json.dumps([m for m in x['messages'] if m['role']=='user'],sort_keys=True).encode()).hexdigest()
 assert not ({identity(x) for x in splits['train']}&{identity(x) for x in splits['eval']})
 for split,rows in splits.items():(out/f'{d}_{split}.json').write_text(json.dumps(rows,indent=2))
 ids=json.loads((src/f'{old}_gate_ids.json').read_text());ids=[v.replace('nanocoder/','codealpaca/',1) if d=='codealpaca' else v for v in ids]
 assert len(ids)==2 and set(ids)<={x['group_id'] for x in splits['eval']}
 (out/f'{d}_gate_ids.json').write_text(json.dumps(ids,indent=2))
 record['domains'][d]={'source_cohorts':provenance,'prompt_change':'Unchanged math messages' if d=='math' else 'Verbatim published CodeAlpaca user prompt; replace NanoCoder-specific system persona with a generic coding assistant. Same held-out cohort.','reference_use':'Source answers retained for provenance, not mapper labels or claimed accuracy. Mapper labels require this active 8B target.','target_training_contract':'Published adapter card does not establish exact preprocessing or overlap. This is our evaluation contract, not a claimed replication of adapter training.'}
(out/'contract.json').write_text(json.dumps(record,indent=2));print('Prepared prompts only; tokenizer/runtime gate required before generation.')
