"""Freeze decisions and build policy-specific selected-target reference requests."""
from pathlib import Path
import json,random,hashlib
from transformers import AutoTokenizer
from router import Router
from contract import messages
R=Path(__file__).resolve().parent;E=R.parent;ROOT=R.parents[1]
router=Router(R/'setup/router');systems=json.loads((R/'setup/systems.json').read_text());data=json.loads((R/'setup/eval.json').read_text())
t0=AutoTokenizer.from_pretrained(ROOT/'model_staging/dflash_qwen3_4b/target',local_files_only=True);ts=[t0,t0,AutoTokenizer.from_pretrained(E/'dflash_nanocoder_20260909/adapter',local_files_only=True)]
# Canonical original prompts/references from recorded serving and NanoCoder AR outputs.
old=json.loads((R/'setup/previous_requests.json').read_text())['full']
lookup={(x['domain'],x['group_id']):x for x in old if x['domain'] in [0,1]}
for p in (E/'dflash_nanocoder_20260909/measurements/full_ar').glob('*.json'):
 for x in json.loads(p.read_text())['rows']:lookup[2,x['group_id']]={'reference_ids':x['output_ids'],'reference_finish':x['finish_reason']}
extra=json.loads((R/'setup/extra_references.json').read_text()) if (R/'setup/extra_references.json').exists() else {}
missing={};policies={}
for policy in ['oracle','learned']:
 rows=[]
 for x in data:
  d=x['label'] if policy=='oracle' else router.predict(x['text'])[0];cap=8192 if x['label']==1 else 2048
  msg=messages(d,x['text'],systems);tokens=ts[d].apply_chat_template(msg,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
  if d==x['label']:assert msg==x['messages']
  key=hashlib.sha256(json.dumps([d,tokens,cap]).encode()).hexdigest();ref=lookup.get((d,x['group_id'])) if d==x['label'] else extra.get(key)
  row={'domain':d,'source_domain':x['label'],'group_id':x['group_id'],'text':x['text'],'max_tokens':cap,'prompt_token_ids':tokens}
  if ref is None:missing[key]=row
  else:
   if 'prompt_token_ids' in ref:assert ref['prompt_token_ids']==tokens
   row.update(reference_ids=ref['reference_ids'],reference_finish=ref['reference_finish'])
  rows.append(row)
 policies[policy]=rows
(R/'setup/missing_references.json').write_text(json.dumps(missing,indent=2)+'\n')
if not missing:
 for policy,rows in policies.items():
  gate=[]
  for d in range(3):gate+=sorted([r for r in rows if r['source_domain']==d],key=lambda r:len(r['reference_ids']))[:2]
  for reason in ['stop','length']:
   rr=[r for r in rows if r['reference_finish']==reason]
   if rr:gate.append(min(rr,key=lambda r:len(r['reference_ids'])))
  for rep in range(2):
   ordered=list(rows);random.Random(20260911+rep).shuffle(ordered)
   (R/'setup'/f'requests_{policy}_trial{rep}.json').write_text(json.dumps({'gate':gate,'full':ordered},indent=2)+'\n')
print('MISSING_REFERENCES',len(missing))
