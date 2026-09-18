"""Prompt-only domain labels; no answer, target-ID or system-template inputs."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent;E=R.parent
for folder in ['setup','validation','results','data']:(R/folder).mkdir(exist_ok=True)
SOURCES={
 'math':('dflash_lora_pilot_20260906/setup/math_train.json','dflash_workload_transfer_20260908/setup/math_eval.json'),
 'kicad':('dflash_kicad_mapping_20260908/setup/train.json','dflash_kicad_mapping_20260908/setup/eval.json'),
 'nanocoder':('dflash_nanocoder_20260909/setup/train.json','dflash_nanocoder_20260909/setup/eval.json')}
def text(row,domain):
 if domain=='math':return row['question'].strip()
 raw='\n\n'.join(m['content'] for m in row['messages'] if m['role']=='user')
 return raw if domain=='nanocoder' else raw.strip()
def sha(b):return hashlib.sha256(b).hexdigest()
outputs={'train':[],'eval':[]};sources={};systems={}
for label,(domain,paths) in enumerate(SOURCES.items()):
 for split,name in zip(outputs,paths):
  p=E/name;rows=json.loads(p.read_text());assert len(rows)==(4096 if split=='train' else 128)
  sources[name]=sha(p.read_bytes())
  for row in rows:
   message=text(row,domain);assert message
   outputs[split].append({'group_id':row['group_id'],'domain':domain,'label':label,'text':message,'text_sha256':sha(message.encode()),'messages':row['messages']})
   ss=[m['content'] for m in row['messages'] if m['role']=='system']
   systems.setdefault(domain,ss);assert systems[domain]==ss
train_hashes={r['text_sha256'] for r in outputs['train']};overlap=[r['group_id'] for r in outputs['eval'] if r['text_sha256'] in train_hashes]
assert not overlap,overlap
(R/'data').mkdir(exist_ok=True)
for split,rows in outputs.items():(R/('data' if split=='train' else 'setup')/f'{split}.json').write_text(json.dumps(rows,indent=2)+'\n')
(R/'setup/systems.json').write_text(json.dumps(systems,indent=2)+'\n')
protocol={'routing':'request-level hard top1; fixed for entire generated sequence','experts':'frozen actual Qwen3-4B LoRAs: GSM8K, KiCad, NanoCoder; matching existing DFlash fusion correction','router_input':'user request only; Math unwrapped question; no system messages, gold IDs, reference answers or output caps','labels':'source-domain ID; not best-expert quality labels','training_examples':12288,'eval_examples':384,'source_sha256':sources,'inference':'vLLM pinned existing0.28.0 deployment; one LoRARequest target and same adapter-ID correction','evaluation':'12 clients; compare routed native drafter vs routed fitted corrections, router included in timing; score routing accuracy separately; selected-target AR references required','limits':'in-distribution domain classification; no claim of optimal expert choice or per-token target MoE','gpu_cap':4}
(R/'setup/protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
(R/'validation/data.json').write_text(json.dumps({'passed':True,'train_eval_text_overlap':overlap,'counts':{s:len(x) for s,x in outputs.items()},'training_text_duplicates':12288-len(train_hashes)},indent=2)+'\n')
print({s:len(x) for s,x in outputs.items()})
