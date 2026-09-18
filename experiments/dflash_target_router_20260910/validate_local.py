from pathlib import Path
import json,hashlib,time,numpy as np
from transformers import AutoTokenizer
from router import Router
from contract import messages
R=Path(__file__).resolve().parent;ROOT=R.parents[1];tok=AutoTokenizer.from_pretrained(ROOT/'model_staging/dflash_qwen3_4b/target',local_files_only=True);gate=Router(R/'modules');systems=json.loads((R/'setup/systems.json').read_text());evals=json.loads((R/'setup/eval.json').read_text());lookup={(r['label'],r['group_id']):r for r in evals}
checked=0
for rep in range(2):
 data=json.loads((R/'setup'/f'requests_trial{rep}.json').read_text())
 for row in data['full']:
  d,p=gate.predict(row['text']);assert d==row['domain'];assert messages(d,row['text'],systems)==lookup[d,row['group_id']]['messages']
  tokens=tok.apply_chat_template(messages(d,row['text'],systems),tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False);assert tokens==row['prompt_token_ids'];checked+=1
cases=[('math','I have three apples and buy five more. How many apples do I have?'),('kicad','Design a KiCad netlist with a 555 timer, resistor, capacitor, VCC and GND.'),('rust','Explain how Rust ownership and borrowing work with a Vec<String>.'),('ambiguous','Write Rust code that parses a KiCad netlist.'),('out_of_scope','Translate this greeting into French.'),('out_of_scope','雪 ❄️')]
manual=[]
for expected,text in cases:
 d,p=gate.predict(text);manual.append({'expected':expected,'text':text,'selected':['math','kicad','rust'][d],'probabilities':p})
 for repeat in range(3):assert gate.predict(text)==(d,p)
 if expected not in ['ambiguous','out_of_scope']:assert ['math','kicad','rust'][d]==expected
manifest={'passed':True,'prompt_contract_checks':checked,'router_reference_decisions':384,'manual_cases':manual,'note':'Ambiguous and outside-domain cases have no canonical expert label and are not scored as wrong; this is a closed-set classifier with no OOD guarantee. All in-distribution routing decisions are unchanged across probability export and canonical rendering.','source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py') if not p.is_symlink()}}
(R/'validation/local_release.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manual,indent=2));print('CANONICAL_PROMPTS',checked)
