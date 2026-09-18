from pathlib import Path
import json,hashlib
from transformers import AutoTokenizer
R=Path(__file__).resolve().parent;root=R.parents[1];tok=AutoTokenizer.from_pretrained(root/'model_staging/dflash_qwen3_4b/target',local_files_only=True)
paths=[root/'experiments/dflash_workload_transfer_20260908/setup/math_eval.json',root/'experiments/dflash_kicad_mapping_20260908/setup/eval.json',root/'experiments/dflash_coding_lora_20260908/setup/eval.json']
refs=json.loads((R/'setup/references.json').read_text());probe=json.loads((R/'setup/probe_indices.json').read_text());names=['math','kicad','rust'];allrows=[]
for d,p in enumerate(paths):
 rows=json.loads(p.read_text())[:128];index={x['group_id']:x for x in refs[names[d]]['ar']};out=[]
 for i,row in enumerate(rows):
  ref=index[row['group_id']];out.append({'domain':d,'index':i,'group_id':row['group_id'],'prompt_token_ids':tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False),'max_tokens':8192 if d==1 else 2048,'reference_ids':ref['output_ids'],'reference_finish':ref['finish_reason']})
 allrows.append(out)
full=[allrows[d][i] for i in range(128) for d in range(3)];gate=[allrows[d][probe[names[d]][i]] for i in range(2) for d in range(3)]
# Repeat in reverse order to check recycling and adapter slot/order changes.
gate+=list(reversed(gate[:3]))
(R/'setup/requests.json').write_text(json.dumps({'full':full,'gate':gate}))
print('Prepared384 full and9 gate requests with exact target references')
