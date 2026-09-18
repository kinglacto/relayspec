"""Pinned local GSM8K acquisition and upstream prompt provenance."""
import json,hashlib,urllib.request,random,ast
from pathlib import Path
import pyarrow.parquet as pq
R=Path(__file__).resolve().parent
REV='816390766c9251cb0e8a1699b145ec56dd83bf67'
DS='740312add88f781978c0658806c59bc2815b9866'
records=[]
def fetch(url,p):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=60).read())
 records.append({'url':url,'file':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
 return p
for name in ['gsm8k_grpo.py','eval_gsm8k.py','gsm8k_extract.py','grpo_rewards.py']:
 fetch(f'https://raw.githubusercontent.com/notwitcheer/llm-bench-rig/{REV}/scripts/train/{name}',R/'setup/math_upstream'/name)
for name in ['test_gsm8k_extract.py','test_grpo_rewards.py']:
 fetch(f'https://raw.githubusercontent.com/notwitcheer/llm-bench-rig/{REV}/tests/{name}',R/'setup/math_upstream'/name)
tree=ast.parse((R/'setup/math_upstream/eval_gsm8k.py').read_text())
prompt=next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROMPT' for t in x.targets))
seen={}
for split,count in [('train',4096),('test',128)]:
 p=fetch(f'https://huggingface.co/datasets/openai/gsm8k/resolve/{DS}/main/{split}-00000-of-00001.parquet',R/'setup/gsm8k'/f'{split}.parquet')
 rows=pq.read_table(p).to_pylist();random.Random(42).shuffle(rows)
 selected=[]
 for x in rows:
  k=hashlib.sha256(x['question'].strip().encode()).hexdigest()
  if k in seen:continue
  seen[k]=split
  selected.append({'group_id':k,'question':x['question'],'reference':x['answer'],'messages':[{'role':'user','content':prompt.format(q=x['question'])}]})
  if len(selected)==count:break
 assert len(selected)==count
 (R/'setup'/('math_train.json' if split=='train' else 'math_eval.json')).write_text(json.dumps(selected,indent=2))
contract={'dataset':'openai/gsm8k','revision':DS,'author_code_revision':REV,'prompt':prompt,'train_count':4096,'eval_count':128,'train_split':'train','eval_split':'test','selection':'Python Random(42), unique stripped-question SHA256, disjoint train/test','train_response_cap':4096,'eval_response_cap':2048,'thinking':False,'epochs':3,'checkpoint':'final','feature_sampling':0.25,'mapper':'five added linear 2560-to-2560 context maps; frozen drafter embeddings/head; identity initialization','deviations':['BF16 vLLM deployment instead of author Unsloth 4-bit','thinking explicitly disabled','response caps 4096 train /2048 eval instead of author512','128 evaluation examples; deterministic Python shuffle instead of datasets shuffle'],'files':records}
(R/'setup/math_contract.json').write_text(json.dumps(contract,indent=2))
print('PREPARED 4096 train, 128 test, pinned original prompt')
