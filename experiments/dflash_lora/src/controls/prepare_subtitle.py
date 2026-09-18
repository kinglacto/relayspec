"""Independent evaluation contract; never represented as author's unpublished eval."""
from common import *
import random,pyarrow.parquet as pq
D=R/'setup/subtitle'
train=[json.loads(x) for x in (D/'dataset_v4adv.jsonl').read_text().splitlines()];random.Random(42).shuffle(train)
system=train[0]['messages'][0]['content'];assert all(x['messages'][0]['content']==system for x in train)
seen={line.strip() for x in train for line in x['messages'][1]['content'].splitlines()}
examples=[]
for x in train[:1536]:
 msgs=x['messages'][:2];examples.append({'group_id':hashlib.sha256(msgs[1]['content'].encode()).hexdigest(),'messages':msgs,'reference':x['messages'][2]['content']})
assert len({x['group_id'] for x in examples})==1536
put(D/'train.json',examples)
rows=pq.read_table(D/'opus_test.parquet').to_pylist();random.Random(20260908).shuffle(rows);selected=[]
for row in rows:
 x=row['translation'];en=x['en'].strip()
 if not 1<=len(en)<=80 or '\n' in en or en in seen:continue
 seen.add(en);selected.append(x)
assert len(selected)>=128*8,len(selected)
eval=[]
for start in range(0,128*8,8):
 chunk=selected[start:start+8];en='\n'.join(x['en'].strip() for x in chunk)
 eval.append({'group_id':hashlib.sha256(en.encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':en}],'reference':'\n'.join(x['es'].strip() for x in chunk)})
put(D/'eval.json',eval)
put(D/'contract.json',{'adapter':'Hookem22/qwen3-4b-subtitle-es-v4adv-lora','adapter_revision':'3b0b976a76472013b9bc99bbae52d11e1c221776','training_dataset':'Hookem22/subtitle-es-v4adv','training_revision':'56c15228d70ccc8c5d4def53a0c9fcee8aeb30c4','train_count':1536,'eval_dataset':'Helsinki-NLP/opus-100','eval_revision':'805090dc28bf78897da9641cdf08b61287580df9','eval_split':'en-es test','eval_count':128,'source_lines_per_prompt':8,'selection':'Random20260908; unique nonempty English single lines <=80 characters, excluding author training lines; eight unrelated sentences per request','deviations':['Independent batched translation workload, not coherent author scenes or replication of reported36scene score','Author target is Unsloth4bit derivative; deploy BF16 original Qwen3-4B','No author verifier source found; do not claim canonical task-quality replication','OPUS references are unconstrained translations, not <=42-character gold outputs'],'prompt':system,'thinking':False,'temperature':0,'eval_cap':2048,'training_cap':4096,'stage':'bounded runtime validation only'})
print('Prepared1536train/128eval; independent8line translation batches.')
