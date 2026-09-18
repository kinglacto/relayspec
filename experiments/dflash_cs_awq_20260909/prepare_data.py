"""Explicit mapper-only split of two pinned PrimeIntellect source shards.

This is not the target author's unpublished split or a target-quality benchmark.
Preserve source problem text verbatim; never parse model answers into labels.
"""
from pathlib import Path
import json,random,hashlib,re
import pyarrow.parquet as pq
from transformers import AutoTokenizer
R=Path(__file__).resolve().parent
tok=AutoTokenizer.from_pretrained(R/'target',local_files_only=True)
rows=[];seen=set();sources=[];excluded=[]
for file in sorted((R/'dataset/primeintellect').glob('*.parquet')):
    sources.append({'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
    for i,x in enumerate(pq.read_table(file).to_pylist()):
        body=x['problem'].removeprefix('Solve the following coding problem using the programming language python:').strip()
        body=re.sub(r'^Time Limit:[^\n]*\n','',body).strip()
        if body.startswith(('Example\n\nInput','Input\n\n')) or '<image>' in body:
            excluded.append({'file':file.name,'index':i,'reason':'manual audit: missing problem specification or image asset; unresolved input excluded, not scored wrong'})
            continue
        assert isinstance(x['problem'],str) and x['problem'].strip()
        assert isinstance(x['solutions'],list) and all(isinstance(s,str) for s in x['solutions'])
        digest=hashlib.sha256(x['problem'].encode()).hexdigest()
        if digest in seen:continue
        seen.add(digest)
        messages=[{'role':'user','content':x['problem']}]
        ids=tok.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
        if len(ids)>3072:
            excluded.append({'file':file.name,'index':i,'reason':'prompt exceeds3072; no truncation'});continue
        rows.append({'group_id':f'cs/{file.stem}/{i}','messages':messages,'reference':x['solutions'],
                     'source_file':file.name,'source_index':i,'prompt_sha256':digest,'prompt_tokens':len(ids)})
random.Random(20260909).shuffle(rows)
assert len(rows)>=4224
evaluation=rows[:128];pool=rows[128:]
# Put prompt length extremes into the bounded training check before random rows.
extremes=sorted(pool,key=lambda x:x['prompt_tokens'])
first=[extremes[0],extremes[-1]]
train=(first+[x for x in pool if x not in first])[:4096]
assert not ({x['prompt_sha256'] for x in train}&{x['prompt_sha256'] for x in evaluation})
for name,data in [('train',train),('eval',evaluation)]:
    (R/'setup'/f'{name}.json').write_text(json.dumps(data,ensure_ascii=False)+'\n')
contract={'dataset':'agentica-org/DeepCoder-Preview-Dataset','config':'primeintellect',
          'revision':'177913a7bd43791646ef6a43645caa3c871ab3db','sources':sources,
          'selection':'two publisher train shards 2 and3; exact prompt deduplication, seed20260909 shuffle, first128 mapper-held-out eval, remaining4096 train with length extremes first',
          'target_training_overlap':'unknown; not held out from target training and not a target-quality estimate',
          'train_count':4096,'eval_count':128,'train_response_cap':4096,'eval_response_cap':2048,
          'prompt_contract':'verbatim problem as single user message; release chat template, thinking disabled',
          'verifier':'exact AR token IDs and finish reason; no executable-code labels',
          'excluded':excluded,'manual_data_gate_pending':True}
(R/'setup/data_contract.json').write_text(json.dumps(contract,indent=2)+'\n')
print('Prepared mapper train4096/eval128; manual gate pending')
