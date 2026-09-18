"""Precommit a fresh GSM8K test subset using the pinned upstream prompt."""
from common import *
import random,pyarrow.parquet as pq,ast

def main():
    contract=json.loads((OLD/'setup/math_contract.json').read_text())
    tree=ast.parse((OLD/'setup/math_upstream/eval_gsm8k.py').read_text())
    prompt=next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROMPT' for t in x.targets))
    assert prompt==contract['prompt']
    excluded={x['group_id'] for split in ['train','eval'] for x in json.loads((OLD/f'setup/math_{split}.json').read_text())}
    p=OLD/'setup/gsm8k/test.parquet';rows=pq.read_table(p).to_pylist();random.Random(20260907).shuffle(rows)
    chosen=[];seen=set(excluded)
    for x in rows:
        gid=hashlib.sha256(x['question'].strip().encode()).hexdigest()
        if gid in seen:continue
        seen.add(gid);chosen.append(dict(group_id=gid,question=x['question'],reference=x['answer'],messages=[dict(role='user',content=prompt.format(q=x['question']))]))
        if len(chosen)==128:break
    assert len(chosen)==128 and len({x['group_id'] for x in chosen})==128
    assert all(x['group_id'] not in excluded and x['messages'][0]['content']==prompt.format(q=x['question']) for x in chosen)
    put(R/'setup/confirmation_eval.json',chosen)
    put(R/'setup/confirmation_contract.json',{'dataset':'openai/gsm8k','revision':contract['revision'],'test_parquet_sha256':sha(p),
      'author_code_revision':contract['author_code_revision'],'prompt':prompt,'count':128,'cap':2048,'temperature':0,'thinking':False,
      'selection':'Python Random(20260907), exclude all prior pilot train/eval question hashes',
      'evaluation_sha256':sha(R/'setup/confirmation_eval.json'),'excluded_count':len(excluded),
      'primary_pair':['fusion_r56','draft_r3'],'control':'original draft','target_conditions':['adapted target','base target without LoRA'],
      'purpose':'Confirm smallest matched budget on unused prompts; diagnose whether gains transfer to base target. Not a matched base-trained causal control.',
      'predeclared_before_rank_results':True})
    for i in [0,1,64,127]:print(i,json.dumps(chosen[i]),flush=True)
if __name__=='__main__':main()
