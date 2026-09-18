"""Reconstruct publisher split without executing training; retain source row identity."""
from pathlib import Path
import ast,json,hashlib,random,time
R=Path(__file__).resolve().parent
SOURCE=R.parent/'dflash_kicad_mechanism_20260908'

def main():
 from transformers import AutoTokenizer
 from datasets import Dataset
 source=ast.parse((SOURCE/'upstream/train_local.py').read_text())
 tools=next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TOOLS' for t in n.targets))
 tok=AutoTokenizer.from_pretrained(SOURCE/'adapter',local_files_only=True)
 items=[];failures=[];raw=0;t0=time.time()
 for file in ['train_tool_augmented.jsonl','train.jsonl']:
  with (SOURCE/'data'/file).open() as f:
   for idx,line in enumerate(f):
    if not line.strip():continue
    x=json.loads(line)
    if 'messages' not in x:continue
    raw+=1;messages=x['messages'];has_tools=any('tool_calls' in m for m in messages)
    try:text=tok.apply_chat_template(messages,tools=tools if has_tools else None,tokenize=False,add_generation_prompt=False,enable_thinking=False)
    except Exception as e:
     # Preserve author's exact documented fallback, and audit its occurrence.
     failures.append({'file':file,'row':idx,'error':str(e)});parts=[]
     for m in messages:
      content=m.get('content','')
      for tc in m.get('tool_calls',[]):content+='\n<tool_call>\n'+json.dumps(tc['function'])+'\n</tool_call>'
      parts.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>")
     text='\n'.join(parts)
    n=len(tok.encode(text))
    if n<=8192:items.append({'file':file,'row':idx,'tokens':n,'messages':messages,'source_url':x.get('source_url'),'has_tools':has_tools})
    if raw%4000==0:print('FILTER',raw,len(items),flush=True)
 split=Dataset.from_dict({'i':list(range(len(items)))}).train_test_split(test_size=.02,seed=42)
 train=[items[i] for i in split['train']['i']];test=[items[i] for i in split['test']['i']]
 def prompt(x):return json.dumps(x['messages'][:-1],ensure_ascii=False,sort_keys=True)
 training=[{'group_id':hashlib.sha256(prompt(x).encode()).hexdigest(),'messages':x['messages'][:-1],'reference':x['messages'][-1]['content']} for x in train if x['file']=='train.jsonl' and not x['has_tools']]
 unique={x['group_id']:x for x in training};training=list(unique.values());random.Random(42).shuffle(training);assert len(training)>=4096
 (R/'setup/train.json').write_text(json.dumps(training[:4096],ensure_ascii=False)+'\n')
 train_prompts={prompt(x) for x in train};train_sources={x['source_url'] for x in train if x['source_url']}
 eligible=[]
 for x in test:
  if x['file']!='train.jsonl' or x['has_tools'] or x['messages'][-1]['role']!='assistant':continue
  if prompt(x) in train_prompts:continue
  q=hashlib.sha256(prompt(x).encode()).hexdigest()
  eligible.append({'group_id':q,'messages':x['messages'][:-1],'reference':x['messages'][-1]['content'],'source_url':x['source_url'],'source_seen_in_train':bool(x['source_url'] and x['source_url'] in train_sources),'row':x['row'],'reference_full_tokens':x['tokens']})
 random.Random(20260908).shuffle(eligible)
 for name,rows in [('eval',eligible[:128]),('quality',eligible),('warmup',[{'group_id':str(i),'messages':x['messages'][:-1],'reference':x['messages'][-1]['content']} for i,x in enumerate(train) if x['file']=='train.jsonl' and not x['has_tools']][:2])]:
  (R/'setup'/f'{name}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
 audit={'raw_rows':raw,'filtered_rows':len(items),'train':len(train),'validation':len(test),'direct_unique_validation':len(eligible),'template_failures':failures,'seconds':time.time()-t0,'training_script_claim_filtered_rows':16738,'count_matches_claim':len(items)==16738,'source_seen_in_train':sum(x['source_seen_in_train'] for x in eligible),'test_source_disjoint':False,'heldout_status':'candidate reconstructed author validation; not independent test, exact historical provenance not guaranteed by count match'}
 (R/'validation/data.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
