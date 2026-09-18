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

 old=json.loads((R.parent/'dflash_kicad_mapping_20260908/setup/train.json').read_text());heldout=json.loads((R.parent/'dflash_kicad_mapping_20260908/setup/eval.json').read_text());assert [x['group_id'] for x in training[:4096]]==[x['group_id'] for x in old]
 assert not {x['group_id'] for x in training}&{x['group_id'] for x in heldout}
 (R/'setup/eligible_train.json').write_text(json.dumps(training,ensure_ascii=False)+'\n')
 audit={'raw_rows':raw,'filtered_rows':len(items),'publisher_train_rows':len(train),'eligible_unique_direct_train_prompts':len(training),'old_4096_prefix_exact':True,'heldout_overlap':0,'seconds':time.time()-t0,'template_failures':failures}
 (R/'setup/availability.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
