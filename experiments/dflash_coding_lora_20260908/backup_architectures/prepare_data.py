"""Declared Strandset schema bridge into the author's unchanged chat formatter.
No executable correctness labels are generated. Original structured inputs and
reference strings are retained; target-generated continuations supply mapper CE.
"""
from pathlib import Path
import json,ast,sys,hashlib,random,argparse,collections
import pyarrow.parquet as pq
R=Path(__file__).resolve().parent;UP=R/'upstream/slm-rust-model';sys.path.insert(0,str(UP))
from rustmentor.data.preprocessing import format_strandset_sample
from rustmentor.config import SYSTEM_PROMPT
TASKS={'bug_detection':'Identify and fix the bug in the Rust code; explain the fix.','comment_generation':'Add helpful comments to the Rust code.','docstring_generation':'Write Rust documentation comments for the supplied code.','code_explanation':'Explain how the Rust code works.','function_naming':'Suggest an appropriate function name for the Rust code.','code_generation':'Implement the described task in Rust using the supplied context.','code_summarization':'Summarize the Rust code.','code_refactoring':'Refactor the Rust code while preserving its behavior.','code_review':'Review the Rust code and explain improvements.','variable_naming':'Suggest appropriate variable names for the Rust code.','code_optimization':'Optimize the Rust code while preserving its behavior.','test_generation':'Write Rust tests for the supplied code and specification.','api_usage_prediction':'Identify the appropriate API usage for the supplied Rust context.','code_search':'Find the Rust code relevant to the supplied query.','code_completion':'Complete the supplied Rust code.'}
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def convert(row,index,split):
 cat=row['task_category'];assert cat in TASKS
 try:obj=json.loads(row['input_data'])
 except json.JSONDecodeError:obj=ast.literal_eval(row['input_data'])
 if not isinstance(obj,dict) or not obj:raise ValueError('Unresolved non-object or empty structured input')
 if not isinstance(row['output_data'],str) or not row['output_data'].strip():raise ValueError('Missing publisher reference')
 instruction=TASKS[cat]+'\n\nSupplied task data:\n'+json.dumps(obj,ensure_ascii=False,indent=2)
 formatted=format_strandset_sample({'instruction':instruction,'output':row['output_data']})
 if formatted is None:return None
 messages=formatted['conversations'];assert messages[0]['content']==SYSTEM_PROMPT and messages[-1]['content']==row['output_data']
 return {'group_id':f'rust/{split}/{index}','messages':messages[:-1],'reference':row['output_data'],'source_split':split,'source_index':index,'task_category':cat,'crate_name':row['crate_name'],'source_input_sha256':digest(row['input_data']),'prompt_sha256':digest(instruction)}
def table(split):return pq.read_table(R/'dataset/data'/f'{split}-00000-of-00001.parquet').to_pylist()
def main(a):
 (R/'validation').mkdir(exist_ok=True);test=table('test')
 if a.audit:
  cases=[];seen=set()
  for i,row in enumerate(test):
   cat=row['task_category']
   if cat in seen:continue
   assert format_strandset_sample(row) is None,'Upstream schema behavior changed; inspect before use'
   x=convert(row,i,'test')
   if x is None:continue
   seen.add(cat);assert x['messages'][0]['role']=='system' and x['messages'][1]['role']=='user';cases.append(x)
  assert seen==set(TASKS)
  malformed={**test[0],'input_data':'{not parseable'}
  try:convert(malformed,0,'bad');raise AssertionError('Malformed structure accepted')
  except (SyntaxError,ValueError):pass
  (R/'validation/data_cases.json').write_text(json.dumps({'passed':True,'categories':sorted(seen),'cases':cases,'malformed_input_status':'unresolved, not assigned a wrong-answer label','upstream_discrepancy':'All native-schema examples return None in author formatter; explicit input_data/output_data bridge supplies instruction/output. Author target-training claim is not independently reproduced.'},indent=2)+'\n');print('Audited',len(cases),'task contracts');return
 assert json.loads((R/'validation/manual_data_gate.json').read_text())['passed']
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(R.parents[1]/'model_staging/dflash_qwen3_4b/target',local_files_only=True)
 def eligible(row,i,split):
  x=convert(row,i,split)
  if x is None:return None
  n=len(tok.apply_chat_template(x['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False))
  if n>3072:return None
  x['prompt_tokens']=n;return x
 groups=collections.defaultdict(list);excluded=[]
 for i,row in enumerate(test):
  try:x=eligible(row,i,'test')
  except (ValueError,SyntaxError,TypeError) as e:excluded.append({'split':'test','index':i,'status':'unresolved_schema','error':str(e)});continue
  if x:groups[x['task_category']].append(x)
 assert set(groups)==set(TASKS)
 rng=random.Random(20260908)
 for v in groups.values():rng.shuffle(v)
 ev=[]
 while len(ev)<128:
  old=len(ev)
  for cat in TASKS:
   if groups[cat] and len(ev)<128:ev.append(groups[cat].pop())
  assert len(ev)>old,'Insufficient eligible publisher test rows'
 blocked={digest(row['input_data']) for row in test};data=table('train');order=list(range(len(data)));rng.shuffle(order);pool=[];seen=set()
 for i in order:
  row=data[i]
  if digest(row['input_data']) in blocked:continue
  try:x=eligible(row,i,'train')
  except (ValueError,SyntaxError,TypeError) as e:excluded.append({'split':'train','index':i,'status':'unresolved_schema','error':str(e)});continue
  if x and x['prompt_sha256'] not in seen:pool.append(x);seen.add(x['prompt_sha256'])
  if len(pool)>=8192 and set(TASKS)<={x['task_category'] for x in pool}:break
 probe=[]
 for cat in TASKS:
  candidates=[x for x in pool if x['task_category']==cat];assert len(candidates)>=2;probe.extend(candidates[:2])
 for x in [min(pool,key=lambda x:x['prompt_tokens']),max(pool,key=lambda x:x['prompt_tokens'])]:
  if x not in probe:probe.append(x)
 for x in pool:
  if len(probe)==32:break
  if x not in probe:probe.append(x)
 selected=probe+[x for x in pool if x not in probe];selected=selected[:4096];assert len(selected)==4096
 assert not ({x['source_input_sha256'] for x in selected}&{x['source_input_sha256'] for x in ev})
 for name,rows in [('train',selected),('eval',ev)]:
  (R/'setup'/f'{name}.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
 contract={'dataset_revision':json.loads((R/'setup/dataset_info.json').read_text())['sha'],'train_count':4096,'eval_count':128,'train_selection':'seed20260908 random unique train prompts, first32 cover all15 categories and prompt-length extremes','eval_selection':'seed20260908 balanced round robin from publisher test split; all15 categories','prompt_cap':3072,'no_prompt_truncation':True,'train_response_cap':4096,'eval_response_cap':2048,'target_always':'Qwen3-4B plus RustMentor LoRA','system_prompt':SYSTEM_PROMPT,'task_instructions':TASKS,'schema_bridge':'canonical author formatter receives declared instruction/output fields created from original Strandset structured data; no target-training replication claim','decoding':'greedy, thinking disabled; deviation from author sampling example','quality_scoring':'No new code-execution or task-accuracy labels; teacher token agreement and inference metrics only','source_split_overlap':'all publisher test input hashes excluded from mapper training; semantic overlap not ruled out','category_counts':{name:dict(collections.Counter(x['task_category'] for x in rows)) for name,rows in [('train',selected),('eval',ev)]},'unresolved_inputs':excluded}
 (R/'setup/data_contract.json').write_text(json.dumps(contract,indent=2)+'\n');print('Prepared 4096 training and128 evaluation prompts')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');main(p.parse_args())
