"""Publisher-compatible prompt/filter contract, explicit mapper-only grouped split."""
from pathlib import Path
import json,random,hashlib
import pyarrow.parquet as pq
from transformers import AutoTokenizer
R=Path(__file__).resolve().parent
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
def main():
 tok=AutoTokenizer.from_pretrained(R/'target',local_files_only=True);rows=[];seen=set();excluded={};sources=[]
 for file in sorted((R/'data/source/synthetic_sft').glob('*.parquet')):
  sources.append({'file':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
  for i,x in enumerate(pq.read_table(file).to_pylist()):
   problem=x.get('problem') or x.get('question') or x.get('prompt') or x.get('instruction') or '';solution=x.get('solution') or x.get('answer') or x.get('response') or x.get('output') or ''
   reason=None
   if not isinstance(problem,str) or not problem.strip() or not isinstance(solution,str):reason='missing_text'
   elif not 50<=len(solution)<=12000 or not any(k in solution for k in ['def ','class ']):reason='publisher_solution_length_or_function_filter'
   elif not isinstance(x.get('seed_question'),str) or not x['seed_question'].strip():reason='missing_seed_group'
   elif '<image>' in problem or '![' in problem:reason='unresolved_image_asset'
   if reason:excluded[reason]=excluded.get(reason,0)+1;continue
   digest=sha(problem)
   if digest in seen:continue
   seen.add(digest);messages=[{'role':'system','content':'You are a programming expert.'},{'role':'user','content':problem}]
   ids=tok.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
   assert tok.decode(ids).endswith('<think>\n\n</think>\n\n')
   if len(ids)>3072:excluded['prompt_over3072']=excluded.get('prompt_over3072',0)+1;continue
   rows.append({'group_id':f'prometheus/{file.stem}/{i}','messages':messages,'reference':x.get('code',''),'seed_sha256':sha(x['seed_question']),'prompt_sha256':digest,'prompt_tokens':len(ids),'source_file':file.name,'source_index':i})
 random.Random(20260909).shuffle(rows);assert len(rows)>=4224,len(rows)
 evaluation=[];eval_groups=set()
 for x in rows:
  if x['seed_sha256'] in eval_groups:continue
  evaluation.append(x);eval_groups.add(x['seed_sha256'])
  if len(evaluation)==128:break
 pool=[x for x in rows if x['seed_sha256'] not in eval_groups];assert len(pool)>=4096,len(pool)
 extremes=sorted(pool,key=lambda x:x['prompt_tokens']);first=[extremes[0],extremes[-1]];train=(first+[x for x in pool if x not in first])[:4096]
 assert not ({x['seed_sha256'] for x in train}&eval_groups)
 for name,data in [('train',train),('eval',evaluation)]: (R/'setup'/f'{name}.json').write_text(json.dumps(data,ensure_ascii=False)+'\n')
 contract={'dataset':'microsoft/rStar-Coder','config':'synthetic_sft','revision':'3a7a0a0636ec96e3c1ec42ebe79ade467caa040d','sources':sources,'train_count':4096,'eval_count':128,'selection':'first source shard, publisher solution-length/function filters; exact question dedup; seed20260909 shuffle; eval128 distinct seed_question groups; training4096 from disjoint seed groups, shortest/longest prompts first','prompt_contract':'publisher system You are a programming expert. plus verbatim question; released template enable_thinking=False','deviations':'Mapper split, not reconstruction of publisher curriculum-selected10k; no source-answer correctness scoring or benchmark decontamination claim; grouped split additionally excludes same seed questions across mapper train/eval','target_training_overlap':'unknown; mapper-held-out only','train_response_cap':4096,'eval_response_cap':2048,'excluded':excluded,'manual_data_gate_pending':True,'verifier':'Exact adapted-target AR token IDs and finish reason. No code-execution accuracy labels.'}
 (R/'setup/data_contract.json').write_text(json.dumps(contract,indent=2));print('DATA_READY',len(rows),len(train),len(evaluation),flush=True)
if __name__=='__main__':main()
