"""Pinned DFlash native rollouts then one teacher-forced capture; active 8B LoRA only."""
from pathlib import Path
import argparse,json,sys,time,hashlib,os
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_transformers_20260912/upstream'))
from dflash.model import DFlashDraftModel,dflash_generate,extract_context_feature
from dflash.benchmark import stop_token_ids
p=argparse.ArgumentParser();p.add_argument('--domain',choices=['math','codealpaca'],required=True);p.add_argument('--gate',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
c=json.loads((R.parent/'dflash_ready_20260913/setup/qwen8b.json').read_text());pair=ROOT/c['pair'];adapter=ROOT/c['adapters'][a.domain]
rows=json.loads((ROOT/c['data_setup']/f'{a.domain}_train.json').read_text());assert len(rows)==4096
selected=list(enumerate(rows))
if a.gate:
 order=sorted(range(len(rows)),key=lambda i:sum(len(m['content']) for m in rows[i]['messages']))
 chosen=list(dict.fromkeys(list(range(14))+[order[0],order[-1]]))
 selected=[(i,rows[i]) for i in chosen]
else:selected=selected[a.worker::a.workers]
torch.manual_seed(0);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
target=AutoModelForCausalLM.from_pretrained(pair/'target',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();target=PeftModel.from_pretrained(target,adapter,is_trainable=False).merge_and_unload().eval()
draft=DFlashDraftModel.from_pretrained(pair/'draft',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();tok=AutoTokenizer.from_pretrained(ROOT/c['tokenizers'][a.domain],local_files_only=True);stops=stop_token_ids(target,tok);layers=draft.config.dflash_config['target_layer_ids']
out=R/'features'/a.domain;out.mkdir(parents=True,exist_ok=True);records=[]
with torch.inference_mode():
 for index,row in selected:
  dest=out/f'{index:05d}.pt';meta=dest.with_suffix('.json')
  if dest.exists() and meta.exists():
   x=json.loads(meta.read_text());assert x['group_id']==row['group_id'] and x['adapter']==str(adapter) and x['cap']==4096;records.append(x);continue
  prompt=tok.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors='pt',return_dict=False).cuda()
  assert prompt.ndim==2 and prompt.shape[0]==1
  torch.cuda.synchronize();start=time.perf_counter();stats=dflash_generate(draft,target,prompt,4096,stops,0,1,0,block_size=16,return_stats=True);torch.cuda.synchronize();generation=time.perf_counter()-start
  ids=stats.output_ids;start=time.perf_counter();outputs=target.model(input_ids=ids,use_cache=False,output_hidden_states=True,return_dict=True);h=extract_context_feature(outputs.hidden_states,layers)[0].cpu();torch.cuda.synchronize();capture=time.perf_counter()-start
  assert h.shape==(ids.shape[1],20480) and torch.isfinite(h).all()
  record={'group_id':row['group_id'],'full_ids':ids[0].tolist(),'prompt_token_ids':prompt[0].tolist()}
  tmp=dest.with_suffix('.tmp');torch.save({'rows':[record],'features':[h]},tmp);tmp.replace(dest)
  x={'group_id':row['group_id'],'source_index':index,'adapter':str(adapter),'cap':4096,'length':ids.shape[1],'prompt_length':prompt.shape[1],'layer_ids':layers,'generation_seconds':generation,'capture_seconds':capture,'path':str(dest),'row':0,'feature_shape':list(h.shape),'token_sha256':hashlib.sha256(json.dumps(record['full_ids']).encode()).hexdigest()};meta.write_text(json.dumps(x,indent=2));records.append(x);del outputs,h,ids,stats
  print('CAPTURED',a.domain,index,x['length'],generation,capture,flush=True)
(R/'setup').mkdir(exist_ok=True);(R/'setup'/f'{a.domain}_{"gate" if a.gate else "worker"+str(a.worker)}.json').write_text(json.dumps({'complete':True,'records':records,'gate':a.gate,'worker':a.worker,'workers':a.workers,'backend':'pinned DFlash Transformers generation; merged active target LoRA teacher-forced hidden capture'},indent=2))
