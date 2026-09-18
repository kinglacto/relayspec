"""Pinned upstream EaModel generator; custom workload/timing harness, active LoRA target."""
from pathlib import Path
import argparse,json,time,sys,os,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R/'compat/EAGLE'))
import torch
from peft import PeftModel
from transformers import AutoTokenizer
from eagle.model.ea_model import EaModel
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--domain',required=True);p.add_argument('--phase',choices=['gate','full'],default='gate');p.add_argument('--method',choices=['eagle3','eagle_ar'],default='eagle3');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--total-token',type=int,default=60);p.add_argument('--depth',type=int,default=7);p.add_argument('--tree-top-k',type=int,default=10);a=p.parse_args()
c=json.loads(Path(a.config).read_text());d=a.domain;pair=ROOT/c['pair'];adapter=ROOT/c['adapters'][d];draft=ROOT/c['eagle'];assert adapter.is_dir()
source=ROOT/c.get('data_setup','experiments/dflash_auf32_20260912/setup');rows=json.loads((source/f'{d}_eval.json').read_text());train=json.loads((source/f'{d}_train.json').read_text())
capacity_rows=rows+train[:2]
if a.phase=='gate':
 selected=json.loads((source/f'{d}_gate_ids.json').read_text());rows=[x for x in rows if x['group_id'] in selected]
rows=rows[a.worker::a.workers];torch.manual_seed(0)
# No modifications to upstream tree generation, verification, or acceptance algorithm.
model=EaModel.from_pretrained(base_model_path=str(pair/'target'),ea_model_path=str(draft),total_token=a.total_token,depth=a.depth,top_k=a.tree_top_k,use_eagle3=True,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
model.base_model=PeftModel.from_pretrained(model.base_model,str(adapter),is_trainable=False).merge_and_unload().eval()
tok=AutoTokenizer.from_pretrained(ROOT/c['tokenizers'][d],local_files_only=True);model.tokenizer=tok
cap=8192 if d=='kicad' else 2048
# Upstream log=True returns (full sequence, newly accepted tokens, zero-based last step).
def inputs(row):
 text=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 return tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'].cuda()
# Upstream allocates persistent KV storage on the first call; all calls need the same sufficient capacity.
cache_capacity=max(inputs(row).shape[1] for row in capacity_rows)+cap+a.total_token+32
generate=model.eagenerate if a.method=='eagle3' else model.naivegenerate
@torch.inference_mode()
def run(ids,limit):return generate(ids,temperature=0,top_p=1,top_k=0,max_new_tokens=limit,max_length=cache_capacity,log=True)
for row in train[:2]:run(inputs(row),64)
out=R/'measurements'/f'{Path(a.config).stem}_{d}_{a.method}_{a.phase}_part{a.worker}.json';out.parent.mkdir(exist_ok=True)
result={'method':a.method,'domain':d,'phase':a.phase,'rows':[],'target_adapter':str(adapter),'draft':str(draft),'compatibility_patch':json.loads((R/'setup/eagle_compat.json').read_text()),'upstream':json.loads((R/'setup/eagle_source.json').read_text()),'tree':{'total_tokens':a.total_token,'depth':a.depth,'top_k':a.tree_top_k},'cap':cap,'cache_capacity':cache_capacity,'temperature':0,'thinking':False,'timing':'CUDA synchronized generation including prefill; excludes load, prompt preparation, warmup; upstream custom KV model','agreement_checked':False,'length_validity_checked':False,'gpu':torch.cuda.get_device_name(),'complete':False}
if out.exists():
 previous=json.loads(out.read_text())
 for key in ['method','domain','phase','target_adapter','draft','tree','cap','temperature','thinking','cache_capacity']:
  assert previous[key]==result[key],('Incompatible resume',key)
 expected={row['group_id'] for row in rows}
 assert all(row['group_id'] in expected for row in previous['rows'])
 assert len({row['group_id'] for row in previous['rows']})==len(previous['rows'])
 result['rows']=previous['rows']
 result['resumed_from_jobs']=previous.get('resumed_from_jobs',[])+[previous.get('slurm_job_id')]
result['slurm_job_id']=os.environ.get('SLURM_JOB_ID')
done={row['group_id'] for row in result['rows']}
for row in rows:
 if row['group_id'] in done:continue
 ids=inputs(row);torch.cuda.synchronize();t=time.perf_counter();output,new_tokens,index=run(ids,cap);torch.cuda.synchronize();seconds=time.perf_counter()-t
 generated=output[0,ids.shape[1]:].tolist();steps=int(index)+1
 result['rows'].append({'group_id':row['group_id'],'output_ids':generated,'seconds':seconds,'tokens_per_second':len(generated)/seconds,'accepted_new_tokens_upstream':int(new_tokens),'verification_steps':steps,'acceptance_length':int(new_tokens)/steps if a.method=='eagle3' else None})
 tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)
 print('DONE',d,a.method,len(result['rows']),flush=True)
result['complete']=True;out.write_text(json.dumps(result,indent=2))
