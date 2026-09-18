"""T1 base-target EAGLE3: unchanged upstream tree; saved prompt IDs and synchronized timing."""
from pathlib import Path
import argparse,json,sys,time,os,hashlib
E=Path(__file__).resolve().parent;P=E.parent;ROOT=P.parents[1];OLD=ROOT/'experiments/dflash_ready_20260913'
sys.path[:0]=[str(OLD/'compat/EAGLE'),str(P)]
import torch
from eagle.model.ea_model import EaModel
from transformers import AutoTokenizer
from common import put,read,path,digest
from output_contract import response_prefix
import importlib.metadata
p=argparse.ArgumentParser();p.add_argument('--task',choices=['math','gsm','code','chat'],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
c=read(P/'configs/T1.json');manifest=read(ROOT/'model_staging/eagle3_qwen3_8b/download_manifest.json')
if not a.preflight:assert read(E/'readiness.json')['standalone_passed']
rows=read(path(c['eval'][a.task]));warm=read(path(c['warmup']));assert len(rows)==128
if a.preflight:
 dev=read(P/'data/workloads/qwen'/f'{a.task}_development.json');rows=[min(dev,key=lambda x:len(x['prompt_token_ids'])),max(dev,key=lambda x:len(x['prompt_token_ids']))]
model=EaModel.from_pretrained(base_model_path=str(path(c['target_model'])),ea_model_path=str(ROOT/'model_staging/eagle3_qwen3_8b'),total_token=60,depth=7,top_k=10,use_eagle3=True,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
model.tokenizer=AutoTokenizer.from_pretrained(path(c['target_model']));capacity=max(len(x['prompt_token_ids']) for x in rows+warm)+2048+92
@torch.inference_mode()
def gen(row,cap,ar=False):
 ids=torch.tensor([row['prompt_token_ids']],device='cuda');f=model.naivegenerate if ar else model.eagenerate
 return f(ids,temperature=0,top_p=1,top_k=0,max_new_tokens=cap,max_length=capacity,log=True)
for row in warm[:2]:gen(row,64)
out=E/('validation' if a.preflight else 'measurements')/(a.task+'.json');contract={'target':c['target_revision'],'draft':manifest['revision'],'tree':[60,7,10],'cap':64 if a.preflight else 2048,'ids':[x['id'] for x in rows],'code':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
result={'complete':False,'contract':contract,'rows':[],'backend':'upstream EAGLE Transformers custom KV model','target_lora':None,'compatibility':read(OLD/'setup/eagle_compat.json'),'source':read(OLD/'setup/eagle_source.json'),'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers']},'output_contract':'first EOS inclusive or requested cap; raw upstream tail preserved; time includes all upstream work'}
if out.exists():
 old=read(out);assert old['contract']==contract;result=old
for row in rows:
 if row['id'] in {x['id'] for x in result['rows']}:continue
 torch.cuda.synchronize();start=time.perf_counter();ids,new,index=gen(row,contract['cap']);torch.cuda.synchronize();seconds=time.perf_counter()-start;raw_tokens=ids[0,len(row['prompt_token_ids']):].tolist();tokens=response_prefix(raw_tokens,contract['cap'],model.tokenizer.eos_token_id)
 x={'id':row['id'],'output_ids':tokens,'raw_output_ids':raw_tokens,'seconds':seconds,'mean_tps':len(tokens)/seconds,'verification_steps':int(index)+1,'accepted_tokens_upstream':int(new),'mean_acceptance':int(new)/(int(index)+1),'emitted_per_verification':len(tokens)/(int(index)+1),'peak_memory_bytes':torch.cuda.max_memory_allocated(),'text':model.tokenizer.decode(tokens)}
 if a.preflight:
  ar,_,_=gen(row,contract['cap'],ar=True);x['raw_ar_ids']=ar[0,len(row['prompt_token_ids']):].tolist();x['ar_ids']=response_prefix(x['raw_ar_ids'],contract['cap'],model.tokenizer.eos_token_id);x['agreement']=x['ar_ids']==tokens
 result['rows'].append(x);put(out,result);print(a.task,len(result['rows']),flush=True)
result['complete']=True;put(out,result)
