"""Resume T2 AR only using the existing upstream DFlash block-size-one path."""
import argparse,sys,json,time,hashlib,os
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[1];OLD=ROOT/'experiments/dflash_phase2_20260913'
sys.path.insert(0,str(OLD))
from common import read,put,sha
p=argparse.ArgumentParser();p.add_argument('--task',choices=['math','gsm','code','chat']);p.add_argument('--preflight',action='store_true');a=p.parse_args()
import torch
from runtime import setup,dflash_generate
c=read(OLD/'configs/T2.json');target,wrapped,draft,tok,stops=setup(c,'ar')
def inputs(r):
 if 'prompt_token_ids' in r:return torch.tensor([r['prompt_token_ids']],device='cuda')
 return tok(tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids.cuda()
def source(t):return ROOT/c['eval'][t]
def run(r,cap):
 ids=inputs(r);torch.cuda.synchronize();start=time.perf_counter();v=dflash_generate(draft,wrapped,ids,cap,stops,0,1,0,block_size=1,return_stats=True);torch.cuda.synchronize();seconds=time.perf_counter()-start
 out=v.output_ids[0,ids.shape[1]:].tolist();return dict(id=r['id'],seconds=seconds,output_ids=out,mean_tps=len(out)/seconds,emitted_lengths=v.acceptance_lengths,ttft=v.time_to_first_token,peak_gpu_bytes=torch.cuda.max_memory_allocated(),text=tok.decode(out,skip_special_tokens=True))
contract=dict(config=c,upstream_sha=sha(ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py'),runtime_sha=sha(OLD/'runtime.py'),worker_sha=sha(__file__),torch=torch.__version__,transformers=__import__('transformers').__version__,cap=2048,block_size=1,dtype='bfloat16',attention='sdpa',temperature=0,top_p=1,top_k=0)
for r in read(ROOT/c['warmup'])[:2]:run(r,64)
if a.preflight:
 evidence=[]
 for task in ['math','gsm','code','chat']:
  rows=read(source(task));assert len(rows)==128 and len({r['id'] for r in rows})==128
  ranked=sorted(rows,key=lambda r:inputs(r).shape[1])
  for r in [ranked[0],ranked[len(ranked)//2],ranked[-1]]:
   v=run(r,16);assert 0<len(v['output_ids'])<=16;assert v['seconds']>0;evidence.append(dict(task=task,prompt_tokens=inputs(r).shape[1],**v))
  old=OLD/f'measurements/T2_ar_{task}_part0.json'
  if old.exists():
   saved=read(old);assert saved['cap']==2048 and saved['method']=='ar' and saved['task']==task
   assert [r['id'] for r in saved['rows']]==[r['id'] for r in rows[:len(saved['rows'])]]
   if saved['rows']:
    v=run(rows[0],16);assert v['output_ids']==saved['rows'][0]['output_ids'][:16],f'Legacy AR disagreement: {task}'
 # Exercise cap-one stopping without altering model weights or the verifier.
 r=read(source('math'))[0];v=run(r,1);assert len(v['output_ids'])==1
 ids=inputs(r);forced=dflash_generate(draft,wrapped,ids,16,[v['output_ids'][0]],0,1,0,block_size=1,return_stats=True);assert forced.output_ids.shape[1]-ids.shape[1]==1
 evidence.append(dict(task='cap_and_stop_contract',id=r['id'],cap_one_passed=True,first_token_stop_passed=True))
 put(H/'validation/preflight.json',dict(passed=True,contract=contract,cases=evidence));print('Preflight passed',flush=True);sys.exit()
release=read(H/'validation/release.json');assert release['manual_audit'] and release['contract']==contract
rows=read(source(a.task));assert len(rows)==128 and len({r['id'] for r in rows})==128
out=H/f'measurements/T2_ar_{a.task}_part0.json'
if out.exists():
 result=read(out);assert result['contract']==contract
else:
 old=OLD/f'measurements/T2_ar_{a.task}_part0.json';saved=read(old) if old.exists() else {'rows':[]}
 assert [r['id'] for r in saved['rows']]==[r['id'] for r in rows[:len(saved['rows'])]]
 result=dict(complete=False,pair='T2',method='ar',task=a.task,cap=2048,contract=contract,rows=saved['rows'],inherited_rows=len(saved['rows']),inherited_sha=sha(old) if old.exists() else None,prompt_manifest_sha=sha(source(a.task)))
 put(out,result)
done={r['id'] for r in result['rows']}
for r in rows:
 if r['id'] in done:continue
 result['rows'].append(run(r,2048));put(out,result);print(a.task,len(result['rows']),flush=True)
result['complete']=len(result['rows'])==128;put(out,result)
