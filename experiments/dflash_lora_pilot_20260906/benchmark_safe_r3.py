"""GSM8K LoRA pilot: native vLLM generation/pooling and frozen-feature map fitting."""
import os,json,time,argparse,hashlib,math
from pathlib import Path
R=Path(__file__).resolve().parent;BASE=R.parents[1]
PAIR=BASE/'model_staging/dflash_qwen3_4b';ADAPTER=BASE/'model_staging/qwen3_4b_math_lora_20260906/math_grpo'
def put(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def rows(split):return json.loads((R/'setup'/f'math_{split}.json').read_text())
def llm(spec=False,pool=False,draft=None):
 from vllm import LLM
 assert os.environ.get('VLLM_BATCH_INVARIANT')=='1'
 kw=dict(disable_log_stats=False,async_scheduling=False,worker_extension_cls='safe_benchmark_worker.SafeWorker',model=str(PAIR/'target'),dtype='bfloat16',enable_lora=True,max_lora_rank=32,max_loras=1,max_model_len=5120,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm')
 if pool:kw.update(runner='pooling',hf_overrides={'architectures':['CaptureQwen3ForCausalLM']},pooler_config={'task':'token_embed'},enable_chunked_prefill=False)
 else:kw['compilation_config']={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]}
 if spec:kw['speculative_config']={'method':'dflash','model':str(draft or PAIR/'draft'),'num_speculative_tokens':15}
 return LLM(**kw)
def request():
 from vllm.lora.request import LoRARequest
 return LoRARequest('math_grpo',1,str(ADAPTER))
def inputs(engine,data):
 tok=engine.get_tokenizer()
 return [{'prompt_token_ids':tok.apply_chat_template(x['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)} for x in data]
def generate(a):
 from vllm import SamplingParams
 from sampling import key
 data=rows('train')[:a.count];engine=llm();ins=inputs(engine,data);outdir=R/'rollouts'/a.tag;outdir.mkdir(parents=True,exist_ok=True)
 for start in range(0,len(data),32):
  if (start//32)%a.workers!=a.worker:continue
  p=outdir/f'{start:05}.json';
  if p.exists():continue
  t=time.perf_counter();outs=engine.generate(ins[start:start+32],SamplingParams(temperature=0,max_tokens=a.cap,seed=0),lora_request=request(),use_tqdm=False)
  saved=[]
  for x,i,o in zip(data[start:start+32],ins[start:start+32],outs):
   ids=list(o.outputs[0].token_ids);saved.append(dict(group_id=x['group_id'],prompt_token_ids=i['prompt_token_ids'],output_ids=ids,full_ids=i['prompt_token_ids']+ids,text=o.outputs[0].text,finish_reason=o.outputs[0].finish_reason))
  put(p,{'rows':saved,'seconds':time.perf_counter()-t});print('ROLLOUT',start,len(saved),flush=True)

def capture(a):
 import torch
 from vllm import PoolingParams
 from sampling import positions
 engine=llm(pool=True);dst=R/'features'/a.tag/a.side;dst.mkdir(parents=True,exist_ok=True)
 for p in sorted((R/'rollouts'/a.tag).glob('*.json')):
  if (int(p.stem)//32)%a.workers!=a.worker:continue
  out=dst/(p.stem+'.pt')
  if out.exists():continue
  data=json.loads(p.read_text())['rows'];zs=[];ps=[];t=time.perf_counter()
  for start in range(0,len(data),4):
   batch=data[start:start+4];outputs=engine.encode([{'prompt_token_ids':x['full_ids']} for x in batch],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request() if a.side=='adapted' else None,use_tqdm=False)
   for x,o in zip(batch,outputs):
    idx=positions(len(x['full_ids']),len(x['prompt_token_ids']),x['group_id']);z=o.outputs.data.to(torch.bfloat16).cpu()
    assert z.shape==(len(idx),12800) and torch.isfinite(z).all();zs.append(z);ps.append(torch.tensor(idx))
  tmp=out.with_suffix('.part');torch.save({'features':zs,'positions':ps,'group_ids':[x['group_id'] for x in data],'rollout_sha256':hashlib.sha256(p.read_bytes()).hexdigest()},tmp);tmp.replace(out)
  put(out.with_suffix('.json'),{'seconds':time.perf_counter()-t,'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest()});print('CAPTURE',a.side,p.stem,flush=True)
def fit(a):
 import torch
 from types import SimpleNamespace
 from safetensors.torch import load_file,save_file
 from modules import Context,context_export,relative
 torch.manual_seed(42);w=load_file(PAIR/'draft/model.safetensors');spec=SimpleNamespace(fusion='added',order='linear')
 m=Context(w['fc.weight'],w['hidden_norm.weight'],spec,d8=2560).cuda()
 with torch.no_grad():
  for p in m.maps:p.weight.copy_(torch.eye(2560,device='cuda'))
 paths=sorted((R/'features'/a.tag/'adapted').glob('*.pt'));assert paths
 def items():
  for p in paths:
   x=torch.load(p,weights_only=True);y=torch.load(R/'features'/a.tag/'base'/p.name,weights_only=True)
   assert x['group_ids']==y['group_ids'] and x['rollout_sha256']==y['rollout_sha256']
   for xx,yy,px,py in zip(x['features'],y['features'],x['positions'],y['positions']):
    assert torch.equal(px,py)
    yield 0,xx,yy
 from math_batches import batches
 positions_total=sum(len(x) for _,x,y in items());count=sum(1 for _ in items());steps=math.ceil(positions_total/2048)*3;opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=0,fused=True);step=0;history=[];t=time.perf_counter()
 for epoch in range(3):
  total=0;n=0;opt.zero_grad();acc=0
  for x,y,weights in batches(items(),2048,42+epoch):
   step+=1;lr=1e-3*min(1,step/max(1,.05*steps))*.5*(1+math.cos(math.pi*max(0,(step-.05*steps)/(.95*steps))))
   for g in opt.param_groups:g['lr']=lr
   with torch.autocast('cuda',dtype=torch.bfloat16):loss=(m.loss(x.cuda(),y.cuda())*weights.cuda()).sum()*(positions_total/count)/2048
   assert torch.isfinite(loss) and loss.item()>0;loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();opt.zero_grad();total+=loss.item();n+=1
  history.append({'epoch':epoch,'loss_sum':total,'batches':n});print('EPOCH',history[-1],flush=True)
 assert any((p.weight.detach()-torch.eye(2560,device='cuda')).abs().max().item()>0 for p in m.maps),'No parameter updates'
 out=R/'modules'/a.tag;out.mkdir(parents=True,exist_ok=True);torch.save({'model':m.state_dict(),'epoch':2,'history':history},out/'final.pt')
 fc,_=context_export(m)
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  _,x,y=next(items());x=x[:64].cuda();expected=m(x)[0];actual=m.frozen_norm(torch.nn.functional.linear(x,fc.to(torch.bfloat16)));err=relative(actual,expected).mean().item();assert err<1e-3,err
 w['fc.weight']=fc.to(torch.bfloat16).cpu().contiguous();dst=R/'exports'/a.tag;dst.mkdir(parents=True,exist_ok=True)
 save_file(w,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
 put(out/'summary.json',{'seconds':time.perf_counter()-t,'epochs':3,'history':history,'export':str(dst)})
def bench(a):
 from vllm import SamplingParams
 setup=time.perf_counter();engine=llm(spec=a.side!='ar',draft=R/'exports'/a.tag if a.side=='mapped' else None);data=rows('eval')[:a.count][a.worker::a.workers];ins=inputs(engine,data);params=SamplingParams(temperature=0,max_tokens=a.cap,seed=0)
 if a.side!='ar':engine.collective_rpc('sd_assert_sharing')
 engine.generate(inputs(engine,rows('train')[:2]),SamplingParams(temperature=0,max_tokens=32),lora_request=request(),use_tqdm=False)
 setup_seconds=time.perf_counter()-setup;engine.collective_rpc('sd_install_monitor');result=[];dst=R/'measurements'/(a.results_tag or a.tag)/(f'{a.side}.json' if a.workers==1 else f'{a.side}_part{a.worker}.json')
 import sys
 sys.path.insert(0,str(R.parent))
 from acceptance_metrics import snapshot,delta
 from resume_state import restored
 result=restored(dst,data,a);resume_rows=len(result)
 assert a.side=='ar' or all('verification_iterations' in x and 'proposed_draft_tokens' in x for x in result),'Use a fresh --results-tag; older rows have no acceptance counters'
 for x,i in zip(data[resume_rows:],ins[resume_rows:]):
  counts0=snapshot(engine) if a.side!='ar' else None
  before=engine.collective_rpc('sd_stats');t=time.perf_counter();o=engine.generate([i],params,lora_request=request(),use_tqdm=False)[0].outputs[0];dt=time.perf_counter()-t
  after=engine.collective_rpc('sd_stats');cold=None
  if before[0]['jit_events']!=after[0]['jit_events']:
   cold=dt
   counts0=snapshot(engine) if a.side!='ar' else None
   t=time.perf_counter();o=engine.generate([i],params,lora_request=request(),use_tqdm=False)[0].outputs[0];dt=time.perf_counter()-t
   assert engine.collective_rpc('sd_stats')[0]['jit_events']==after[0]['jit_events']
  acceptance=delta(counts0,snapshot(engine)) if counts0 is not None else {}
  result.append({**acceptance,'group_id':x['group_id'],'cold_seconds':cold,'device':after,'seconds':dt,'output_ids':list(o.token_ids),'text':o.text,'finish_reason':o.finish_reason,'reference':x['reference']});put(dst,{'rows':result,'complete':len(result)==len(data),'backend':'vllm','compilation_mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','requested_cudagraph_mode':'FULL','batch_invariant':True,'async_scheduling':False,'cap':a.cap,'worker':a.worker,'workers':a.workers,'side':a.side,'resumed_existing_rows':resume_rows,'setup_and_warmup_seconds':setup_seconds});print('EVAL',a.side,len(result),dt,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['generate','capture','fit','bench']);p.add_argument('--tag',default='probe');p.add_argument('--results-tag',default=None);p.add_argument('--count',type=int,default=8);p.add_argument('--cap',type=int,default=256);p.add_argument('--side',default='adapted');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args();assert 0<=a.worker<a.workers;globals()[a.mode](a)
