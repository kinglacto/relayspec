"""Unmodified pinned DFlash generation; same active merged-LoRA target for all methods."""
from pathlib import Path
import os,sys,json,time,argparse,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R/'upstream'))
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
from dflash.model import DFlashDraftModel,dflash_generate
from dflash.benchmark import stop_token_ids
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--suite',default='baseline');p.add_argument('--phase',choices=['gate','full','comparison'],default='gate');p.add_argument('--dtype',choices=['bfloat16','float32'],default='bfloat16');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--variants',nargs='*',default=[]);p.add_argument('--methods',nargs='+');p.add_argument('--audit-token',type=int);p.add_argument('--only-id');p.add_argument('--ids-file');p.add_argument('--max-tokens',type=int);p.add_argument('--attention',default='sdpa',choices=['sdpa','eager','sdpa_math']);a=p.parse_args()
d=a.domain;source=ROOT/'experiments/dflash_auf32_20260912';pair=ROOT/'model_staging/dflash_qwen3_4b'
adapter={'math':ROOT/'model_staging/qwen3_4b_math_lora_20260906/math_grpo','kicad':ROOT/'experiments/dflash_kicad_mechanism_20260908/adapter','nanocoder':ROOT/'experiments/dflash_nanocoder_20260909/adapter'}[d]
if a.attention=='sdpa_math':
 from torch.nn.attention import sdpa_kernel,SDPBackend
 attention_context=sdpa_kernel([SDPBackend.MATH]);attention_context.__enter__()
dtype=getattr(torch,a.dtype);torch.manual_seed(0);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
rows=json.loads((source/'setup'/f'{d}_eval.json').read_text())
if a.phase=='gate':
 ids=json.loads((source/'setup'/f'{d}_gate_ids.json').read_text());rows=[x for x in rows if x['group_id'] in ids]
if a.only_id:rows=[x for x in rows if x['group_id']==a.only_id]
if a.ids_file:
 ids=json.loads(Path(a.ids_file).read_text())
 assert isinstance(ids,list) and len(ids)==len(set(ids)) and ids
 rows=[x for x in rows if x['group_id'] in set(ids)]
 assert {x['group_id'] for x in rows}==set(ids)
if a.phase=='comparison':assert d=='math' and a.dtype=='bfloat16' and not a.variants
rows=rows[a.worker::a.workers]
out=R/'measurements'/f'{d}_{a.dtype}_{a.phase}_{a.suite}_part{a.worker}.json';out.parent.mkdir(parents=True,exist_ok=True)
def save(x):
 tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(out)
t0=time.perf_counter()
target=AutoModelForCausalLM.from_pretrained(pair/'target',dtype=dtype,attn_implementation=('sdpa' if a.attention=='sdpa_math' else a.attention),local_files_only=True).to('cuda').eval()
target=PeftModel.from_pretrained(target,adapter,is_trainable=False).merge_and_unload().eval()
draft=DFlashDraftModel.from_pretrained(pair/'draft',dtype=dtype,attn_implementation=('sdpa' if a.attention=='sdpa_math' else a.attention),local_files_only=True).to('cuda').eval()
tok=AutoTokenizer.from_pretrained(adapter if d=='nanocoder' else pair/'target',local_files_only=True)
stops=stop_token_ids(target,tok);cap=8192 if d=='kicad' else 2048
if a.max_tokens is not None:
 assert a.max_tokens > 0
 cap=a.max_tokens
native_state={k:v.detach().cpu().clone() for k,v in draft.state_dict().items()}
variants=a.methods or ['ar','native']+a.variants
result={'domain':d,'dtype':a.dtype,'phase':a.phase,'worker':a.worker,'workers':a.workers,'methods':{},'complete':False,'output_agreement_checked':False,'output_length_validity_checked':False,'job_id':os.environ.get('SLURM_JOB_ID'),'node':os.uname().nodename,'upstream':json.loads((R/'upstream/provenance.json').read_text()),'target_adapter':str(adapter),'attention_backend':a.attention,'target_lora_mode':'PEFT merge_and_unload','cap':cap,'temperature':0,'top_p':1,'top_k':0,'block_size':16,'setup_seconds':time.perf_counter()-t0}
if out.exists():
 previous=json.loads(out.read_text())
 if previous.get('domain')==d and previous.get('dtype')==a.dtype and previous.get('phase')==a.phase:
  result['methods']=previous.get('methods',{})
train=json.loads((source/'setup'/f'{d}_train.json').read_text())
def inputs(row):
 text=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 return tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'].to('cuda')
audit=[];audit_position=None
if a.audit_token is not None:
 def hook(module,args,kwargs,output):
  if audit_position is None:return
  pos=kwargs['position_ids'][0,-output.logits.shape[1]:]
  indexes=(pos==audit_position).nonzero().flatten()
  for index in indexes.tolist():
   logits=output.logits[0,index];v,i=logits.float().topk(8)
   audit.append(dict(method=name,absolute_position=audit_position,input_ids=args[0][0].tolist(),positions=kwargs['position_ids'][0].tolist(),logits_dtype=str(logits.dtype),argmax=int(logits.argmax()),top_ids=i.tolist(),top_logits=v.tolist()))
 target.register_forward_hook(hook,with_kwargs=True)
 result['sampling_audit']=audit
for name in variants:
 completed={x['group_id'] for x in result['methods'].get(name,[])}
 if all(row['group_id'] in completed for row in rows):continue
 draft.load_state_dict(native_state,strict=True)
 if name not in ['ar','native']:
  from safetensors.torch import load_file
  weights=load_file(str(R/'assets'/f'{d}_{name}.safetensors'))
  state={**native_state,**weights};draft.load_state_dict(state,strict=True)
 bs=1 if name=='ar' else 16
 audit_position=None
 for row in train[:2]:dflash_generate(draft,target,inputs(row),64,stops,0,1,0,block_size=bs)
 output=result['methods'].setdefault(name,[])
 for row in rows:
  if row['group_id'] in completed:continue
  ids=inputs(row);audit_position=ids.shape[1]+a.audit_token-1 if a.audit_token is not None else None;torch.cuda.synchronize();t=time.perf_counter()
  stats=dflash_generate(draft,target,ids,cap,stops,0,1,0,block_size=bs,return_stats=True)
  torch.cuda.synchronize();dt=time.perf_counter()-t;generated=stats.output_ids[0,ids.shape[1]:].tolist()
  finish='stop' if generated and generated[-1] in stops else 'length'
  value={'group_id':row['group_id'],'output_ids':generated,'finish_reason':finish,'seconds':dt,'time_to_first_token':stats.time_to_first_token,'upstream_time_per_output_token':stats.time_per_output_token,'acceptance_lengths':stats.acceptance_lengths,'text':tok.decode(generated,skip_special_tokens=True)}
  output.append(value);save(result);print('EVAL',d,name,len(output),dt,flush=True)
result['complete']=True;save(result)
