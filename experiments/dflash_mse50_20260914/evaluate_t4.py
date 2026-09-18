import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913/t4'))
from paths import *
OLD=R;R=HERE/'t4'
import argparse,torch,time,gc
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors.torch import load_file
from generation import cross_generate,upstream
p=argparse.ArgumentParser();p.add_argument('--loss',default='initializer');p.add_argument('--method',choices=['mapped','ar','native'],default='mapped');p.add_argument('--full',action='store_true');p.add_argument('--diagnose',action='store_true');p.add_argument('--native-export');p.add_argument('--task',choices=['math','gsm','code','chat']);a=p.parse_args()
assert a.loss=='mse'
if a.full:assert (HERE/'validation/T4_eval_approved.json').exists()
export=R/'initializer/epoch-1/export' if a.loss=='initializer' else R/'fits'/a.loss/'export'
target=AutoModelForCausalLM.from_pretrained(TARGET,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();st=AutoTokenizer.from_pretrained(SOURCE);tt=AutoTokenizer.from_pretrained(TARGET)
if a.method=='mapped':
 draft=upstream.DFlashDraftModel.from_pretrained(DRAFT,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();weights=load_file(str(export/'model.safetensors'));draft.fc=torch.nn.Linear(20480,2560,bias=False,device='cuda',dtype=torch.bfloat16);draft.fc.weight.data.copy_(weights['fc.weight']);draft.target_layer_ids=[1,8,15,22,29]
 # Preserve source embedding/head while target forward/logits remain Llama.
 class Facade(torch.nn.Module):
  def __init__(self):
   super().__init__();self.target=target;self.embed=torch.nn.Embedding.from_pretrained(weights['embed_tokens.weight'].cuda(),freeze=True);self.lm_head=torch.nn.Linear(2560,weights['lm_head.weight'].shape[0],bias=False,device='cuda',dtype=torch.bfloat16);self.lm_head.weight.data.copy_(weights['lm_head.weight'])
  @property
  def device(self):return target.device
  @property
  def config(self):return target.config
  def get_input_embeddings(self):return self.embed
  def get_output_embeddings(self):return self.lm_head
  def forward(self,*args,**kw):return target(*args,**kw)
 wrapped=Facade();del weights
elif a.method=='native':
 draft=upstream.DFlashDraftModel.from_pretrained(Path(a.native_export) if a.native_export else ROOT/'model_staging/phase2_llama/llama8-draft',torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval();wrapped=target
else:
 from types import SimpleNamespace
 draft=SimpleNamespace(config=target.config,block_size=1,mask_token_id=0);wrapped=target
calls=[]
def hook(mod,args,kw,out):
 pos=kw['position_ids'][0].tolist();k=min(len(pos),out.logits.shape[1]);v,ix=out.logits[0].float().topk(4,dim=-1);calls.extend([{'position':p,'ids':ii,'values':vv} for p,ii,vv in zip(pos[-k:],ix.cpu().tolist(),v.cpu().tolist())])
if a.diagnose:target.register_forward_hook(hook,with_kwargs=True)
cases=[]
for task in ([a.task] if a.task else ['math','gsm','code','chat']):
 source=ROOT/'experiments/dflash_phase2_20260913/data/workloads/llama'/f'{task}_{"confirmation" if a.full else "development"}.json'
 if not source.exists():raise FileNotFoundError(source)
 rows=json.loads(source.read_text());cases.extend([dict(x,task=task) for x in (rows[:128] if a.full else [min(rows,key=lambda x:len(x['prompt_token_ids'])),max(rows,key=lambda x:len(x['prompt_token_ids']))])])
references={}
if a.full and a.method!='ar':
 references={x['id']:x for x in json.loads((OLD/'measurements/ar.json').read_text())}
# Warm model/cache paths before full timing; excluded from recorded requests.
if a.full:
 warm=json.loads((ROOT/'experiments/dflash_phase2_20260913/data/workloads/llama/math_warmup.json').read_text())
 for row in warm:
  ids=torch.tensor([row['prompt_token_ids']],device='cuda')
  if a.method=='mapped':cross_generate(draft,wrapped,ids,32,[tt.eos_token_id],block_size=16,source_tokenizer=st,target_tokenizer=tt)
  else:upstream.dflash_generate(draft,target,ids,32,[tt.eos_token_id],block_size=1 if a.method=='ar' else 16)
result_path=R/('measurements' if a.full else 'validation')/((a.loss+('_'+a.task if a.task else '') if a.method=='mapped' else ('body_'+a.loss if a.native_export else a.method))+('_diagnosed' if a.diagnose else '')+'.json')
report=[]
if a.full and result_path.exists():
 report=json.loads(result_path.read_text())
 # Resume only an ordered prefix of this exact frozen workload and method file.
 assert [x['id'] for x in report]==[x['id'] for x in cases[:len(report)]]
 assert all(x['task']==cases[i]['task'] and x['mapped_seconds']>0 and x['ar_seconds']>0 for i,x in enumerate(report))
completed_ids={x['id'] for x in report}
for row in cases:
 if row['id'] in completed_ids:continue
 ids=torch.tensor([row['prompt_token_ids']],device='cuda');cap=2048 if a.full else 64;stops=[tt.eos_token_id];t0=time.time()
 calls.clear()
 if not a.full or a.method=='ar':
  ar_start=upstream._cuda_time()
  ar=upstream.dflash_generate(draft,target,ids,cap,stops,block_size=1,return_stats=True)
  ar_seconds=upstream._cuda_time()-ar_start
  aa=ar.output_ids[0,ids.shape[1]:].tolist()
 else:
  ref=references[row['id']];aa=ref['output'];ar_seconds=ref['ar_seconds']
 ar_calls=list(calls);calls.clear();mapped_start=upstream._cuda_time()
 if a.method=='mapped':got=cross_generate(draft,wrapped,ids,cap,stops,block_size=16,return_stats=True,source_tokenizer=st,target_tokenizer=tt)
 elif a.method=='ar':got=ar
 else:got=upstream.dflash_generate(draft,target,ids,cap,stops,block_size=16,return_stats=True)
 mapped_seconds=ar_seconds if a.method=='ar' else upstream._cuda_time()-mapped_start
 bb=got.output_ids[0,ids.shape[1]:].tolist();report.append({'id':row['id'],'task':row['task'],'reference':aa,'output':bb,'agreement':aa==bb,'acceptance':got.acceptance_lengths,'text':tt.decode(bb),'wall_seconds':time.time()-t0,'mapped_seconds':mapped_seconds,'ar_seconds':ar_seconds,'mapped_tps':len(bb)/mapped_seconds,'ar_tps':len(aa)/ar_seconds});print(row['task'],report[-1]['agreement'],flush=True)
 if a.diagnose and aa!=bb:
  first=next((j for j,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)));pos=ids.shape[1]+first-1;report[-1]['diagnosis']={'first_difference':first,'ar_target_logits':[x for x in ar_calls if x['position']==pos],'spec_target_logits':[x for x in calls if x['position']==pos]}
 put(result_path,report)
