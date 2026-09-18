"""Capture two teacher-conditioned D4 blocks/example using vLLM's actual draft path.
Capture-only anchor substitution supplies the recorded 8B token; generated outputs
are discarded. Never install these hooks in a timed or correctness benchmark.
"""
import os,json,time,hashlib
from pathlib import Path
import torch
from sampling import key
from rpc_tensor import encode,decode
from data import BASE,rows
R=Path(os.environ.get("SD_SWEEP_OUTPUT",str(Path(__file__).resolve().parent)))
INDEX={};CAPTURED=[]
class HeadWorker:
 def head_begin(self,index):
  global INDEX,CAPTURED
  INDEX=index;CAPTURED=[]
 def head_end(self):
  global CAPTURED
  out=[{'meta':x['meta'],'hidden_bf16':encode(x['hidden'])} for x in CAPTURED];CAPTURED=[];return out

def install():
 from vllm.v1.spec_decode.dflash import DFlashProposer
 from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
 old=DFlashProposer.set_inputs_first_pass;sample=SpecDecodeBaseProposer._greedy_sample
 def inputs(self,*args,**kw):
  assert not args
  lens=kw['cad'].query_start_loc_cpu.tolist() if hasattr(kw['cad'],'query_start_loc_cpu') else kw['cad'].query_start_loc.cpu().tolist()
  ids=kw['target_token_ids'].cpu().tolist();pending=[];anchor=kw['next_token_ids'].clone()
  for i,(a,b) in enumerate(zip(lens,lens[1:])):
   item=INDEX.get(key(ids[a:b]));pending.append(item)
   if item:anchor[i]=item['anchor_token']
  self._head_pending=pending;kw['next_token_ids']=anchor
  return old(self,**kw)
 def greedy(self,h):
  pending=getattr(self,'_head_pending',None)
  if pending:
   assert h.shape==(len(pending)*15,2560),h.shape
   for item,z in zip(pending,h.reshape(-1,15,2560)):
    if item is not None:CAPTURED.append({'meta':item,'hidden':z.detach().to(torch.bfloat16).cpu()})
   self._head_pending=None
  return sample(self,h)
 DFlashProposer.set_inputs_first_pass=inputs;SpecDecodeBaseProposer._greedy_sample=greedy

def anchors(row,length):
 end=min(len(row['full_ids']),len(row['prompt_token_ids'])+length)
 start=len(row['prompt_token_ids']);last=end-1
 assert last>start,'Need two distinct response anchors'
 # Every chosen clean anchor has causal teacher context; masked future block may extend beyond EOS.
 span=last-start
 return [start+span//4,start+(3*span)//4] if span>=4 else [start,last]

def main(length,split,count):
 assert os.environ.get('SD_HEAD_CAPTURE')=='1'
 from vllm import LLM,SamplingParams
 llm=LLM(model=str(BASE/'model_staging/dflash_qwen3_4b/target'),speculative_config={'method':'dflash','model':str(BASE/'model_staging/dflash_qwen3_4b/draft'),'num_speculative_tokens':15},worker_extension_cls='capture_head.HeadWorker',dtype='bfloat16',max_model_len=5120,max_num_seqs=16,max_num_batched_tokens=8192,enable_chunked_prefill=False,enable_prefix_caching=False,gpu_memory_utilization=.8,generation_config='vllm',attention_config={'backend':'FLASH_ATTN'},seed=0)
 dst=R/'head_features'/str(length)/split;dst.mkdir(parents=True,exist_ok=True)
 source=list(rows(split,count))
 for begin in range(0,len(source),128):
  out=dst/(f'{begin//128:05d}.pt')
  if out.exists():
   meta=json.loads(out.with_suffix('.json').read_text());assert hashlib.file_digest(out.open('rb'),'sha256').hexdigest()==meta['sha256'];continue
  batch=source[begin:begin+128];features=[];metadata=[];t=time.perf_counter()
  # Process anchor0/anchor1 separately to prevent shared-prefix request ambiguity.
  blocks={x['group_id']:[None,None] for x in batch}
  for anchor_number in [0,1]:
   index={};prompts=[]
   for row in batch:
    anchor=anchors(row,length)[anchor_number];prefix=row['full_ids'][:anchor]
    item={'group_id':row['group_id'],'anchor':anchor,'anchor_number':anchor_number,'anchor_token':row['full_ids'][anchor],'prefix_sha256':key(prefix)}
    assert key(prefix) not in index;index[key(prefix)]=item;prompts.append({'prompt_token_ids':prefix})
   llm.collective_rpc('head_begin',args=(index,))
   llm.generate(prompts,SamplingParams(temperature=0,max_tokens=2,ignore_eos=True,seed=0),use_tqdm=False)
   captured=llm.collective_rpc('head_end')[0]
   seen=set()
   for item in captured:
    meta=item['meta'];g=meta['group_id'];assert g not in seen;seen.add(g)
    hidden=decode(item['hidden_bf16']);blocks[g][anchor_number]=hidden;metadata.append(meta)
   assert seen==set(blocks),(len(seen),len(blocks))
  for row in batch:features.append(torch.cat(blocks[row['group_id']]))
  tmp=out.with_suffix('.part');torch.save({'features':features,'group_ids':[x['group_id'] for x in batch],'anchors':metadata,'length':length,'contract':'frozen native4 DFlash sampled-query states, 15 positions per recorded-8B anchor, two anchors/example; capture-only substitution'},tmp);tmp.replace(out)
  out.with_suffix('.json').write_text(json.dumps({'examples':len(batch),'bytes':out.stat().st_size,'sha256':hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),'wall_seconds':time.perf_counter()-t,'job_id':os.environ.get('SLURM_JOB_ID')}));print(out,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('length',type=int);p.add_argument('split');p.add_argument('--count',type=int,required=True);a=p.parse_args();main(a.length,a.split,a.count)
