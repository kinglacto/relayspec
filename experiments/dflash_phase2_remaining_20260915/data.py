"""Canonical messages -> Transformers rollouts -> paired sampled teacher features.
The upstream generate/teacher APIs are unchanged. Batching, persistence and cross
alignment are explicit custom integration. No sampled-feature interpolation.
"""
from contract import *
import argparse,time

def generate(pair,prompts,small):
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM
 c=config(pair);rows=read(prompts);rows=rows['rows'] if isinstance(rows,dict) else rows
 assert len(rows)>=16384 and len({r['id'] for r in rows[:16384]})==16384
 assert all('messages' in r for r in rows[:16384]),'Provide original messages, not independently decoded template text'
 eval_ids={r['id'] for t in TASKS for r in read(resolve(c['eval'][t]))};assert not eval_ids&{r['id'] for r in rows[:16384]}
 tok=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
 selected=rows[:16384]
 if small:
  ranked=sorted(selected,key=lambda r:len(tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)));selected=[ranked[i] for i in [0,1,len(ranked)//2,-2,-1]]
 else:gate(pair,'generation')
 out=run(pair)/('preflight_rollouts' if small else 'rollouts');out.mkdir(parents=True,exist_ok=True)
 model=AutoModelForCausalLM.from_pretrained(resolve(c['target_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 from dflash.benchmark import stop_token_ids
 stops=stop_token_ids(model,tok);torch.manual_seed(42)
 for off in range(0,len(selected),8):
  batch=selected[off:off+8];batch=[r for r in batch if not (out/(digest(r['id'])+'.json')).exists()]
  if not batch:continue
  ids=[tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False) for r in batch]
  if pair=='T2':assert all(pre==r['original_qwen_prompt_ids'] for pre,r in zip(ids,batch)), 'Original Qwen prompt contract changed'
  assert all(len(x)+4096<=c['max_context'] for x in ids),'Context overflow; do not truncate silently'
  inp=tok.pad({'input_ids':ids},return_tensors='pt').to('cuda');torch.cuda.synchronize();start=time.perf_counter()
  with torch.inference_mode():result=model.generate(**inp,do_sample=False,max_new_tokens=4096,use_cache=True,eos_token_id=stops,pad_token_id=tok.pad_token_id)
  torch.cuda.synchronize();seconds=time.perf_counter()-start
  for r,pre,outids in zip(batch,ids,result[:,inp.input_ids.shape[1]:].tolist()):
   end=next((i+1 for i,v in enumerate(outids) if v in stops),len(outids));response=outids[:end];assert response
   put(out/(digest(r['id'])+'.json'),dict(id=r['id'],prompt_token_ids=pre,output_ids=response,full_ids=pre+response,prompt_length=len(pre),messages=r['messages'],fingerprint=fingerprint(pair),source_prompts_sha=sha(prompts),batch_seconds=seconds))
 paths=[str(out/(digest(r['id'])+'.json')) for r in selected]
 for f in paths:assert read(f)['fingerprint']==fingerprint(pair) and read(f)['source_prompts_sha']==sha(prompts),'Stale rollout'
 put(out/'manifest.json',dict(complete=True,files=paths,prompts_sha=sha(prompts),fingerprint=fingerprint(pair)))
 if small:record(pair,'generation',True,samples=paths,note='Manually inspect template, stop/cap handling and saved output samples before release')

def capture(pair,small):
 import torch,importlib.util
 from transformers import AutoModel,AutoTokenizer
 c=config(pair)
 if not small:gate(pair,'capture')
 src=run(pair)/('preflight_rollouts' if small else 'rollouts');dest=run(pair)/('preflight_features' if small else 'features');dest.mkdir(parents=True,exist_ok=True)
 rows=[read(p) for p in read(src/'manifest.json')['files']];assert small or len(rows)==16384
 tt=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True);st=AutoTokenizer.from_pretrained(resolve(c['source_model']),local_files_only=True)
 if pair!='T4':assert tt.get_vocab()==st.get_vocab(),'Identical token IDs must be verified, not inferred from widths'
 sp=ROOT/'experiments/dflash_mse25_20260914/sampling.py';spec=importlib.util.spec_from_file_location('quarter_sampling',sp);sampling=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampling)
 prepared=[]
 for r in rows:
  full=r['full_ids'];pre=r['prompt_length']
  from common import digest as original_digest
  th=original_digest(full)
  if pair=='T4':
   sys.path.insert(0,str(UP));from experiments.handoff_transfer.cross.alignment import aligned_blocks
   # Same audited source-prefix contract. Enumerate eligible endpoints first;
   # then take a quarter separately from prompt and response populations.
   align=aligned_blocks(full,1,st,tt,candidate_positions=range(1,len(full)-1));blocks=align['blocks'];population=sorted(blocks,key=lambda b:b['target_anchor']);prompt_count=sum(b['target_anchor']<pre for b in population)
   assert 0<prompt_count<len(population),'Both segments require eligible shared-prefix endpoints'
   choose=sampling.select_positions(th,prompt_count,len(population),'prompt_response');selected=[population[k] for k in choose]
   ti=[b['target_anchor'] for b in selected];si=[b['source_anchor'] for b in selected];sourceids=align['source_ids'];scope='25% of eligible shared text-prefix endpoints per segment, not 25% of all target tokens'
  else:ti=sampling.select_positions(th,pre,len(full),'prompt_response');si=ti;sourceids=full;scope='25% prompt and response tokens; nested original half sampling'
  prepared.append(dict(id=r['id'],target_ids=full,source_ids=sourceids,target_positions=ti,source_positions=si,prompt_length=pre,token_hash=th,scope=scope))
 for key,modelkey,layers in [('target','target_model','target_layers'),('source','source_model','source_layers')]:
  model=AutoModel.from_pretrained(resolve(c[modelkey]),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
  for r in prepared:
   f=dest/(digest(r['id'])+'_'+key+'.pt')
   if f.exists():
    old=torch.load(f,weights_only=True);assert old['fingerprint']==fingerprint(pair) and old['positions']==r[key+'_positions'];continue
   ids=torch.tensor([r[key+'_ids']],device='cuda');positions=r[key+'_positions']
   with torch.inference_mode():
    output=model(input_ids=ids,use_cache=False,output_hidden_states=True)
    h=torch.cat([output.hidden_states[i+1][0,positions] for i in c[layers]],-1).cpu().contiguous();assert torch.isfinite(h).all()
   tmp=f.with_suffix('.tmp');torch.save(dict(id=r['id'],features=h,positions=positions,fingerprint=fingerprint(pair)),tmp);tmp.replace(f)
   del output,h
  del model;torch.cuda.empty_cache()
 put(dest/'manifest.json',dict(complete=True,rows=prepared,fingerprint=fingerprint(pair)))
 if small:record(pair,'capture',True,records=len(prepared),note='Audit shared-prefix alignment and actual feature taps before scale')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--stage',choices=['generate','capture'],required=True);p.add_argument('--prompts',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
 sys.path.insert(0,str(ROOT/'experiments/dflash_transformers_20260912/upstream'))
 if a.stage=='generate':assert a.prompts;generate(a.pair,a.prompts,a.preflight)
 else:capture(a.pair,a.preflight)
