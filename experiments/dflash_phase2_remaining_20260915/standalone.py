"""Transformers standalone and full-output checks, using existing DFlash verifier."""
from contract import *
import argparse,time,statistics
p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--method',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();assert a.method in methods(a.pair)
if not a.preflight:gate(a.pair,'standalone')
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from safetensors.torch import load_file
from runtime import setup,dflash_generate,TargetFacade
from assets import embeddings_head
from dflash.model import DFlashDraftModel
from dflash.benchmark import stop_token_ids
c=config(a.pair);export=checkpoint(a.pair)/'export'
if a.pair!='T4':target,wrapped,draft,tok,stops=setup(c,a.method,export if a.method=='mapped' else None);generate=dflash_generate;extra={}
else:
 target=AutoModelForCausalLM.from_pretrained(resolve(c['target_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();tok=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True);stops=stop_token_ids(target,tok);wrapped=target;generate=dflash_generate;extra={}
 if a.method=='ar':
  from types import SimpleNamespace
  draft=SimpleNamespace(config=target.config,block_size=1,mask_token_id=0)
 else:
  draft=DFlashDraftModel.from_pretrained(resolve(c['source_draft'] if a.method=='mapped' else c['native_draft']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
  if a.method=='mapped':
   weights=load_file(str(export/'overrides.safetensors'));w=weights['fc.weight'];draft.fc=torch.nn.Linear(w.shape[1],w.shape[0],bias=False,device='cuda',dtype=torch.bfloat16);draft.fc.weight.data.copy_(w);draft.target_layer_ids=c['target_layers'];e,h=embeddings_head(resolve(c['source_model']));wrapped=TargetFacade(target,e,h)
   import importlib.util
   sys.path.insert(0,str(OLD/'t4'))
   spec=importlib.util.spec_from_file_location('phase2_cross_generator',OLD/'t4/generation.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);generate=mod.cross_generate
   extra=dict(source_tokenizer=AutoTokenizer.from_pretrained(resolve(c['source_model']),local_files_only=True),target_tokenizer=tok)
bs=1 if a.method=='ar' else 16
folder=run(a.pair)/('preflight_standalone' if a.preflight else 'standalone')
def ids(r):return r['prompt_token_ids'] if 'prompt_token_ids' in r else tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False)
def call(r,cap):return generate(draft,wrapped,torch.tensor([ids(r)],device='cuda'),cap,stops,block_size=bs,return_stats=True,**extra)
for r in read(resolve(c['warmup'])):call(r,64)
for t in TASKS:
 rows=read(resolve(c['eval'][t]));assert len(rows)==128
 if a.preflight:
  rows=sorted(rows,key=lambda r:len(ids(r)));rows=[rows[i] for i in [0,18,36,54,72,90,108,127]]
 dest=folder/f'{a.method}_{t}.json';d=read(dest) if dest.exists() else dict(complete=False,rows=[],fingerprint=fingerprint(a.pair))
 assert d['fingerprint']==fingerprint(a.pair);done={r['id'] for r in d['rows']}
 for i,r in enumerate(rows):
  if r['id'] in done:continue
  cap=[1,16,64,64,64,64,64,2048][i] if a.preflight else 2048
  torch.cuda.synchronize();start=time.perf_counter();out=call(r,cap);torch.cuda.synchronize();seconds=time.perf_counter()-start
  output=out.output_ids[0,len(ids(r)):].tolist();d['rows'].append(dict(id=r['id'],input_ids=ids(r),output_ids=output,seconds=seconds,emitted_lengths=out.acceptance_lengths,cap=cap));put(dest,d)
 d['complete']=True;put(dest,d)
