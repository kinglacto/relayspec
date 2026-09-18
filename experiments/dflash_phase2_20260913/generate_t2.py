"""One-time authorized vLLM greedy generation on the original ordered training prompts.
Custom batching/persistence wrapper; generation is upstream vLLM with compilation/graphs and continuous batching.
No adapter, no answer filtering, no reformatting of saved nonthinking prompts.
"""
import argparse,json,time,hashlib,os
from pathlib import Path
import transformers
from vllm import LLM,SamplingParams
from transformers import AutoTokenizer,AutoModelForCausalLM
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=8);a=p.parse_args();a.worker=int(os.environ.get("SLURM_PROCID",a.worker))
root=Path('/tmp/yashas.kotre/spec_decode');shared=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit');out=shared/'T2_generated';out.mkdir(exist_ok=True)
modelpath=root/'model_staging/dflash_qwen3_4b/target';tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token;vocab_size=len(tok)
model=LLM(model=str(modelpath),dtype='bfloat16',max_model_len=8192,max_num_seqs=64,max_num_batched_tokens=8192,gpu_memory_utilization=.88,enable_prefix_caching=True,generation_config='vllm',compilation_config={'mode':3},seed=0)

cohort=json.loads((shared/'T1/cohort.json').read_text())['rows'][:4096]
def load(row):
 t=json.loads(Path(row['tokens_file']).read_text());return t['full_ids'][:t['prompt_length']]
rows=[(r,load(r)) for r in cohort]
assert len({r['id'] for r,ids in rows})==4096
assert all(tok.decode(ids).endswith('<think>\n\n</think>\n\n') for r,ids in rows), 'Expected saved nonthinking prompt suffix'
if a.preflight:
 ordered=sorted(rows,key=lambda x:len(x[1]));rows=[ordered[0],ordered[len(ordered)//2],ordered[-1],ordered[-2]]
else:
 receipt=json.loads((out/'approval.json').read_text());assert receipt['passed'] and receipt['script_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 rows=rows[a.worker::a.workers]
rows=sorted(rows,key=lambda x:len(x[1]));dest=out/('preflight.jsonl' if a.preflight else f'part{a.worker}.jsonl');done=set()
if dest.exists():done={json.loads(l)['id'] for l in dest.read_text().splitlines()}
rows=[x for x in rows if x[0]['id'] not in done];t0=time.time();count=0
for offset in range(0,len(rows),64):
 batch=rows[offset:offset+64];cap=4096
 start=time.time()
 result=model.generate([{'prompt_token_ids':ids} for r,ids in batch],SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=cap,seed=0),use_tqdm=False)
 elapsed=time.time()-start
 with dest.open('a') as f:
  for (r,ids),response in zip(batch,result):
   seq=list(response.outputs[0].token_ids)
   assert seq and all(0<=x<vocab_size for x in seq)
   item={'id':r['id'],'source_row_id':r['source_row_id'],'prompt_token_ids':ids,'output_ids':seq,'text':tok.decode(seq,skip_special_tokens=True),'finish_reason':response.outputs[0].finish_reason,'batch_seconds':elapsed,'target_revision':'1cfa9a7208912126459214e8b04321603b3df60c'}
   f.write(json.dumps(item)+'\n')
  f.flush();os.fsync(f.fileno())
 count+=len(batch);progress={'worker':a.worker,'completed':len(done)+count,'total':len(done)+len(rows),'wall_seconds':time.time()-t0,'transformers':transformers.__version__,'preflight':a.preflight,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(out/('preflight_progress.json' if a.preflight else f'progress{a.worker}.json')).write_text(json.dumps(progress));print(progress,flush=True)

if not a.preflight:
 (out/f'complete{a.worker}.json').write_text(json.dumps(progress))
 import subprocess,sys
 subprocess.run([sys.executable,str(shared/'finalize_t2.py')],check=True)

model.llm_engine.engine_core.shutdown()
