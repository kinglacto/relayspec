"""Reuse saved prompts and controls; measure only new adapted draft pipelines."""
import sys,argparse,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
sys.path.insert(0,str(HERE))
from runtime import setup_mlp,setup_eagle
import torch
p=argparse.ArgumentParser();p.add_argument('--kind',choices=['mlp','eagle'],required=True);p.add_argument('--task',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
c=read(HERE.parent/'dflash_phase2_20260913/configs/T1.json');cell=a.kind+'_n16384';export=HERE/('validation_fits' if a.preflight else 'runs')/cell/'export'
if not a.preflight:assert read(HERE/'validation'/f'{a.kind}_eval_approved.json')['passed']
rows=read(path(c['eval'][a.task]));warm=read(path(c['warmup']));assert len(rows)==128
if a.preflight:
 dev=sorted(rows,key=lambda x:len(x['prompt_token_ids']));rows=[dev[0],dev[len(dev)//2],dev[-1]]
cap=64 if a.preflight else 2048
if a.kind=='mlp':target,wrapped,draft,tok,stops,generate=setup_mlp(c,export)
else:
 model=setup_eagle(c,export);tok=model.tokenizer
 sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913/t1_eagle'))
 from output_contract import response_prefix
capacity=max(len(r['prompt_token_ids']) for r in rows+warm)+2048+92
@torch.inference_mode()
def gen(row,budget):
 ids=torch.tensor([row['prompt_token_ids']],device='cuda')
 if a.kind=='mlp':
  s=generate(draft,wrapped,ids,budget,stops,0,1,0,block_size=16,return_stats=True)
  tokens=s.output_ids[0,ids.shape[1]:].tolist();lengths=s.acceptance_lengths
  return dict(output_ids=tokens,emitted_lengths=lengths,verification_steps=len(lengths),accepted_total=sum(lengths),acceptance_definition='emitted verification tokens; initial prefill token excluded')
 out,new,index=model.eagenerate(ids,temperature=0,top_p=1,top_k=0,max_new_tokens=budget,max_length=capacity,log=True)
 raw=out[0,ids.shape[1]:].tolist();tokens=response_prefix(raw,budget,tok.eos_token_id)
 return dict(output_ids=tokens,raw_output_ids=raw,verification_steps=int(index)+1,accepted_total=int(new),acceptance_definition='upstream EAGLE emitted tokens / verification iterations; raw tail preserved')
for row in warm[:2]:gen(row,64)
dest=HERE/('validation_eval' if a.preflight else 'measurements')/(a.kind+'_'+a.task+'.json')
fingerprint=digest(dict(config=c,export=sha(export/'mapper.pt'),kind=a.kind,task=a.task,cap=cap,code={p.name:sha(p) for p in HERE.glob('*.py')}))
result=dict(complete=False,fingerprint=fingerprint,kind=a.kind,task=a.task,cap=cap,rows=[])
if dest.exists():
 result=read(dest);assert result['fingerprint']==fingerprint
for row in rows:
 if row['id'] in {x['id'] for x in result['rows']}:continue
 torch.cuda.synchronize();t=time.perf_counter();r=gen(row,cap);torch.cuda.synchronize();seconds=time.perf_counter()-t
 if a.preflight:
  control_path=(HERE.parent/'dflash_phase2_20260913/measurements'/f'T1_native_{a.task}_part0.json') if a.kind=='mlp' else (HERE.parent/'dflash_phase2_20260913/t1_eagle/measurements'/f'{a.task}.json')
  control=next(v for v in read(control_path)['rows'] if v['id']==row['id']);r['saved_reference_ids']=control['output_ids'][:cap];r['agreement']=r['output_ids']==r['saved_reference_ids']
 r.update(id=row['id'],seconds=seconds,mean_tps=len(r['output_ids'])/seconds,text=tok.decode(r['output_ids']),peak_gpu_bytes=torch.cuda.max_memory_allocated())
 result['rows'].append(r);put(dest,result);print(a.kind,a.task,len(result['rows']),flush=True)
result['complete']=True;put(dest,result)
