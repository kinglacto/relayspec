"""Two interpolations, two domains; canonical Transformers verification unchanged."""
from shared import *
import argparse,torch,time
from runtime import setup,dflash_generate
p=argparse.ArgumentParser();p.add_argument('--variant',choices=['auf_half_mse','decay_half_mse'],required=True);p.add_argument('--task',choices=['math','code'],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
if not a.preflight:gate('intervention')
export=HERE/'exports'/a.variant;target,wrapped,draft,tok,stops=setup(C,'mapped',export)
rows=read(path(C['eval'][a.task]));refs=read(P/'measurements'/f'T1_native_{a.task}_part0.json');refs={r['id']:r for r in refs['rows']}
if a.preflight:
 ranked=sorted(rows,key=lambda r:len(r['prompt_token_ids']));rows=[ranked[0],ranked[len(ranked)//2],ranked[-1]]
for r in read(path(C['warmup']))[:2]:
 ids=r.get('prompt_token_ids') or tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
 dflash_generate(draft,wrapped,torch.tensor([ids],device='cuda'),64,stops,0,1,0,block_size=16)
out=HERE/('validation_intervention' if a.preflight else 'intervention_measurements')/f'{a.variant}_{a.task}.json'
result={'complete':False,'variant':a.variant,'task':a.task,'export_sha':sha(export/'overrides.safetensors'),'source_hashes':source_hashes(),'rows':[]}
for r in rows:
 ids=torch.tensor([r['prompt_token_ids']],device='cuda');cap=64 if a.preflight else 2048
 torch.cuda.synchronize();t=time.perf_counter();s=dflash_generate(draft,wrapped,ids,cap,stops,0,1,0,block_size=16,return_stats=True);torch.cuda.synchronize();dt=time.perf_counter()-t;output=s.output_ids[0,ids.shape[1]:].tolist()
 ref=refs[r['id']]['output_ids'][:cap];v=dict(id=r['id'],output_ids=output,seconds=dt,emitted_lengths=s.acceptance_lengths,native_exact=output==ref,native_reference=ref)
 result['rows'].append(v);put(out,result)
 if not v['native_exact']:raise RuntimeError('Unexplained native output discrepancy; do not scale')
result['complete']=True;put(out,result)
