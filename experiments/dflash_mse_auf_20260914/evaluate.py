"""Transformers single-request eval; primary arithmetic mean of per-request TPS."""
import argparse,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'dflash_phase2_20260913'))
import torch
from common import *
from study import STUDY,study_hashes
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--task',required=True);p.add_argument('--method',default='mapped');p.add_argument('--cell');p.add_argument('--probe');p.add_argument('--epoch',type=int,choices=[1,2,3],required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args();c=config(a.config)
 if not a.preflight:release(c,'probe' if a.probe else 'eval')
 from runtime import setup,dflash_generate
 assert a.method=='mapped' and a.cell and not a.probe
 export=STUDY/'runs'/a.cell/f'epoch{a.epoch}'/'export'
 if not a.preflight:
  audit=read(STUDY/'validation'/f'{a.cell}_epoch{a.epoch}.json')
  assert audit['passed'] and audit['manual_audit'] and audit['export_sha256']==sha(export/'overrides.safetensors')
  assert audit['study_sha256']==study_hashes()
 target,wrapped,draft,tok,stops=setup(c,a.method,export)
 rows=read(path(c['eval'][a.task]));assert len(rows)==128 and len({r['id'] for r in rows})==128
 warm=read(path(c['warmup']));assert not({r['id'] for r in warm}&{r['id'] for r in rows})
 def inputs(r):
  if 'prompt_token_ids' in r:return torch.tensor([r['prompt_token_ids']],device='cuda')
  return tok(tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids.cuda()
 bs=1 if a.method=='ar' else 16
 for r in warm[:2]:dflash_generate(draft,wrapped,inputs(r),64,stops,0,1,0,block_size=bs)
 if a.preflight:
  # Deterministic short + long representatives, beyond warmup but before a full release.
  ranked=sorted(rows,key=lambda r:inputs(r).numel());rows=[ranked[i] for i in [0,len(ranked)//2,-1]]
 rows=rows[a.worker::a.workers]
 name=(a.cell+f'_epoch{a.epoch}')+('_'+a.probe if a.probe else '')+'_'+a.task+f'_part{a.worker}'
 dest=STUDY/('validation_eval' if a.preflight else 'measurements')/(name+'.json')
 fingerprint=digest({'config':c,'code':code_hashes(),'study':study_hashes(),'export_sha':sha(export/'overrides.safetensors') if export else None,'method':a.method,'task':a.task,'worker':a.worker,'workers':a.workers})
 result={'complete':False,'pair':c['pair'],'cell':a.cell,'auf_epoch':a.epoch,'export_sha256':sha(export/'overrides.safetensors'),'method':a.method,'probe':a.probe,'task':a.task,'cap':2048,'preflight':a.preflight,'fingerprint':fingerprint,'rows':[]}
 if dest.exists():
  old=read(dest);assert old['fingerprint']==fingerprint,'Refusing stale result reuse';result=old
 done={r['id'] for r in result['rows']}
 for row in rows:
  if row['id'] in done:continue
  ids=inputs(row);cap=64 if a.preflight else 2048
  torch.cuda.synchronize();t=time.perf_counter();stats=dflash_generate(draft,wrapped,ids,cap,stops,0,1,0,block_size=bs,return_stats=True);torch.cuda.synchronize();seconds=time.perf_counter()-t
  out=stats.output_ids[0,ids.shape[1]:].tolist()
  rec={'id':row['id'],'seconds':seconds,'output_ids':out,'mean_tps':len(out)/seconds,'emitted_lengths':stats.acceptance_lengths,'ttft':stats.time_to_first_token,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'text':tok.decode(out,skip_special_tokens=True)}
  if a.preflight:
   reference=dflash_generate(draft,target,ids,cap,stops,0,1,0,block_size=1,return_stats=True).output_ids[0,ids.shape[1]:].tolist()
   rec['ar_reference_ids']=reference;rec['agreement']=out==reference
  result['rows'].append(rec);put(dest,result)
 result['complete']=len(result['rows'])==len(rows);put(dest,result)
if __name__=='__main__':main()
