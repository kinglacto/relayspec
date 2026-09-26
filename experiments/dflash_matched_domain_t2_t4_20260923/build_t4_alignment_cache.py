#!/usr/bin/env python3
"""Build exact T4 alignment cache using CPU process parallelism."""
import argparse,concurrent.futures,json,multiprocessing,os,sys,time
from pathlib import Path
from t4_alignment_cache import *
SOURCE=TARGET=ALIGN=PIN=DOMAIN=None
def init(pin,domain):
 global SOURCE,TARGET,ALIGN,PIN,DOMAIN
 os.environ['TOKENIZERS_PARALLELISM']='false';DOMAIN=domain;PIN=pin
 from transformers import AutoTokenizer
 sys.path.insert(0,str(ROOT/'experiments/dflash_phase2_20260913/t4/upstream'))
 from experiments.handoff_transfer.cross.alignment import aligned_blocks
 cfg=json.loads((ROOT/'experiments/dflash_phase2_20260913/configs/T4.json').read_text())
 SOURCE=AutoTokenizer.from_pretrained(ROOT/cfg['source_model'],local_files_only=True)
 TARGET=AutoTokenizer.from_pretrained(ROOT/cfg['target_model'],local_files_only=True);ALIGN=aligned_blocks
def work(name):
 r=json.loads(Path(name).read_text());ids=r['full_ids'];assert ids==r['prompt_token_ids']+r['output_ids']
 if path_for(DOMAIN,ids,PIN).exists():read_cache(DOMAIN,ids,PIN);return dict(id=r['id'],cached=True,tokens=len(ids))
 t=time.perf_counter();out=ALIGN(ids,1,SOURCE,TARGET,candidate_positions=range(1,len(ids)-1));f=write_cache(DOMAIN,ids,PIN,out)
 return dict(id=r['id'],cached=False,seconds=time.perf_counter()-t,cache=str(f),tokens=len(ids))
def main():
 p=argparse.ArgumentParser();p.add_argument('--domain',required=True,choices=['codealpaca','chat']);p.add_argument('--workers',type=int,default=2)
 p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1);p.add_argument('--preflight',action='store_true');a=p.parse_args()
 assert os.environ.get('SLURM_JOB_ID') and 0<=a.shard_index<a.shard_count and 1<=a.workers<=int(os.environ['SLURM_CPUS_PER_TASK'])
 pin=digest(descriptor(a.domain));files=sorted(folder(a.domain).glob('rollouts/*.json'))
 if a.preflight:
  assert len(files)==16384;ranked=sorted(files,key=lambda f:len(json.loads(f.read_text())['full_ids']));files=[ranked[i] for i in [0,5461,10922,16383]]
 else:
  rel=json.loads((HERE/f'validation/T4_{a.domain}_alignment_preflight_release.json').read_text());assert rel['passed'] and rel['manual_audit'] and rel['pin']==pin
  files=[f for f in files if int(f.stem,16)%a.shard_count==a.shard_index]
 start=time.perf_counter();rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init,initargs=(pin,a.domain)) as pool:
  for row in pool.map(work,map(str,files),chunksize=1):
   rows.append(row)
   if len(rows)%128==0:print('aligned',len(rows),'/',len(files),flush=True)
 report=dict(complete=True,preflight=a.preflight,domain=a.domain,pin=pin,descriptor=descriptor(a.domain),job_id=os.environ['SLURM_JOB_ID'],
  snapshot_records=len(files),seconds=time.perf_counter()-start,workers=a.workers,shard_index=a.shard_index,shard_count=a.shard_count,
  newly_computed=sum(not r['cached'] for r in rows),reused=sum(r['cached'] for r in rows),rows=rows if a.preflight else None)
 out=HERE/'validation'/f"T4_{a.domain}_alignment_{report['job_id']}.json";out.write_text(json.dumps(report,indent=2)+'\n');print(out)
if __name__=='__main__':main()
