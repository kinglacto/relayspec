"""Parallel CPU execution of the original T4 prefix-alignment and sampling code."""
import sys,os,importlib.util,argparse,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
def init():
 global tt,st,sampling,aligned_blocks,original_digest
 os.environ['TOKENIZERS_PARALLELISM']='false'
 from transformers import AutoTokenizer
 c=config('T4');tt=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True);st=AutoTokenizer.from_pretrained(resolve(c['source_model']),local_files_only=True)
 spec=importlib.util.spec_from_file_location('quarter_sampling',ROOT/'experiments/dflash_mse25_20260914/sampling.py');sampling=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampling)
 sys.path.insert(0,str(UP));from experiments.handoff_transfer.cross.alignment import aligned_blocks
 from common import digest as original_digest
def one(args):
 f,dest,fp=args;r=read(f);assert r['fingerprint']==fp
 out=Path(dest)/(digest(r['id'])+'.json')
 if out.exists():
  saved=read(out);assert saved['fingerprint']==fp and saved['rollout_sha']==sha(f);return str(out)
 full=r['full_ids'];pre=r['prompt_length'];th=original_digest(full)
 align=aligned_blocks(full,1,st,tt,candidate_positions=range(1,len(full)-1));population=sorted(align['blocks'],key=lambda b:b['target_anchor']);prompt_count=sum(b['target_anchor']<pre for b in population)
 assert 0<prompt_count<len(population),(r['id'],'Missing eligible segment')
 choose=sampling.select_positions(th,prompt_count,len(population),'prompt_response');selected=[population[k] for k in choose]
 row=dict(id=r['id'],target_ids=full,source_ids=align['source_ids'],target_positions=[b['target_anchor'] for b in selected],source_positions=[b['source_anchor'] for b in selected],prompt_length=pre,token_hash=th,scope='25% of eligible shared text-prefix endpoints per segment, not 25% of all target tokens')
 put(out,dict(row=row,fingerprint=fp,rollout_sha=sha(f)));return str(out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--workers',type=int,default=2);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);a=p.parse_args();assert 0<=a.part<a.parts;fp=fingerprint('T4')
 if not a.preflight:
  release=read(run('T4')/'validation/alignment_release.json');assert release['passed'] and release['manual_audit'] and release['fingerprint']==fp and release['script_sha']==sha(__file__)
 src=run('T4')/('preflight_vllm_4096' if a.preflight else 'rollouts');dest=run('T4')/('alignment_check' if a.preflight else 'alignment');manifest=read(src/'manifest.json');assert manifest['complete'] and manifest['fingerprint']==fp
 files=manifest['files'];assert len(files)==(5 if a.preflight else 16384)
 assert not a.preflight or a.parts==1
 files=[f for i,f in enumerate(files) if i%a.parts==a.part]
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  outputs=[]
  for f in pool.map(one,[(f,str(dest),fp) for f in files],chunksize=1):
   outputs.append(f)
   if len(outputs)%128==0:print('Aligned',len(outputs),'of',len(files),flush=True)
 rows=[read(f)['row'] for f in outputs]
 if a.preflight:
  original={r['id']:r for r in read(run('T4')/'preflight_features/manifest.json')['rows']}
  assert all(r==original[r['id']] for r in rows),'CPU preparation changed source IDs/positions/sampling'
 put(dest/('manifest.json' if a.parts==1 else f'part{a.part}.json'),dict(complete=True,rows=rows,fingerprint=fp,script_sha=sha(__file__),preflight=a.preflight,parts=a.parts,part=a.part));print('PASS',len(rows),'aligned records',flush=True)
