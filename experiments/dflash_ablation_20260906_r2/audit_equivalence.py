"""Strict token audit; never truncate, normalize, or replace model output IDs."""
import hashlib,json,sys
from pathlib import Path
R=Path(__file__).resolve().parent
VARIANT='C_l4096_n16384_added_linear'
def load(tag,label):
 paths=sorted((R/'measurements'/tag).glob(f'worker_*/{label}-r0.jsonl'))
 rows=[];sources=[]
 for p in paths:
  rows.extend(json.loads(x) for x in p.read_text().splitlines())
  sources.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
 assert len({x['group_id'] for x in rows})==len(rows)
 assert all(x['output_tokens']==len(x['output_ids']) and x['timing_valid'] for x in rows)
 return {x['group_id']:x for x in rows},sources
def compare(tag,left_label,right_label,count,right_tag=None):
 a,pa=load(tag,left_label);b,pb=load(right_tag or tag,right_label)
 assert len(a)==len(b)==count and a.keys()==b.keys()
 differences=[]
 for k,x in a.items():
  y=b[k];assert x['prompt_ids']==y['prompt_ids'] and x['row_id']==y['row_id']
  if x['output_ids']!=y['output_ids']:
   n=next((i for i,(u,v) in enumerate(zip(x['output_ids'],y['output_ids'])) if u!=v),min(len(x['output_ids']),len(y['output_ids'])))
   differences.append({'group_id':k,'index':x['index'],'first_difference':n,'left_length':len(x['output_ids']),'right_length':len(y['output_ids'])})
 wall_a=sum(x['wall_seconds'] for x in a.values());wall_b=sum(x['wall_seconds'] for x in b.values())
 tokens_a=sum(len(x['output_ids']) for x in a.values());tokens_b=sum(len(x['output_ids']) for x in b.values())
 return dict(left=left_label,right=right_label,count=count,exact_match=count-len(differences),differences=differences,prompt_ids_equal=True,left_tokens=tokens_a,right_tokens=tokens_b,left_seconds=wall_a,right_seconds=wall_b,right_over_left_wall_speedup=wall_b/wall_a,right_over_left_throughput_speedup=(tokens_a/wall_a)/(tokens_b/wall_b),source_files=pa+pb)
def audit(phase):
 count=8 if phase=='probe' else 128;tag='equivalence_'+phase
 comparisons=[compare(tag,VARIANT,'native8',count)]
 if phase=='full':
  current,_=load(tag,'native8');historical={}
  for w in (0,1):
   p=R.parent/'dflash_rollout_length_20260905/evaluation2048'/f'worker_{w}/native8-r0.jsonl'
   historical.update({x['group_id']:x for x in map(json.loads,p.read_text().splitlines())})
  assert current.keys()==historical.keys() and len(historical)==128
  assert all(x['row_id']==historical[k]['row_id'] and len(x['prompt_ids'])==historical[k]['prompt_tokens'] for k,x in current.items())
 if phase=='probe':
  comparisons.extend([compare(tag,VARIANT,'ar8',count),compare(tag,'native8','ar8',count),compare(tag,'ar8','ar8',count,'equivalence_probe_eager')])
 configs=[]
 for p in (R/'measurements'/tag).glob('worker_*/*.summary.json'):
  d=json.loads(p.read_text());c=d['config']
  assert c['model'].endswith('/dflash_qwen3_8b/target')
  assert c['dtype']=='bfloat16' and c['async_scheduling'] is False
  assert c['compilation_config']['mode']==0 and c['compilation_config']['cudagraph_mode']=='FULL'
  assert d['args']['cap']==(256 if phase=='probe' else 2048)
  assert all(x['passed'] for x in d['attachment_check'])
  if d['mode']==VARIANT:assert c['speculative_config']['model'].endswith('/exports/'+VARIANT)
  elif d['mode']=='native8':assert c['speculative_config']['model'].endswith('/dflash_qwen3_8b/draft')
  configs.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mode':d['mode'],'gpu_identity':d['gpu_identity'],'model':c['model'],'draft':c.get('speculative_config',{}).get('model')})
 assert len(configs)==(3 if phase=='probe' else 4)
 result={'passed':all(x['exact_match']==count for x in comparisons),'comparisons':comparisons,'verified_configs':configs,'benchmark_sha256':hashlib.sha256((R/'benchmark_equivalence_r1.py').read_bytes()).hexdigest(),'limitations':['Exact equality only for the tested prompts/settings/checkpoints; no global proof.','No generated tokens replaced, coerced, truncated or normalized for comparison.']}
 p=R/'results'/('equivalence_'+phase+'.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(result,indent=2))
 print(json.dumps({**result,'comparisons':[{k:v for k,v in x.items() if k!='source_files'} for x in comparisons]},indent=2))
 return result
if __name__=='__main__':audit(sys.argv[1])
