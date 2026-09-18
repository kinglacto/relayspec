"""Report fresh AR/native/mapper timing only after auditing all token arrays."""
import json,hashlib,random
from audit_equivalence import R,VARIANT,load,compare
import sys
sys.path.insert(0,str(R.parent))
from acceptance_metrics import aggregate

def report():
 groups={'ar8':load('equivalence_ar128','ar8'),'native8':load('equivalence_full','native8'),'mapper':load('equivalence_full',VARIANT)}
 ar=groups['ar8'][0]
 assert len(ar)==128
 for name,(rows,_) in groups.items():
  assert rows.keys()==ar.keys() and len(rows)==128
  assert all(rows[k]['prompt_ids']==ar[k]['prompt_ids'] for k in ar)
  assert all(0<len(x['output_ids'])<=2048 for x in rows.values())
 configs=[]
 for p in (R/'measurements/equivalence_ar128').glob('worker_*/*.summary.json'):
  d=json.loads(p.read_text());c=d['config']
  assert d['mode']=='ar8' and d['args']['workers']==4 and d['args']['cap']==2048
  assert c['model'].endswith('/dflash_qwen3_8b/target') and 'speculative_config' not in c
  assert c['compilation_config']['mode']==0 and not c['async_scheduling'] and c['dtype']=='bfloat16'
  assert all(x['passed'] for x in d['attachment_check'])
  configs.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'gpu_identity':d['gpu_identity']})
 assert len(configs)==4
 refs=list((R/'measurements/equivalence_ar128').glob('worker_*/*-references.json'))
 assert len(refs)==4 and all(x['passed'] for p in refs for x in json.loads(p.read_text()))
 comparisons=[compare('equivalence_full',VARIANT,'native8',128),compare('equivalence_full',VARIANT,'ar8',128,'equivalence_ar128'),compare('equivalence_full','native8','ar8',128,'equivalence_ar128')]
 table={}
 for name,(rows,sources) in groups.items():
  wall=sum(x['wall_seconds'] for x in rows.values());tokens=sum(len(x['output_ids']) for x in rows.values())
  table[name]={'tokens':tokens,'request_seconds':wall,'tokens_per_second':tokens/wall,'source_files':sources,'acceptance':aggregate(list(rows.values()))}
 for name in table:table[name]['speedup_vs_ar8']=table['ar8']['request_seconds']/table[name]['request_seconds']
 for left,right in [('mapper','ar8'),('native8','ar8'),('mapper','native8')]:
  rng=random.Random(42);keys=sorted(ar);ratios=[]
  for _ in range(2000):
   selected=[rng.choice(keys) for _ in keys]
   ratios.append(sum(groups[right][0][k]['wall_seconds'] for k in selected)/sum(groups[left][0][k]['wall_seconds'] for k in selected))
  ratios.sort()
  table[left]['paired_prompt_ci95_vs_'+right]=[ratios[50],ratios[1949]]
 result={'passed':all(x['exact_match']==128 for x in comparisons),'all_three_exact_match':sum(len({tuple(rows[k]['output_ids']) for rows,_ in groups.values()})==1 for k in ar),'count':128,'comparisons':comparisons,'table':table,'ar_configs':configs,'report_sha256':hashlib.sha256((R/'report_three_way.py').read_bytes()).hexdigest(),'limitations':['Original128 prompts, greedy2048-token cap, no thinking; equality is scoped to these settings.','Single measurement per prompt on independent L40S GPUs; confidence intervals capture prompt sampling, not repeated-run or hardware variance.','Summed sequential request times, not parallel job wall time, determine speedups.']}
 (R/'results/equivalence_three_way.json').write_text(json.dumps(result,indent=2))
 print(json.dumps({'passed':result['passed'],'all_three_exact_match':result['all_three_exact_match'],'table':{k:{kk:vv for kk,vv in v.items() if kk!='source_files'} for k,v in table.items()}},indent=2))
 return result
if __name__=='__main__':report()
