"""Fetch compact measurements; fail closed on missing rows or token disagreement."""
from pathlib import Path
import json,subprocess,shlex,argparse
import control as c
R=Path(__file__).resolve().parent
VARIANTS=['original','constant','centered','full']
def main(tag,count):
 j=c.access()
 try:
  paths=[f'measurements/math_{tag}_{v}/'+('native' if v in ['original','constant'] else 'mapped')+'.json' for v in VARIANTS]
  raw=c.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({p:json.loads(Path(p).read_text()) for p in '+repr(paths)+'}))')
 finally:c.c.ssh('scancel '+j)
 data=json.loads(raw);refpath=R.parent/'dflash_workload_transfer_20260908/measurements/node06full_math_math_ar/ar.json'
 refs={x['group_id']:x for x in json.loads(refpath.read_text())['rows']}
 wanted=[x['group_id'] for x in json.loads((R.parent/'dflash_workload_transfer_20260908/setup/math_eval.json').read_text())[:count]]
 results={}
 for v,path in zip(VARIANTS,paths):
  d=data[path];p=R/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
  rows=d['rows'];bad=[x['group_id'] for x in rows if x['output_ids']!=refs[x['group_id']]['output_ids'] or x['finish_reason']!=refs[x['group_id']]['finish_reason']]
  assert d['complete'] and [x['group_id'] for x in rows]==wanted
  A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows)
  results[v]={'exact':count-len(bad),'disagreements':bad,'seconds':sum(x['seconds'] for x in rows),'tau':1+A/V,'accepted':A,'iterations':V}
 total=results['original']['seconds']
 for x in results.values():x['speedup_vs_original']=total/x['seconds']
 out={'passed':all(x['exact']==count for x in results.values()),'count':count,'variants':results,'manual_audit_complete':False}
 (R/'validation'/f'math_{tag}.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',default='probe_r2');p.add_argument('--count',type=int,default=8);a=p.parse_args();main(a.tag,a.count)
