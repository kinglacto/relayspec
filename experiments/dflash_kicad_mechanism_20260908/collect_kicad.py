"""Fetch bounded outputs; separate exactness, speed and structural diagnostics."""
from pathlib import Path
import json,sys,dataclasses
import control as c
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'upstream'))
from erc_validator import run_erc

def main():
 paths=[f'measurements/kicad_probe_{t}/{s}.json' for t in ['base','kicad'] for s in ['ar','native']]
 j=c.access()
 try:raw=c.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({p:json.loads(Path(p).read_text()) for p in '+repr(paths)+'}))')
 finally:c.c.ssh('scancel '+j)
 ds=json.loads(raw)
 wanted=[x['group_id'] for x in json.loads((R/'setup/probe.json').read_text())]
 results={};diagnostics={}
 for target in ['base','kicad']:
  results[target]={}
  for side in ['ar','native']:
   path=f'measurements/kicad_probe_{target}/{side}.json';d=ds[path];p=R/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
   assert d['complete'] and [x['group_id'] for x in d['rows']]==wanted
   rows=d['rows'];T=sum(x['seconds'] for x in rows);N=sum(len(x['output_ids']) for x in rows)
   res={'seconds':T,'tokens':N,'tokens_per_second':N/T,'cap_terminations':sum(x['finish_reason']=='length' for x in rows)}
   if side=='native':
    refs={x['group_id']:x for x in ds[f'measurements/kicad_probe_{target}/ar.json']['rows']}
    bad=[x['group_id'] for x in rows if x['output_ids']!=refs[x['group_id']]['output_ids'] or x['finish_reason']!=refs[x['group_id']]['finish_reason']]
    V=sum(x['verification_iterations'] for x in rows);A=sum(x['accepted_draft_tokens'] for x in rows)
    res.update(exact=4-len(bad),disagreements=bad,tau=1+A/V,accepted=A,iterations=V,speedup_vs_ar=results[target]['ar']['seconds']/T)
   results[target][side]=res
  diagnostics[target]=[{'group_id':x['group_id'],'finish_reason':x['finish_reason'],'diagnostic':dataclasses.asdict(run_erc(x['text']))} for x in ds[f'measurements/kicad_probe_{target}/ar.json']['rows']]
 out={'targets':results,'structural_diagnostics':diagnostics,'quality_accuracy':None,'note':'Four-prompt diagnostic only. No functional correctness claim or statistically reliable full-workload speed estimate.'}
 (R/'results').mkdir(exist_ok=True);(R/'results/kicad_probe.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
