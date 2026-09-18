"""Audit every saved full cohort; missing controls never count as passing."""
from shared import *
import sys
rows=[];disagreements=[];missing=[]
for c in [1,4,8,16,32]:
 paths={m:HERE/'serving_measurements'/f'{m}_c{c}.json' for m in ['ar','native','mapped']}
 if not all(p.exists() and read(p).get('complete') for p in paths.values()):missing.append(c);continue
 data={m:read(p) for m,p in paths.items()};refs={r['id']:r for r in data['ar']['rows']}
 assert len(refs)==512
 for m,x in data.items():
  rr={r['id']:r for r in x['rows']};assert rr.keys()==refs.keys();exact=0
  for k,r in rr.items():
   same=r['output_ids']==refs[k]['output_ids'];exact+=same
   if not same:
    a,b=r['output_ids'],refs[k]['output_ids'];i=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
    disagreements.append({'method':m,'clients':c,'id':k,'first_mismatch':i,'output_length':len(a),'reference_length':len(b)})
   assert 0<len(r['output_ids'])<=r['cap'] and r['finish_reason'] in ['stop','length']
  rows.append({'method':m,'clients':c,'exact_ar':exact,'requests':512,'timing_valid':x['timing_valid'],'source_sha256':sha(paths[m])})
passed=not missing and not disagreements and all(r['timing_valid'] for r in rows)
put(HERE/'results/serving_audit.json',{'passed':passed,'complete':not missing,'missing_client_controls':missing,'rows':rows,'disagreements':disagreements,'claim':'Identical-output throughput comparison released only if passed; preserve disagreeing raw records.'})
print('serving audit:',len(rows),'rows;',len(disagreements),'disagreements; missing',missing)
if disagreements:sys.exit(1)
